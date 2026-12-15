#pragma once
#include "PathTracerMaterial.h"

constant uint previewToneMappingReinhard = 1;
constant uint previewToneMappingACESApproximation = 2;

static inline float3 preview_aces(float3 color) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return saturate((color * (a * color + b)) / (color * (c * color + d) + e));
}

static inline float3 preview_apply_view_transform(float3 linearColor, float exposure, uint toneMappingMode) {
    float exposureMultiplier = exp2(clamp(exposure, -10.0, 10.0));
    float3 exposedColor = max(linearColor, float3(0.0)) * exposureMultiplier;
    if (toneMappingMode == previewToneMappingReinhard) {
        return exposedColor / (exposedColor + float3(1.0));
    }
    if (toneMappingMode == previewToneMappingACESApproximation) {
        return preview_aces(exposedColor);
    }
    return exposedColor;
}

static inline float3 preview_apply_view_transform(float3 linearColor, constant PathTracerUniforms& uniforms) {
    return preview_apply_view_transform(linearColor, uniforms.viewOptions.x, (uint)round(uniforms.viewOptions.y));
}

// A point or spot light's body, in source radii: geometry this close to the light is the source itself,
// so its shadow rays stop there. A bit over one radius, so a bulb mesh modelled at the light's radius
// is inside it.
constant float ptLightBodyScale = 1.5;

static inline float3 preview_background(float3 direction, constant PathTracerUniforms& uniforms) {
    if (uniforms.backgroundZenith.w < 0.5) {
        return uniforms.backgroundZenith.rgb;
    }
    if (direction.y >= 0.0) {
        float t = sqrt(saturate(direction.y));
        return mix(uniforms.backgroundHorizon.rgb, uniforms.backgroundZenith.rgb, t);
    }
    float t = saturate(-direction.y * 2.0);
    return mix(uniforms.backgroundHorizon.rgb, uniforms.backgroundGround.rgb, t);
}

// The host's environment cube (texture 11), shown and gathered in place of the background colours behind a
// procedural-sky or cubemap background (`backgroundZenith.w == 2`), as the raster sky and IBL use it.
struct PathTracerEnvironment {
    texturecube<float> cube;
};

static inline bool preview_uses_environment_cube(constant PathTracerUniforms& uniforms) {
    return uniforms.backgroundZenith.w > 1.5;
}

static inline float3 preview_environment_cube_radiance(float3 direction, constant PathTracerUniforms& uniforms,
                                                       PathTracerEnvironment environment) {
    constexpr sampler cubeSampler(coord::normalized, address::repeat, filter::linear, mip_filter::linear);
    return max(environment.cube.sample(cubeSampler, direction, level(0.0)).rgb, float3(0.0))
        * max(uniforms.backgroundGround.w, 0.0);
}

static inline float3 preview_background(float3 direction, constant PathTracerUniforms& uniforms,
                                        PathTracerEnvironment environment) {
    return preview_uses_environment_cube(uniforms)
        ? preview_environment_cube_radiance(direction, uniforms, environment)
        : preview_background(direction, uniforms);
}

// Radiance the surroundings send *onto* the scene — what a continuation ray or an environment NEE
// sample gathers when it escapes. The raster path lights every surface with the same constant
// (`frame.environmentLighting`, its stand-in for image-based lighting), so with this the two paths
// agree on an unoccluded surface exactly (radiance L over the hemisphere → outgoing albedo × L) and the
// path tracer additionally occludes it where the raster path relies on AO. Without an authored term
// the background colour keeps acting as the environment light, as before.
static inline float3 preview_environment_radiance(float3 direction, constant PathTracerUniforms& uniforms,
                                                  PathTracerEnvironment environment) {
    // An environment cube lights the scene itself, as the raster path's IBL built from it does.
    if (preview_uses_environment_cube(uniforms)) {
        return preview_environment_cube_radiance(direction, uniforms, environment);
    }
    if (uniforms.environmentLighting.w > 0.5) {
        return max(uniforms.environmentLighting.rgb, float3(0.0));
    }
    return preview_background(direction, uniforms);
}

static inline float preview_volumetric_density_at(float3 worldPos, constant PathTracerUniforms& uniforms) {
    if (!atomic_medium_contains(worldPos, uniforms.volumetricBoundsMin, uniforms.volumetricBoundsMax,
                                uniforms.volumetricFootprint)) {
        return 0.0;
    }
    float heightFalloff = max(uniforms.volumetricOptions.z, 0.0);
    if (heightFalloff <= 0.0) {
        return 1.0;
    }
    float altitude = max(worldPos.y - uniforms.volumetricOptions.w, 0.0);
    return exp(-altitude * heightFalloff);
}

static inline float preview_volumetric_hg_phase(float cosTheta, float anisotropy) {
    float g = clamp(anisotropy, -0.95, 0.95);
    float g2 = g * g;
    float denominator = max(1.0 + g2 - 2.0 * g * clamp(cosTheta, -1.0, 1.0), 0.001);
    return (1.0 - g2) / max(4.0 * pi * pow(denominator, 1.5), 0.0001);
}

// Per-march-sample in-scatter from one analytic light, shadowed by a ray toward the light through the
// scene query — the path-traced counterpart of the raster march's shadow-map taps, so both renderers
// carve the same light shafts out of the medium. The shadow ray is gated by the light's castsShadows
// flag (shadowData.x), matching both the raster volumetrics (only shadow-mapped lights occlude the
// medium) and the PT direct-lighting loop.
// Punctual (point/spot) distance attenuation over the light's finite range, matching the raster
// forward path (`punctual_distance_attenuation` in AtomicForwardShading.h) so both backends agree on
// a light's reach. `falloffMode` (PathTracerLight.volumetricData.z): 0 = smooth quadratic window
// (1 - d/r)^2 (default), 1 = linear (1 - d/r). Both are exactly zero at range.
static inline float pt_punctual_distance_attenuation(float distanceToLight, float range, float falloffMode) {
    float window = 1.0 - saturate(distanceToLight / max(range, 0.0001));
    return falloffMode > 0.5 ? window : window * window;
}

template<typename Scene>
static inline float3 preview_volumetric_light_radiance(float3 samplePosition,
                                                float3 viewRayDirection,
                                                PathTracerLight light,
                                                thread const Scene& scene,
                                                constant PathTracerUniforms& uniforms) {
    float volumetricMultiplier = max(light.volumetricData.y, 0.0);
    if (light.volumetricData.x <= 0.5 || volumetricMultiplier <= 0.0 || light.colorAndIntensity.w <= 0.0) {
        return float3(0.0);
    }

    float lightType = light.positionAndType.w;
    bool isDirectional = lightType > 0.5 && lightType < 1.5;
    bool isSpot = lightType > 1.5 && lightType < 2.5;
    if (lightType > 2.5) {
        return float3(0.0);
    }

    float3 lightDirection;
    float attenuation = 1.0;
    float shadowMaxDistance = 1.0e6;
    if (isDirectional) {
        lightDirection = normalize(-light.directionAndRange.xyz);
    } else {
        float3 toLight = light.positionAndType.xyz - samplePosition;
        float distanceToLight = length(toLight);
        if (distanceToLight <= 0.0001) {
            return float3(0.0);
        }
        lightDirection = toLight / distanceToLight;
        shadowMaxDistance = max(distanceToLight - 0.002, 0.001);
        attenuation = pt_punctual_distance_attenuation(distanceToLight, light.directionAndRange.w,
                                                       light.volumetricData.z);
        if (isSpot) {
            float3 spotAxis = normalize(light.directionAndRange.xyz);
            float cosAngle = dot(spotAxis, -lightDirection);
            attenuation *= smoothstep(light.shadowData.w, light.shadowData.z, cosAngle);
        }
    }

    if (attenuation <= 0.0) {
        return float3(0.0);
    }

    // Occlusion toward the light. Skipped for an empty scene: the query types read triangles[0]
    // unconditionally, which is out of bounds when no geometry was uploaded (pt_trace_path never runs
    // then, so this would be the only query to fire). `visibility` ignores the surface-normal
    // argument — no medium normal exists anyway.
    bool hasGeometry = (uint)round(uniforms.principalPointAndCounts.z) > 0u;
    if (hasGeometry && light.shadowData.x > 0.5
        && scene.visibility(samplePosition, lightDirection, lightDirection, shadowMaxDistance) <= 0.5) {
        return float3(0.0);
    }

    // Photon travel is -lightDirection on arrival and -viewRayDirection towards the eye.
    float anisotropy = isDirectional ? uniforms.volumetricParams.w : uniforms.volumetricRender.z;
    float phase = preview_volumetric_hg_phase(dot(lightDirection, viewRayDirection), anisotropy);
    return max(light.colorAndIntensity.rgb, float3(0.0))
        * max(light.colorAndIntensity.w, 0.0)
        * volumetricMultiplier
        * attenuation
        * phase;
}

// Single-scattering march along the camera ray, applied on top of the traced radiance. Mirrors the
// raster `integrate_volumetric_medium`: Beer-style extinction, constant ambient in-scatter, per-light
// shadowed injection (shadow rays here, shadow maps there), optional exponential height falloff. The
// march offset within each step is jittered per accumulation frame (`frameSeed`) — the sharp shadowed
// in-scatter would otherwise band at fixed sample centers, and unlike the raster's screen-space dither
// the jitter here converges through progressive accumulation. Early-out when volumetrics are disabled
// is unchanged (default-off stays byte-identical).
template<typename Scene>
static inline float3 preview_apply_volumetric_medium(float3 linearColor,
                                              float3 origin,
                                              float3 direction,
                                              float hitDistance,
                                              thread const Scene& scene,
                                              constant PathTracerLight* lights,
                                              constant PathTracerUniforms& uniforms,
                                              uint frameSeed,
                                              uint pixelSeed) {
    if (uniforms.volumetricParams.x < 0.5) {
        return linearColor;
    }

    float3 rayDirection = normalize(direction);
    float maxDistance = max(uniforms.volumetricOptions.x, 0.001);
    float2 interval = atomic_medium_interval(origin, rayDirection, hitDistance > 0.0 ? hitDistance : FLT_MAX,
        maxDistance, uniforms.volumetricBoundsMin, uniforms.volumetricBoundsMax);
    int sampleCount = clamp((int)round(uniforms.volumetricOptions.y), 1, 32);
    float stepLength = interval.y / max((float)sampleCount, 1.0);
    float scattering = max(uniforms.volumetricParams.y, 0.0);
    float absorption = max(uniforms.volumetricParams.z, 0.0);
    float extinction = scattering + absorption;
    if (extinction <= 0.0 || stepLength <= 0.0) {
        return linearColor;
    }

    float opticalDepth = 0.0;
    float3 inScatter = float3(0.0);
    float3 ambientScatter = max(uniforms.volumetricAmbient.rgb, float3(0.0)) * max(uniforms.volumetricAmbient.w, 0.0);
    // The host bounds this count to the packed analytic-light buffer's capacity.
    uint lightCount = (uint)round(uniforms.principalPointAndCounts.w);
    float stepOffset = preview_hash_unit(pixelSeed * 9781u + frameSeed * 26699u + 4243u);

    for (int i = 0; i < sampleCount; ++i) {
        float travel = interval.x + (float(i) + stepOffset) * stepLength;
        float3 samplePosition = origin + rayDirection * travel;
        float density = preview_volumetric_density_at(samplePosition, uniforms);
        if (density <= 0.00001) {
            continue;
        }

        float transmittance = exp(-extinction * opticalDepth);
        float3 source = ambientScatter;
        for (uint lightIndex = 0; lightIndex < lightCount; ++lightIndex) {
            source += preview_volumetric_light_radiance(samplePosition, rayDirection, lights[lightIndex], scene, uniforms);
        }
        inScatter += source * scattering * density * transmittance * stepLength;
        opticalDepth += density * stepLength;
    }

    float surfaceTransmittance = exp(-extinction * opticalDepth);
    return linearColor * surfaceTransmittance + inScatter;
}

// Screen-space motion vector + device depth for the temporal AOVs. `curPoint` is the CURRENT-frame
// world-space surface hit (`w = 1`) or a ray direction for the background (`w = 0`, a point at infinity →
// translation-invariant, rotation still moves it). `prevPoint` is where that same surface point sat LAST
// frame in world space: for a static object it equals `curPoint` (pure camera reprojection); for a mover
// it is the current point pushed through the per-object motion delta (see `pt_previous_world_position`),
// so the AOV captures BOTH camera and object motion. The current point is projected through the current
// view-projection and the previous point through the previous view-projection; motion follows the MetalFX
// convention (points to the pixel's location in the PREVIOUS frame, i.e. prevPixel - curPixel). Depth is
// clip.z/clip.w in [0,1], matching `f_path_tracer_depth`.
static inline void preview_motion_and_depth(float3 curPoint, float3 prevPoint, float w,
                                     constant PathTracerUniforms& uniforms,
                                     thread float2& outMotion, thread float& outDepth) {
    outMotion = float2(0.0);
    outDepth = 1.0;
    float4 curClip = uniforms.viewProjection * float4(curPoint, w);
    if (fabs(curClip.w) < 1e-6) { return; }
    float2 curNdc = curClip.xy / curClip.w;
    float2 curPixel = float2((curNdc.x * 0.5 + 0.5) * uniforms.viewport.x,
                             (0.5 - curNdc.y * 0.5) * uniforms.viewport.y);
    outDepth = clamp(curClip.z / curClip.w, 0.0, 1.0);

    float4 prevClip = uniforms.previousViewProjection * float4(prevPoint, w);
    if (fabs(prevClip.w) < 1e-6) { return; }
    float2 prevNdc = prevClip.xy / prevClip.w;
    float2 prevPixel = float2((prevNdc.x * 0.5 + 0.5) * uniforms.viewport.x,
                              (0.5 - prevNdc.y * 0.5) * uniforms.viewport.y);
    outMotion = prevPixel - curPixel;
}

template<typename Scene>
static inline float3 preview_direct_lighting(PreviewHit hit,
                                      float3 baseColor,
                                      float roughness,
                                      float metallic,
                                      float specularStrength,
                                      float clearcoat,
                                      float clearcoatRoughness,
                                      float sheen,
                                      float3 sheenTint,
                                      float sheenRoughness,
                                      float anisotropy,
                                      float anisotropyRotation,
                                      float3 surfaceNormal,
                                      float3 viewDirection,
                                      bool includeSpecular,
                                      thread const Scene& scene,
                                      constant PathTracerLight* lights,
                                      constant PathTracerUniforms& uniforms,
                                      PathTracerTextureAtlas materialTextureAtlas,
                                      constant PathTracerTextureRegion* materialTextureRegions,
                                      uint materialTextureRegionCount,
                                      sampler materialSampler,
                                      uint sampleIndex,
                                      uint pixelSeed,
                                      bool selectsOneLight = false) {
    float3 normal = normalize(surfaceNormal);
    float3 V = normalize(viewDirection);
    float NdotV = max(dot(normal, V), 0.0001);
    float3 F0 = mix(float3(0.08 * specularStrength), baseColor, metallic);
    float clearcoatAmount = saturate(clearcoat);
    float resolvedClearcoatRoughness = clamp(clearcoatRoughness, 0.04, 1.0);
    float anisotropyAmount = saturate(anisotropy);
    float3 anisotropicTangent = float3(1.0, 0.0, 0.0);
    float3 anisotropicBitangent = float3(0.0, 1.0, 0.0);
    if (anisotropyAmount > 0.0) {
        preview_rotated_anisotropy_frame(hit, normal, anisotropyRotation, anisotropicTangent, anisotropicBitangent);
    }
    float3 color = float3(0.0);
    // A thin translucent surface lets this share of the light through to its far side (`pt_diffuse_transmission`):
    // its diffuse reflection keeps the rest, and a light behind it shines through, scattered.
    float diffuseTransmission = pt_diffuse_transmission(hit.triangle) * (1.0 - metallic);
    // Share the host's admitted count; a second shader cap silently drops valid lights.
    uint lightCount = (uint)round(uniforms.principalPointAndCounts.w);

    // Subsurface mask (`TextureMaterial.subsurfaceTexture`, red channel): weights the scalar amount per
    // texel, matching the raster forward pass. Slot -1 (no map) keeps the uniform amount.
    float subsurfaceMask = 1.0;
    if (preview_valid_texture_slot(hit.triangle.textureSlots3.z, materialTextureRegionCount)) {
        subsurfaceMask = saturate(preview_sample_texture(
            materialTextureAtlas,
            materialTextureRegions,
            materialTextureRegionCount,
            materialSampler,
            hit.triangle.textureSlots3.z,
            hit.uv,
            float3(1.0)
        ).r);
    }
    // One light per vertex (`selectsOneLight`): a first pass weighs every light by what it would add
    // without its shadow (no rays), a second shades the light picked in proportion to that weight, with its
    // shadow, divided by the chance of picking it. Unbiased, since a light that adds nothing unshadowed adds
    // nothing shadowed, and it traces one shadow ray per vertex instead of one per light.
    bool picksOneLight = selectsOneLight && lightCount > 1u;
    uint pickedLight = 0u;
    float pickedWeight = 0.0;
    float weightSum = 0.0;
    uint passCount = picksOneLight ? 2u : 1u;
    for (uint lightPass = 0u; lightPass < passCount; ++lightPass) {
        bool weighing = picksOneLight && lightPass == 0u;
        bool traceShadows = !weighing;
        uint firstLight = 0u;
        uint endLight = lightCount;
        if (picksOneLight && lightPass == 1u) {
            if (weightSum <= 0.0) {
                break;
            }
            firstLight = pickedLight;
            endLight = pickedLight + 1u;
        }
        for (uint i = firstLight; i < endLight; ++i) {
            float3 lightColor = float3(0.0);
            // `continue` below leaves this block for the bookkeeping after it.
            do {
                PathTracerLight light = lights[i];
                float lightType = light.positionAndType.w;
                bool isDirectional = lightType > 0.5 && lightType < 1.5;
                bool isSpot = lightType > 1.5 && lightType < 2.5;
                // PT type encoding: 3 = ambient (never submitted; skipped), 4 = analytic rect area light.
                bool isAreaRect = lightType > 3.5;
                if (lightType > 2.5 && !isAreaRect) {
                    continue;
                }

                float3 L;
                float attenuation = 1.0;
                float shadowMaxDistance = 1.0e6;
                if (isAreaRect) {
                    // Analytic rect emitter, next-event estimation: sample a target uniformly on the rect
                    // (pdf 1/area) and weight by the standard area-to-solid-angle factor
                    // cos(light) * area / d^2 — the same estimator emissive-quad geometry would give this
                    // direct term. Shadow rays toward the sampled point make the penumbra match the rect,
                    // and the raster path's smooth range window is applied for cross-renderer consistency.
                    float3 center = light.positionAndType.xyz;
                    float3 rectNormal = normalize(light.directionAndRange.xyz);
                    float3 tangent = light.areaTangentAndHalfWidth.xyz;
                    float halfWidth = max(light.areaTangentAndHalfWidth.w, 1.0e-4);
                    float halfHeight = max(light.areaData.x, 1.0e-4);
                    bool twoSided = light.areaData.y > 0.5;

                    float2 rotation = preview_hash2(pixelSeed + i * 197u);
                    float u = preview_fract(preview_halton(sampleIndex, 5u) + rotation.x) * 2.0 - 1.0;
                    float v = preview_fract(preview_halton(sampleIndex, 7u) + rotation.y) * 2.0 - 1.0;
                    float3 bitangent = cross(tangent, rectNormal);
                    float3 sampledPosition = center + tangent * (u * halfWidth) + bitangent * (v * halfHeight);

                    float3 toLight = sampledPosition - hit.position;
                    float distanceToLight = max(length(toLight), 1.0e-4);
                    L = toLight / distanceToLight;
                    float cosLight = dot(rectNormal, -L);
                    if (!twoSided && cosLight <= 0.0) {
                        continue;
                    }
                    cosLight = abs(cosLight);

                    float range = max(light.directionAndRange.w, 0.0001);
                    float normalizedDistance = saturate(length(center - hit.position) / range);
                    float window = 1.0 - normalizedDistance * normalizedDistance;
                    window *= window;

                    float rectArea = 4.0 * halfWidth * halfHeight;
                    attenuation = cosLight * rectArea / (distanceToLight * distanceToLight) * window;
                    shadowMaxDistance = max(distanceToLight - 0.002, 0.001);
                } else if (isDirectional) {
                    L = preview_sampled_directional_light_direction(-light.directionAndRange.xyz, sampleIndex, pixelSeed + i * 131u);
                } else {
                    float3 centerToLight = light.positionAndType.xyz - hit.position;
                    float centerDistance = length(centerToLight);
                    float3 centerDirection = centerDistance > 0.0001 ? centerToLight / centerDistance : float3(0.0, 1.0, 0.0);
                    float3 sampledPosition = preview_sampled_local_light_position(
                        light.positionAndType.xyz,
                        centerDirection,
                        max(light.shadowData.y, 0.0),
                        sampleIndex,
                        pixelSeed + i * 193u
                    );
                    float3 toLight = sampledPosition - hit.position;
                    float distanceToLight = length(toLight);
                    L = distanceToLight > 0.0001 ? toLight / distanceToLight : centerDirection;
                    // The shadow ray stops at the light's body: geometry within it is the source itself (a
                    // bulb around its light), which must not shadow its own light.
                    float bodyRadius = max(light.shadowData.y, 0.0) * ptLightBodyScale;
                    shadowMaxDistance = max(distanceToLight - bodyRadius - 0.002, 0.001);
                    attenuation = pt_punctual_distance_attenuation(distanceToLight, light.directionAndRange.w,
                                                                   light.volumetricData.z);
                    if (isSpot) {
                        float3 spotAxis = normalize(light.directionAndRange.xyz);
                        float cosAngle = dot(spotAxis, -L);
                        attenuation *= smoothstep(light.shadowData.w, light.shadowData.z, cosAngle);
                    }
                }

                // Approximate subsurface translucency, evaluated before the front-facing early-out so a
                // back light still bleeds through. Uses unshadowed radiance so thin objects transmit light.
                float sssAmount = saturate(hit.triangle.attenuationAndSubsurface.w) * subsurfaceMask;
                if (includeSpecular && sssAmount > 0.0) {
                    float signedNdotL = dot(normal, L);
                    float wrappedFront = max((signedNdotL + 0.5) / 1.5, 0.0);
                    float backFacing = max(-signedNdotL, 0.0);
                    float scatter = (wrappedFront * 0.25 + backFacing * 0.5) * sssAmount * (1.0 - metallic);
                    float3 sssColor = max(hit.triangle.subsurfaceColorAndRadius.rgb, float3(0.0));
                    float3 unshadowedRadiance = light.colorAndIntensity.rgb * light.colorAndIntensity.w * attenuation;
                    lightColor += sssColor * unshadowedRadiance * scatter;
                }

                float NdotL = max(dot(normal, L), 0.0);
                if (diffuseTransmission > 0.0 && NdotL <= 0.0 && attenuation > 0.0) {
                    // The light is behind the sheet: what passes it scatters out of this side. The shadow ray leaves
                    // from the far side, so the sheet itself does not block it.
                    float farVisibility = traceShadows && light.shadowData.x > 0.5
                        ? scene.visibility(hit.position, -normal, L, shadowMaxDistance)
                        : 1.0;
                    float3 farRadiance = light.colorAndIntensity.rgb * light.colorAndIntensity.w * attenuation * farVisibility;
                    lightColor += diffuseTransmission * baseColor / pi * farRadiance * max(-dot(normal, L), 0.0);
                }
                if (NdotL <= 0.0 || attenuation <= 0.0) {
                    continue;
                }

                // Shadow rays leave from the smooth surface the vertex normals describe (see
                // `PreviewHit.shadingPosition`): from the facet itself, a light the shading normal sees but
                // the facet's plane does not would be blocked by the neighbouring facet — the shadow
                // terminator that drew hard dark wedges on coarse smooth-shaded meshes.
                float visibility = traceShadows && light.shadowData.x > 0.5
                    ? scene.visibility(hit.frontFacing ? hit.shadingPosition : hit.position, normal, L, shadowMaxDistance)
                    : 1.0;
                float3 radiance = light.colorAndIntensity.rgb * light.colorAndIntensity.w * attenuation * visibility;
                float3 H = normalize(L + V);
                float HdotV = max(dot(H, V), 0.0);
                float3 F = includeSpecular
                    ? fresnel_schlick(HdotV, F0)
                    : float3(0.0);
                float3 kD = includeSpecular
                    ? (1.0 - fresnel_schlick(HdotV, float3(0.08 * specularStrength))) * (1.0 - metallic)
                    : float3(1.0 - metallic);
                float3 diffuseBRDF = kD * baseColor / pi * (1.0 - diffuseTransmission);
                lightColor += diffuseBRDF * radiance * NdotL;

                if (includeSpecular && (specularStrength > 0.0 || metallic > 0.0)) {
                    float NdotH = max(dot(normal, H), 0.0);
                    float D = anisotropyAmount > 0.0
                        ? preview_distribution_ggx_anisotropic(
                            normal,
                            H,
                            anisotropicTangent,
                            anisotropicBitangent,
                            roughness,
                            anisotropyAmount
                        )
                        : distribution_ggx(NdotH, roughness);
                    float G = geometry_smith(NdotV, NdotL, roughness);
                    float3 specularBRDF = (D * G * F) / max(4.0 * NdotV * NdotL, 0.0001);
                    lightColor += specularBRDF * radiance * NdotL;
                }

                if (includeSpecular && clearcoatAmount > 0.0) {
                    float NdotH = max(dot(normal, H), 0.0);
                    float Dcc = distribution_ggx(NdotH, resolvedClearcoatRoughness);
                    float Gcc = geometry_smith(NdotV, NdotL, resolvedClearcoatRoughness);
                    float3 Fcc = fresnel_schlick(HdotV, float3(0.04));
                    float3 clearcoatBRDF = (Dcc * Gcc * Fcc) / max(4.0 * NdotV * NdotL, 0.0001);
                    lightColor += clearcoatBRDF * radiance * NdotL * clearcoatAmount;
                }

                if (includeSpecular && sheen > 0.0) {
                    lightColor += preview_sheen_brdf(sheen, sheenTint, sheenRoughness, HdotV, metallic) * radiance * NdotL;
                }
            } while (false);

            if (weighing) {
                // Weighted reservoir sampling over the stream of lights: keeps light i with chance w_i / sum.
                float weight = dot(lightColor, float3(0.2126, 0.7152, 0.0722));
                if (weight > 0.0) {
                    weightSum += weight;
                    if (preview_hash_unit(pixelSeed * 747796405u + i * 2891336453u + 1013u) * weightSum < weight) {
                        pickedLight = i;
                        pickedWeight = weight;
                    }
                }
            } else {
                color += picksOneLight ? lightColor * (weightSum / pickedWeight) : lightColor;
            }
        }
    }

    return color;
}

static inline float preview_luminance(float3 color) {
    return dot(color, float3(0.2126, 0.7152, 0.0722));
}

// Caps one sample's luminance at 24 times display white: a rare path that finds a small, very bright
// patch (a lamp-lit wall seen by a diffuse bounce) would otherwise leave a speck that takes thousands of
// samples to average away. Measured on the display, after `exposure` (EV), so an interior exposed up
// several stops is protected as well as a daylit view; at 0 EV the cap is the historical 24.
static inline float3 preview_firefly_clamp(float3 color, float exposure) {
    float3 safeColor = max(color, float3(0.0));
    float luminance = preview_luminance(safeColor);
    float maximumLuminance = 24.0 * exp2(-clamp(exposure, -10.0, 10.0));
    if (luminance <= maximumLuminance) {
        return safeColor;
    }
    return safeColor * (maximumLuminance / max(luminance, 0.0001));
}

static inline float3 preview_bloom_extract(float3 color) {
    float3 safeColor = max(color, float3(0.0));
    float luminance = preview_luminance(safeColor);
    float weight = smoothstep(1.2, 8.0, luminance) * 0.06;
    return safeColor * weight;
}

static inline uint2 preview_clamped_coord(uint2 coord, int2 offset, uint width, uint height) {
    int2 maximum = int2(int(width) - 1, int(height) - 1);
    int2 resolved = clamp(int2(coord) + offset, int2(0), maximum);
    return uint2(resolved);
}

// Balance-heuristic MIS weight for a BSDF-sampled ray that lands on an emitter triangle. Both the
// forward light path (BSDF sampling) and the explicit next-event estimate sample this same emitter, so
// their contributions are combined by the balance heuristic: w_bsdf = p_bsdf / (p_bsdf + p_light), with
// both pdfs in the solid-angle measure at the PREVIOUS shading point.
//   p_bsdf  — the selected continuation lobe’s solid-angle PDF times its selection probability.
//   p_light — the NEE pdf for THIS emitter triangle as it would have been sampled from the previous
//             point: selectionPdf * dist^2 / (cosLight * area), where selectionPdf = power / totalPower
//             is reconstructed from the hit triangle's luminance*area (matching the CPU-built CDF).
//             `emitterRadiance` must be the triangle's CONSTANT radiance (`preview_explicit_emission`), the
//             one the CPU weighed it by, not the textured radiance at the hit point.
// Folding the lobe-selection probability into p_bsdf is exactly what an earlier attempt omitted, which
// under-counted emissive energy. `prevShadingPoint` is the previous vertex's position (the ray origin).
static inline float pt_emitter_bsdf_mis_weight(float3 emitterRadiance,
                                        float3 triV0, float3 triV1, float3 triV2,
                                        float3 hitPosition,
                                        float3 prevShadingPoint,
                                        float prevBsdfPdf,
                                        float totalEmissivePower, uint uniformCount) {
    float3 lightCross = cross(triV1 - triV0, triV2 - triV0);
    float area = max(0.5 * length(lightCross), 1e-8);
    float totalPower = max(totalEmissivePower, 1e-8);
    float selectionPdf = uniformCount > 0u ? 1.0 / float(uniformCount)
        : clamp(preview_luminance(emitterRadiance) * area / totalPower, 0.0, 1.0);
    float3 toLight = hitPosition - prevShadingPoint;
    float dist2 = max(dot(toLight, toLight), 1e-8);
    float3 wi = toLight * rsqrt(dist2);
    float3 lightNormal = normalize(lightCross);
    float cosLight = abs(dot(lightNormal, wi));
    float pLight = (cosLight > 1e-4) ? selectionPdf * dist2 / (cosLight * area) : 0.0;
    float denom = prevBsdfPdf + pLight;
    return denom > 1e-8 ? (prevBsdfPdf / denom) : 1.0;
}

// Re-evaluation of a neighbour/history reservoir's stored light sample at the CURRENT shading point — the
// shared core of ReSTIR temporal and spatial reuse. The stored sample (emitter + barycentric) is fixed;
// its target pdf p̂ and geometric terms are recomputed here so combining stays correct at the reusing pixel
// (a sample that is backfacing or edge-on at this point yields `valid == false` and contributes nothing).

static inline PathTracerReuseSample pt_evaluate_reuse_sample(
    PathTracerReservoir res,
    constant PathTracerEmissiveLight* emissiveLights,
    uint emissiveCount,
    float3 shadingPoint,
    float3 normal,
    float3 diffuseBRDF) {
    PathTracerReuseSample out;
    out.valid = false;
    out.integrand = float3(0.0);
    out.target = 0.0;
    out.wi = float3(0.0);
    out.dist = 0.0;
    out.light = 0u;
    out.su = 0.0;
    out.b1 = 0.0;
    if (res.weight.z <= 0.5 || emissiveCount == 0u) { return out; }
    uint li = min(uint(round(res.sample.x)), emissiveCount - 1u);
    float su = res.sample.y, b1 = res.sample.z;
    PathTracerEmissiveLight light = emissiveLights[li];
    float3 lp = light.v0.xyz * (1.0 - su) + light.v1.xyz * b1 + light.v2.xyz * (su - b1);
    float3 toL = lp - shadingPoint;
    float dist = sqrt(max(dot(toL, toL), 1e-8));
    float3 wi = toL / dist;
    float cosS = dot(normal, wi);
    float3 ln = normalize(cross(light.v1.xyz - light.v0.xyz, light.v2.xyz - light.v0.xyz));
    float cosL = abs(dot(ln, wi));
    float3 integrand = diffuseBRDF * max(cosS, 0.0) * light.emissionAndArea.rgb;
    float target = preview_luminance(integrand);
    if (cosS <= 1e-4 || cosL <= 1e-4 || target <= 0.0) { return out; }
    out.valid = true;
    out.integrand = integrand;
    out.target = target;
    out.wi = wi;
    out.dist = dist;
    out.light = li;
    out.su = su;
    out.b1 = b1;
    return out;
}
