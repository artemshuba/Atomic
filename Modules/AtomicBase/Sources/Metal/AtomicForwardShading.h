#ifndef ATOMIC_FORWARD_SHADING_H
#define ATOMIC_FORWARD_SHADING_H

#include <metal_stdlib>
#include "AtomicAerialPerspective.h"
using namespace metal;

// =============================================================================
// Atomic — engine forward PBR lighting composition (single source of truth).
//
// This header holds `shade_surface` (clustered direct lights, directional/point/spot shadows, IBL,
// subsurface/sheen/anisotropy, aerial-perspective atmosphere, fog, tone mapping, screen-space refraction)
// plus the forward-pass-private helpers it calls. It is included by BOTH the engine forward pass
// (`Shaders.metal`) and host "surface shaders" (`AtomicShaderMaterial.h`), so stock materials and
// procedural surface shaders are lit by the *same* code — no drift.
//
// It is NOT standalone-compilable: the includer must already have defined the shared ABI structs
// (`FrameUniforms`, `MaterialUniforms`, `SceneLight`), the forward constants (`pi`, `maxForwardLights`,
// `maxForwardLightsPerTile`, `debugView*`, `toneMapping*`) and the leaf helpers (`distribution_ggx`,
// `geometry_smith`, `fresnel_schlick`, `apply_view_transform`, `cotangent_frame`,
// `perpendicular_direction`, `sample_directional_shadow`, `sample_point_shadow`, `sample_spot_shadow`).
// The engine provides these via `ShaderCommon.h` + `Shaders.metal`; hosts provide them via
// `AtomicShaderMaterial.h` before including this file.
// =============================================================================

// Atmospheric distance fog. Blends linear shaded radiance toward the fog color by world-space
// camera distance, with an exponential-squared falloff past `startDistance` clamped to `maxOpacity`.
// Applied before `apply_view_transform` (i.e. in linear HDR, before exposure/tone mapping). Returns
// the input unchanged when disabled (`fogParams.x < 0.5`), keeping the no-fog path byte-identical.
float3 apply_fog(float3 linearColor, float3 worldPos, constant FrameUniforms& frame) {
    if (frame.fogParams.x < 0.5) {
        return linearColor;
    }
    float density = max(frame.fogColorAndDensity.w, 0.0);
    float startDistance = max(frame.fogParams.y, 0.0);
    float maxOpacity = clamp(frame.fogParams.z, 0.0, 1.0);
    float distance = length(worldPos - frame.cameraPositionAndTime.xyz);
    float scaled = max(distance - startDistance, 0.0) * density;
    float fogFactor = min(1.0 - exp(-scaled * scaled), maxOpacity);
    return mix(linearColor, frame.fogColorAndDensity.rgb, fogFactor);
}

static float volumetric_density_at(float3 worldPos, constant FrameUniforms& frame) {
    float heightFalloff = max(frame.volumetricOptions.z, 0.0);
    if (heightFalloff <= 0.0) {
        return 1.0;
    }
    float altitude = max(worldPos.y - frame.volumetricOptions.w, 0.0);
    return exp(-altitude * heightFalloff);
}

static float volumetric_hg_phase(float cosTheta, float anisotropy) {
    float g = clamp(anisotropy, -0.95, 0.95);
    float g2 = g * g;
    float denominator = max(1.0 + g2 - 2.0 * g * clamp(cosTheta, -1.0, 1.0), 0.001);
    return (1.0 - g2) / max(4.0 * pi * pow(denominator, 1.5), 0.0001);
}

static float3 volumetric_light_radiance(float3 samplePosition,
                                        float3 viewRayDirection,
                                        uint lightIndex,
                                        constant FrameUniforms& frame,
                                        constant SceneLight* lights,
                                        depth2d_array<float> shadowTexture,
                                        texturecube_array<float> pointShadowTexture,
                                        depth2d_array<float> spotShadowTexture,
                                        sampler textureSampler,
                                        sampler shadowSampler) {
    SceneLight light = lights[lightIndex];
    if (light.volumetricData.x <= 0.5 || light.colorAndIntensity.w <= 0.0) {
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
    if (isDirectional) {
        lightDirection = normalize(-light.directionAndRange.xyz);
    } else {
        float3 toLight = light.positionAndType.xyz - samplePosition;
        float distanceToLight = length(toLight);
        if (distanceToLight <= 0.0001) {
            return float3(0.0);
        }
        lightDirection = toLight / distanceToLight;
        float range = max(light.directionAndRange.w, 0.0001);
        float normalizedDistance = saturate(distanceToLight / range);
        attenuation = (1.0 - normalizedDistance) * (1.0 - normalizedDistance);
        if (isSpot) {
            float3 spotAxis = normalize(light.directionAndRange.xyz);
            float cosAngle = dot(spotAxis, -lightDirection);
            attenuation *= smoothstep(light.shadowData.w, light.shadowData.z, cosAngle);
        }
    }

    if (attenuation <= 0.0) {
        return float3(0.0);
    }

    float visibility = 1.0;
    uint shadowedLightIndex = (uint)round(frame.rendererOptions.w);
    if (isDirectional) {
        if (lightIndex == shadowedLightIndex) {
            visibility = sample_directional_shadow(samplePosition,
                                                   shadowTexture,
                                                   shadowSampler,
                                                   frame,
                                                   lightDirection,
                                                   lightDirection);
        }
    } else if (isSpot) {
        if (light.shadowData.y >= 0.0) {
            visibility = sample_spot_shadow(samplePosition,
                                            lightDirection,
                                            lightDirection,
                                            spotShadowTexture,
                                            shadowSampler,
                                            frame,
                                            uint(light.shadowData.y));
        }
    } else if (light.shadowData.x >= 0.0) {
        visibility = sample_point_shadow(samplePosition,
                                         light.positionAndType.xyz,
                                         light.directionAndRange.w,
                                         uint(light.shadowData.x),
                                         frame.shadowParameters.y,
                                         pointShadowTexture,
                                         textureSampler);
    }

    float phase = volumetric_hg_phase(dot(lightDirection, -viewRayDirection), frame.volumetricParams.w);
    return max(light.colorAndIntensity.rgb, float3(0.0))
        * max(light.colorAndIntensity.w, 0.0)
        * attenuation
        * visibility
        * phase;
}

// Interleaved gradient noise (Jimenez 2014): a per-pixel value in [0,1) with high neighbor
// contrast, used to jitter the volumetric march start so its few steps dither into unstructured
// noise instead of aliasing into visible layer bands.
static inline float interleaved_gradient_noise(float2 pixel) {
    return fract(52.9829189 * fract(dot(pixel, float2(0.06711056, 0.00583715))));
}

// Volumetric march-start offset within one step, in [0,1): 0.5 = centered (the original unjittered
// behavior), otherwise interleaved gradient noise blended in by `frame.volumetricRender.x`.
static inline float volumetric_step_offset(float2 pixel, constant FrameUniforms& frame) {
    float strength = clamp(frame.volumetricRender.x, 0.0, 1.0);
    return mix(0.5, interleaved_gradient_noise(pixel), strength);
}

// Single-scattering volumetric integral along camera -> worldPos: Beer-style extinction, constant
// ambient in-scatter, per-light phase/shadowed injection, optional exponential height falloff.
// `stepOffset01` places each sample within its step (0.5 = centered; see volumetric_step_offset).
// Returns float4(in-scattered radiance, surface transmittance). Shared by the inline forward path
// (`apply_volumetric_medium`) and the deferred reduced-resolution pass (`f_volumetric`), so both
// evaluate the identical integral.
static float4 integrate_volumetric_medium(float3 worldPos,
                                          float stepOffset01,
                                          constant FrameUniforms& frame,
                                          constant SceneLight* lights,
                                          depth2d_array<float> shadowTexture,
                                          texturecube_array<float> pointShadowTexture,
                                          depth2d_array<float> spotShadowTexture,
                                          sampler textureSampler,
                                          sampler shadowSampler) {
    float3 cameraPosition = frame.cameraPositionAndTime.xyz;
    float3 ray = worldPos - cameraPosition;
    float surfaceDistance = length(ray);
    if (surfaceDistance <= 0.0001) {
        return float4(0.0, 0.0, 0.0, 1.0);
    }

    float3 rayDirection = ray / surfaceDistance;
    float marchDistance = min(surfaceDistance, max(frame.volumetricOptions.x, 0.001));
    int sampleCount = clamp((int)round(frame.volumetricOptions.y), 1, 32);
    float stepLength = marchDistance / max((float)sampleCount, 1.0);
    float scattering = max(frame.volumetricParams.y, 0.0);
    float absorption = max(frame.volumetricParams.z, 0.0);
    float extinction = scattering + absorption;
    if (extinction <= 0.0 || stepLength <= 0.0) {
        return float4(0.0, 0.0, 0.0, 1.0);
    }

    float opticalDepth = 0.0;
    float3 inScatter = float3(0.0);
    float3 ambientScatter = max(frame.volumetricAmbient.rgb, float3(0.0)) * max(frame.volumetricAmbient.w, 0.0);
    uint lightCount = min((uint)frame.ambientColorAndLightCount.w, maxForwardLights);

    for (int i = 0; i < sampleCount; ++i) {
        float travel = (float(i) + stepOffset01) * stepLength;
        float3 samplePosition = cameraPosition + rayDirection * travel;
        float density = volumetric_density_at(samplePosition, frame);
        if (density <= 0.00001) {
            continue;
        }

        float transmittance = exp(-extinction * opticalDepth);
        float3 source = ambientScatter;
        for (uint lightIndex = 0; lightIndex < lightCount; ++lightIndex) {
            source += volumetric_light_radiance(samplePosition,
                                                rayDirection,
                                                lightIndex,
                                                frame,
                                                lights,
                                                shadowTexture,
                                                pointShadowTexture,
                                                spotShadowTexture,
                                                textureSampler,
                                                shadowSampler);
        }

        inScatter += source * scattering * density * transmittance * stepLength;
        opticalDepth += density * stepLength;
    }

    float surfaceTransmittance = exp(-extinction * opticalDepth);
    return float4(inScatter, surfaceTransmittance);
}

static float3 apply_volumetric_medium(float3 linearColor,
                                      float3 worldPos,
                                      float stepOffset01,
                                      constant FrameUniforms& frame,
                                      constant SceneLight* lights,
                                      depth2d_array<float> shadowTexture,
                                      texturecube_array<float> pointShadowTexture,
                                      depth2d_array<float> spotShadowTexture,
                                      sampler textureSampler,
                                      sampler shadowSampler) {
    if (frame.volumetricParams.x < 0.5) {
        return linearColor;
    }

    float4 medium = integrate_volumetric_medium(worldPos,
                                                stepOffset01,
                                                frame,
                                                lights,
                                                shadowTexture,
                                                pointShadowTexture,
                                                spotShadowTexture,
                                                textureSampler,
                                                shadowSampler);
    return linearColor * medium.a + medium.rgb;
}

float distribution_ggx_anisotropic(float3 N, float3 H, float3 T, float3 B, float roughness, float anisotropy) {
    float alpha = max(roughness, 0.04);
    float aspect = sqrt(max(0.1, 1.0 - 0.9 * saturate(anisotropy)));
    float alphaX = max(alpha / aspect, 0.001);
    float alphaY = max(alpha * aspect, 0.001);
    float TdotH = dot(T, H);
    float BdotH = dot(B, H);
    float NdotH = max(dot(N, H), 0.0);
    float denominator = (TdotH * TdotH) / (alphaX * alphaX)
        + (BdotH * BdotH) / (alphaY * alphaY)
        + NdotH * NdotH;
    return 1.0 / max(pi * alphaX * alphaY * denominator * denominator, 0.0001);
}

// Roughness-aware Fresnel for IBL: rough surfaces keep less grazing reflectance.
float3 fresnel_schlick_roughness(float cosTheta, float3 F0, float roughness) {
    float3 Fr = max(float3(1.0 - roughness), F0);
    return F0 + (Fr - F0) * pow(saturate(1.0 - cosTheta), 5.0);
}

static void rotated_anisotropy_frame(float3 N,
                                     float3 worldPosition,
                                     float2 uv,
                                     float rotation,
                                     thread float3& tangent,
                                     thread float3& bitangent) {
    float3x3 frame = cotangent_frame(N, -worldPosition, uv);
    float3 T = frame[0];
    float3 B = frame[1];
    if (!(dot(T, T) > 0.000001) || !(dot(B, B) > 0.000001)) {
        T = perpendicular_direction(N);
        B = normalize(cross(N, T));
    } else {
        T = normalize(T);
        B = normalize(B);
    }

    float s = sin(rotation);
    float c = cos(rotation);
    tangent = normalize(T * c + B * s);
    bitangent = normalize(-T * s + B * c);
}

float3 sheen_brdf(float sheenAmount,
                  float3 sheenTint,
                  float sheenRoughness,
                  float HdotV,
                  float metallic) {
    float exponent = mix(5.0, 2.0, saturate(sheenRoughness));
    float glancing = pow(saturate(1.0 - HdotV), exponent);
    return max(sheenTint, float3(0.0)) * saturate(sheenAmount) * glancing * (1.0 - metallic);
}

static float specular_antialias_roughness(float roughness,
                                          float3 normal,
                                          constant FrameUniforms& frame) {
    if (frame.specularAAOptions.x <= 0.5 || frame.specularAAOptions.y <= 0.0) {
        return roughness;
    }

    float3 resolvedNormal = normalize(normal);
    float3 dndx = dfdx(resolvedNormal);
    float3 dndy = dfdy(resolvedNormal);
    float normalVariance = max(dot(dndx, dndx), dot(dndy, dndy));
    float widened = sqrt(roughness * roughness + saturate(normalVariance * frame.specularAAOptions.y));
    float maxRoughness = min(1.0, roughness + max(frame.specularAAOptions.z, 0.0));
    return clamp(widened, roughness, maxRoughness);
}

static float3 sample_refracted_scene_color(texture2d<float> sceneColor,
                                           float4 fragmentPosition,
                                           float3 worldPosition,
                                           float3 normal,
                                           float transmission,
                                           float roughness,
                                           float thickness,
                                           constant FrameUniforms& frame) {
    constexpr sampler refractionSampler(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 sceneSize = float2(sceneColor.get_width(), sceneColor.get_height());
    if (sceneSize.x <= 1.0 || sceneSize.y <= 1.0 || transmission <= 0.0) {
        return float3(0.0);
    }

    float fallbackThickness = mix(0.025, 0.18, saturate(transmission));
    float opticalThickness = thickness > 0.0 ? thickness : fallbackThickness;
    float distortionScale = saturate(transmission)
        * (1.0 - saturate(roughness) * 0.75)
        * clamp(opticalThickness, 0.01, 0.55);

    float4 currentClip = frame.viewProj * float4(worldPosition, 1.0);
    float4 offsetClip = frame.viewProj * float4(worldPosition + normal * distortionScale, 1.0);
    float2 screenOffset = float2(0.0);
    if (abs(currentClip.w) > 0.0001 && abs(offsetClip.w) > 0.0001) {
        float2 currentNDC = currentClip.xy / currentClip.w;
        float2 offsetNDC = offsetClip.xy / offsetClip.w;
        float2 ndcOffset = clamp(offsetNDC - currentNDC, float2(-0.08), float2(0.08));
        screenOffset = float2(ndcOffset.x * 0.5, -ndcOffset.y * 0.5);
    }

    float2 screenUV = fragmentPosition.xy / sceneSize;
    return sceneColor.sample(refractionSampler, screenUV + screenOffset).rgb;
}

// Aerial perspective: single-scattering in-scatter + view extinction along the camera->fragment ray
// where it crosses the planetary atmosphere shell (parallels the sky march in Sky.metal, bounded to
// the fragment). Returns in-scattered radiance; writes camera->fragment transmittance to
// `outTransmittance` (multiply the surface radiance by it). Default-off via atmosphereEnabledRadii.x.
static float3 atmosphere_aerial_perspective(float3 camPos, float3 worldPos,
                                            constant FrameUniforms& frame,
                                            float3 sunDir, float3 sunRadiance,
                                            texture2d<float> transmittanceLUT,
                                            thread float3& outTransmittance) {
    // Delegates to the shared, struct-free integration in AtomicAerialPerspective.h so the engine forward
    // path and the public ShaderMaterial ABI helper (`atomic_aerial_perspective`) stay bit-for-bit
    // identical.
    return atomic_aerial_perspective_core(camPos, worldPos,
                                          frame.atmosphereEnabledRadii, frame.atmosphereRayleigh,
                                          frame.atmosphereMie, frame.atmospherePlanetCenter.xyz,
                                          sunDir, sunRadiance, transmittanceLUT, outTransmittance);
}

// Primary (first) directional light. Shared by aerial perspective and light-gated emission so they
// agree on which light defines the incidence boundary. Returns true and sets `dir` (normalized, toward
// the light) / `radiance` when a directional light is present.
static bool primary_directional_light(constant SceneLight* lights, uint count,
                              thread float3& dir, thread float3& radiance) {
    for (uint i = 0; i < count; ++i) {
        if (lights[i].positionAndType.w == 1.0) {
            dir = normalize(-lights[i].directionAndRange.xyz);
            radiance = max(lights[i].colorAndIntensity.rgb, float3(0.0))
                * max(lights[i].colorAndIntensity.w, 0.0);
            return true;
        }
    }
    dir = float3(0.0, 1.0, 0.0);
    radiance = float3(0.0);
    return false;
}

// Smooth incidence factor in [0,1]: ~1 where the key directional light faces the surface (N·L > 0),
// ~0 where it is shadowed from it, blended across the boundary. Shared by light-gated emission.
static inline float directional_light_incidence(float NdotL) {
    return smoothstep(-0.1, 0.1, NdotL);
}

// A fully gathered surface handed to the engine's forward PBR lighting (`shade_surface`). `shade_forward_main`
// resolves textures/normal/parallax/debug-view state into these channels, then `shade_surface` applies
// direct lights, shadows, IBL, atmosphere, fog and tone mapping. Splitting the two lets a host "surface
// shader" fill the same channels procedurally and reuse the identical lighting path (no drift). Fields are
// the derived values the lighting body reads — not the raw MaterialUniforms.
struct ForwardSurface {
    float4 baseColor;
    float3 N;
    float3 viewDir;
    float NdotV;
    float roughness;
    float metallic;
    float specularStrength;
    float specularRoughness;
    float clearcoatSpecularRoughness;
    float ambientOcclusion;
    float3 explicitEmission;
    float clearcoatAmount;
    float sheenAmount;
    float3 sheenTint;
    float sheenRoughness;
    float anisotropyAmount;
    float anisotropyRotation;
    float transmission;
    float3 transmissionTint;
    float ior;
    float thickness;
    float3 subsurfaceColor;
    float subsurfaceAmount;
    float2 materialUV;
    uint debugViewMode;
    bool isEmissive;
    bool lightingEnabled;
    bool hasSpecular;
    // Screen-space GI injection opt-in: true on the engine's stock forward path (which binds
    // the SSGI texture at slot 24); false on the host surface-shader path, whose public ABI does
    // not carry the SSGI binding — those surfaces keep ambient/IBL (documented residual). Gates the
    // `ssgiTexture` sample in `shade_surface`, so the host path may pass any bound texture there.
    bool allowsScreenSpaceGI;
};

// Engine forward PBR lighting for a gathered `ForwardSurface`: clustered direct lights, directional/point/
// spot shadows, IBL (irradiance + prefiltered + BRDF LUT), subsurface/sheen/anisotropy, aerial-perspective
// atmosphere, fog, tone mapping and screen-space refraction. Split out of `shade_forward_main` verbatim so
// stock materials and host "surface shaders" share one lighting path.
// `shade_surface` takes only the resources the lighting body actually reads (the channel-gather
// textures stay in the engine fragment). These are the exact slots the engine binds for a forward draw,
// so a host surface-shader fragment declares the same set and forwards them here:
//   texture(1) specular  texture(3) directional-shadow  texture(8) irradiance  texture(9) prefiltered
//   texture(10) BRDF LUT  texture(11) point-shadow cube  texture(12) spot-shadow  texture(16) refraction
//   texture(22) atmosphere-transmittance LUT  sampler(0) texture  sampler(1) shadow
//   buffer(0) MaterialUniforms  buffer(1) FrameUniforms  buffer(2) lights  buffer(3)/(4) light tiles
static float4 shade_surface(ForwardSurface surface,
                            float3 worldPos,
                            float4 fragCoord,
                            texture2d<float> specularTexture,
                            depth2d_array<float> shadowTexture,
                            texturecube<float> irradianceTexture,
                            texturecube<float> prefilteredTexture,
                            texture2d<float> brdfLUT,
                            texturecube_array<float> pointShadowTexture,
                            depth2d_array<float> spotShadowTexture,
                            texture2d<float> refractiveSceneTexture,
                            texture2d<float> atmosphereTransmittanceLUT,
                            texture2d_array<float> rtShadowMask,
                            texture2d<float> ssgiTexture,
                            sampler textureSampler,
                            sampler shadowSampler,
                            constant MaterialUniforms& material,
                            constant FrameUniforms& frame,
                            constant SceneLight* lights,
                            constant uint4* lightTileHeaders,
                            constant uint* lightTileIndices) {
    float4 baseColor = surface.baseColor;
    bool rtShadowsActive = frame.rtShadowOptions.x > 0.5;
    float3 N = surface.N;
    float3 viewDir = surface.viewDir;
    float NdotV = surface.NdotV;
    float roughness = surface.roughness;
    float metallic = surface.metallic;
    float specularStrength = surface.specularStrength;
    float specularRoughness = surface.specularRoughness;
    float clearcoatSpecularRoughness = surface.clearcoatSpecularRoughness;
    float ambientOcclusion = surface.ambientOcclusion;
    float3 explicitEmission = surface.explicitEmission;
    float clearcoatAmount = surface.clearcoatAmount;
    float sheenAmount = surface.sheenAmount;
    float3 sheenTint = surface.sheenTint;
    float sheenRoughness = surface.sheenRoughness;
    float anisotropyAmount = surface.anisotropyAmount;
    float anisotropyRotation = surface.anisotropyRotation;
    float transmission = surface.transmission;
    float3 transmissionTint = surface.transmissionTint;
    float ior = surface.ior;
    float thickness = surface.thickness;
    float3 subsurfaceColor = surface.subsurfaceColor;
    float subsurfaceAmount = surface.subsurfaceAmount;
    float2 materialUV = surface.materialUV;
    uint debugViewMode = surface.debugViewMode;
    bool isEmissive = surface.isEmissive;
    bool lightingEnabled = surface.lightingEnabled;
    bool hasSpecular = surface.hasSpecular;

    uint submittedLightCount = min((uint)frame.ambientColorAndLightCount.w, maxForwardLights);
    uint shadowedLightIndex = (uint)round(frame.rendererOptions.w);

    // Light-gated emission: suppress the emission term where the key directional light illuminates the
    // fragment, so an emissive surface glows only where it faces away from that light. Reuses the key
    // light + N·L terminator helper. material.emissionTextureOptions.z = key-light suppression in [0,1]
    // (0 = unconditional). The host assigns any domain meaning (e.g. night-side) to this.
    float emissionKeyLightSuppression = saturate(material.emissionTextureOptions.z);
    if (emissionKeyLightSuppression > 0.0) {
        float3 keyLightDir;
        float3 keyLightRadiance;
        if (primary_directional_light(lights, submittedLightCount, keyLightDir, keyLightRadiance)) {
            float litFactor = directional_light_incidence(dot(N, keyLightDir));
            explicitEmission *= mix(1.0, 1.0 - litFactor, emissionKeyLightSuppression);
        }
    }

    if (debugViewMode == debugViewShadows) {
        float3 shadowLightDir = float3(0.0, 1.0, 0.0);
        if (shadowedLightIndex < submittedLightCount && lights[shadowedLightIndex].positionAndType.w > 0.5) {
            shadowLightDir = normalize(-lights[shadowedLightIndex].directionAndRange.xyz);
        }
        float shadowVisibility = sample_directional_shadow(
            worldPos,
            shadowTexture,
            shadowSampler,
            frame,
            N,
            shadowLightDir
        );
        return float4(float3(shadowVisibility), baseColor.a);
    }

    float specularIntensity = specularStrength;
    if (hasSpecular) {
        specularIntensity *= specularTexture.sample(textureSampler, materialUV).r;
    }
    float3 dielectricF0 = float3(0.08 * specularIntensity);
    float3 F0 = mix(dielectricF0, baseColor.rgb, metallic);

    if (debugViewMode == debugViewRoughness) {
        return float4(float3(roughness), baseColor.a);
    }

    if (debugViewMode == debugViewMetallic) {
        return float4(float3(metallic), baseColor.a);
    }

    if (debugViewMode == debugViewSpecular) {
        return float4(F0, baseColor.a);
    }

    // If emissive or lighting disabled, return base color
    if (isEmissive || !lightingEnabled) {
        if (debugViewMode == debugViewLightingOnly) {
            return float4(0.0, 0.0, 0.0, baseColor.a);
        }
        float3 emissiveShaded = apply_volumetric_medium(baseColor.rgb + explicitEmission,
                                                        worldPos,
                                                        volumetric_step_offset(fragCoord.xy, frame),
                                                        frame,
                                                        lights,
                                                        shadowTexture,
                                                        pointShadowTexture,
                                                        spotShadowTexture,
                                                        textureSampler,
                                                        shadowSampler);
        emissiveShaded = apply_fog(emissiveShaded, worldPos, frame);
        return float4(apply_view_transform(emissiveShaded, frame), baseColor.a);
    }

    float3 anisotropicTangent = float3(1.0, 0.0, 0.0);
    float3 anisotropicBitangent = float3(0.0, 1.0, 0.0);
    if (anisotropyAmount > 0.0) {
        rotated_anisotropy_frame(
            N,
            worldPos,
            materialUV,
            anisotropyRotation,
            anisotropicTangent,
            anisotropicBitangent
        );
    }

    // ---- Indirect lighting: constant ambient + scalar probe, or HDR image-based lighting. ----
    constexpr sampler iblSampler(coord::normalized, filter::linear, mip_filter::linear);
    float3 fresnelIBL = fresnel_schlick_roughness(NdotV, F0, specularRoughness);

    // Incoming diffuse irradiance (pre-albedo): constant ambient + scalar env, plus the HDR
    // irradiance cube sampled along N when diffuse IBL is active.
    float3 diffuseIrradiance = frame.ambientColorAndLightCount.rgb + max(frame.environmentLighting.rgb, float3(0.0));
    if (frame.iblParameters.x > 0.5) {
        diffuseIrradiance += max(irradianceTexture.sample(iblSampler, N).rgb, float3(0.0)) * frame.iblParameters.w;
    }

    // Screen-space GI injection: where the SSGI gather has data (rays hit lit
    // geometry — confidence in .a), that fraction of the hemisphere is occluded from the constant
    // ambient / environment, so the measured bounce radiance *replaces* the ambient/IBL irradiance
    // by confidence; misses/offscreen keep the ambient/IBL fallback (energy consistency). The
    // injected value is last frame's temporally accumulated, depth-aware-upsampled gather (one
    // frame of latency — absorbed by the temporal accumulation; see SSGI.metal). Skipped entirely
    // (byte-identical) while `ssgiOptions.x == 0`.
    if (frame.ssgiOptions.x > 0.5 && surface.allowsScreenSpaceGI) {
        constexpr sampler ssgiSampler(coord::normalized, address::clamp_to_edge, filter::linear);
        float4 ssgi = ssgiTexture.sample(ssgiSampler, fragCoord.xy * frame.ssgiOptions.zw);
        float3 bounce = max(ssgi.rgb, float3(0.0)) * max(frame.ssgiOptions.y, 0.0);
        diffuseIrradiance = mix(diffuseIrradiance, bounce, saturate(ssgi.a));
    }

    // Outgoing specular: prefiltered-environment split-sum when specular IBL is active, else
    // the legacy flat scalar approximation. `specularReflectance` drives diffuse energy split.
    float3 indirectSpecular;
    float3 specularReflectance;
    if (frame.iblParameters.y > 0.5) {
        float3 reflection = reflect(-viewDir, N);
        float3 prefiltered = prefilteredTexture.sample(iblSampler, reflection, level(specularRoughness * frame.iblParameters.z)).rgb * frame.iblParameters.w;
        float2 brdf = brdfLUT.sample(iblSampler, float2(NdotV, specularRoughness)).rg;
        indirectSpecular = prefiltered * (fresnelIBL * brdf.x + brdf.y);
        specularReflectance = fresnelIBL;

        if (clearcoatAmount > 0.0) {
            float3 clearcoatFresnel = fresnel_schlick_roughness(NdotV, float3(0.04), clearcoatSpecularRoughness);
            float3 clearcoatPrefiltered = prefilteredTexture.sample(
                iblSampler,
                reflection,
                level(clearcoatSpecularRoughness * frame.iblParameters.z)
            ).rgb * frame.iblParameters.w;
            float2 clearcoatBRDF = brdfLUT.sample(iblSampler, float2(NdotV, clearcoatSpecularRoughness)).rg;
            indirectSpecular += clearcoatPrefiltered
                * (clearcoatFresnel * clearcoatBRDF.x + clearcoatBRDF.y)
                * clearcoatAmount;
            specularReflectance = min(specularReflectance + clearcoatFresnel * clearcoatAmount, float3(1.0));
        }
    } else {
        indirectSpecular = F0 * max(frame.environmentSpecularLighting.rgb, float3(0.0)) * (1.0 - specularRoughness * 0.75);
        if (clearcoatAmount > 0.0) {
            float3 clearcoatFresnel = fresnel_schlick_roughness(NdotV, float3(0.04), clearcoatSpecularRoughness);
            indirectSpecular += clearcoatFresnel
                * max(frame.environmentSpecularLighting.rgb, float3(0.0))
                * (1.0 - clearcoatSpecularRoughness * 0.75)
                * clearcoatAmount;
        }
        specularReflectance = float3(0.0); // legacy path preserves the previous diffuse look
    }

    // Diffuse outgoing radiance: energy-conserving (1 - specular) * non-metal albedo * irradiance.
    float3 iblDiffuseFactor = (1.0 - specularReflectance) * (1.0 - metallic);
    float3 indirectDiffuse = iblDiffuseFactor * baseColor.rgb * diffuseIrradiance * ambientOcclusion;
    indirectSpecular *= ambientOcclusion;

    float3 litColor = indirectDiffuse + indirectSpecular;
    float3 lightingOnlyColor = diffuseIrradiance * ambientOcclusion + indirectSpecular;

    if (subsurfaceAmount > 0.0) {
        float3 subsurfaceIBL = subsurfaceColor
            * diffuseIrradiance
            * ambientOcclusion
            * subsurfaceAmount
            * 0.35;
        litColor += subsurfaceIBL;
        lightingOnlyColor += subsurfaceIBL;
    }

    if (sheenAmount > 0.0) {
        float3 sheenIBL = sheen_brdf(sheenAmount, sheenTint, sheenRoughness, NdotV, metallic)
            * diffuseIrradiance
            * ambientOcclusion;
        litColor += sheenIBL;
        lightingOnlyColor += sheenIBL;
    }

    bool hasTileGrid = frame.forwardTileOptions.x > 0.5
        && frame.forwardTileOptions.y > 0.5
        && frame.forwardTileOptions.z > 0.5;
    uint tileLightBase = 0;
    uint tileLightCount = submittedLightCount;
    if (hasTileGrid) {
        uint tileSize = max((uint)round(frame.forwardTileOptions.x), 1u);
        uint tileColumns = max((uint)round(frame.forwardTileOptions.y), 1u);
        uint tileRows = max((uint)round(frame.forwardTileOptions.z), 1u);
        uint tileX = min((uint)(fragCoord.x / float(tileSize)), tileColumns - 1u);
        uint tileY = min((uint)(fragCoord.y / float(tileSize)), tileRows - 1u);
        uint tileIndex = tileY * tileColumns + tileX;
        uint4 tileHeader = lightTileHeaders[tileIndex];
        tileLightBase = tileHeader.x;
        tileLightCount = min(tileHeader.y, maxForwardLightsPerTile);
    }

    for (uint tileSlot = 0; tileSlot < tileLightCount; ++tileSlot) {
        uint lightIndex = hasTileGrid ? lightTileIndices[tileLightBase + tileSlot] : tileSlot;
        if (lightIndex >= submittedLightCount) {
            continue;
        }

        SceneLight light = lights[lightIndex];
        float lightType = light.positionAndType.w; // 0 point, 1 directional, 2 spot
        bool isDirectional = lightType > 0.5 && lightType < 1.5;
        bool isSpot = lightType > 1.5;

        float3 lightDir;
        float attenuation = 1.0;
        if (isDirectional) {
            lightDir = normalize(-light.directionAndRange.xyz);
        } else {
            float3 toLight = light.positionAndType.xyz - worldPos;
            float distanceToLight = length(toLight);
            lightDir = distanceToLight > 0.0001 ? toLight / distanceToLight : float3(0, 1, 0);
            float range = max(light.directionAndRange.w, 0.0001);
            float normalizedDistance = saturate(distanceToLight / range);
            attenuation = (1.0 - normalizedDistance) * (1.0 - normalizedDistance);
            if (isSpot) {
                // Cone falloff: full intensity inside the inner half-angle, smoothly to zero at the
                // outer. `spotAxis` is the direction the light travels; -lightDir points light→fragment.
                float3 spotAxis = normalize(light.directionAndRange.xyz);
                float cosAngle = dot(spotAxis, -lightDir);
                attenuation *= smoothstep(light.shadowData.w, light.shadowData.z, cosAngle);
            }
        }

        float NdotL = max(dot(N, lightDir), 0.0);
        float3 radiance = light.colorAndIntensity.rgb * light.colorAndIntensity.w * attenuation;
        float shadowVisibility = 1.0;
        // Ray-traced shadows (Hybrid RT-on-raster): a light with a valid RT mask-layer index samples
        // the traced mask (r8Unorm visibility) at this pixel instead of its shadow map. Every other
        // light — and every light when RT shadows are inactive — keeps the shadow-map path unchanged.
        int rtLayer = rtShadowsActive ? int(light.rtShadowData.x) : -1;
        if (rtLayer >= 0) {
            uint2 maskCoord = uint2(fragCoord.xy);
            shadowVisibility = rtShadowMask.read(maskCoord, uint(rtLayer)).r;
        } else if (isDirectional) {
            if (lightIndex == shadowedLightIndex) {
                shadowVisibility = sample_directional_shadow(worldPos, shadowTexture, shadowSampler, frame, N, lightDir);
            }
        } else if (isSpot) {
            if (light.shadowData.y >= 0.0) {
                shadowVisibility = sample_spot_shadow(worldPos, N, lightDir, spotShadowTexture,
                                                      shadowSampler, frame, uint(light.shadowData.y));
            }
        } else if (light.shadowData.x >= 0.0) {
            shadowVisibility = sample_point_shadow(worldPos, light.positionAndType.xyz,
                                                   light.directionAndRange.w, uint(light.shadowData.x),
                                                   frame.shadowParameters.y,
                                                   pointShadowTexture, textureSampler);
        }
        radiance *= shadowVisibility;

        if (subsurfaceAmount > 0.0) {
            float wrappedNdotL = saturate((dot(N, lightDir) + 0.45) / 1.45);
            float backScatter = pow(saturate(dot(viewDir, -lightDir)), 2.0) * (1.0 - saturate(NdotL));
            float scatterWeight = wrappedNdotL * 0.35 + backScatter * 0.55;
            float3 subsurfaceDirect = subsurfaceColor * radiance * subsurfaceAmount * scatterWeight;
            litColor += subsurfaceDirect;
            lightingOnlyColor += subsurfaceDirect;
        }

        if (NdotL > 0.0) {
            float3 halfVector = normalize(lightDir + viewDir);
            float NdotH = max(dot(N, halfVector), 0.0);
            float HdotV = max(dot(halfVector, viewDir), 0.0);

            float D = anisotropyAmount > 0.0
                ? distribution_ggx_anisotropic(
                    N,
                    halfVector,
                    anisotropicTangent,
                    anisotropicBitangent,
                    specularRoughness,
                    anisotropyAmount
                )
                : distribution_ggx(NdotH, specularRoughness);
            float G = geometry_smith(NdotV, NdotL, specularRoughness);
            float3 F = fresnel_schlick(HdotV, F0);

            float3 specularBRDF = (D * G * F) / max(4.0 * NdotV * NdotL, 0.0001);
            float3 kD = (1.0 - F) * (1.0 - metallic);
            float3 diffuseBRDF = kD * baseColor.rgb / pi;
            float3 contribution = (diffuseBRDF + specularBRDF) * radiance * NdotL;

            if (clearcoatAmount > 0.0) {
                float Dcc = distribution_ggx(NdotH, clearcoatSpecularRoughness);
                float Gcc = geometry_smith(NdotV, NdotL, clearcoatSpecularRoughness);
                float3 Fcc = fresnel_schlick(HdotV, float3(0.04));
                float3 clearcoatBRDF = (Dcc * Gcc * Fcc) / max(4.0 * NdotV * NdotL, 0.0001);
                contribution += clearcoatBRDF * radiance * NdotL * clearcoatAmount;
            }

            if (sheenAmount > 0.0) {
                contribution += sheen_brdf(sheenAmount, sheenTint, sheenRoughness, HdotV, metallic)
                    * radiance
                    * NdotL;
            }

            litColor += contribution;
            lightingOnlyColor += contribution;
        }
    }
    if (debugViewMode == debugViewLightingOnly) {
        return float4(max(lightingOnlyColor, float3(0.0)), baseColor.a);
    }
    // Fog the surface's own lit radiance in linear HDR before tone mapping; the refracted scene
    // behind glass is sampled from an already-fogged scene texture, so it needs no extra fog here.
    float3 shaded = apply_volumetric_medium(litColor + explicitEmission,
                                            worldPos,
                                            volumetric_step_offset(fragCoord.xy, frame),
                                            frame,
                                            lights,
                                            shadowTexture,
                                            pointShadowTexture,
                                            spotShadowTexture,
                                            textureSampler,
                                            shadowSampler);
    shaded = apply_fog(shaded, worldPos, frame);
    if (frame.atmosphereEnabledRadii.x > 0.5) {
        float3 apSunDir;
        float3 apSunRadiance;
        primary_directional_light(lights, submittedLightCount, apSunDir, apSunRadiance);
        float3 apTransmittance;
        float3 apInscatter = atmosphere_aerial_perspective(
            frame.cameraPositionAndTime.xyz, worldPos, frame,
            apSunDir, apSunRadiance, atmosphereTransmittanceLUT, apTransmittance);
        shaded = shaded * apTransmittance + apInscatter;
    }
    float3 outputColor = apply_view_transform(shaded, frame);
    if (transmission > 0.0
        && refractiveSceneTexture.get_width() > 1
        && refractiveSceneTexture.get_height() > 1) {
        float eta = (ior - 1.0) / max(ior + 1.0, 0.0001);
        float fresnel = fresnel_schlick(NdotV, float3(eta * eta)).x;
        float refractionWeight = saturate(transmission * (1.0 - fresnel) * (1.0 - metallic) * (1.0 - roughness * 0.5));
        float3 refractedColor = sample_refracted_scene_color(
            refractiveSceneTexture,
            fragCoord,
            worldPos,
            N,
            transmission,
            roughness,
            thickness,
            frame
        ) * transmissionTint;
        outputColor = mix(outputColor, refractedColor, refractionWeight);
        baseColor.a = max(baseColor.a, refractionWeight);
    }
    return float4(outputColor, baseColor.a);
}

#endif // ATOMIC_FORWARD_SHADING_H
