#ifndef ATOMIC_SURFACE_SHADER_H
#define ATOMIC_SURFACE_SHADER_H

#include "AtomicShaderMaterial.h"

// =============================================================================
// Surface shaders (procedural PBR) — fill an AtomicSurface, return atomic_shade_surface(...).
//
// A "surface shader" is a host ShaderMaterial whose fragment outputs material *channels* instead of a
// final color; the engine then lights it exactly like a BasicMaterial. To run the engine's real forward
// lighting inside the host metallib, this section mirrors the engine's full lighting ABI (structs,
// constants and leaf BRDF/shadow/tone-map helpers from ShaderCommon.h / Shaders.metal / Shadows.metal),
// then includes the shared lighting *composition* (AtomicForwardShading.h). The mirrored leaf helpers are
// stable primitives; the composition (shade_surface) is single-source, so stock and procedural materials
// never drift (guarded by an offscreen parity test).
// =============================================================================

constant float pi = 3.14159265359;
constant uint debugViewAlbedo = 1;
constant uint debugViewNormals = 2;
constant uint debugViewUV = 3;
constant uint debugViewLightingOnly = 4;
constant uint debugViewShadows = 5;
constant uint debugViewRoughness = 6;
constant uint debugViewMetallic = 7;
constant uint debugViewSpecular = 8;
constant uint debugViewAmbientOcclusion = 9;
constant uint toneMappingReinhard = 1;
constant uint toneMappingACESApproximation = 2;
constant uint maxForwardLights = 64;
constant uint maxForwardLightsPerTile = 64;

struct MaterialUniforms {
    float4 color;
    float4 flags; // x=hasDiffuse, y=hasSpecular, z=hasNormal, w=lightingEnabled
    float4 extra; // x=isEmissive, y=usesVertexColor, z=hasRoughness, w=hasMetallic
    float4 surface; // x=roughness, y=metallic, z=specularStrength, w=shininess
    float4 emission; // rgb=linear emission color, w=strength
    float4 clearcoat; // x=amount, y=roughness, zw=reserved
    float4 sheen; // rgb=linear tint, w=amount
    float4 anisotropy; // x=amount, y=rotation radians, z=sheen roughness, w=reserved
    float4 subsurface; // rgb=linear scattering color, w=amount
    float4 transmissionOptions; // x=ior, y=thickness, z=attenuation distance, w=reserved
    float4 attenuation; // rgb=linear attenuation color, w=reserved
    float4 textureOptions; // x=hasAmbientOcclusion, y=hasORM, z=hasDisplacement, w=transmission
    float4 uvTransform; // xy=offset, zw=scale
    float4 textureFactors; // x=roughness, y=metallic, z=aoStrength, w=displacementScale
    float4 procedural; // x=grid enabled, y=spacing, z=major interval, w=reserved
    float4 gridMinorColorAlpha;
    float4 gridMajorColorAlpha;
    float4 gridXAxisColorAlpha;
    float4 gridZAxisColorAlpha;
    float4 gridLineOptions; // x=minor px, y=major px, z=axis px, w=reserved
    float4 gridFade; // x=start distance, y=end distance, zw=reserved
    float4 backdropOptions; // x=enabled, y=projection, z=depth behavior, w=layer count
    float4 backdropLayer0Transform; // xy=offset, zw=scale
    float4 backdropLayer0ScrollOpacity; // xy=scroll velocity, z=opacity, w=has texture
    float4 backdropLayer1Transform; // xy=offset, zw=scale
    float4 backdropLayer1ScrollOpacity; // xy=scroll velocity, z=opacity, w=has texture
    float4 emissionTextureOptions; // x=has emission texture, y=baked-lighting layer count [0,4], z=emission daylight suppression, w=reserved
    float4 lightLayerWeights; // per-layer scalar weights for the baked-lighting layers (x=layer0 … w=layer3)
};

struct FrameUniforms {
    float4x4 viewProj;
    float4 cameraPositionAndTime;
    float4 ambientColorAndLightCount;
    float4 rendererOptions; // x=debug view mode, y=exposure stops, z=tone mapping mode, w=shadowed light index
    float4 environmentLighting; // rgb=linear diffuse irradiance approximation, w=intensity
    float4 environmentSpecularLighting; // rgb=linear specular radiance approximation, w=intensity
    float4x4 shadowCascadeViewProj[4]; // one light view-projection per cascade
    float4 shadowCascadeSplits; // far view-depth of each cascade (x..w)
    float4 shadowCascadeTexelSizes; // world size of one shadow texel per cascade (x..w)
    float4 shadowOptions; // x=enabled, y=texel size, z=constant bias, w=slope bias
    float4 shadowParameters; // x=strength, y=softness texels, z=cascade count, w=normal bias texels
    float4 cameraForward; // xyz = camera forward (world), for view-depth cascade selection
    float4 iblParameters; // x=diffuse IBL, y=specular IBL, z=max specular mip, w=intensity
    float4x4 spotShadowViewProj[4]; // one perspective light view-projection per shadow-casting spot
    float4 spotShadowParams; // x=texel size (1/mapSize), y=spot shadow count, z=world normal offset, w=reserved
    float4 forwardTileOptions; // x=tile size px, y=tile columns, z=tile rows, w=max lights per tile
    float4 fogColorAndDensity; // rgb=linear fog color, w=exponential density
    float4 fogParams; // x=enabled (0/1), y=start distance, z=max opacity, w=reserved
    float4 volumetricParams; // x=enabled, y=scattering, z=absorption, w=anisotropy
    float4 volumetricAmbient; // rgb=ambient in-scatter, w=intensity
    float4 volumetricOptions; // x=max distance, y=sample count, z=height falloff, w=height
    float4 specularAAOptions; // x=enabled, y=strength, z=max roughness increase, w=reserved
    float4 atmosphereEnabledRadii;   // x=enabled, y=bottom radius, z=top radius, w=intensity
    float4 atmosphereRayleigh;       // rgb=Rayleigh scattering, w=Rayleigh scale height
    float4 atmosphereMie;            // x=Mie scattering, y=Mie scale height, z=anisotropy g, w=Mie extinction
    float4 atmospherePlanetCenter;   // xyz=planet center (world), w unused
    float4 volumetricRender;         // x=raymarch jitter strength (0=centered steps), yzw=reserved
    float4 clipPlane;                // section-cut plane (nx,ny,nz,-distance); .zero = no cut
    float4 clipCapColorAndEnabled;   // rgb=linear cap color, w=cut enabled (1/0)
    float4 rtShadowOptions;          // x=RT shadow mask active (0/1), y=mask layer count, zw=reserved
    float4 viewTransformOptions;     // x=defer view transform to post (1=write scene-referred HDR), yzw=reserved
    float4 ssgiOptions;              // x=SSGI injection active, y=intensity, zw=1/viewport size px (engine forward path; inert in host surface shaders)
    float4 spotShadowAreaRadii;      // per spot-shadow slice: area-light PCSS source-radius coefficient; inert for host surface shaders today
};

// -- Leaf helpers: verbatim mirror of the engine forward pass (composition lives in AtomicForwardShading.h) --
static float3x3 cotangent_frame(float3 N, float3 p, float2 uv) {
    // get edge vectors of the pixel triangle
    float3 dp1 = dfdx(p);
    float3 dp2 = dfdy(p);
    float2 duv1 = dfdx(uv);
    float2 duv2 = dfdy(uv);
    
    // solve the linear system
    float3 dp2perp = cross(dp2, N);
    float3 dp1perp = cross(N, dp1);
    float3 T = dp2perp * duv1.x + dp1perp * duv2.x;
    float3 B = dp2perp * duv1.y + dp1perp * duv2.y;
    
    // construct a scale-invariant frame
    float invmax = rsqrt(max(dot(T,T), dot(B,B)));
    return float3x3(T * invmax, B * invmax, N);
}

static float3 perpendicular_direction(float3 direction) {
    float3 reference = abs(direction.y) < 0.9 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    return normalize(cross(reference, direction));
}

static float3 aces_fitted_approximation(float3 color) {
    // Narkowicz 2015 ACES approximation for viewport display, not a full ACES pipeline.
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return saturate((color * (a * color + b)) / (color * (c * color + d) + e));
}

static float3 apply_view_transform(float3 linearColor, constant FrameUniforms& frame) {
    // HDR render-space ordering: when the view transform is deferred to the post
    // composite, world-content writers emit scene-referred linear HDR unchanged (exposure + tone
    // mapping are applied once, at the end of post, after TAA/SSGI accumulation and OIT compose).
    if (frame.viewTransformOptions.x >= 0.5) {
        return max(linearColor, float3(0.0));
    }
    uint toneMappingMode = (uint)round(frame.rendererOptions.z);
    float exposureMultiplier = exp2(clamp(frame.rendererOptions.y, -10.0, 10.0));
    float3 exposedColor = max(linearColor, float3(0.0)) * exposureMultiplier;

    if (toneMappingMode == toneMappingReinhard) {
        return exposedColor / (exposedColor + float3(1.0));
    }

    if (toneMappingMode == toneMappingACESApproximation) {
        return aces_fitted_approximation(exposedColor);
    }

    return exposedColor;
}

static float distribution_ggx(float NdotH, float roughness) {
    float alpha = max(roughness, 0.04);
    float alpha2 = alpha * alpha;
    float denom = (NdotH * NdotH) * (alpha2 - 1.0) + 1.0;
    return alpha2 / max(pi * denom * denom, 0.0001);
}

static float geometry_schlick_ggx(float NdotV, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    return NdotV / max(NdotV * (1.0 - k) + k, 0.0001);
}

static float geometry_smith(float NdotV, float NdotL, float roughness) {
    return geometry_schlick_ggx(NdotV, roughness) * geometry_schlick_ggx(NdotL, roughness);
}

static float3 fresnel_schlick(float cosTheta, float3 F0) {
    float clamped = saturate(1.0 - cosTheta);
    return F0 + (1.0 - F0) * pow(clamped, 5.0);
}

constant float2 shadowPoissonDisk[16] = {
    float2(-0.942016, -0.399062), float2( 0.945586, -0.768907),
    float2(-0.094184, -0.929389), float2( 0.344959,  0.293878),
    float2(-0.915886,  0.457714), float2(-0.815442, -0.879125),
    float2(-0.382775,  0.276768), float2( 0.974844,  0.756484),
    float2( 0.443233, -0.975116), float2( 0.537430, -0.473734),
    float2(-0.264969, -0.418930), float2( 0.791975,  0.190902),
    float2(-0.241888,  0.997065), float2(-0.814100,  0.914376),
    float2( 0.199841,  0.786414), float2( 0.143832, -0.141008)
};

static float shadow_rotation_noise(float2 p) {
    return fract(52.9829189 * fract(dot(p, float2(0.06711056, 0.00583715))));
}

static float sample_shadow_cascade(int cascade,
                            float3 worldPos,
                            float3 surfaceNormal,
                            depth2d_array<float> shadowTexture,
                            sampler shadowSampler,
                            constant FrameUniforms& frame,
                            float slopeFactor) {
    float worldPerTexel = max(frame.shadowCascadeTexelSizes[cascade], 1e-6);
    float referencePerTexel = max(frame.shadowCascadeTexelSizes[0], 1e-6);

    float3 biasedPos = worldPos + surfaceNormal * (frame.shadowParameters.w * worldPerTexel);
    float4 shadowPosition = frame.shadowCascadeViewProj[cascade] * float4(biasedPos, 1.0);
    float3 projected = shadowPosition.xyz / max(shadowPosition.w, 0.00001);
    if (projected.x < -1.0 || projected.x > 1.0 ||
        projected.y < -1.0 || projected.y > 1.0 ||
        projected.z < 0.0 || projected.z > 1.0) {
        return 1.0;
    }

    float2 uv = projected.xy * 0.5 + 0.5;
    uv.y = 1.0 - uv.y;

    float texelSize = max(frame.shadowOptions.y, 0.000001);
    float depthBias = frame.shadowOptions.z + frame.shadowOptions.w * slopeFactor;
    float compareDepth = projected.z - depthBias;

    // Soft PCF: a Poisson disk whose radius is `softness` texels, rotated per pixel so the penumbra
    // dithers smoothly. Scale by referencePerTexel/worldPerTexel so the soft falloff stays ~constant
    // in world space across cascades; the ~1-texel floor keeps even a hard shadow anti-aliased.
    float softnessTexels = max(frame.shadowParameters.y, 0.0) * (referencePerTexel / worldPerTexel);
    float radius = max(softnessTexels, 1.0) * texelSize;
    float angle = shadow_rotation_noise(uv / texelSize) * 6.2831853;
    float cosA = cos(angle);
    float sinA = sin(angle);
    float2x2 rotation = float2x2(cosA, -sinA, sinA, cosA);

    float visibility = 0.0;
    for (int i = 0; i < 16; ++i) {
        float2 offset = (rotation * shadowPoissonDisk[i]) * radius;
        visibility += shadowTexture.sample_compare(shadowSampler, uv + offset, uint(cascade), compareDepth);
    }
    return visibility / 16.0;
}

static float sample_directional_shadow(float3 worldPos,
                                depth2d_array<float> shadowTexture,
                                sampler shadowSampler,
                                constant FrameUniforms& frame,
                                float3 surfaceNormal,
                                float3 lightDir) {
    if (frame.shadowOptions.x <= 0.5) {
        return 1.0;
    }

    float3 N = normalize(surfaceNormal);
    float NdotL = dot(N, normalize(lightDir));
    if (NdotL <= 0.0) {
        return 1.0;
    }
    NdotL = saturate(NdotL);
    float slopeFactor = min(sqrt(max(1.0 - NdotL * NdotL, 0.0)) / max(NdotL, 0.1), 4.0);

    // Pick a cascade by the fragment's view-space depth (distance along the camera forward axis).
    float viewDepth = dot(worldPos - frame.cameraPositionAndTime.xyz, frame.cameraForward.xyz);
    int cascadeCount = max(int(frame.shadowParameters.z), 1);
    int cascade = cascadeCount - 1;
    for (int c = 0; c < cascadeCount; ++c) {
        if (viewDepth <= frame.shadowCascadeSplits[c]) { cascade = c; break; }
    }

    float nearSplit = (cascade == 0) ? 0.0 : frame.shadowCascadeSplits[cascade - 1];
    float farSplit = frame.shadowCascadeSplits[cascade];

    float visibility = sample_shadow_cascade(cascade, worldPos, N, shadowTexture, shadowSampler,
                                             frame, slopeFactor);

    // Cross-fade into the next cascade over the last fraction of this cascade's depth range, so
    // the change in resolution/penumbra is a gradient instead of a hard seam.
    if (cascade + 1 < cascadeCount) {
        float band = 0.2 * max(farSplit - nearSplit, 0.0001);
        float bandStart = farSplit - band;
        if (viewDepth > bandStart) {
            float t = saturate((viewDepth - bandStart) / band);
            float nextVisibility = sample_shadow_cascade(cascade + 1, worldPos, N, shadowTexture,
                                                         shadowSampler, frame, slopeFactor);
            visibility = mix(visibility, nextVisibility, t);
        }
    }

    return mix(1.0 - saturate(frame.shadowParameters.x), 1.0, visibility);
}

static float sample_spot_shadow(float3 worldPos,
                         float3 surfaceNormal,
                         float3 lightDir,
                         depth2d_array<float> spotShadowTexture,
                         sampler shadowSampler,
                         constant FrameUniforms& frame,
                         uint slice) {
    float3 N = normalize(surfaceNormal);
    float NdotL = dot(N, normalize(lightDir));
    if (NdotL <= 0.0) {
        return 1.0;
    }
    NdotL = saturate(NdotL);
    float slopeFactor = min(sqrt(max(1.0 - NdotL * NdotL, 0.0)) / max(NdotL, 0.1), 4.0);

    // Normal-offset bias (world units) to suppress acne, then project into the spot's clip space.
    float3 biasedPos = worldPos + N * frame.spotShadowParams.z;
    float4 shadowPosition = frame.spotShadowViewProj[slice] * float4(biasedPos, 1.0);
    if (shadowPosition.w <= 0.0) {
        return 1.0;
    }
    float3 projected = shadowPosition.xyz / shadowPosition.w;
    if (projected.x < -1.0 || projected.x > 1.0 ||
        projected.y < -1.0 || projected.y > 1.0 ||
        projected.z < 0.0 || projected.z > 1.0) {
        return 1.0;
    }

    float2 uv = projected.xy * 0.5 + 0.5;
    uv.y = 1.0 - uv.y;

    float texelSize = max(frame.spotShadowParams.x, 0.000001);
    float depthBias = frame.shadowOptions.z + frame.shadowOptions.w * slopeFactor;
    float compareDepth = projected.z - depthBias;

    // Same rotated Poisson-disk PCF as the directional cascade, sharing the softness texel control.
    float softnessTexels = max(frame.shadowParameters.y, 0.0);
    float radius = max(softnessTexels, 1.0) * texelSize;
    float angle = shadow_rotation_noise(uv / texelSize) * 6.2831853;
    float cosA = cos(angle);
    float sinA = sin(angle);
    float2x2 rotation = float2x2(cosA, -sinA, sinA, cosA);

    float visibility = 0.0;
    for (int i = 0; i < 16; ++i) {
        float2 offset = (rotation * shadowPoissonDisk[i]) * radius;
        visibility += spotShadowTexture.sample_compare(shadowSampler, uv + offset, slice, compareDepth);
    }
    visibility /= 16.0;

    return mix(1.0 - saturate(frame.shadowParameters.x), 1.0, visibility);
}

static float spot_shadow_read_depth(depth2d_array<float> spotShadowTexture,
                                    float2 uv,
                                    uint slice) {
    uint width = max(spotShadowTexture.get_width(), 1u);
    uint height = max(spotShadowTexture.get_height(), 1u);
    float2 clampedUV = clamp(uv, float2(0.0), float2(1.0));
    uint2 coord = uint2(min(clampedUV * float2(float(width), float(height)),
                           float2(float(width - 1u), float(height - 1u))));
    return spotShadowTexture.read(coord, slice);
}

static float sample_spot_shadow_pcss(float3 worldPos,
                              float3 surfaceNormal,
                              float3 lightDir,
                              depth2d_array<float> spotShadowTexture,
                              sampler shadowSampler,
                              constant FrameUniforms& frame,
                              uint slice,
                              float sourceRadiusCoefficient) {
    if (sourceRadiusCoefficient <= 0.0) {
        return sample_spot_shadow(worldPos, surfaceNormal, lightDir, spotShadowTexture,
                                  shadowSampler, frame, slice);
    }

    float3 N = normalize(surfaceNormal);
    float NdotL = dot(N, normalize(lightDir));
    if (NdotL <= 0.0) {
        return 1.0;
    }
    NdotL = saturate(NdotL);
    float slopeFactor = min(sqrt(max(1.0 - NdotL * NdotL, 0.0)) / max(NdotL, 0.1), 4.0);

    float3 biasedPos = worldPos + N * frame.spotShadowParams.z;
    float4 shadowPosition = frame.spotShadowViewProj[slice] * float4(biasedPos, 1.0);
    if (shadowPosition.w <= 0.0) {
        return 1.0;
    }
    float3 projected = shadowPosition.xyz / shadowPosition.w;
    if (projected.x < -1.0 || projected.x > 1.0 ||
        projected.y < -1.0 || projected.y > 1.0 ||
        projected.z < 0.0 || projected.z > 1.0) {
        return 1.0;
    }

    float2 uv = projected.xy * 0.5 + 0.5;
    uv.y = 1.0 - uv.y;

    float texelSize = max(frame.spotShadowParams.x, 0.000001);
    float depthBias = frame.shadowOptions.z + frame.shadowOptions.w * slopeFactor;
    float compareDepth = projected.z - depthBias;
    if (compareDepth <= 0.0) {
        return 1.0;
    }

    float softnessTexels = max(frame.shadowParameters.y, 0.0);
    float baseRadius = max(softnessTexels, 1.0) * texelSize;
    float sourceRadiusUV = clamp(sourceRadiusCoefficient / max(shadowPosition.w, 0.001),
                                 baseRadius, 0.10);

    float searchRadius = max(baseRadius * 2.0, sourceRadiusUV);
    float blockerDepthSum = 0.0;
    float blockerCount = 0.0;
    for (int i = 0; i < 16; ++i) {
        float2 offset = shadowPoissonDisk[i] * searchRadius;
        float tapDepth = spot_shadow_read_depth(spotShadowTexture, uv + offset, slice);
        if (tapDepth < compareDepth) {
            blockerDepthSum += tapDepth;
            blockerCount += 1.0;
        }
    }
    for (int i = 0; i < 16; ++i) {
        float2 rotatedTap = float2(shadowPoissonDisk[i].y, -shadowPoissonDisk[i].x);
        float2 offset = rotatedTap * (searchRadius * 0.55);
        float tapDepth = spot_shadow_read_depth(spotShadowTexture, uv + offset, slice);
        if (tapDepth < compareDepth) {
            blockerDepthSum += tapDepth;
            blockerCount += 1.0;
        }
    }

    if (blockerCount < 0.5) {
        return 1.0;
    }

    float averageBlockerDepth = blockerDepthSum / blockerCount;
    float receiverBlockerDelta = max(compareDepth - averageBlockerDepth, 0.0);
    float penumbraRatio = saturate(receiverBlockerDelta / max(1.0 - averageBlockerDepth, 0.02));
    float radius = clamp(sourceRadiusUV * (0.25 + 1.75 * penumbraRatio), baseRadius, 0.10);

    float visibility = 0.0;
    for (int i = 0; i < 16; ++i) {
        float2 offset = shadowPoissonDisk[i] * radius;
        visibility += spotShadowTexture.sample_compare(shadowSampler, uv + offset, slice, compareDepth);
    }
    for (int i = 0; i < 16; ++i) {
        float2 rotatedTap = float2(shadowPoissonDisk[i].y, -shadowPoissonDisk[i].x);
        float2 offset = rotatedTap * (radius * 0.55);
        visibility += spotShadowTexture.sample_compare(shadowSampler, uv + offset, slice, compareDepth);
    }
    visibility /= 32.0;

    return mix(1.0 - saturate(frame.shadowParameters.x), 1.0, visibility);
}

constant float pointShadowFaceSize = 1024.0;

static float sample_point_shadow(float3 worldPos,
                          float3 lightPosition,
                          float range,
                          uint slice,
                          float softness,
                          texturecube_array<float> pointShadowTexture,
                          sampler pointShadowSampler) {
    float3 toFragment = worldPos - lightPosition;
    float currentDistance = length(toFragment) / max(range, 0.0001);
    float3 direction = normalize(toFragment);
    const float bias = 0.02;     // normalized; tuned against acne vs peter-panning
    // Penumbra of `softness` cube-texels expressed as an angular offset (90° per face); the ~1
    // texel floor keeps softness 0 a crisp edge, matching the directional shadow.
    float diskRadius = max(softness, 1.0) * (pi * 0.5 / pointShadowFaceSize);

    // Soft PCF: average the depth comparison over a small disk of directions perpendicular to the
    // fragment->light direction, rotated per pixel, so the cube-resolution edge dithers into a
    // penumbra instead of showing raw stair-steps (the single-tap version looked jagged).
    float3 up = abs(direction.y) < 0.999 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    float3 tangent = normalize(cross(up, direction));
    float3 bitangent = cross(direction, tangent);
    float angle = shadow_rotation_noise(direction.xy * 37.0 + direction.z) * 6.2831853;
    float2x2 rotation = float2x2(cos(angle), -sin(angle), sin(angle), cos(angle));

    float visibility = 0.0;
    for (int i = 0; i < 16; ++i) {
        float2 offset = (rotation * shadowPoissonDisk[i]) * diskRadius;
        float3 sampleDirection = normalize(direction + tangent * offset.x + bitangent * offset.y);
        float storedDistance = pointShadowTexture.sample(pointShadowSampler, sampleDirection, slice).r;
        visibility += (currentDistance - bias > storedDistance) ? 0.0 : 1.0;
    }
    return visibility / 16.0;
}

#include "AtomicForwardShading.h"

// =============================================================================
// Single source of truth for the engine's forward-lighting resource bindings.
//
// The engine binds the same set of textures/uniforms/samplers for every surface-shader draw. Rather
// than have each host fragment (and the material-graph codegen, and the tests) hand-copy that list —
// where a wrong slot or a reordered same-typed texture compiles clean and renders wrong — the list
// lives here once, as an X-macro. A host fragment declares the whole engine block with one token and
// forwards it with one token; `atomic_shade_surface` builds its own signature and its `shade_surface`
// call from the same list. Adding a lighting texture is a one-line row here (+ the CHANGELOG line and
// golden-test update the gate forces); no consumer signature changes, and misordering is impossible
// because there is exactly one order. This mirrors how Unity URP hosts pull the engine binding set from
// a shared `#include` rather than re-declaring it — adapted to MSL, whose fragment resource arguments
// must live on the entry point.
//
// Each row is X(metalType, argumentName, textureSlot). Order == `shade_surface`'s texture-argument
// order, so the forwarding expander below feeds them in the right positions.
#define ATOMIC_FORWARD_LIGHTING_TEXTURE_LIST(X) \
    X(texture2d<float>,         specularTexture,                  1)  \
    X(depth2d_array<float>,     shadowTexture,                    3)  \
    X(texturecube<float>,       irradianceTexture,                8)  \
    X(texturecube<float>,       prefilteredTexture,               9)  \
    X(texture2d<float>,         brdfLUT,                          10) \
    X(texturecube_array<float>, pointShadowTexture,               11) \
    X(depth2d_array<float>,     spotShadowTexture,                12) \
    X(texture2d<float>,         refractiveSceneTexture,           16) \
    X(texture2d<float>,         atmosphereTransmittanceLUT,       22) \
    X(texture3d<float>,         atmosphereAerialRadianceLUT,      27) \
    X(texture3d<float>,         atmosphereAerialTransmittanceLUT, 28) \
    X(texture2d_array<float>,   rtShadowMask,                     23)

// Per-shape expanders. Each emits a *leading* comma so the block appends cleanly after a caller's own
// leading arguments (`in [[stage_in]]`, `params [[buffer(5)]]`, custom textures, `in.position`, …).
#define ATOMIC_FWD_TEX_DECL(type, name, slot)  , type name [[texture(slot)]] // fragment entry-point param
#define ATOMIC_FWD_TEX_PARAM(type, name, slot) , type name                   // plain-function param (no attr)
#define ATOMIC_FWD_TEX_ARG(type, name, slot)   , name                        // call-site argument

// The full engine lighting binding block for a host **fragment** entry point: uniform buffers, the
// texture list (with [[texture(N)]] slots), and the two samplers. Drop it in after your own leading
// parameters (your params at buffer(5), any custom textures at 18..21):
//   fragment float4 my_surface(ShaderMaterialVertex in [[stage_in]],
//                              constant ShaderMaterialParameters& params [[buffer(5)]]
//                              ATOMIC_SURFACE_LIGHTING_BINDINGS) { … }
#define ATOMIC_SURFACE_LIGHTING_BINDINGS \
    , constant MaterialUniforms& material [[buffer(0)]] \
    , constant FrameUniforms& frame [[buffer(1)]] \
    , constant SceneLight* lights [[buffer(2)]] \
    , constant uint4* lightTileHeaders [[buffer(3)]] \
    , constant uint* lightTileIndices [[buffer(4)]] \
    ATOMIC_FORWARD_LIGHTING_TEXTURE_LIST(ATOMIC_FWD_TEX_DECL) \
    , sampler textureSampler [[sampler(0)]] \
    , sampler shadowSampler [[sampler(1)]]

// Forward every bound name into `atomic_shade_surface`, in its parameter order. Use right after `in`:
//   return atomic_shade_surface(surface, in ATOMIC_SURFACE_LIGHTING_ARGS);
#define ATOMIC_SURFACE_LIGHTING_ARGS \
    ATOMIC_FORWARD_LIGHTING_TEXTURE_LIST(ATOMIC_FWD_TEX_ARG) \
    , textureSampler, shadowSampler, material, frame, lights, lightTileHeaders, lightTileIndices

// --- Public procedural surface descriptor + engine lighting entry point ---

/// A host-authored PBR surface. Fill these channels procedurally in your `ShaderMaterial` fragment and
/// return `atomic_shade_surface(...)` so Atomic lights the surface exactly like a `BasicMaterial` with the
/// same channels (sun, clustered lights, directional/point/spot shadows, IBL, fog/atmosphere, tone mapping).
/// Append-only across releases — pin this header to the engine version you build against.
struct AtomicSurface {
    float3 baseColor;         // linear albedo
    float opacity;            // 0..1 straight alpha
    float3 normal;            // world-space shading normal (need not be pre-normalized)
    float roughness;          // 0..1 (clamped to >= 0.04 for stable speculars)
    float metallic;           // 0..1
    float specular;           // dielectric specular strength; 1.0 matches the BasicMaterial default
    float clearcoat;          // 0..1 clearcoat layer amount
    float clearcoatRoughness; // 0..1
    float ambientOcclusion;   // 0..1 (1 = no occlusion)
    float3 emission;          // linear additive emission (pre-exposure)
};

/// Applies Atomic's standard forward PBR lighting to a host-authored `AtomicSurface` and returns the final
/// shaded color — the surface-output evolution of a final-color `ShaderMaterial`. Declare the lighting set
/// the engine binds for a surface-shader draw with `ATOMIC_SURFACE_LIGHTING_BINDINGS` and forward it with
/// `ATOMIC_SURFACE_LIGHTING_ARGS` — both expand from the single-source list above so you never hand-order
/// the slots. The bindings, for reference:
///   buffer(0) MaterialUniforms  buffer(1) FrameUniforms  buffer(2) SceneLight[]  buffer(3)/(4) light tiles
///   texture(1) specular  texture(3) directional-shadow  texture(8) irradiance  texture(9) prefiltered
///   texture(10) BRDF LUT  texture(11) point-shadow cube  texture(12) spot-shadow  texture(16) refraction
///   texture(22) atmosphere transmittance  texture(23) ray-traced shadow mask
///   texture(27)/(28) atmosphere aerial radiance/transmittance  sampler(0) texture  sampler(1) shadow
/// (Your custom ShaderMaterial params stay at buffer(5) and custom textures at 18..21.)
static inline float4 atomic_shade_surface(thread const AtomicSurface& surface,
                                          ShaderMaterialVertex in
                                          ATOMIC_FORWARD_LIGHTING_TEXTURE_LIST(ATOMIC_FWD_TEX_PARAM)
                                          , sampler textureSampler
                                          , sampler shadowSampler
                                          , constant MaterialUniforms& material
                                          , constant FrameUniforms& frame
                                          , constant SceneLight* lights
                                          , constant uint4* lightTileHeaders
                                          , constant uint* lightTileIndices) {
    ForwardSurface s;
    s.baseColor = float4(max(surface.baseColor, float3(0.0)), saturate(surface.opacity));
    s.N = normalize(surface.normal);
    s.viewDir = normalize(frame.cameraPositionAndTime.xyz - in.worldPos);
    s.NdotV = max(dot(s.N, s.viewDir), 0.0001);
    s.roughness = clamp(surface.roughness, 0.04, 1.0);
    s.metallic = saturate(surface.metallic);
    s.specularStrength = max(surface.specular, 0.0);
    s.specularRoughness = specular_antialias_roughness(s.roughness, s.N, frame);
    s.clearcoatSpecularRoughness = specular_antialias_roughness(clamp(surface.clearcoatRoughness, 0.04, 1.0), s.N, frame);
    s.ambientOcclusion = saturate(surface.ambientOcclusion);
    s.explicitEmission = max(surface.emission, float3(0.0));
    s.clearcoatAmount = saturate(surface.clearcoat);
    s.sheenAmount = 0.0;
    s.sheenTint = float3(0.0);
    s.sheenRoughness = 0.5;
    s.anisotropyAmount = 0.0;
    s.anisotropyRotation = 0.0;
    s.transmission = 0.0;
    s.transmissionTint = float3(1.0);
    s.ior = 1.5;
    s.thickness = 0.0;
    s.subsurfaceColor = float3(0.0);
    s.subsurfaceAmount = 0.0;
    s.materialUV = in.uv;
    s.debugViewMode = (uint)round(frame.rendererOptions.x);
    s.isEmissive = false;
    s.lightingEnabled = true;
    s.hasSpecular = false;
    // LTC area-light tables are not part of this ABI revision: hosts keep the pre-area-light
    // signature, so null textures are passed and `shade_surface` skips analytic area lights on
    // this path (they are never sampled). Host surface shaders therefore receive no direct
    // rect-area-light term until a table-carrying overload is introduced; every other light type
    // is unchanged.
    texture2d<float> nullLTCMatrixLUT;
    texture2d<float> nullLTCMagnitudeLUT;
    // The public surface-shader ABI carries neither the SSGI injection (texture 26) nor the LTC
    // tables (24/25), so this path opts out of both — host surfaces keep ambient/IBL and skip
    // analytic area lights (documented residuals). The refraction texture stands in for the
    // never-sampled `ssgiTexture` argument.
    s.allowsScreenSpaceGI = false;
    return shade_surface(s, in.worldPos, in.position
                         ATOMIC_FORWARD_LIGHTING_TEXTURE_LIST(ATOMIC_FWD_TEX_ARG)
                         , nullLTCMatrixLUT, nullLTCMagnitudeLUT, /*ltcTablesBound=*/false
                         , refractiveSceneTexture  // stands in for the never-sampled ssgiTexture (opted out above)
                         , textureSampler, shadowSampler
                         , material, frame, lights, lightTileHeaders, lightTileIndices);
}

#endif // ATOMIC_SURFACE_SHADER_H
