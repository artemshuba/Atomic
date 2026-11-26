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
// Surface channel views (`SurfaceChannelView`): a host surface writes one group of its own channels,
// unlit, instead of its lighting. Their codes in `rendererOptions.x` start past every debug view.
constant uint surfaceChannelViewBase = 100;
constant uint surfaceChannelBaseColor = 1;
constant uint surfaceChannelNormal = 2;
constant uint surfaceChannelOcclusionRoughnessMetallic = 3;
constant uint surfaceChannelSpecularClearcoat = 4;
constant uint surfaceChannelEmission = 5;
constant uint surfaceChannelSheenTint = 6;
constant uint surfaceChannelSheenParameters = 7;
constant uint toneMappingReinhard = 1;
constant uint toneMappingACESApproximation = 2;
constant uint toneMappingACESApproximationNormalized = 3;

// The forward-lighting budgets (`maxForwardLights`, `maxForwardLightsPerTile`, …) come from
// AtomicLightingABI.h — they used to be declared here *and* in the engine's own shaders, which is exactly
// the divergence that header exists to prevent.
#include "AtomicLightingABI.h"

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

// Mirror of the engine's `surface_tangent_frame`: pass `in.tangent` from `ShaderMaterialVertex` for
// the mesh's authored frame, which falls back to the UV-derived one where the mesh has no tangent.
static float3x3 surface_tangent_frame(float3 N, float4 vertexTangent, float3 p, float2 uv) {
    float authoredSquared = dot(vertexTangent.xyz, vertexTangent.xyz);
    float3 T = vertexTangent.xyz - N * dot(N, vertexTangent.xyz);
    float lengthSquared = dot(T, T);
    if (authoredSquared > 0.0 && lengthSquared > authoredSquared * 1e-4 && isfinite(lengthSquared)) {
        T *= rsqrt(lengthSquared);
        float bitangentSign = vertexTangent.w < 0.0 ? -1.0 : 1.0;
        return float3x3(T, cross(N, T) * bitangentSign, N);
    }

    return cotangent_frame(N, p, uv);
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

// White-normalized variant of the same Narkowicz rational: divided by its own value at the ACES white
// point (11.2) so the curve reaches display white there instead of crossing 1.0 near input 7.2, where
// the plateau would put a hard visible edge across a smooth highlight ramp. Mirrored verbatim in
// Shaders.metal and PostProcess.metal; keep the three in sync.
static float3 aces_fitted_approximation_normalized(float3 color) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    const float whitePoint = 11.2;
    // Compile-time constant: curve(11.2) ≈ 1.011630.
    const float whiteScale = (whitePoint * (a * whitePoint + b))
                           / (whitePoint * (c * whitePoint + d) + e);
    float3 mapped = (color * (a * color + b)) / (color * (c * color + d) + e);
    return saturate(mapped / whiteScale);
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

    if (toneMappingMode == toneMappingACESApproximationNormalized) {
        return aces_fitted_approximation_normalized(exposedColor);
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

// PCF disk rotation (radians) for screen pixel `pixel` (fragCoord.xy), so a soft penumbra dithers
// into per-pixel grain. Seeded from continuous shadow-map coordinates instead, the noise is a smooth
// sawtooth across the map that a magnified penumbra (a camera near the ground) draws as streaks.
// `frame.volumetricRender.y` is the temporal dither frame: non-zero only under TAA, it slides the
// pattern each frame so the history averages the grain away; zero keeps the pattern static.
static float shadow_disk_rotation(float2 pixel, constant FrameUniforms& frame) {
    return shadow_rotation_noise(pixel + 5.588238 * frame.volumetricRender.y) * 6.2831853;
}

static float sample_shadow_cascade(int cascade,
                            float3 worldPos,
                            float3 surfaceNormal,
                            float3 toLight,
                            depth2d_array<float> shadowTexture,
                            sampler shadowSampler,
                            constant FrameUniforms& frame,
                            float slopeFactor,
                            float diskRotation) {
    float worldPerTexel = max(frame.shadowCascadeTexelSizes[cascade], 1e-6);
    float referencePerTexel = max(frame.shadowCascadeTexelSizes[0], 1e-6);
    // Soft PCF kernel radius in this cascade's texels: `softness` cascade-0 texels, so the penumbra
    // stays ~constant in world space across cascades; the ~1-texel floor keeps a hard shadow anti-aliased.
    float kernelTexels = max(max(frame.shadowParameters.y, 0.0) * (referencePerTexel / worldPerTexel), 1.0);

    // Both offsets are world distances measured in this cascade's texels, so they track the map's
    // resolution and never the cascade's depth range (which the caster bounds stretch to the whole
    // scene). Normal offset: `normalBias` texels along the normal. Depth bias: `depthBias` texels plus
    // `slopeDepthBias` x tan(N, L) x the kernel radius — how far a flat receiver's own depth drifts
    // across the PCF kernel — applied toward the light, which moves only the compared depth.
    float depthBias = worldPerTexel * (frame.shadowOptions.z + frame.shadowOptions.w * slopeFactor * kernelTexels);
    float3 biasedPos = worldPos + surfaceNormal * (frame.shadowParameters.w * worldPerTexel) + toLight * depthBias;
    float4 shadowPosition = frame.shadowCascadeViewProj[cascade] * float4(biasedPos, 1.0);
    float3 projected = shadowPosition.xyz / max(shadowPosition.w, 0.00001);
    // Past the part of the window a tap can meet a caster in, the map holds its clear depth and every
    // tap would read "lit": the open ground around a model is spared them.
    float4 reach = frame.shadowCascadeCasterReach[cascade];
    if (projected.x < reach.x || projected.x > reach.z ||
        projected.y < reach.y || projected.y > reach.w ||
        projected.z < 0.0 || projected.z > 1.0) {
        return 1.0;
    }

    float2 uv = projected.xy * 0.5 + 0.5;
    uv.y = 1.0 - uv.y;
    // The map is stored wrapped around a texel fixed in the world (`DirectionalShadowWindow`), so a
    // moving cascade keeps the texels it already drew; the shadow sampler repeats across the wrap.
    uv += float2(frame.shadowCascadeWrapU[cascade], frame.shadowCascadeWrapV[cascade]);

    float texelSize = max(frame.shadowOptions.y, 0.000001);
    float compareDepth = projected.z;

    // Soft PCF: a Poisson disk of `kernelTexels` radius, rotated per pixel so the penumbra dithers smoothly.
    float radius = kernelTexels * texelSize;
    float cosA = cos(diskRotation);
    float sinA = sin(diskRotation);
    float2x2 rotation = float2x2(cosA, -sinA, sinA, cosA);

    // Under temporal AA (a non-zero dither frame) each frame takes every other tap of the disk,
    // alternating halves from frame to frame on top of the per-frame rotation: the history
    // accumulates the whole disk, at half the cost per frame. Without it (stills, MSAA) all 16.
    int temporalFrame = int(frame.volumetricRender.y);
    int step = temporalFrame != 0 ? 2 : 1;
    float visibility = 0.0;
    for (int i = temporalFrame & (step - 1); i < 16; i += step) {
        float2 offset = (rotation * shadowPoissonDisk[i]) * radius;
        visibility += shadowTexture.sample_compare(shadowSampler, uv + offset, uint(cascade), compareDepth);
    }
    return visibility * float(step) / 16.0;
}

static float sample_directional_shadow(float3 worldPos,
                                depth2d_array<float> shadowTexture,
                                sampler shadowSampler,
                                constant FrameUniforms& frame,
                                float3 surfaceNormal,
                                float3 lightDir,
                                float2 pixel) {
    if (frame.shadowOptions.x <= 0.5) {
        return 1.0;
    }

    float3 N = normalize(surfaceNormal);
    float3 L = normalize(lightDir);
    float NdotL = dot(N, L);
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

    float diskRotation = shadow_disk_rotation(pixel, frame);

    // Cross-fade into the next cascade over the last fraction of this cascade's depth range, so
    // the change in resolution/penumbra is a gradient instead of a hard seam.
    float t = 0.0;
    if (cascade + 1 < cascadeCount) {
        float band = 0.2 * max(farSplit - nearSplit, 0.0001);
        t = saturate((viewDepth - (farSplit - band)) / band);
    }
    if (t > 0.0 && frame.volumetricRender.y != 0.0) {
        // Under temporal AA each pixel samples one cascade, the next with probability t; the
        // history averages them into the same cross-fade at the cost of one cascade.
        bool next = shadow_rotation_noise(pixel.yx + 3.17 * frame.volumetricRender.y) < t;
        float visibility = sample_shadow_cascade(next ? cascade + 1 : cascade, worldPos, N, L, shadowTexture,
                                                 shadowSampler, frame, slopeFactor, diskRotation);
        return mix(1.0 - saturate(frame.shadowParameters.x), 1.0, visibility);
    }
    float visibility = sample_shadow_cascade(cascade, worldPos, N, L, shadowTexture, shadowSampler,
                                             frame, slopeFactor, diskRotation);
    if (t > 0.0) {
        float nextVisibility = sample_shadow_cascade(cascade + 1, worldPos, N, L, shadowTexture,
                                                     shadowSampler, frame, slopeFactor, diskRotation);
        visibility = mix(visibility, nextVisibility, t);
    }

    return mix(1.0 - saturate(frame.shadowParameters.x), 1.0, visibility);
}

// World size of one spot shadow-map texel at view depth `viewDepth` (a perspective clip w). Row 1 of
// the view-projection is the projection's y scale (1 / tan(fovY / 2)) times the view's unit up axis,
// so its length recovers that scale without another uniform.
static float spot_shadow_texel_world_size(float4x4 viewProjection, float viewDepth, float texelSize) {
    float yScale = length(float3(viewProjection[0][1], viewProjection[1][1], viewProjection[2][1]));
    return 2.0 * viewDepth * texelSize / max(yScale, 1e-6);
}

static float sample_spot_shadow(float3 worldPos,
                         float3 surfaceNormal,
                         float3 lightDir,
                         depth2d_array<float> spotShadowTexture,
                         sampler shadowSampler,
                         constant FrameUniforms& frame,
                         uint slice,
                         float2 pixel) {
    float3 N = normalize(surfaceNormal);
    float3 L = normalize(lightDir);
    float NdotL = dot(N, L);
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
    // The directional cascade's texel-measured depth bias, with the texel's world size taken at this
    // fragment's depth in the spot frustum (a perspective depth bias would grow with distance squared).
    // `L` points at the projection centre, so the move changes only the compared depth.
    float texelSize = max(frame.spotShadowParams.x, 0.000001);
    float kernelTexels = max(max(frame.shadowParameters.y, 0.0), 1.0);
    float depthBias = spot_shadow_texel_world_size(frame.spotShadowViewProj[slice], shadowPosition.w, texelSize)
        * (frame.shadowOptions.z + frame.shadowOptions.w * slopeFactor * kernelTexels);
    shadowPosition = frame.spotShadowViewProj[slice] * float4(biasedPos + L * depthBias, 1.0);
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

    float compareDepth = projected.z;

    // Same rotated Poisson-disk PCF as the directional cascade, sharing the softness texel control.
    float radius = kernelTexels * texelSize;
    float angle = shadow_disk_rotation(pixel, frame);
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
                              float sourceRadiusCoefficient,
                              float2 pixel) {
    if (sourceRadiusCoefficient <= 0.0) {
        return sample_spot_shadow(worldPos, surfaceNormal, lightDir, spotShadowTexture,
                                  shadowSampler, frame, slice, pixel);
    }

    float3 N = normalize(surfaceNormal);
    float3 L = normalize(lightDir);
    float NdotL = dot(N, L);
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
    // The directional cascade's texel-measured depth bias, with the texel's world size taken at this
    // fragment's depth in the spot frustum (a perspective depth bias would grow with distance squared).
    // `L` points at the projection centre, so the move changes only the compared depth.
    float texelSize = max(frame.spotShadowParams.x, 0.000001);
    float kernelTexels = max(max(frame.shadowParameters.y, 0.0), 1.0);
    float depthBias = spot_shadow_texel_world_size(frame.spotShadowViewProj[slice], shadowPosition.w, texelSize)
        * (frame.shadowOptions.z + frame.shadowOptions.w * slopeFactor * kernelTexels);
    shadowPosition = frame.spotShadowViewProj[slice] * float4(biasedPos + L * depthBias, 1.0);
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

    float compareDepth = projected.z;
    if (compareDepth <= 0.0) {
        return 1.0;
    }

    float baseRadius = kernelTexels * texelSize;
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

/// Taps of `shadowPoissonDisk` at its rim, one to a quarter, and in its middle.
constant int pointShadowProbeCount = 5;
constant int pointShadowProbes[pointShadowProbeCount] = { 1, 5, 7, 13, 15 };

/// Widest penumbra a point light's shadow is given, radians (about 14°): past it the disk's taps spread too thin.
constant float pointShadowMaxPenumbraAngle = 0.25;
/// Nearest a blocker is searched for, in the light's radii from its centre: a lampshade's rim, not the bulb's glass.
constant float pointShadowNearestBlockerRadii = 2.0;
/// Taps of the wide blocker search: every other one of `shadowPoissonDisk`, so it still spans the disk.
constant int pointShadowSearchCount = 8;

/// Whether tap `index` of the disk round `direction` sees the light: 1 or 0.
static float point_shadow_tap(int index,
                              float3 direction,
                              float3 tangent,
                              float3 bitangent,
                              float2x2 rotation,
                              float diskRadius,
                              float currentDistance,
                              uint slice,
                              texturecube_array<float> pointShadowTexture,
                              sampler pointShadowSampler) {
    float2 offset = (rotation * shadowPoissonDisk[index]) * diskRadius;
    // A cube lookup takes a direction of any length.
    float3 sampleDirection = direction + tangent * offset.x + bitangent * offset.y;
    float storedDistance = pointShadowTexture.sample(pointShadowSampler, sampleDirection, slice).r;
    return currentDistance > storedDistance ? 0.0 : 1.0;
}

/// The angle round the receiver's direction, seen from the light's centre, within which a blocker `blocker` metres
/// from the light hides part of a light of radius `sourceRadius` from a receiver `receiver` metres away.
static float point_shadow_penumbra_angle(float sourceRadius, float receiver, float blocker) {
    return sourceRadius * max(receiver - blocker, 0.0) / max(receiver * blocker, 1e-4);
}

/// Along tap `index` of the disk round `direction`: x = the distance stored in the cube, y = the distance the
/// receiver's plane lies at, less the bias, both over the light's range. Compared with the plane rather than with
/// the receiver's own distance, a wide disk does not find the receiver's own surface in front of it.
static float2 point_shadow_plane_tap(int index,
                                     float3 direction,
                                     float3 tangent,
                                     float3 bitangent,
                                     float2x2 rotation,
                                     float diskRadius,
                                     float3 planeNormal,
                                     float planeDistance,
                                     float depthBias,
                                     float currentDistance,
                                     float range,
                                     uint slice,
                                     texturecube_array<float> pointShadowTexture,
                                     sampler pointShadowSampler) {
    float2 offset = (rotation * shadowPoissonDisk[index]) * diskRadius;
    float3 sampleDirection = normalize(direction + tangent * offset.x + bitangent * offset.y);
    float stored = pointShadowTexture.sample(pointShadowSampler, sampleDirection, slice).r;
    // A direction nearly along the plane meets it far away or never: compare it as the receiver's own.
    float facing = dot(planeNormal, -sampleDirection);
    float receiver = facing > 0.05
        ? (planeDistance / facing - depthBias) / max(range, 0.0001)
        : currentDistance;
    return float2(stored, receiver);
}

/// Visibility for a point light of radius `sourceRadius` (percentage-closer soft shadows over the cube): the
/// blockers' mean distance sets how wide the penumbra is, so a shadow is sharp where its caster touches the
/// receiver and widens away from it, as a lampshade's rim draws a soft circle on the floor far below.
/// `planeNormal` faces the light and `planeDistance` is how far the receiver's plane is from it, metres.
static float point_shadow_soft(float3 direction,
                               float3 tangent,
                               float3 bitangent,
                               float2x2 rotation,
                               float diskRadius,
                               float3 planeNormal,
                               float planeDistance,
                               float depthBias,
                               float currentDistance,
                               float range,
                               float sourceRadius,
                               uint slice,
                               constant FrameUniforms& frame,
                               texturecube_array<float> pointShadowTexture,
                               sampler pointShadowSampler) {
    float receiver = currentDistance * range;
    float nearest = min(sourceRadius * pointShadowNearestBlockerRadii, receiver * 0.5);
    float searchRadius = clamp(point_shadow_penumbra_angle(sourceRadius, receiver, nearest),
                               diskRadius, pointShadowMaxPenumbraAngle);

    // Blockers: the small disk's rim and middle, so that a thin caster (a lamp's pole) is not missed, then the
    // wide disk a blocker near the light could hide the light from.
    float blockerSum = 0.0;
    float blockerCount = 0.0;
    for (int i = 0; i < pointShadowProbeCount + pointShadowSearchCount; ++i) {
        bool isProbe = i < pointShadowProbeCount;
        int index = isProbe ? pointShadowProbes[i] : (i - pointShadowProbeCount) * 2;
        float2 tap = point_shadow_plane_tap(index, direction, tangent, bitangent, rotation,
                                            isProbe ? diskRadius : searchRadius, planeNormal, planeDistance,
                                            depthBias, currentDistance, range, slice, pointShadowTexture,
                                            pointShadowSampler);
        if (tap.y > tap.x) {
            blockerSum += tap.x;
            blockerCount += 1.0;
        }
    }
    if (blockerCount < 0.5) {
        return 1.0;
    }
    if (blockerCount > float(pointShadowProbeCount + pointShadowSearchCount) - 0.5) {
        return 0.0;
    }

    float blocker = blockerSum / blockerCount * range;
    float penumbraRadius = clamp(point_shadow_penumbra_angle(sourceRadius, receiver, blocker),
                                 diskRadius, pointShadowMaxPenumbraAngle);

    // Under temporal AA every other tap, in turns, as for the hard shadow.
    int temporalFrame = int(frame.volumetricRender.y);
    int step = temporalFrame != 0 ? 2 : 1;
    float visibility = 0.0;
    for (int i = temporalFrame & (step - 1); i < 16; i += step) {
        float2 tap = point_shadow_plane_tap(i, direction, tangent, bitangent, rotation, penumbraRadius, planeNormal,
                                            planeDistance, depthBias, currentDistance, range, slice,
                                            pointShadowTexture, pointShadowSampler);
        visibility += tap.y > tap.x ? 0.0 : 1.0;
    }
    return visibility * float(step) / 16.0;
}

static float sample_point_shadow(float3 worldPos,
                          float3 surfaceNormal,
                          float3 lightPosition,
                          float range,
                          uint slice,
                          constant FrameUniforms& frame,
                          texturecube_array<float> pointShadowTexture,
                          sampler pointShadowSampler,
                          float sourceRadius,
                          float2 pixel) {
    float3 toFragment = worldPos - lightPosition;
    float distanceToLight = length(toFragment);
    if (distanceToLight < 1e-5) {
        return 1.0;
    }
    // The directional/spot bias contract with the cube face's texel: a 90-degree face of
    // `pointShadowFaceSize` texels spans 2 x distance, so one texel covers this many metres here.
    // The normal is turned toward the light so a surface lit from behind (the unlit overlay's
    // orientation-free lighting) is offset the same way.
    float3 L = -toFragment / distanceToLight;
    float3 N = normalize(surfaceNormal);
    N = dot(N, L) < 0.0 ? -N : N;
    float NdotL = saturate(dot(N, L));
    float slopeFactor = min(sqrt(max(1.0 - NdotL * NdotL, 0.0)) / max(NdotL, 0.1), 4.0);
    float softness = max(frame.shadowParameters.y, 0.0);
    float texelWorld = distanceToLight * 2.0 / pointShadowFaceSize;
    float3 biasedPos = worldPos + N * (frame.shadowParameters.w * texelWorld);
    float depthBias = texelWorld * (frame.shadowOptions.z + frame.shadowOptions.w * slopeFactor * max(softness, 1.0));
    float3 toBiased = biasedPos - lightPosition;
    float currentDistance = (length(toBiased) - depthBias) / max(range, 0.0001);
    float3 direction = normalize(toBiased);
    // Penumbra of `softness` cube-texels expressed as an angular offset (90° per face); the ~1
    // texel floor keeps softness 0 a crisp edge, matching the directional shadow.
    float diskRadius = max(softness, 1.0) * (pi * 0.5 / pointShadowFaceSize);

    // Soft PCF: average the depth comparison over a small disk of directions perpendicular to the
    // fragment->light direction, rotated per pixel, so the cube-resolution edge dithers into a
    // penumbra instead of showing raw stair-steps (the single-tap version looked jagged).
    float3 up = abs(direction.y) < 0.999 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    float3 tangent = normalize(cross(up, direction));
    float3 bitangent = cross(direction, tangent);
    float angle = shadow_disk_rotation(pixel, frame);
    float2x2 rotation = float2x2(cos(angle), -sin(angle), sin(angle), cos(angle));
    if (sourceRadius > 0.0) {
        return point_shadow_soft(direction, tangent, bitangent, rotation, diskRadius, N, -dot(N, toBiased),
                                 depthBias, currentDistance, range, sourceRadius, slice, frame,
                                 pointShadowTexture, pointShadowSampler);
    }

    // The disk's rim and middle first. Where they agree the whole disk does, all but at the edges of shadows: the
    // lamps of a home cast theirs over every pixel of it.
    float probed = 0.0;
    for (int i = 0; i < pointShadowProbeCount; ++i) {
        probed += point_shadow_tap(pointShadowProbes[i], direction, tangent, bitangent, rotation, diskRadius,
                                   currentDistance, slice, pointShadowTexture, pointShadowSampler);
    }
    if (probed <= 0.0 || probed >= float(pointShadowProbeCount)) {
        return probed / float(pointShadowProbeCount);
    }

    // Under temporal AA every other tap, in turns, as for the directional shadow.
    int temporalFrame = int(frame.volumetricRender.y);
    int step = temporalFrame != 0 ? 2 : 1;
    float visibility = 0.0;
    for (int i = temporalFrame & (step - 1); i < 16; i += step) {
        visibility += point_shadow_tap(i, direction, tangent, bitangent, rotation, diskRadius,
                                       currentDistance, slice, pointShadowTexture, pointShadowSampler);
    }
    return visibility * float(step) / 16.0;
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
    X(texture2d<float>,         atmosphereMultipleScatteringLUT,  29) \
    X(texture3d<float>,         atmosphereAerialRadianceLUT,      27) \
    X(texture3d<float>,         atmosphereAerialTransmittanceLUT, 28) \
    X(texture2d_array<float>,   rtShadowMask,                     23)

// Textures a surface shader receives beyond the shared list above, in `shade_surface`'s order after it.
// They live in their own list because the one above mirrors `shade_surface`'s texture order exactly, and
// in that signature these come later, around the `ltcTablesBound` flag.
// ltcMatrixLUT (24), ltcMagnitudeLUT (25): the baked LTC fit tables of rect area lights.
// ssgiTexture (26): the screen-space GI injection, irradiance + confidence.
//   ssgiDirectionTexture (36): where that injection comes from, so relief shades in it.
//   reflectionTexture (37): this frame's traced reflections, radiance + confidence.
//   skyOcclusionTexture (33): the top-down sky-occlusion height map (`RendererSkyOcclusionSettings`).
//   probeIrradianceTexture (34), probeDepthTexture (35): the probe volume's irradiance and distance
//   atlases (`RendererProbeVolumeSettings`).
#define ATOMIC_SURFACE_EXTRA_TEXTURE_LIST(X) \
    X(texture2d<float>,         ltcMatrixLUT,                     24) \
    X(texture2d<float>,         ltcMagnitudeLUT,                  25) \
    X(texture2d<float>,         ssgiTexture,                      26) \
    X(depth2d<float>,           skyOcclusionTexture,              33) \
    X(texture2d<float>,         probeIrradianceTexture,           34) \
    X(texture2d<float>,         probeDepthTexture,                35) \
    X(texture2d<float>,         ssgiDirectionTexture,             36) \
    X(texture2d<float>,         reflectionTexture,                37)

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
    ATOMIC_SURFACE_EXTRA_TEXTURE_LIST(ATOMIC_FWD_TEX_DECL) \
    , sampler textureSampler [[sampler(0)]] \
    , sampler shadowSampler [[sampler(1)]]

// Forward every bound name into `atomic_shade_surface`, in its parameter order. Use right after `in`:
//   return atomic_shade_surface(surface, in ATOMIC_SURFACE_LIGHTING_ARGS);
#define ATOMIC_SURFACE_LIGHTING_ARGS \
    ATOMIC_FORWARD_LIGHTING_TEXTURE_LIST(ATOMIC_FWD_TEX_ARG) \
    ATOMIC_SURFACE_EXTRA_TEXTURE_LIST(ATOMIC_FWD_TEX_ARG) \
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

/// Optional sheen lobe for a host surface: the soft rim light of fibres (cloth, velvet, peach skin), on
/// top of the surface's specular. Pass it to `atomic_shade_surface_sheen`.
struct AtomicSheen {
    float amount;     // 0..1, 0 = no sheen
    float3 tint;      // linear sheen colour
    float roughness;  // 0..1: low = a tight rim at grazing angles, high = a broad soft glow
};

/// Optional fibre highlight for a host surface: the shimmer of wood grain under a finish, light scattered
/// off fibres into a cone around them (Marschner et al. 2005). Fibres that dive in and out of the surface
/// move the highlight as the eye moves (chatoyance, the figure of curly maple). Pass it to
/// `atomic_shade_surface_fibre`.
struct AtomicFibre {
    float amount;     // 0..1, 0 = no fibre highlight
    float3 tint;      // linear highlight colour (a wood's own colour, less saturated)
    float3 direction; // world-space fibre direction; tilt it out of the surface for figure
    float width;      // the highlight cone's angular width, radians (wood: about 0.17-0.26)
};

/// The `ForwardSurface` a host surface lights as: every channel `AtomicSurface` has, defaults for the rest.
static inline ForwardSurface atomic_forward_surface(thread const AtomicSurface& surface,
                                                    ShaderMaterialVertex in,
                                                    constant FrameUniforms& frame) {
    ForwardSurface s;
    s.baseColor = float4(max(surface.baseColor, float3(0.0)), saturate(surface.opacity));
    // Host surface shaders carry no baked-lighting layers, so the overlay's albedo is the base color
    // itself — behavior is unchanged for every custom-material path.
    s.overlayAlbedo = s.baseColor.rgb;
    s.N = normalize(surface.normal);
    s.geometricNormal = normalize(in.normal);
    if (dot(s.geometricNormal, s.N) < 0.0) {
        s.geometricNormal = -s.geometricNormal;
    }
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
    s.fibreAmount = 0.0;
    s.fibreTint = float3(0.0);
    s.fibreDirection = float3(0.0, 0.0, 1.0);
    s.fibreWidth = 0.2;
    s.transmission = 0.0;
    s.transmissionTint = float3(1.0);
    s.ior = 1.5;
    s.thickness = 0.0;
    s.subsurfaceColor = float3(0.0);
    s.subsurfaceAmount = 0.0;
    s.subsurfaceRadius = 0.0;
    s.vertexTangent = in.tangent;
    s.materialUV = in.uv;
    s.debugViewMode = (uint)round(frame.rendererOptions.x);
    s.isEmissive = false;
    s.lightingEnabled = true;
    s.hasSpecular = false;
    // Opaque host surfaces receive the screen-space GI injection (texture 26) like `f_main`: where the
    // gather hit something, its bounce replaces the ambient/IBL diffuse irradiance. Translucent ones keep
    // ambient/IBL: they may draw into the reduced-resolution side target, whose fragment coordinates do
    // not address the full-resolution injection.
    s.allowsScreenSpaceGI = s.baseColor.a >= 1.0;
    return s;
}

/// One group of a prepared surface's own channels, unlit and linear, for `SurfaceChannelView`. Every group
/// fits in RGB, values in 0…1: specular strength (0…2) is halved, emission (unbounded) goes through
/// e / (1 + e), which a reader inverts.
static inline float4 atomic_surface_channel(thread const ForwardSurface& s, uint channel) {
    switch (channel) {
    case surfaceChannelBaseColor:
        return float4(s.baseColor.rgb, 1.0);
    case surfaceChannelNormal:
        return float4(normalize(s.N) * 0.5 + 0.5, 1.0);
    case surfaceChannelOcclusionRoughnessMetallic:
        return float4(s.ambientOcclusion, s.roughness, s.metallic, 1.0);
    case surfaceChannelSpecularClearcoat:
        return float4(saturate(s.specularStrength * 0.5), s.clearcoatAmount, s.clearcoatSpecularRoughness, 1.0);
    case surfaceChannelEmission:
        return float4(s.explicitEmission / (1.0 + s.explicitEmission), 1.0);
    case surfaceChannelSheenTint:
        return float4(saturate(s.sheenTint), 1.0);
    case surfaceChannelSheenParameters:
        return float4(s.sheenAmount, s.sheenRoughness, 0.0, 1.0);
    default:
        return float4(0.0, 0.0, 0.0, 1.0);
    }
}

/// Lights a prepared `ForwardSurface`, or shows one of its channels: in the albedo and normal debug views,
/// or a group of them for `SurfaceChannelView`.
static inline float4 atomic_shade_forward_surface(thread const ForwardSurface& s,
                                                  ShaderMaterialVertex in
                                                  ATOMIC_FORWARD_LIGHTING_TEXTURE_LIST(ATOMIC_FWD_TEX_PARAM)
                                                  ATOMIC_SURFACE_EXTRA_TEXTURE_LIST(ATOMIC_FWD_TEX_PARAM)
                                                  , sampler textureSampler
                                                  , sampler shadowSampler
                                                  , constant MaterialUniforms& material
                                                  , constant FrameUniforms& frame
                                                  , constant SceneLight* lights
                                                  , constant uint4* lightTileHeaders
                                                  , constant uint* lightTileIndices) {
    if (s.debugViewMode > surfaceChannelViewBase) {
        return atomic_surface_channel(s, s.debugViewMode - surfaceChannelViewBase);
    }
    // The albedo and normal debug views show the surface's own channels, as `f_main` does for built-in
    // materials.
    if (s.debugViewMode == debugViewAlbedo) {
        return s.baseColor;
    }
    if (s.debugViewMode == debugViewNormals) {
        return float4(s.N * 0.5 + 0.5, s.baseColor.a);
    }
    return shade_surface(s, in.worldPos, in.position
                         ATOMIC_FORWARD_LIGHTING_TEXTURE_LIST(ATOMIC_FWD_TEX_ARG)
                         // The engine binds the LTC tables for every draw that declares them, so rect
                         // area lights reach host surfaces exactly as they reach `f_main`.
                         , ltcMatrixLUT, ltcMagnitudeLUT, /*ltcTablesBound=*/true
                         , ssgiTexture, skyOcclusionTexture, probeIrradianceTexture, probeDepthTexture
                         , ssgiDirectionTexture, reflectionTexture
                         , textureSampler, shadowSampler
                         , material, frame, lights, lightTileHeaders, lightTileIndices, forwardFeaturesAll);
}

/// Applies Atomic's standard forward PBR lighting to a host-authored `AtomicSurface` and returns the final
/// shaded color — the surface-output evolution of a final-color `ShaderMaterial`. Declare the lighting set
/// the engine binds for a surface-shader draw with `ATOMIC_SURFACE_LIGHTING_BINDINGS` and forward it with
/// `ATOMIC_SURFACE_LIGHTING_ARGS` — both expand from the single-source list above so you never hand-order
/// the slots. The bindings, for reference:
///   buffer(0) MaterialUniforms  buffer(1) FrameUniforms  buffer(2) SceneLight[]  buffer(3)/(4) light tiles
///   texture(1) specular  texture(3) directional-shadow  texture(8) irradiance  texture(9) prefiltered
///   texture(10) BRDF LUT  texture(11) point-shadow cube  texture(12) spot-shadow  texture(16) refraction
///   texture(22) atmosphere transmittance  texture(23) ray-traced shadow mask
///   texture(24)/(25) LTC area-light matrix/magnitude tables  texture(33) sky-occlusion height map
///   texture(34)/(35) probe-volume irradiance/distance atlases  texture(36) screen-space GI direction
///   texture(29) atmosphere multiple scattering
///   texture(27)/(28) atmosphere aerial radiance/transmittance  texture(26) screen-space GI injection
///   sampler(0) texture  sampler(1) shadow
/// (Your custom ShaderMaterial params stay at buffer(5) and custom textures at 18..21.)
static inline float4 atomic_shade_surface(thread const AtomicSurface& surface,
                                          ShaderMaterialVertex in
                                          ATOMIC_FORWARD_LIGHTING_TEXTURE_LIST(ATOMIC_FWD_TEX_PARAM)
                                          ATOMIC_SURFACE_EXTRA_TEXTURE_LIST(ATOMIC_FWD_TEX_PARAM)
                                          , sampler textureSampler
                                          , sampler shadowSampler
                                          , constant MaterialUniforms& material
                                          , constant FrameUniforms& frame
                                          , constant SceneLight* lights
                                          , constant uint4* lightTileHeaders
                                          , constant uint* lightTileIndices) {
    ForwardSurface s = atomic_forward_surface(surface, in, frame);
    return atomic_shade_forward_surface(s, in ATOMIC_SURFACE_LIGHTING_ARGS);
}

/// `atomic_shade_surface` with a sheen lobe for fibres (`AtomicSheen`): cloth, velvet. Same bindings.
static inline float4 atomic_shade_surface_sheen(thread const AtomicSurface& surface,
                                                thread const AtomicSheen& sheen,
                                                ShaderMaterialVertex in
                                                ATOMIC_FORWARD_LIGHTING_TEXTURE_LIST(ATOMIC_FWD_TEX_PARAM)
                                                ATOMIC_SURFACE_EXTRA_TEXTURE_LIST(ATOMIC_FWD_TEX_PARAM)
                                                , sampler textureSampler
                                                , sampler shadowSampler
                                                , constant MaterialUniforms& material
                                                , constant FrameUniforms& frame
                                                , constant SceneLight* lights
                                                , constant uint4* lightTileHeaders
                                                , constant uint* lightTileIndices) {
    ForwardSurface s = atomic_forward_surface(surface, in, frame);
    s.sheenAmount = saturate(sheen.amount);
    s.sheenTint = max(sheen.tint, float3(0.0));
    s.sheenRoughness = saturate(sheen.roughness);
    return atomic_shade_forward_surface(s, in ATOMIC_SURFACE_LIGHTING_ARGS);
}

/// `atomic_shade_surface` with a fibre highlight (`AtomicFibre`): finished wood. Same bindings.
static inline float4 atomic_shade_surface_fibre(thread const AtomicSurface& surface,
                                                thread const AtomicFibre& fibre,
                                                ShaderMaterialVertex in
                                                ATOMIC_FORWARD_LIGHTING_TEXTURE_LIST(ATOMIC_FWD_TEX_PARAM)
                                                ATOMIC_SURFACE_EXTRA_TEXTURE_LIST(ATOMIC_FWD_TEX_PARAM)
                                                , sampler textureSampler
                                                , sampler shadowSampler
                                                , constant MaterialUniforms& material
                                                , constant FrameUniforms& frame
                                                , constant SceneLight* lights
                                                , constant uint4* lightTileHeaders
                                                , constant uint* lightTileIndices) {
    ForwardSurface s = atomic_forward_surface(surface, in, frame);
    float3 direction = fibre.direction;
    if (dot(direction, direction) > 1e-8) {
        s.fibreAmount = saturate(fibre.amount);
        s.fibreTint = max(fibre.tint, float3(0.0));
        s.fibreDirection = normalize(direction);
        s.fibreWidth = clamp(fibre.width, 0.02, 1.0);
    }
    return atomic_shade_forward_surface(s, in ATOMIC_SURFACE_LIGHTING_ARGS);
}

#endif // ATOMIC_SURFACE_SHADER_H
