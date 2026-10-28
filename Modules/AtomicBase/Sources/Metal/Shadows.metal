#include "ShaderCommon.h"

// Directional cascaded shadow maps, extracted from Shaders.metal: the depth-only cascade
// vertex shader and the cascade-selecting soft-PCF sampling. sample_directional_shadow is
// declared in ShaderCommon.h so the forward pass (f_main) can call it across files.

// Depth-only shadow vertex output. `clipDistance` carries the section-cut half-space so the removed
// portion of a cut mesh casts no shadow (a cut-open room isn't shadowed by its removed roof). The
// GPU clips triangles where `clipDistance < 0`; a zeroed plane (no cut) makes it 0 everywhere, which
// the rasterizer treats as "keep", so shadows are byte-identical when no clip plane is set. Per-draw
// opt-out (`D.clipControl.x == 0`) forces the distance positive so the mesh casts its full shadow.
struct ShadowVSOut {
    float4 position [[position]];
    float clipDistance [[clip_distance]];
};

// `draws` is indexed by `instance_id`, so one cascade encodes a run of compatible casters as a single
// instanced draw whose `baseInstance` selects the run's first record — the same immutable per-frame
// upload the forward pass uses, shared unchanged across every cascade. A scalar draw is the degenerate
// case: `instanceCount = 1` with the item's own index as `baseInstance`.
vertex ShadowVSOut v_shadow(VSIn in [[stage_in]],
                            constant float4x4& cascadeViewProjection [[buffer(1)]],
                            device const DrawUniforms* draws [[buffer(2)]],
                            constant float4& clipPlane [[buffer(3)]],
                            uint instanceID [[instance_id]]) {
    device const DrawUniforms& D = draws[instanceID];
    float4 worldPos = D.model * float4(in.position, 1.0);
    ShadowVSOut out;
    out.position = cascadeViewProjection * worldPos;
    out.clipDistance = D.clipControl.x < 0.5 ? 1.0 : dot(clipPlane, float4(worldPos.xyz, 1.0));
    return out;
}

// Alpha-cutout cascade caster.
//
// `v_shadow` above is fragment-less so ordinary casters keep the depth-only fast path. A masked
// caster needs its texel test in the shadow map too — otherwise ivy, chains and grilles cast the
// shadow of their solid card. Those items are drawn with this pair instead: the same projection and
// the same section-cut clip distance, plus a UV interpolant and one texture fetch.
//
// Used by the directional cascades and by the spot shadow pass, which shares this vertex stage.
struct ShadowCutoutVSOut {
    float4 position [[position]];
    float clipDistance [[clip_distance]];
    float2 uv;
};

vertex ShadowCutoutVSOut v_shadow_cutout(VSIn in [[stage_in]],
                                         constant float4x4& cascadeViewProjection [[buffer(1)]],
                                         device const DrawUniforms* draws [[buffer(2)]],
                                         constant float4& clipPlane [[buffer(3)]],
                                         uint instanceID [[instance_id]]) {
    device const DrawUniforms& D = draws[instanceID];
    float4 worldPos = D.model * float4(in.position, 1.0);
    ShadowCutoutVSOut out;
    out.position = cascadeViewProjection * worldPos;
    out.clipDistance = D.clipControl.x < 0.5 ? 1.0 : dot(clipPlane, float4(worldPos.xyz, 1.0));
    out.uv = in.uv;
    return out;
}

fragment void f_shadow_cutout(ShadowCutoutVSOut in [[stage_in]],
                              constant AlphaCutoutUniforms& cutout [[buffer(0)]],
                              texture2d<float> opacitySource [[texture(0)]]) {
    if (alpha_cutout_rejects(cutout, opacitySource, in.uv)) {
        discard_fragment();
    }
}

// 16-sample Poisson disk for soft-shadow PCF: smooth penumbra at a fixed tap count.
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

// Per-pixel rotation angle (interleaved gradient noise) so the disk dithers instead of bands.
float shadow_rotation_noise(float2 p) {
    return fract(52.9829189 * fract(dot(p, float2(0.06711056, 0.00583715))));
}

// PCF visibility (0 = fully shadowed, 1 = lit) for one cascade. Returns 1.0 outside the cascade.
// Uses the cascade's exact world texel size to (a) offset the lookup along the surface normal
// (resolution-aware normal bias — kills acne without the peter-panning a big depth bias causes) and
// (b) keep the penumbra ~constant in world space across cascades (else texel softness jumps at seams).
float sample_shadow_cascade(int cascade,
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

float sample_directional_shadow(float3 worldPos,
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

// MARK: - Spot-light perspective shadows
//
// A shadow-casting spot light renders the casters' depth from its own perspective frustum (FOV =
// 2×outer cone) into one slice of a depth2d_array. The forward pass projects the fragment with the
// same view-projection and PCF-compares depth — the same technique as one directional cascade.

// Visibility (0 = shadowed, 1 = lit) for a spot light. `slice` selects both the depth slice and the
// `frame.spotShadowViewProj` matrix. Reuses the directional shadow's strength/softness/bias controls.
float sample_spot_shadow(float3 worldPos,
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

// Area-light fallback visibility on the spot-like rect-center projection. This is PCSS: first find
// blockers in a source-sized neighborhood, then widen the final PCF kernel as receiver/blocker
// separation grows. It is still a single projection-map approximation; `.rayTraced` remains the
// accurate rect-shadow path.
float sample_spot_shadow_pcss(float3 worldPos,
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

// MARK: - Point-light cube shadows
//
// Each shadow-casting point light renders the scene's distance-from-light into one slice of an
// r32Float cube array (6 faces, 90° perspective each). The forward pass then compares a fragment's
// distance to the light against the stored nearest-occluder distance along that direction.

struct PointShadowFaceUniforms {
    float4x4 viewProjection;
    float4 lightPositionAndRange; // xyz = light world position, w = range
};

struct PointShadowVSOut {
    float4 position [[position]];
    float3 worldPos;
    // Section-cut half-space (see `v_shadow`): removed geometry casts no cube-map shadow either.
    float clipDistance [[clip_distance]];
};

vertex PointShadowVSOut v_point_shadow(VSIn in [[stage_in]],
                                       constant PointShadowFaceUniforms& F [[buffer(1)]],
                                       constant DrawUniforms& D [[buffer(2)]],
                                       constant float4& clipPlane [[buffer(3)]]) {
    float4 worldPos = D.model * float4(in.position, 1.0);
    PointShadowVSOut out;
    out.position = F.viewProjection * worldPos;
    out.worldPos = worldPos.xyz;
    out.clipDistance = D.clipControl.x < 0.5 ? 1.0 : dot(clipPlane, float4(worldPos.xyz, 1.0));
    return out;
}

// Stores normalized distance from the light (0 at the light, 1 at its range).
fragment float4 f_point_shadow(PointShadowVSOut in [[stage_in]],
                               constant PointShadowFaceUniforms& F [[buffer(1)]]) {
    float dist = length(in.worldPos - F.lightPositionAndRange.xyz) / max(F.lightPositionAndRange.w, 0.0001);
    return float4(dist, 0.0, 0.0, 1.0);
}

// Alpha-cutout cube-face caster: `v_point_shadow`/`f_point_shadow` with a UV interpolant and the
// texel test, so a masked caster punches the same hole in the cube map that it does on screen.
struct PointShadowCutoutVSOut {
    float4 position [[position]];
    float3 worldPos;
    float clipDistance [[clip_distance]];
    float2 uv;
};

vertex PointShadowCutoutVSOut v_point_shadow_cutout(VSIn in [[stage_in]],
                                                    constant PointShadowFaceUniforms& F [[buffer(1)]],
                                                    constant DrawUniforms& D [[buffer(2)]],
                                                    constant float4& clipPlane [[buffer(3)]]) {
    float4 worldPos = D.model * float4(in.position, 1.0);
    PointShadowCutoutVSOut out;
    out.position = F.viewProjection * worldPos;
    out.worldPos = worldPos.xyz;
    out.clipDistance = D.clipControl.x < 0.5 ? 1.0 : dot(clipPlane, float4(worldPos.xyz, 1.0));
    out.uv = in.uv;
    return out;
}

fragment float4 f_point_shadow_cutout(PointShadowCutoutVSOut in [[stage_in]],
                                      constant AlphaCutoutUniforms& cutout [[buffer(0)]],
                                      constant PointShadowFaceUniforms& F [[buffer(1)]],
                                      texture2d<float> opacitySource [[texture(0)]]) {
    if (alpha_cutout_rejects(cutout, opacitySource, in.uv)) {
        discard_fragment();
    }
    float dist = length(in.worldPos - F.lightPositionAndRange.xyz) / max(F.lightPositionAndRange.w, 0.0001);
    return float4(dist, 0.0, 0.0, 1.0);
}

// Must match MetalPointShadowPass.cubeSize: lets `softness` (texels) map to an angular PCF radius.
constant float pointShadowFaceSize = 1024.0;

// Visibility (0 = shadowed, 1 = lit) for a point light: sample its cube-array slice along the
// fragment->light direction and compare normalized distance with a small bias. `softness` is the
// same penumbra-in-texels control the directional shadow uses, so one slider drives both (0 = hard).
float sample_point_shadow(float3 worldPos,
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
