#pragma once
#include "PathTracerSampling.h"

static inline bool preview_valid_texture_slot(float slot, uint textureRegionCount) {
    int index = int(round(slot));
    return index >= 0 && index < int(textureRegionCount);
}

static inline float3 preview_sample_texture(PathTracerTextureAtlas materialTextureAtlas,
                                     constant PathTracerTextureRegion* materialTextureRegions,
                                     uint materialTextureRegionCount,
                                     sampler materialSampler,
                                     float slot,
                                     float2 uv,
                                     float3 fallback) {
    int textureIndex = int(round(slot));
    if (textureIndex < 0 || textureIndex >= int(materialTextureRegionCount)) {
        return fallback;
    }

    PathTracerTextureRegion region = materialTextureRegions[textureIndex];
    if (region.originAndScale.z <= 0.0 || region.originAndScale.w <= 0.0) {
        return fallback;
    }

    float2 atlasUV = region.originAndScale.xy + fract(uv) * region.originAndScale.zw;
    return pt_atlas_sample(materialTextureAtlas, materialSampler, region, atlasUV).rgb;
}

static inline float3 preview_base_color(PreviewHit hit,
                                 PathTracerTextureAtlas materialTextureAtlas,
                                 constant PathTracerTextureRegion* materialTextureRegions,
                                 uint materialTextureRegionCount,
                                 sampler materialSampler) {
    float3 baseColor = max(hit.triangle.baseColorAndRoughness.rgb, float3(0.0));
    baseColor *= max(preview_sample_texture(
        materialTextureAtlas,
        materialTextureRegions,
        materialTextureRegionCount,
        materialSampler,
        hit.triangle.textureSlots.x,
        hit.uv,
        1.0 - float3(hit.triangle.vertexNormal0.w, hit.triangle.vertexNormal1.w, hit.triangle.vertexNormal2.w)
    ), float3(0.0));
    return baseColor;
}

// Baked-lighting treatment selected by the host through `RendererPathTracerSettings.bakedLightingMode`,
// carried in `uniforms.cameraLens.w`. The names mirror the Swift enum's raw values.
#define PT_BAKED_LIGHTING_IGNORED 0
#define PT_BAKED_LIGHTING_ALBEDO_MODULATION 1
#define PT_BAKED_LIGHTING_EMISSIVE 2

// The weighted baked-lighting layer sum the raster forward shader composes:
// `Σ (weight_i × layer_i.sample(uv1))`, sampled by the secondary UV set. Returns `float3(1)` when the
// material carries no baked lighting, so a caller can multiply unconditionally.
//
// Layer 0 is `TextureMaterial.lightmapTexture`; a `nil` layer 0 disables the whole stack (count == 0),
// matching the raster contract exactly. Absent layers keep the white placeholder the bounded loop never
// samples, so weights beyond the active count cannot brighten a surface.
static inline float3 pt_baked_lighting_sum(PreviewHit hit,
                                    PathTracerTextureAtlas materialTextureAtlas,
                                    constant PathTracerTextureRegion* materialTextureRegions,
                                    uint materialTextureRegionCount,
                                    sampler materialSampler) {
    int layerCount = int(hit.triangle.lightmapUV2AndCount.z);
    if (layerCount <= 0) {
        return float3(1.0);
    }
    float3 sum = float3(0.0);
    for (int layer = 0; layer < layerCount && layer < 4; ++layer) {
        float slot = hit.triangle.lightmapSlots[layer];
        if (!preview_valid_texture_slot(slot, materialTextureRegionCount)) {
            continue;
        }
        float weight = max(hit.triangle.lightLayerWeights[layer], 0.0);
        sum += weight * max(preview_sample_texture(
            materialTextureAtlas,
            materialTextureRegions,
            materialTextureRegionCount,
            materialSampler,
            slot,
            hit.lightmapUV,
            float3(1.0)
        ), float3(0.0));
    }
    return sum;
}

static inline float3 preview_explicit_emission(PathTracerTriangle triangle) {
    return max(triangle.emissionColorAndStrength.rgb, float3(0.0)) * max(triangle.emissionColorAndStrength.w, 0.0);
}

static inline float3 preview_emission(PreviewHit hit,
                               PathTracerTextureAtlas materialTextureAtlas,
                               constant PathTracerTextureRegion* materialTextureRegions,
                               uint materialTextureRegionCount,
                               sampler materialSampler) {
    float3 emission = preview_explicit_emission(hit.triangle);
    if (preview_valid_texture_slot(hit.triangle.textureSlots3.x, materialTextureRegionCount)) {
        emission *= max(preview_sample_texture(
            materialTextureAtlas,
            materialTextureRegions,
            materialTextureRegionCount,
            materialSampler,
            hit.triangle.textureSlots3.x,
            hit.uv,
            float3(1.0)
        ), float3(0.0));
    }
    return emission;
}

// RGBA atlas sample for layered compositing (the RGB helper above discards alpha, which portal
// backdrop foreground layers need). Out-of-range or unresolved slots return `fallback`.
static inline float4 preview_sample_texture_rgba(PathTracerTextureAtlas materialTextureAtlas,
                                          constant PathTracerTextureRegion* materialTextureRegions,
                                          uint materialTextureRegionCount,
                                          sampler materialSampler,
                                          float slot,
                                          float2 uv,
                                          float4 fallback) {
    int textureIndex = int(round(slot));
    if (textureIndex < 0 || textureIndex >= int(materialTextureRegionCount)) {
        return fallback;
    }

    PathTracerTextureRegion region = materialTextureRegions[textureIndex];
    if (region.originAndScale.z <= 0.0 || region.originAndScale.w <= 0.0) {
        return fallback;
    }

    float2 atlasUV = region.originAndScale.xy + fract(uv) * region.originAndScale.zw;
    return pt_atlas_sample(materialTextureAtlas, materialSampler, region, atlasUV);
}

// True for a portal-backdrop triangle (packed with lightingFlag == -1; see the lane-reuse contract
// in MetalPathTracerPass).
static inline bool preview_is_portal_backdrop(PathTracerTriangle triangle) {
    return triangle.normalAndLighting.w < -0.5;
}

// One portal backdrop layer over `color`: projected UV → layer uvTransform + scroll * phase →
// atlas sample → alpha-composite (alpha scaled by layer opacity). `scrollOpacity.w` gates absent
// textures. Mirrors the raster `sample_portal_backdrop_layer` compositing exactly.
static inline float3 preview_portal_backdrop_layer(float3 color,
                                            float2 baseUV,
                                            float phase,
                                            float4 transform,
                                            float4 scrollOpacity,
                                            float slot,
                                            PathTracerTextureAtlas materialTextureAtlas,
                                            constant PathTracerTextureRegion* materialTextureRegions,
                                            uint materialTextureRegionCount,
                                            sampler materialSampler) {
    if (scrollOpacity.w <= 0.5 || scrollOpacity.z <= 0.0) {
        return color;
    }
    float2 uv = fract(baseUV * transform.zw + transform.xy + scrollOpacity.xy * phase);
    float4 sample = preview_sample_texture_rgba(
        materialTextureAtlas, materialTextureRegions, materialTextureRegionCount,
        materialSampler, slot, uv, float4(0.0));
    return mix(color, sample.rgb, saturate(sample.a * scrollOpacity.z));
}

// Portal-backdrop radiance at a path vertex: projects the incoming ray direction with the
// material's backdrop projection (shared ShaderCommon.h math — identical to the raster pass) and
// composites the two animated layers over the linear fallback colour. The animation phase was
// resolved on the CPU at packing (manual clock phase, or 0 for the renderer clock), so the result
// is constant during an accumulation — progressive history never resets or smears from scroll.
// Lane-reuse layout is documented at the packers in MetalPathTracerPass.
static inline float3 preview_portal_backdrop_radiance(PathTracerTriangle triangle,
                                               float3 rayDirection,
                                               PathTracerTextureAtlas materialTextureAtlas,
                                               constant PathTracerTextureRegion* materialTextureRegions,
                                               uint materialTextureRegionCount,
                                               sampler materialSampler) {
    float4 projection = triangle.attenuationAndSubsurface;
    float2 baseUV = projection.x > 0.5
        ? portal_backdrop_flattened_uv(rayDirection, projection.y, projection.z, projection.w)
        : portal_backdrop_equirect_uv(rayDirection);
    float phase = triangle.subsurfaceColorAndRadius.x;

    float3 color = max(triangle.baseColorAndRoughness.rgb, float3(0.0));
    color = preview_portal_backdrop_layer(color, baseUV, phase,
                                          triangle.clearcoat, triangle.anisotropy,
                                          triangle.textureSlots.x,
                                          materialTextureAtlas, materialTextureRegions,
                                          materialTextureRegionCount, materialSampler);
    color = preview_portal_backdrop_layer(color, baseUV, phase,
                                          triangle.sheen, triangle.transmission,
                                          triangle.textureSlots.y,
                                          materialTextureAtlas, materialTextureRegions,
                                          materialTextureRegionCount, materialSampler);
    return max(color, float3(0.0));
}

// An unlit (or emissive) surface carries its colour straight to the film — it never enters the BSDF
// path — so baked lighting must be composed here as well as in `preview_material_sample`. This is the
// path baked content actually takes: the bake *is* the lighting, so the surface is authored unlit.
// `.albedoModulation` and `.emissive` coincide here (an unlit surface's outgoing radiance is
// `albedo × Σ(weights × layers)` either way); they diverge only for surfaces the tracer also lights.
static inline float3 preview_unlit_surface_radiance(PreviewHit hit,
                                             float3 rayDirection,
                                             PathTracerTextureAtlas materialTextureAtlas,
                                             constant PathTracerTextureRegion* materialTextureRegions,
                                             uint materialTextureRegionCount,
                                             sampler materialSampler,
                                             int bakedLightingMode) {
    if (preview_is_portal_backdrop(hit.triangle)) {
        return preview_portal_backdrop_radiance(hit.triangle, rayDirection,
                                                materialTextureAtlas, materialTextureRegions,
                                                materialTextureRegionCount, materialSampler);
    }
    float3 baseColor = preview_base_color(
        hit, materialTextureAtlas, materialTextureRegions, materialTextureRegionCount, materialSampler);
    if (bakedLightingMode != PT_BAKED_LIGHTING_IGNORED && hit.triangle.lightmapUV2AndCount.z > 0.0) {
        baseColor *= pt_baked_lighting_sum(
            hit, materialTextureAtlas, materialTextureRegions, materialTextureRegionCount, materialSampler);
    }
    return baseColor
        + preview_emission(hit, materialTextureAtlas, materialTextureRegions, materialTextureRegionCount, materialSampler);
}

static inline PreviewTangentFrame preview_tangent_frame(PreviewHit hit, float3 surfaceNormal) {
    PreviewTangentFrame frame;
    frame.tangent = float3(1.0, 0.0, 0.0);
    frame.bitangent = float3(0.0, 1.0, 0.0);
    frame.valid = false;
    float3 geometricNormal = normalize(hit.triangle.normalAndLighting.xyz);

    // The mesh's authored tangent, made orthogonal to the shading
    // normal. On a back-face hit `surfaceNormal` is flipped, so the cross product flips the bitangent
    // as the derived frame below does.
    float3 authored = hit.tangent.xyz - surfaceNormal * dot(surfaceNormal, hit.tangent.xyz);
    if (dot(hit.tangent.xyz, hit.tangent.xyz) > 0.0
        && dot(authored, authored) > dot(hit.tangent.xyz, hit.tangent.xyz) * 1e-4) {
        frame.tangent = normalize(authored);
        frame.bitangent = cross(surfaceNormal, frame.tangent) * (hit.tangent.w < 0.0 ? -1.0 : 1.0);
        frame.valid = true;
        return frame;
    }

    float3 edge1 = hit.triangle.v1.xyz - hit.triangle.v0.xyz;
    float3 edge2 = hit.triangle.v2.xyz - hit.triangle.v0.xyz;
    float2 uv0 = hit.triangle.uv0uv1.xy;
    float2 uv1 = hit.triangle.uv0uv1.zw;
    float2 uv2 = hit.triangle.uv2AndTexture.xy;
    float2 deltaUV1 = uv1 - uv0;
    float2 deltaUV2 = uv2 - uv0;
    float determinant = deltaUV1.x * deltaUV2.y - deltaUV1.y * deltaUV2.x;
    if (fabs(determinant) <= 0.000001) {
        return frame;
    }

    float inverseDeterminant = 1.0 / determinant;
    float3 tangentCandidate = (edge1 * deltaUV2.y - edge2 * deltaUV1.y) * inverseDeterminant;
    float3 bitangentCandidate = (edge2 * deltaUV1.x - edge1 * deltaUV2.x) * inverseDeterminant;
    float3 tangent = tangentCandidate - surfaceNormal * dot(surfaceNormal, tangentCandidate);
    if (length(tangent) <= 0.000001 || length(bitangentCandidate) <= 0.000001) {
        return frame;
    }

    tangent = normalize(tangent);
    float handedness = dot(cross(surfaceNormal, tangent), bitangentCandidate) < 0.0 ? -1.0 : 1.0;
    float3 bitangent = normalize(cross(surfaceNormal, tangent)) * handedness;
    if (dot(geometricNormal, surfaceNormal) < 0.0) {
        bitangent = -bitangent;
    }

    frame.tangent = tangent;
    frame.bitangent = bitangent;
    frame.valid = true;
    return frame;
}

static inline float3 preview_mapped_tangent_normal(float3 tangentNormal,
                                            float3 surfaceNormal,
                                            PreviewTangentFrame frame) {
    if (!frame.valid || length(tangentNormal) <= 0.000001) {
        return surfaceNormal;
    }

    tangentNormal = normalize(tangentNormal);
    float3 mappedNormal = frame.tangent * tangentNormal.x
        + frame.bitangent * tangentNormal.y
        + surfaceNormal * tangentNormal.z;
    return length(mappedNormal) > 0.000001 ? normalize(mappedNormal) : surfaceNormal;
}

static inline float preview_distribution_ggx_anisotropic(float3 N,
                                                  float3 H,
                                                  float3 T,
                                                  float3 B,
                                                  float roughness,
                                                  float anisotropy) {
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

static inline void preview_rotated_anisotropy_frame(PreviewHit hit,
                                             float3 normal,
                                             float rotation,
                                             thread float3& tangent,
                                             thread float3& bitangent) {
    PreviewTangentFrame frame = preview_tangent_frame(hit, normal);
    float3 T = frame.valid ? frame.tangent : preview_perpendicular(normal);
    float3 B = frame.valid ? frame.bitangent : normalize(cross(normal, T));
    float s = sin(rotation);
    float c = cos(rotation);
    tangent = normalize(T * c + B * s);
    bitangent = normalize(-T * s + B * c);
}

static inline float3 preview_sheen_brdf(float sheenAmount,
                                 float3 sheenTint,
                                 float sheenRoughness,
                                 float HdotV,
                                 float metallic) {
    float exponent = mix(5.0, 2.0, saturate(sheenRoughness));
    float glancing = pow(saturate(1.0 - HdotV), exponent);
    return max(sheenTint, float3(0.0)) * saturate(sheenAmount) * glancing * (1.0 - metallic);
}

static inline float preview_sample_height(PathTracerTextureAtlas materialTextureAtlas,
                                   constant PathTracerTextureRegion* materialTextureRegions,
                                   uint materialTextureRegionCount,
                                   sampler materialSampler,
                                   float slot,
                                   float2 uv) {
    return saturate(preview_sample_texture(
        materialTextureAtlas,
        materialTextureRegions,
        materialTextureRegionCount,
        materialSampler,
        slot,
        uv,
        float3(0.5)
    ).r);
}

static inline float3 preview_shading_normal(PreviewHit hit,
                                     PathTracerTextureAtlas materialTextureAtlas,
                                     constant PathTracerTextureRegion* materialTextureRegions,
                                     uint materialTextureRegionCount,
                                     sampler materialSampler) {
    float3 surfaceNormal = normalize(hit.normal);
    PreviewTangentFrame frame = preview_tangent_frame(hit, surfaceNormal);

    if (preview_valid_texture_slot(hit.triangle.textureSlots2.z, materialTextureRegionCount)) {
        float3 tangentNormal = preview_sample_texture(
            materialTextureAtlas,
            materialTextureRegions,
            materialTextureRegionCount,
            materialSampler,
            hit.triangle.textureSlots2.z,
            hit.uv,
            float3(0.5, 0.5, 1.0)
        ) * 2.0 - 1.0;
        // A two-channel normal source (region flag z = 2) carries X and Y only: rebuild Z.
        if (materialTextureRegions[int(round(hit.triangle.textureSlots2.z))].texelSizeAndFlags.z > 1.5) {
            tangentNormal.z = sqrt(saturate(1.0 - dot(tangentNormal.xy, tangentNormal.xy)));
        }
        return preview_mapped_tangent_normal(tangentNormal, surfaceNormal, frame);
    }

    float displacementScale = clamp(hit.triangle.textureFactors.w, 0.0, 0.25);
    if (!preview_valid_texture_slot(hit.triangle.textureSlots2.w, materialTextureRegionCount) || displacementScale <= 0.0) {
        return surfaceNormal;
    }

    int textureIndex = int(round(hit.triangle.textureSlots2.w));
    PathTracerTextureRegion displacementRegion = materialTextureRegions[textureIndex];
    float2 texel = displacementRegion.texelSizeAndFlags.xy;
    if (texel.x <= 0.0 || texel.y <= 0.0) {
        return surfaceNormal;
    }

    float hL = preview_sample_height(materialTextureAtlas, materialTextureRegions, materialTextureRegionCount, materialSampler, hit.triangle.textureSlots2.w, hit.uv - float2(texel.x, 0.0));
    float hR = preview_sample_height(materialTextureAtlas, materialTextureRegions, materialTextureRegionCount, materialSampler, hit.triangle.textureSlots2.w, hit.uv + float2(texel.x, 0.0));
    float hD = preview_sample_height(materialTextureAtlas, materialTextureRegions, materialTextureRegionCount, materialSampler, hit.triangle.textureSlots2.w, hit.uv - float2(0.0, texel.y));
    float hU = preview_sample_height(materialTextureAtlas, materialTextureRegions, materialTextureRegionCount, materialSampler, hit.triangle.textureSlots2.w, hit.uv + float2(0.0, texel.y));
    float bumpStrength = min(displacementScale * 25.0, 2.5);
    float3 tangentNormal = float3((hL - hR) * bumpStrength,
                                  (hD - hU) * bumpStrength,
                                  1.0);
    return preview_mapped_tangent_normal(tangentNormal, surfaceNormal, frame);
}

// `bakedLightingMode` is one of the `PT_BAKED_LIGHTING_*` constants; the host chooses it explicitly so a
// bake that already contains a bounce is not silently re-lit (which reads as an exposure bug).
static inline PreviewMaterialSample preview_material_sample(PreviewHit hit,
                                                     PathTracerTextureAtlas materialTextureAtlas,
                                                     constant PathTracerTextureRegion* materialTextureRegions,
                                                     uint materialTextureRegionCount,
                                                     sampler materialSampler,
                                                     int bakedLightingMode) {
    PreviewMaterialSample material;
    material.baseColor = preview_base_color(
        hit,
        materialTextureAtlas,
        materialTextureRegions,
        materialTextureRegionCount,
        materialSampler
    );
    material.roughness = clamp(hit.triangle.baseColorAndRoughness.w, 0.04, 1.0);
    material.metallic = saturate(hit.triangle.material.x);
    material.specularStrength = max(hit.triangle.material.y, 0.0);
    material.clearcoat = saturate(hit.triangle.clearcoat.x);
    material.clearcoatRoughness = clamp(hit.triangle.clearcoat.y, 0.04, 1.0);
    material.sheen = saturate(hit.triangle.sheen.w);
    material.sheenTint = max(hit.triangle.sheen.rgb, float3(0.0));
    material.sheenRoughness = clamp(hit.triangle.anisotropy.z, 0.04, 1.0);
    material.anisotropy = saturate(hit.triangle.anisotropy.x);
    material.anisotropyRotation = hit.triangle.anisotropy.y;
    material.ambientOcclusion = 1.0;
    material.emission = preview_emission(
        hit,
        materialTextureAtlas,
        materialTextureRegions,
        materialTextureRegionCount,
        materialSampler
    );
    material.normal = preview_shading_normal(
        hit,
        materialTextureAtlas,
        materialTextureRegions,
        materialTextureRegionCount,
        materialSampler
    );

    float roughnessFactor = max(hit.triangle.textureFactors.x, 0.0);
    float metallicFactor = max(hit.triangle.textureFactors.y, 0.0);
    float aoStrength = saturate(hit.triangle.textureFactors.z);

    if (preview_valid_texture_slot(hit.triangle.textureSlots2.x, materialTextureRegionCount)) {
        float3 orm = saturate(preview_sample_texture(
            materialTextureAtlas,
            materialTextureRegions,
            materialTextureRegionCount,
            materialSampler,
            hit.triangle.textureSlots2.x,
            hit.uv,
            float3(1.0, material.roughness, material.metallic)
        ));
        material.ambientOcclusion = mix(1.0, orm.r, aoStrength);
        material.roughness = clamp(orm.g * roughnessFactor, 0.04, 1.0);
        material.metallic = saturate(orm.b * metallicFactor);
    }
    if (preview_valid_texture_slot(hit.triangle.textureSlots.y, materialTextureRegionCount)) {
        float roughness = preview_sample_texture(
            materialTextureAtlas,
            materialTextureRegions,
            materialTextureRegionCount,
            materialSampler,
            hit.triangle.textureSlots.y,
            hit.uv,
            float3(material.roughness)
        ).r;
        material.roughness = clamp(roughness * roughnessFactor, 0.04, 1.0);
    }
    if (preview_valid_texture_slot(hit.triangle.textureSlots.z, materialTextureRegionCount)) {
        float metallic = preview_sample_texture(
            materialTextureAtlas,
            materialTextureRegions,
            materialTextureRegionCount,
            materialSampler,
            hit.triangle.textureSlots.z,
            hit.uv,
            float3(material.metallic)
        ).r;
        material.metallic = saturate(metallic * metallicFactor);
    }
    if (preview_valid_texture_slot(hit.triangle.textureSlots.w, materialTextureRegionCount)) {
        float ao = saturate(preview_sample_texture(
            materialTextureAtlas,
            materialTextureRegions,
            materialTextureRegionCount,
            materialSampler,
            hit.triangle.textureSlots.w,
            hit.uv,
            float3(1.0)
        ).r);
        material.ambientOcclusion = mix(1.0, ao, aoStrength);
    }
    if (preview_valid_texture_slot(hit.triangle.textureSlots2.y, materialTextureRegionCount)) {
        float specular = max(preview_sample_texture(
            materialTextureAtlas,
            materialTextureRegions,
            materialTextureRegionCount,
            materialSampler,
            hit.triangle.textureSlots2.y,
            hit.uv,
            float3(1.0)
        ).r, 0.0);
        material.specularStrength *= specular;
    }

    // Baked lighting, resolved last so it composes over the fully textured base color exactly the way the
    // raster forward shader does. `.ignored` leaves the tracer owning all lighting (the historical
    // behavior); `.albedoModulation` reproduces the raster look; `.emissive` treats the bake as irradiance
    // the tracer must not recompute and emits `albedo × Σ(weights × layers)` instead of modulating.
    if (bakedLightingMode != PT_BAKED_LIGHTING_IGNORED && hit.triangle.lightmapUV2AndCount.z > 0.0) {
        float3 baked = pt_baked_lighting_sum(
            hit,
            materialTextureAtlas,
            materialTextureRegions,
            materialTextureRegionCount,
            materialSampler
        );
        if (bakedLightingMode == PT_BAKED_LIGHTING_EMISSIVE) {
            material.emission += material.baseColor * baked;
        } else {
            material.baseColor *= baked;
        }
    }
    return material;
}
