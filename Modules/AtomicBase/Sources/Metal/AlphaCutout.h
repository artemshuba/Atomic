#pragma once
#include <metal_stdlib>
using namespace metal;

// Shared alpha-cutout (opacity threshold) support for the passes that draw geometry *without* the
// full forward material binding: the depth prepass, the directional/spot/point shadow passes and the
// velocity pass. Each of those has a cheap depth-or-attribute-only pipeline that must stay
// fragment-less (or material-free) for ordinary opaque geometry, so cutout casters render through a
// second, narrow pipeline variant instead — see `MetalPipelineFactory`.
//
// The forward pass does NOT use this uniform: it already has the whole `MaterialUniforms` block and
// tests through `atomic_alpha_cutout_rejects` in `AtomicLightingABI.h`. The two paths must agree, so
// both resolve opacity the same way: the mask map's red channel when a dedicated map is bound,
// otherwise the base-colour texture's alpha.
//
// Deliberately narrow: one texture (the opacity source the CPU already picked), one small uniform
// block, and a built-in sampler — nothing a draw will not consume, which is what the engine's Metal
// binding-usage gate requires.

/// Per-draw cutout state for the prepass pipelines. Mirrors the Swift `GPUAlphaCutoutUniforms`.
struct AlphaCutoutUniforms {
    /// x = threshold in (0, 1]; y = source channel (0 = sample `.a`, 1 = sample `.r`); z = sampling
    /// (0 = trilinear, 1 = bilinear level 0, 2 = nearest level 0, as the material's filtering); w reserved.
    float4 params;
    /// xy = UV offset, zw = UV scale — the owning material's UV transform, applied here because the
    /// cutout vertex shaders pass the mesh UV through untransformed.
    float4 uvTransform;
};

/// Sampler for the cutout prepasses. Matches the renderer's default material sampler (linear,
/// mipmapped, repeat) so a masked texel is masked identically in the colour pass and in the depth,
/// shadow and velocity passes; a mismatch would show as shadows detaching from their silhouette.
/// Declared here rather than bound so the prepass pipelines need no sampler argument table.
constexpr sampler alphaCutoutSampler(filter::linear, mip_filter::linear, address::repeat);
/// Level-0 samplers for materials whose filtering has no mipmaps (`.bilinear`, `.nearest`), so the
/// prepasses mask exactly what the colour pass's sampler does.
constexpr sampler alphaCutoutBilinearSampler(filter::linear, mip_filter::none, address::repeat);
constexpr sampler alphaCutoutNearestSampler(filter::nearest, mip_filter::none, address::repeat);

/// True when the cutout rejects this texel. `uv` is the raw mesh UV; the material's UV transform is
/// applied here.
static inline bool alpha_cutout_rejects(constant AlphaCutoutUniforms& cutout,
                                        texture2d<float> opacitySource,
                                        float2 uv) {
    float threshold = cutout.params.x;
    if (threshold <= 0.0) {
        return false;
    }
    float2 transformedUV = uv * cutout.uvTransform.zw + cutout.uvTransform.xy;
    float4 texel = cutout.params.z > 1.5 ? opacitySource.sample(alphaCutoutNearestSampler, transformedUV, level(0))
        : cutout.params.z > 0.5 ? opacitySource.sample(alphaCutoutBilinearSampler, transformedUV, level(0))
        : opacitySource.sample(alphaCutoutSampler, transformedUV);
    float opacity = cutout.params.y > 0.5 ? texel.r : texel.a;
    return opacity < threshold;
}
