#include <metal_stdlib>
using namespace metal;

struct RasterPostOut {
    float4 position [[position]];
    float2 uv;
};

// Post-process controls for the raster path. Mirrors Swift `GPURasterPostUniforms`.
struct RasterPostUniforms {
    float4 tintAndSaturation; // rgb = multiplicative tint, w = saturation
    float4 gradeParams;       // x = grade enabled (0/1), y = contrast, z = lift, w = reserved
    float4 aoParams;          // x = enabled (0/1), y = intensity, z = radius pixels, w = depth bias
    float4 bloomParams;       // x = enabled (0/1), y = threshold, z = intensity, w = radius multiplier
    float4 bloomOptions;      // x = soft knee, yzw = reserved
};

vertex RasterPostOut v_raster_post_fullscreen(uint vertexID [[vertex_id]]) {
    float2 positions[3] = {
        float2(-1.0, -1.0),
        float2( 3.0, -1.0),
        float2(-1.0,  3.0)
    };
    float2 uvs[3] = {
        float2(0.0, 1.0),
        float2(2.0, 1.0),
        float2(0.0, -1.0)
    };

    RasterPostOut out;
    out.position = float4(positions[vertexID], 0.0, 1.0);
    out.uv = uvs[vertexID];
    return out;
}

static float raster_post_luminance(float3 color) {
    return dot(color, float3(0.2126, 0.7152, 0.0722));
}

static float3 raster_bloom_extract(float3 color, constant RasterPostUniforms& post) {
    if (post.bloomParams.x <= 0.5 || post.bloomParams.z <= 0.0) {
        return float3(0.0);
    }
    float3 safeColor = max(color, float3(0.0));
    float luminance = raster_post_luminance(safeColor);
    float threshold = max(post.bloomParams.y, 0.0);
    float softKnee = max(post.bloomOptions.x, 0.001);
    float weight = smoothstep(threshold, threshold + softKnee, luminance) * 0.08 * post.bloomParams.z;
    return safeColor * weight;
}

static float3 composite_weighted_oit(float3 opaqueColor,
                                     float2 uv,
                                     texture2d<float> accumulationTexture,
                                     texture2d<float> revealageTexture) {
    if (accumulationTexture.get_width() <= 1 || revealageTexture.get_width() <= 1) {
        return opaqueColor;
    }

    constexpr sampler oitSampler(coord::normalized, address::clamp_to_edge, filter::nearest);
    float4 accumulation = accumulationTexture.sample(oitSampler, uv);
    float revealage = saturate(revealageTexture.sample(oitSampler, uv).r);
    if (accumulation.a <= 0.00001 || revealage >= 0.9999) {
        return opaqueColor;
    }

    float3 transparentColor = accumulation.rgb / max(accumulation.a, 0.00001);
    return opaqueColor * revealage + transparentColor * (1.0 - revealage);
}

static float raster_ssao_factor(float2 uv,
                                depth2d<float> sceneDepth,
                                constant RasterPostUniforms& post) {
    if (post.aoParams.x <= 0.5 || sceneDepth.get_width() <= 1 || sceneDepth.get_height() <= 1) {
        return 1.0;
    }

    constexpr sampler depthSampler(coord::normalized, address::clamp_to_edge, filter::nearest);
    float centerDepth = sceneDepth.sample(depthSampler, uv);
    if (centerDepth >= 0.9999 || centerDepth <= 0.0) {
        return 1.0;
    }

    float2 texelSize = 1.0 / float2(sceneDepth.get_width(), sceneDepth.get_height());
    float2 minUV = texelSize * 0.5;
    float2 maxUV = float2(1.0) - minUV;
    float radiusPixels = clamp(post.aoParams.z, 1.0, 24.0);
    float bias = max(post.aoParams.w, 0.0);

    float2 offsets[8] = {
        float2( 1.0,  0.0),
        float2(-1.0,  0.0),
        float2( 0.0,  1.0),
        float2( 0.0, -1.0),
        float2( 0.7071,  0.7071),
        float2(-0.7071,  0.7071),
        float2( 0.7071, -0.7071),
        float2(-0.7071, -0.7071)
    };

    float occlusion = 0.0;
    for (uint i = 0; i < 8; ++i) {
        float2 sampleUV = clamp(uv + offsets[i] * radiusPixels * texelSize, minUV, maxUV);
        float sampleDepth = sceneDepth.sample(depthSampler, sampleUV);
        float delta = centerDepth - sampleDepth;
        float nearRange = 1.0 - smoothstep(0.02, 0.12, abs(delta));
        occlusion += smoothstep(bias, bias + 0.015, delta) * nearRange;
    }

    float averageOcclusion = occlusion * 0.125;
    return saturate(1.0 - averageOcclusion * clamp(post.aoParams.y, 0.0, 2.0));
}

// Final-image color grade applied after the bloom composite and tone mapping. Order: tint multiply,
// contrast about mid-gray (0.5), saturation, then lift; result clamped to [0,1]. Identity params
// (tint 1, contrast 1, saturation 1, lift 0) leave the input unchanged.
static float3 apply_color_grade(float3 color, constant RasterPostUniforms& post) {
    float3 graded = color * post.tintAndSaturation.rgb;
    float contrast = post.gradeParams.y;
    graded = (graded - float3(0.5)) * contrast + float3(0.5);
    float luma = raster_post_luminance(graded);
    graded = mix(float3(luma), graded, post.tintAndSaturation.w);
    graded += float3(post.gradeParams.z);
    return saturate(graded);
}

fragment float4 f_raster_bloom_composite(RasterPostOut in [[stage_in]],
                                         texture2d<float> sceneColor [[texture(0)]],
                                         texture2d<float> oitAccumulation [[texture(1)]],
                                         texture2d<float> oitRevealage [[texture(2)]],
                                         depth2d<float> sceneDepth [[texture(3)]],
                                         texture2d<float> bloomTexture [[texture(4)]],
                                         constant RasterPostUniforms& post [[buffer(0)]]) {
    constexpr sampler colorSampler(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 texelSize = 1.0 / float2(sceneColor.get_width(), sceneColor.get_height());
    float3 centerColor = max(sceneColor.sample(colorSampler, in.uv).rgb, float3(0.0));
    centerColor = max(composite_weighted_oit(centerColor, in.uv, oitAccumulation, oitRevealage), float3(0.0));
    float ao = raster_ssao_factor(in.uv, sceneDepth, post);

    float3 bloom;
    if (post.bloomOptions.y > 0.5) {
        // Mip-chain bloom: the precomputed, already-blurred glow is sampled (bilinear upscale) and scaled
        // by intensity. No inline kernel, so there is no ring/stripe undersampling.
        bloom = max(bloomTexture.sample(colorSampler, in.uv).rgb, float3(0.0)) * max(post.bloomParams.z, 0.0);
    } else {
        // Fixed-kernel bloom (historical): a single-pass 8-tap gather scaled by radius.
        bloom = raster_bloom_extract(centerColor, post) * 0.30;
        float2 offsets[8] = {
            float2( 2.0,  0.0),
            float2(-2.0,  0.0),
            float2( 0.0,  2.0),
            float2( 0.0, -2.0),
            float2( 4.0,  4.0),
            float2(-4.0,  4.0),
            float2( 4.0, -4.0),
            float2(-4.0, -4.0)
        };
        float weights[8] = {
            0.11,
            0.11,
            0.11,
            0.11,
            0.055,
            0.055,
            0.055,
            0.055
        };

        for (uint i = 0; i < 8; ++i) {
            float2 sampleUV = in.uv + offsets[i] * texelSize * post.bloomParams.w;
            float3 sampleColor = max(sceneColor.sample(colorSampler, sampleUV).rgb, float3(0.0));
            sampleColor = max(composite_weighted_oit(sampleColor, sampleUV, oitAccumulation, oitRevealage), float3(0.0));
            bloom += raster_bloom_extract(sampleColor, post) * weights[i];
        }
    }

    float3 composited = min(centerColor * ao + bloom, float3(1.0));
    if (post.gradeParams.x > 0.5) {
        composited = apply_color_grade(composited, post);
    }
    return float4(composited, 1.0);
}

// --- Mip-chain bloom (dual-filter): prefilter → 13-tap downsample chain → 3x3-tent upsample-accumulate ---

constexpr sampler bloom_sampler(coord::normalized, address::clamp_to_edge, filter::linear);

// Soft-knee bright-pass extraction (no intensity; the composite applies intensity).
static float3 bloom_threshold(float3 color, constant RasterPostUniforms& post) {
    float3 c = max(color, float3(0.0));
    float lum = raster_post_luminance(c);
    float threshold = max(post.bloomParams.y, 0.0);
    float knee = max(post.bloomOptions.x, 0.001);
    return c * smoothstep(threshold, threshold + knee, lum);
}

// One prefilter tap: OIT-composite the scene color, then bright-pass extract.
static float3 bloom_prefilter_tap(texture2d<float> sceneColor,
                                  texture2d<float> oitAccumulation,
                                  texture2d<float> oitRevealage,
                                  float2 uv, constant RasterPostUniforms& post) {
    float3 c = max(sceneColor.sample(bloom_sampler, uv).rgb, float3(0.0));
    c = max(composite_weighted_oit(c, uv, oitAccumulation, oitRevealage), float3(0.0));
    return bloom_threshold(c, post);
}

// 13-tap downsample weights (Jimenez / Call of Duty); the four 2x2 groups sum to weight 1.
static float3 bloom_downsample_weighted(float3 j, float3 k, float3 l, float3 m,
                                        float3 a, float3 b, float3 c, float3 d, float3 e,
                                        float3 f, float3 g, float3 h, float3 i) {
    float3 r = (j + k + l + m) * (0.25 * 0.5);
    r += (a + b + d + e) * (0.25 * 0.125);
    r += (b + c + e + f) * (0.25 * 0.125);
    r += (d + e + g + h) * (0.25 * 0.125);
    r += (e + f + h + i) * (0.25 * 0.125);
    return r;
}

// Prefilter + downsample full-res scene color into half-res mip 0.
fragment float4 f_bloom_prefilter(RasterPostOut in [[stage_in]],
                                  texture2d<float> sceneColor [[texture(0)]],
                                  texture2d<float> oitAccumulation [[texture(1)]],
                                  texture2d<float> oitRevealage [[texture(2)]],
                                  constant RasterPostUniforms& post [[buffer(0)]]) {
    float2 t = 1.0 / float2(sceneColor.get_width(), sceneColor.get_height());
    float2 uv = in.uv;
#define P(ox, oy) bloom_prefilter_tap(sceneColor, oitAccumulation, oitRevealage, uv + t * float2(ox, oy), post)
    float3 r = bloom_downsample_weighted(
        P(-1, 1), P(1, 1), P(-1, -1), P(1, -1),
        P(-2, 2), P(0, 2), P(2, 2), P(-2, 0), P(0, 0), P(2, 0), P(-2, -2), P(0, -2), P(2, -2));
#undef P
    return float4(r, 1.0);
}

// Plain 13-tap downsample of `input` into the next (smaller) mip.
fragment float4 f_bloom_downsample(RasterPostOut in [[stage_in]],
                                   texture2d<float> input [[texture(0)]],
                                   constant RasterPostUniforms& post [[buffer(0)]]) {
    float2 t = 1.0 / float2(input.get_width(), input.get_height());
    float2 uv = in.uv;
#define S(ox, oy) input.sample(bloom_sampler, uv + t * float2(ox, oy)).rgb
    float3 r = bloom_downsample_weighted(
        S(-1, 1), S(1, 1), S(-1, -1), S(1, -1),
        S(-2, 2), S(0, 2), S(2, 2), S(-2, 0), S(0, 0), S(2, 0), S(-2, -2), S(0, -2), S(2, -2));
#undef S
    return float4(r, 1.0);
}

// 3x3 tent upsample of the smaller `input` mip; the pipeline blends this additively onto the larger mip.
// The glow width comes from the mip-pyramid depth, so the tent must stay within neighbouring texels — a
// large per-texel offset would create a box-shaped ring. `radius` (bloomParams.w) only gently scales it.
fragment float4 f_bloom_upsample(RasterPostOut in [[stage_in]],
                                 texture2d<float> input [[texture(0)]],
                                 constant RasterPostUniforms& post [[buffer(0)]]) {
    float scale = clamp(0.85 + max(post.bloomParams.w, 0.25) * 0.1, 0.85, 1.6);
    float2 t = (1.0 / float2(input.get_width(), input.get_height())) * scale;
    float2 uv = in.uv;
#define S(ox, oy) input.sample(bloom_sampler, uv + t * float2(ox, oy)).rgb
    float3 r = S(-1, 1) * 1.0 + S(0, 1) * 2.0 + S(1, 1) * 1.0
             + S(-1, 0) * 2.0 + S(0, 0) * 4.0 + S(1, 0) * 2.0
             + S(-1, -1) * 1.0 + S(0, -1) * 2.0 + S(1, -1) * 1.0;
#undef S
    return float4(r * (1.0 / 16.0), 1.0);
}

// --- Reduced-resolution upsample-composite ---
// Composites a reduced-resolution **premultiplied** HDR source (e.g. a raymarched transparent shell drawn
// at scale x native) back to full resolution. The pipeline blends the result source-over onto the target
// (premultiplied: srcRGB = one, dstRGB = oneMinusSourceAlpha). `mode`: 0 = bilinear; 1 = depth-aware
// bilateral — weights the reduced taps by how well their depth matches the full-res depth at this pixel,
// so the shell's edge against opaque geometry stays crisp instead of bleeding.
struct ReducedResolutionCompositeUniforms {
    float4 params; // x = mode (0 bilinear / 1 depth-aware), y = depthSigma, zw = reserved
};

fragment float4 f_reduced_resolution_composite(
    RasterPostOut in [[stage_in]],
    texture2d<float> source [[texture(0)]],
    texture2d<float> sourceDepth [[texture(1)]],
    texture2d<float> fullDepth [[texture(2)]],
    constant ReducedResolutionCompositeUniforms& u [[buffer(0)]]) {
    constexpr sampler linearSampler(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    if (u.params.x < 0.5) {
        return source.sample(linearSampler, in.uv);
    }
    constexpr sampler pointSampler(mag_filter::nearest, min_filter::nearest, address::clamp_to_edge);
    float2 texel = 1.0 / float2(source.get_width(), source.get_height());
    float centerDepth = fullDepth.sample(pointSampler, in.uv).r;
    float sigma = max(u.params.y, 1e-4);
    float4 accum = float4(0.0);
    float weightSum = 0.0;
    for (int oy = 0; oy <= 1; ++oy) {
        for (int ox = 0; ox <= 1; ++ox) {
            float2 uv = in.uv + texel * (float2(float(ox), float(oy)) - 0.5);
            float sampleDepth = sourceDepth.sample(pointSampler, uv).r;
            float weight = exp(-abs(sampleDepth - centerDepth) / sigma);
            accum += source.sample(linearSampler, uv) * weight;
            weightSum += weight;
        }
    }
    return accum / max(weightSum, 1e-4);
}
