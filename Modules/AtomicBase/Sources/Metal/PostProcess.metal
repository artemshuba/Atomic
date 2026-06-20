#include <metal_stdlib>
using namespace metal;

struct RasterPostOut {
    float4 position [[position]];
    float2 uv;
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

static float3 raster_bloom_extract(float3 color) {
    float3 safeColor = max(color, float3(0.0));
    float luminance = raster_post_luminance(safeColor);
    float weight = smoothstep(0.78, 1.0, luminance) * 0.08;
    return safeColor * weight;
}

fragment float4 f_raster_bloom_composite(RasterPostOut in [[stage_in]],
                                         texture2d<float> sceneColor [[texture(0)]]) {
    constexpr sampler colorSampler(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 texelSize = 1.0 / float2(sceneColor.get_width(), sceneColor.get_height());
    float3 centerColor = max(sceneColor.sample(colorSampler, in.uv).rgb, float3(0.0));

    float3 bloom = raster_bloom_extract(centerColor) * 0.30;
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
        float3 sampleColor = max(sceneColor.sample(colorSampler, in.uv + offsets[i] * texelSize).rgb, float3(0.0));
        bloom += raster_bloom_extract(sampleColor) * weights[i];
    }

    return float4(min(centerColor + bloom, float3(1.0)), 1.0);
}
