#include <metal_stdlib>
using namespace metal;

// Temporal anti-aliasing resolve.
//
// Fullscreen pass over the post-transparency scene color: reprojects the previous frame's
// resolved history through the raster velocity target (screen-space pixel delta
// current→previous, jitter-free — see Velocity.metal), rectifies it against the current frame's
// 3x3 neighborhood with a **YCoCg min-max AABB clamp** (the documented clamp choice: cheaper than
// variance clipping, and in the display-referred [0,1] space this pipeline resolves in, the
// min-max box is tight enough that ghosting is rejected without the extra moments), and blends
// `feedback` of the clamped history with the current sample.
//
// Motion is dilated to the closest-depth pixel in the 3x3 neighborhood (standard "velocity
// dilation") so silhouettes reproject with the foreground's motion — together with the AABB
// clamp this is the disocclusion rejection: history revealed from behind a mover falls outside
// the disoccluded region's color bounds and is clamped away.
//
// Space (HDR ordering): with `params.z >= 0.5` the resolve runs on **scene-referred linear
// HDR** — the forward writers defer exposure/tone mapping to the post composite while TAA is
// active — so accumulation and the YCoCg clamp happen on HDR radiance and the tone map runs once,
// afterwards. Firefly control in HDR: the current/history blend is luminance-weighted (Karis
// anti-flicker average, weight `1 / (1 + luma)`), so one hot sample cannot dominate the running
// mean; the neighborhood AABB clamp bounds the history side as before. With `params.z == 0`
// (display-referred [0,1] inputs — the original behavior) the plain `mix` is kept byte-identical.
//
// History invalidation is driven from the Swift side (`historyValid` uniform): first frame,
// resize, scene swap, camera teleport, AA-mode toggle → the pass outputs the current frame
// unblended and restarts accumulation.

struct TAAVertexOut {
    float4 position [[position]];
    float2 uv;
};

// Uniform layout mirrors the Swift `GPUTemporalAAUniforms`.
struct TAAUniforms {
    // x = history feedback (0.5...0.98), y = history valid (0/1),
    // z = HDR resolve (scene-referred inputs, luminance-weighted blend), w = pass the current frame's
    // alpha through (it carries the forward pass's indirect share for the post AO) instead of writing 1.
    float4 params;
};

vertex TAAVertexOut v_taa_fullscreen(uint vertexID [[vertex_id]]) {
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
    TAAVertexOut out;
    out.position = float4(positions[vertexID], 0.0, 1.0);
    out.uv = uvs[vertexID];
    return out;
}

static float3 taa_rgb_to_ycocg(float3 c) {
    return float3( 0.25 * c.r + 0.5 * c.g + 0.25 * c.b,
                   0.5  * c.r             - 0.5  * c.b,
                  -0.25 * c.r + 0.5 * c.g - 0.25 * c.b);
}

static float3 taa_ycocg_to_rgb(float3 c) {
    return float3(c.x + c.y - c.z,
                  c.x       + c.z,
                  c.x - c.y - c.z);
}

fragment float4 f_taa_resolve(TAAVertexOut in [[stage_in]],
                              texture2d<float> currentColor [[texture(0)]],
                              texture2d<float> historyColor [[texture(1)]],
                              texture2d<float> motionTexture [[texture(2)]],
                              depth2d<float> motionDepth [[texture(3)]],
                              constant TAAUniforms& taa [[buffer(0)]]) {
    constexpr sampler pointSampler(coord::normalized, address::clamp_to_edge, filter::nearest);
    constexpr sampler linearSampler(coord::normalized, address::clamp_to_edge, filter::linear);

    float2 dims = float2(currentColor.get_width(), currentColor.get_height());
    float2 texel = 1.0 / dims;
    float2 uv = in.uv;

    float4 currentSample = currentColor.sample(pointSampler, uv);
    float3 current = currentSample.rgb;
    // The indirect share belongs to this frame's surface at this pixel; it is not accumulated.
    float alpha = taa.params.w > 0.5 ? currentSample.a : 1.0;
    if (taa.params.y < 0.5) {
        return float4(current, alpha);
    }

    // One 3x3 sweep gathers both rectification bounds (YCoCg min/max of the current
    // neighborhood) and the closest-depth offset for velocity dilation.
    float3 minColor = taa_rgb_to_ycocg(current);
    float3 maxColor = minColor;
    float closestDepth = motionDepth.sample(pointSampler, uv);
    float2 closestOffset = float2(0.0);
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) { continue; }
            float2 offset = float2(dx, dy) * texel;
            float3 neighbor = taa_rgb_to_ycocg(currentColor.sample(pointSampler, uv + offset).rgb);
            minColor = min(minColor, neighbor);
            maxColor = max(maxColor, neighbor);
            float depth = motionDepth.sample(pointSampler, uv + offset);
            if (depth < closestDepth) {
                closestDepth = depth;
                closestOffset = offset;
            }
        }
    }

    // Motion in pixels (current→previous); dilated to the closest-depth neighbor.
    float2 motion = motionTexture.sample(pointSampler, uv + closestOffset).xy;
    float2 historyUV = uv + motion * texel;
    if (any(historyUV < float2(0.0)) || any(historyUV > float2(1.0))) {
        // Reprojected off-screen (includes the camera-cut case): no usable history.
        return float4(current, alpha);
    }

    float3 history = historyColor.sample(linearSampler, historyUV).rgb;
    // YCoCg min-max AABB clamp: history outside the current neighborhood's color bounds is
    // stale (disocclusion, lighting change) and is pulled to the nearest valid value.
    float3 historyYCoCg = clamp(taa_rgb_to_ycocg(history), minColor, maxColor);
    history = taa_ycocg_to_rgb(historyYCoCg);

    float feedback = clamp(taa.params.x, 0.0, 0.98);
    float3 resolved;
    if (taa.params.z >= 0.5) {
        // HDR resolve: Karis anti-flicker weighted average — each side of the blend is
        // weighted by 1/(1+luma), so an HDR firefly in the current sample (or one that survived
        // the clamp in history) is averaged with proportionally less energy instead of flashing.
        float currentWeight = (1.0 - feedback) / (1.0 + dot(current, float3(0.2126, 0.7152, 0.0722)));
        float historyWeight = feedback / (1.0 + dot(history, float3(0.2126, 0.7152, 0.0722)));
        resolved = (current * currentWeight + history * historyWeight)
            / max(currentWeight + historyWeight, 1e-5);
    } else {
        // Display-referred resolve (the original behavior, byte-identical).
        resolved = mix(current, history, feedback);
    }
    return float4(resolved, alpha);
}
