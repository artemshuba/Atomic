#include <metal_stdlib>
using namespace metal;

// Screen-space diffuse global illumination for the raster path.
//
// Three fullscreen passes, owned by `MetalScreenSpaceGIPass`:
//
// 1. `f_ssgi_gather` (half resolution): for each pixel, reconstruct the world position from the
//    opaque depth (the velocity pass depth — single-sample, jitter-free) and a world normal from
//    min-side depth differences (the GTAO reconstruction — no G-buffer pass needed), then march
//    `rayCount` cosine-weighted hemisphere rays through the depth buffer (the SSR world-space
//    march). A ray that passes behind a surface within the thickness tolerance is a hit and
//    samples the **TAA-resolved scene-referred HDR scene color** — the lit image of the frame the
//    velocity/depth targets describe — as the bounce radiance. Output: rgb = mean radiance over
//    the *hits* (the units of the forward shader's `diffuseIrradiance` term — see the injection
//    note below), a = hit fraction (confidence).
//
// 2. `f_ssgi_temporal` (half resolution): TAA-style accumulation into a history ping-pong —
//    reproject through the velocity target (full-resolution pixel deltas current→previous),
//    rectify against the current gather's 3x3 min-max box, blend with the Karis luminance-weighted
// feedback (HDR firefly control, same scheme as the TAA resolve). History invalidation
//    shares the TAA triggers (resize, scene swap, camera teleport, mode toggle).
//
// 3. `f_ssgi_upsample` (full resolution): depth-aware bilateral upsample of the accumulated
//    half-resolution result (the reduced-AO upsample pattern) into the full-resolution injection
//    texture the *next* frame's forward pass samples.
//
// Injection semantics (AtomicForwardShading.h): the forward shader's `diffuseIrradiance` is a
// radiance-like quantity (the irradiance cube stores the cosine-convolved E/π, and the constant
// ambient adds linearly to it), so the gather's per-hit *mean radiance* injects unit-consistently:
// `diffuseIrradiance = mix(diffuseIrradiance, ssgi.rgb * intensity, ssgi.a)` — where rays hit
// geometry the constant ambient/IBL is replaced by the measured bounce (that part of the
// hemisphere is occluded from the environment); misses keep ambient/IBL (energy fallback).
//
// The injected bounce lags one frame (the gather runs after the TAA resolve, its output feeds the
// next frame's forward pass) — standard for forward-pipeline SSGI; the temporal accumulation and
// the TAA settle window absorb it. This is a realtime approximation: offscreen occluders and
// hidden emitters contribute nothing (R2's documented contract).

struct SSGIVertexOut {
    float4 position [[position]];
    float2 uv;
};

vertex SSGIVertexOut v_ssgi_fullscreen(uint vertexID [[vertex_id]]) {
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
    SSGIVertexOut out;
    out.position = float4(positions[vertexID], 0.0, 1.0);
    out.uv = uvs[vertexID];
    return out;
}

// Uniform layout mirrors the Swift `GPUSSGIUniforms`.
struct SSGIUniforms {
    float4x4 viewProj;    // unjittered view-projection (matches the velocity-pass depth)
    float4x4 invViewProj; // its inverse
    float4 cameraPos;     // xyz = world camera position
    float4 params0;       // x = radius (m), y = ray count, z = step count, w = thickness (m)
    float4 params1;       // x = temporal jitter frame index, y = feedback, z = history valid (0/1), w = reserved
    float4 depthParams;   // x/y = depth→view-distance terms A/B (viewDist = B / (depth + A)), zw = reserved
};

static float3 ssgi_world_position(float2 uv, float deviceDepth, float4x4 invViewProj) {
    float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    float4 world = invViewProj * float4(ndc, deviceDepth, 1.0);
    return world.xyz / world.w;
}

static float ssgi_interleaved_gradient_noise(float2 pixel) {
    return fract(52.9829189 * fract(dot(pixel, float2(0.06711056, 0.00583715))));
}

static float ssgi_luminance(float3 c) {
    return dot(c, float3(0.2126, 0.7152, 0.0722));
}

// World normal from min-side depth differences (the GTAO reconstruction): for each screen axis,
// take the neighbor whose depth is closer to the center (avoids crossing silhouettes), build the
// two tangent vectors from the reconstructed world positions, and cross them.
static float3 ssgi_reconstruct_normal(float2 uv,
                                      float centerDepth,
                                      float3 centerWorld,
                                      depth2d<float> sceneDepth,
                                      float4x4 invViewProj) {
    constexpr sampler pointSampler(coord::normalized, address::clamp_to_edge, filter::nearest);
    float2 texel = 1.0 / float2(sceneDepth.get_width(), sceneDepth.get_height());

    float depthL = sceneDepth.sample(pointSampler, uv - float2(texel.x, 0.0));
    float depthR = sceneDepth.sample(pointSampler, uv + float2(texel.x, 0.0));
    float depthD = sceneDepth.sample(pointSampler, uv - float2(0.0, texel.y));
    float depthU = sceneDepth.sample(pointSampler, uv + float2(0.0, texel.y));

    bool useRight = abs(depthR - centerDepth) <= abs(depthL - centerDepth);
    bool useUp = abs(depthU - centerDepth) <= abs(depthD - centerDepth);

    float3 horizontal = useRight
        ? ssgi_world_position(uv + float2(texel.x, 0.0), depthR, invViewProj) - centerWorld
        : centerWorld - ssgi_world_position(uv - float2(texel.x, 0.0), depthL, invViewProj);
    float3 vertical = useUp
        ? ssgi_world_position(uv + float2(0.0, texel.y), depthU, invViewProj) - centerWorld
        : centerWorld - ssgi_world_position(uv - float2(0.0, texel.y), depthD, invViewProj);

    // uv.y grows downward while NDC y grows upward, so "up" in uv space is -y in world reconstruction;
    // the sample choices above already account for it through the reconstructed positions.
    float3 n = cross(vertical, horizontal);
    float len = length(n);
    return len > 1e-6 ? n / len : float3(0.0, 1.0, 0.0);
}

fragment float4 f_ssgi_gather(SSGIVertexOut in [[stage_in]],
                              texture2d<float> sceneColor [[texture(0)]],
                              depth2d<float> sceneDepth [[texture(1)]],
                              constant SSGIUniforms& U [[buffer(0)]]) {
    constexpr sampler pointSampler(coord::normalized, address::clamp_to_edge, filter::nearest);
    constexpr sampler linearSampler(coord::normalized, address::clamp_to_edge, filter::linear);

    float depth = sceneDepth.sample(pointSampler, in.uv);
    if (depth >= 1.0 || depth <= 0.0) {
        return float4(0.0); // sky / no geometry: nothing to bounce onto
    }

    float3 P = ssgi_world_position(in.uv, depth, U.invViewProj);
    float3 N = ssgi_reconstruct_normal(in.uv, depth, P, sceneDepth, U.invViewProj);
    // Flip toward the camera if the reconstruction faced away (grazing silhouettes).
    float3 toCamera = normalize(U.cameraPos.xyz - P);
    if (dot(N, toCamera) < 0.0) {
        N = -N;
    }

    float radius = max(U.params0.x, 0.01);
    uint rayCount = uint(clamp(U.params0.y, 1.0, 16.0));
    uint stepCount = uint(clamp(U.params0.z, 2.0, 64.0));
    float thickness = max(U.params0.w, 0.01);

    // Deterministic per-pixel, per-frame sampling: IGN gives the spatial decorrelation, the
    // golden-ratio frame offset walks the pattern so the temporal pass accumulates new directions
    // every frame (the same scheme GTAO + TAA use).
    float2 pixel = in.uv * float2(sceneDepth.get_width(), sceneDepth.get_height());
    float baseNoise = ssgi_interleaved_gradient_noise(pixel);
    float frameOffset = fract(U.params1.x * 0.618034);

    // Tangent basis around N for hemisphere sampling.
    float3 reference = abs(N.y) < 0.9 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    float3 T = normalize(cross(reference, N));
    float3 B = cross(N, T);

    float3 radianceSum = float3(0.0);
    float hitCount = 0.0;

    for (uint r = 0; r < rayCount; ++r) {
        // Cosine-weighted hemisphere direction (pdf = cosθ/π): golden-angle azimuth + stratified
        // radial term, both jittered per pixel and per frame.
        float u1 = fract(baseNoise + float(r) * 0.618034 + frameOffset);
        float u2 = fract(baseNoise * 0.7548776 + float(r) * 0.381966 + frameOffset * 0.5);
        float phi = u1 * 2.0 * M_PI_F;
        float sinTheta = sqrt(u2);          // sinθ = √u → cosine-weighted
        float cosTheta = sqrt(1.0 - u2);
        float3 dir = normalize(T * (cos(phi) * sinTheta) + B * (sin(phi) * sinTheta) + N * cosTheta);

        float stepLength = radius / float(stepCount);
        // Per-ray jittered start offset breaks banding along the march.
        float3 marchPos = P + N * 0.02 + dir * (stepLength * fract(u1 + u2));

        for (uint s = 0; s < stepCount; ++s) {
            marchPos += dir * stepLength;
            float4 clip = U.viewProj * float4(marchPos, 1.0);
            if (clip.w <= 0.0) {
                break;
            }
            float3 ndc = clip.xyz / clip.w;
            float2 sampleUV = float2(ndc.x * 0.5 + 0.5, 1.0 - (ndc.y * 0.5 + 0.5));
            if (sampleUV.x < 0.0 || sampleUV.x > 1.0 || sampleUV.y < 0.0 || sampleUV.y > 1.0) {
                break; // offscreen: no data — counts as a miss (ambient/IBL fallback)
            }

            float sceneSampleDepth = sceneDepth.sample(pointSampler, sampleUV);
            if (sceneSampleDepth >= 1.0) {
                continue;
            }
            float3 sceneWorld = ssgi_world_position(sampleUV, sceneSampleDepth, U.invViewProj);
            float rayDistance = length(marchPos - U.cameraPos.xyz);
            float sceneDistance = length(sceneWorld - U.cameraPos.xyz);

            if (rayDistance > sceneDistance && (rayDistance - sceneDistance) < thickness) {
                // Bounce radiance: the lit HDR scene color at the hit (Lambertian assumption —
                // radiance toward the camera stands in for radiance toward P). A mild fade toward
                // the radius end avoids popping when a hit crosses the march boundary.
                float travelled = length(marchPos - P);
                float fade = 1.0 - saturate((travelled / radius) * (travelled / radius));
                radianceSum += max(sceneColor.sample(linearSampler, sampleUV).rgb, float3(0.0)) * fade;
                hitCount += fade;
                break;
            }
        }
    }

    float3 meanRadiance = hitCount > 0.0 ? radianceSum / hitCount : float3(0.0);
    float confidence = hitCount / float(rayCount);
    return float4(meanRadiance, confidence);
}

fragment float4 f_ssgi_temporal(SSGIVertexOut in [[stage_in]],
                                texture2d<float> currentGather [[texture(0)]],
                                texture2d<float> history [[texture(1)]],
                                texture2d<float> motionTexture [[texture(2)]],
                                constant SSGIUniforms& U [[buffer(0)]]) {
    constexpr sampler pointSampler(coord::normalized, address::clamp_to_edge, filter::nearest);
    constexpr sampler linearSampler(coord::normalized, address::clamp_to_edge, filter::linear);

    float4 current = currentGather.sample(pointSampler, in.uv);
    if (U.params1.z < 0.5) {
        return current; // history invalid: restart accumulation from this frame's gather
    }

    // 3x3 min-max rectification box over the current gather (rgb + confidence).
    float2 texel = 1.0 / float2(currentGather.get_width(), currentGather.get_height());
    float4 minBox = current;
    float4 maxBox = current;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) { continue; }
            float4 neighbor = currentGather.sample(pointSampler, in.uv + float2(dx, dy) * texel);
            minBox = min(minBox, neighbor);
            maxBox = max(maxBox, neighbor);
        }
    }

    // Reproject through the velocity target (full-resolution pixel deltas current→previous; the
    // uv shift divides by the *motion texture's* dimensions).
    float2 motion = motionTexture.sample(pointSampler, in.uv).xy;
    float2 historyUV = in.uv + motion / float2(motionTexture.get_width(), motionTexture.get_height());
    if (any(historyUV < float2(0.0)) || any(historyUV > float2(1.0))) {
        return current;
    }

    float4 reprojected = history.sample(linearSampler, historyUV);
    float4 clamped = clamp(reprojected, minBox, maxBox);

    // Karis luminance-weighted feedback blend (HDR firefly control, matching the TAA resolve).
    float feedback = clamp(U.params1.y, 0.0, 0.98);
    float currentWeight = (1.0 - feedback) / (1.0 + ssgi_luminance(current.rgb));
    float historyWeight = feedback / (1.0 + ssgi_luminance(clamped.rgb));
    float3 rgb = (current.rgb * currentWeight + clamped.rgb * historyWeight)
        / max(currentWeight + historyWeight, 1e-5);
    float confidence = mix(current.a, clamped.a, feedback);
    return float4(rgb, confidence);
}

// Depth-aware bilateral upsample of the accumulated half-resolution SSGI into the full-resolution
// injection texture (the reduced-AO upsample pattern): the four nearest half-res texels are
// weighted by how well the full-resolution depth at their centers matches this pixel's depth (in
// view metres via the projection depth terms), so bounce light does not bleed across silhouettes.
fragment float4 f_ssgi_upsample(SSGIVertexOut in [[stage_in]],
                                texture2d<float> accumulated [[texture(0)]],
                                depth2d<float> sceneDepth [[texture(1)]],
                                constant SSGIUniforms& U [[buffer(0)]]) {
    constexpr sampler pointSampler(coord::normalized, address::clamp_to_edge, filter::nearest);

    float2 dims = float2(accumulated.get_width(), accumulated.get_height());
    float2 texel = 1.0 / dims;
    float depthA = U.depthParams.x;
    float depthB = U.depthParams.y;
    bool linearDepth = depthB != 0.0;
    float centerDepth = sceneDepth.sample(pointSampler, in.uv);
    if (centerDepth >= 1.0 || centerDepth <= 0.0) {
        return float4(0.0);
    }
    float centerMetric = linearDepth ? depthB / (centerDepth + depthA) : centerDepth;

    float2 baseTexel = floor(in.uv * dims - 0.5);
    float4 accum = float4(0.0);
    float weightSum = 0.0;
    for (int oy = 0; oy <= 1; ++oy) {
        for (int ox = 0; ox <= 1; ++ox) {
            float2 tapUV = (baseTexel + float2(float(ox), float(oy)) + 0.5) * texel;
            float tapDepth = sceneDepth.sample(pointSampler, tapUV);
            float tapMetric = linearDepth ? depthB / (tapDepth + depthA) : tapDepth;
            float weight = exp(-abs(tapMetric - centerMetric) / max(U.depthParams.z, 1e-4));
            accum += accumulated.sample(pointSampler, tapUV) * weight;
            weightSum += weight;
        }
    }
    return weightSum > 1e-5 ? accum / weightSum : accumulated.sample(pointSampler, in.uv);
}
