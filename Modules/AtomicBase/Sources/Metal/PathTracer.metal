#include "ShaderCommon.h"
#include "PathTracer/PathTracerTypes.h"
#include "PathTracer/PathTracerSampling.h"
#include "PathTracer/PathTracerIntersect.h"
#include "PathTracer/PathTracerMaterial.h"
#include "PathTracer/PathTracerShading.h"
#include "PathTracer/PathTracerIntegrator.h"
using namespace raytracing;

// Portable GPU path-tracer path. It traces a CPU-built linear BVH in Metal compute,
// accumulates jittered samples in an HDR ping-pong buffer, and resolves through a small
// normal/depth-aware denoise filter. The goal is progressive still-preview quality on every
// Apple GPU, with Metal RT available as a backend-specific acceleration path.

fragment PathTracerDepthOut f_path_tracer_depth(
    PathTracerDepthIn in [[stage_in]],
    texture2d<float> attributes [[texture(0)]],
    constant PathTracerUniforms& uniforms [[buffer(0)]]
) {
    PathTracerDepthOut out;
    out.depth = 1.0;

    uint width = attributes.get_width();
    uint height = attributes.get_height();
    if (width == 0 || height == 0 ||
        uniforms.viewport.x <= 0.0 || uniforms.viewport.y <= 0.0) {
        return out;
    }

    float2 uv = clamp(in.uv, float2(0.0), float2(1.0));
    uint2 coord = uint2(
        min((uint)(uv.x * (float)width), width - 1),
        min((uint)((1.0 - uv.y) * (float)height), height - 1)
    );
    float hitDistance = attributes.read(coord).w;
    if (hitDistance < 0.0) {
        return out;
    }

    float2 pixel = float2(coord) + 0.5;
    float2 ndc = float2(pixel.x / uniforms.viewport.x, pixel.y / uniforms.viewport.y) * 2.0 - 1.0;
    ndc.y = -ndc.y;
    float viewX = (ndc.x + uniforms.principalPointAndCounts.x) * uniforms.viewport.z * uniforms.viewport.w;
    float viewY = (ndc.y + uniforms.principalPointAndCounts.y) * uniforms.viewport.z;
    // Reconstructs the hit position along the PINHOLE ray. With depth of field the stored distance is along
    // a lens-jittered ray, so this is a sub-`aperture`-radius approximation for the depth AOV — the lens
    // sample for this pixel/frame is not persisted and cannot be recovered here. Identical to the pinhole
    // reconstruction when `cameraLens.x == 0`.
    float3 direction = pt_pinhole_ray_direction(uniforms, viewX, viewY);
    float3 worldPosition = uniforms.cameraPosition.xyz + direction * hitDistance;
    float4 clip = uniforms.viewProjection * float4(worldPosition, 1.0);
    if (fabs(clip.w) < 1e-6) {
        return out;
    }

    out.depth = clamp(clip.z / clip.w, 0.0, 1.0);
    return out;
}

// Resolve one accumulated HDR sample buffer into display output. The filter keeps edges stable by
// rejecting neighbours whose packed normal/depth attributes do not match the center pixel closely.
// --- SVGF-class temporal + à-trous denoise fallback -----------------------------------------
//
// The fallback denoise path used when the MetalFX temporal upscaler/denoiser is off or unavailable
// (`RendererPathTracerDenoiser.svgfFallback`). It is a SCOPED SVGF: temporal accumulation with per-object
// motion reprojection + history clamping (the anti-ghosting mechanism), a luminance-variance estimate
// carried in the moments buffer, and 3 variance-guided edge-aware à-trous wavelet iterations. It is NOT the
// full SVGF variance estimator (no spatial 7x7 variance fallback for short histories, no separate
// disocclusion pass).
//
// Denoise runs on demodulated *irradiance* is the textbook SVGF choice; here we denoise the composited HDR
// radiance directly (the demodulation albedo AOV exists but the megakernel accumulates modulated colour),
// which is the documented simplification. Determinism: every stage is a pure function of the AOVs + history
// (no RNG), so a fixed seed still yields a byte-identical image.

// Temporal accumulation for the fallback denoiser. Reprojects the previous denoised colour + luminance
// moments via the motion AOV, clamps the reprojected colour to the current pixel's 3x3 neighbourhood
// (mean +/- k*stddev — the SVGF/TAA anti-ghosting clamp), then blends. Also integrates the luminance first
// and second moments so the à-trous pass can steer by variance. `accumulation` is the raw HDR frame;
// `historyColor`/`historyMoments` are the previous denoised outputs (reprojected). Writes the accumulated
// colour + updated moments + history length (packed in moments.w).
kernel void path_tracer_denoise_temporal(
    texture2d<float, access::read> accumulation [[texture(0)]],
    texture2d<float, access::read> attributes [[texture(1)]],
    texture2d<float, access::read> motion [[texture(2)]],
    texture2d<float, access::read> historyColor [[texture(3)]],
    texture2d<float, access::read> historyMoments [[texture(4)]],
    texture2d<float, access::write> outColor [[texture(5)]],
    texture2d<float, access::write> outMoments [[texture(6)]],
    constant PathTracerUniforms& uniforms [[buffer(0)]],
    uint2 tid [[thread_position_in_grid]]) {
    uint width = accumulation.get_width();
    uint height = accumulation.get_height();
    if (tid.x >= width || tid.y >= height) { return; }

    float3 current = max(accumulation.read(tid).rgb, float3(0.0));
    float curLuma = preview_luminance(current);
    float4 centerAttr = attributes.read(tid);
    float centerDepth = centerAttr.w;

    // Current-frame 3x3 colour moments for the neighbourhood clamp.
    float3 m1 = float3(0.0);
    float3 m2 = float3(0.0);
    float count = 0.0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            uint2 c = preview_clamped_coord(tid, int2(dx, dy), width, height);
            float3 s = max(accumulation.read(c).rgb, float3(0.0));
            m1 += s; m2 += s * s; count += 1.0;
        }
    }
    float3 mean = m1 / count;
    float3 var3 = max(m2 / count - mean * mean, float3(0.0));
    float3 sigma = sqrt(var3);

    // Reproject the previous denoised colour: motion.xy = prevPixel - curPixel (top-left pixels).
    float2 mv = motion.read(tid).xy;
    float2 prevPixelF = float2(tid) + mv;
    int px = int(floor(prevPixelF.x + 0.5));
    int py = int(floor(prevPixelF.y + 0.5));

    // `denoiseFallbackReset` (restirReuse.w on this pass) drops history on a content discontinuity.
    bool reset = uniforms.restirReuse.w > 0.5;
    bool historyValid = !reset && centerDepth >= 0.0
        && px >= 0 && px < int(width) && py >= 0 && py < int(height);

    float3 blended = current;
    float2 outLumaMoments = float2(curLuma, curLuma * curLuma);
    float historyLength = 1.0;
    if (historyValid) {
        uint2 pc = uint2(uint(px), uint(py));
        float3 histColor = max(historyColor.read(pc).rgb, float3(0.0));
        float4 histM = historyMoments.read(pc);
        // History clamp — the anti-ghosting mechanism. A reprojected colour outside the current
        // neighbourhood's mean +/- k*stddev is a disocclusion/edge; clamp it so it cannot ghost.
        float kClamp = 1.5;
        float3 lo = mean - kClamp * sigma;
        float3 hi = mean + kClamp * sigma;
        float3 clampedHist = clamp(histColor, lo, hi);
        float clampDelta = length(histColor - clampedHist);
        // Reset history weight when the clamp had to move the colour a lot (disocclusion), so a freshly
        // revealed surface converges from the current frame instead of dragging stale colour.
        historyLength = min(histM.w, 32.0) + 1.0;
        float disoccl = saturate(clampDelta / (length(sigma) + 1e-3));
        float effHist = mix(historyLength, 1.0, disoccl);
        float alpha = 1.0 / max(effHist, 1.0); // running mean over the (clamped) history
        blended = mix(clampedHist, current, alpha);
        float histLuma = mix(preview_luminance(clampedHist), curLuma, alpha);
        float histLuma2 = mix(histM.y, curLuma * curLuma, alpha);
        outLumaMoments = float2(histLuma, histLuma2);
        historyLength = effHist;
    }

    outColor.write(float4(blended, 1.0), tid);
    outMoments.write(float4(outLumaMoments.x, outLumaMoments.y, 0.0, historyLength), tid);
}

// One edge-aware à-trous wavelet iteration for the fallback denoiser. Uses a 5-tap (per axis) B3-spline
// kernel at stride `2^iteration`, with SVGF edge-stopping weights on depth, world normal, and luminance
// (the luminance weight is scaled by the estimated variance from the moments buffer — high-variance pixels
// trust neighbours more). `stepSize` is 1/2/4 over the three iterations.
kernel void path_tracer_denoise_atrous(
    texture2d<float, access::read> inColor [[texture(0)]],
    texture2d<float, access::read> attributes [[texture(1)]],
    texture2d<float, access::read> moments [[texture(2)]],
    texture2d<float, access::write> outColor [[texture(3)]],
    constant PathTracerUniforms& uniforms [[buffer(0)]],
    constant uint& stepSize [[buffer(1)]],
    uint2 tid [[thread_position_in_grid]]) {
    uint width = inColor.get_width();
    uint height = inColor.get_height();
    if (tid.x >= width || tid.y >= height) { return; }

    float3 centerColor = max(inColor.read(tid).rgb, float3(0.0));
    float4 centerAttr = attributes.read(tid);
    float3 centerNormal = centerAttr.xyz;
    float centerDepth = centerAttr.w;
    float centerLuma = preview_luminance(centerColor);
    if (centerDepth < 0.0) {
        // Background: pass through unfiltered (no geometry to steer by).
        outColor.write(float4(centerColor, 1.0), tid);
        return;
    }

    // Variance from the temporal moments (E[L^2] - E[L]^2), the luminance edge-stopping denominator.
    float4 mo = moments.read(tid);
    float lumaVariance = max(mo.y - mo.x * mo.x, 0.0);
    float sigmaL = sqrt(lumaVariance) + 1e-2;

    // B3-spline row weights {1/16, 1/4, 3/8, 1/4, 1/16} (2D = outer product).
    const float kernelWeights[3] = { 3.0 / 8.0, 1.0 / 4.0, 1.0 / 16.0 };
    const float sigmaDepth = 1.0;
    const float sigmaNormal = 128.0;

    float3 sum = float3(0.0);
    float weightSum = 0.0;
    for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
            int2 offset = int2(dx, dy) * int(stepSize);
            uint2 c = preview_clamped_coord(tid, offset, width, height);
            float4 sAttr = attributes.read(c);
            if (sAttr.w < 0.0) { continue; } // skip background neighbours
            float3 sColor = max(inColor.read(c).rgb, float3(0.0));

            float kernelW = kernelWeights[abs(dx)] * kernelWeights[abs(dy)];
            // Depth edge stopping (relative).
            float depthDelta = abs(sAttr.w - centerDepth) / (sigmaDepth * max(centerDepth, 1e-3) + 1e-4);
            float wDepth = exp(-depthDelta);
            // Normal edge stopping.
            float nDot = max(dot(centerNormal, sAttr.xyz), 0.0);
            float wNormal = pow(nDot, sigmaNormal);
            // Luminance edge stopping, scaled by the variance estimate.
            float lumaDelta = abs(preview_luminance(sColor) - centerLuma) / (4.0 * sigmaL);
            float wLuma = exp(-lumaDelta);

            float w = kernelW * wDepth * wNormal * wLuma;
            sum += sColor * w;
            weightSum += w;
        }
    }

    float3 filtered = weightSum > 1e-5 ? sum / weightSum : centerColor;
    outColor.write(float4(filtered, 1.0), tid);
}

kernel void path_tracer_resolve(texture2d<float, access::write> output [[texture(0)]],
                                      texture2d<float, access::read> accumulation [[texture(1)]],
                                      texture2d<float, access::read> attributes [[texture(2)]],
                                      constant PathTracerUniforms& uniforms [[buffer(0)]],
                                      // 1 when the SVGF-class fallback denoiser already filtered the input
                                      // colour (à-trous output bound to texture(1)); the resolve then skips
                                      // its own spatial filter and does tone-map + bloom only. 0 = legacy.
                                      constant uint& denoiseAlreadyApplied [[buffer(1)]],
                                      uint2 tid [[thread_position_in_grid]]) {
    uint width = output.get_width();
    uint height = output.get_height();
    if (tid.x >= width || tid.y >= height) {
        return;
    }

    float3 centerColor = max(accumulation.read(tid).rgb, float3(0.0));
    float4 centerAttributes = attributes.read(tid);
    float3 centerNormal = centerAttributes.xyz;
    float centerDepth = centerAttributes.w;
    float3 resolvedColor = centerColor;
    uint sampleIndex = uniforms.accumulation.x;
    float denoiseStrength = saturate(uniforms.viewOptions.z);
    bool keepResolveDenoise = uniforms.cameraLens.z > 0.5;
    if (denoiseAlreadyApplied == 0u
        && sampleIndex > 0u
        && (sampleIndex < 96u || keepResolveDenoise)
        && centerDepth >= 0.0
        && denoiseStrength > 0.0) {
        float centerLuminance = preview_luminance(centerColor);
        float colorSigma = mix(0.22, 0.08, saturate(float(sampleIndex) / 64.0));
        float depthSigma = max(centerDepth * 0.015, 0.02);
        float3 weightedColor = centerColor;
        float weightSum = 1.0;

        for (int y = -1; y <= 1; ++y) {
            for (int x = -1; x <= 1; ++x) {
                if (x == 0 && y == 0) {
                    continue;
                }

                int2 offset = int2(x, y);
                uint2 sampleCoord = preview_clamped_coord(tid, offset, width, height);
                float3 sampleColor = max(accumulation.read(sampleCoord).rgb, float3(0.0));
                float4 sampleAttributes = attributes.read(sampleCoord);
                float sampleDepth = sampleAttributes.w;
                if (sampleDepth < 0.0) {
                    continue;
                }

                float luminanceDelta = abs(preview_luminance(sampleColor) - centerLuminance);
                float normalAgreement = saturate(dot(centerNormal, sampleAttributes.xyz));
                float depthDelta = abs(sampleDepth - centerDepth);
                float spatialWeight = (x == 0 || y == 0) ? 0.70 : 0.45;
                float colorWeight = 1.0 / (1.0 + luminanceDelta / max(colorSigma, 0.001));
                float normalWeight = normalAgreement * normalAgreement;
                float depthWeight = 1.0 / (1.0 + depthDelta / depthSigma);
                float weight = spatialWeight * colorWeight * normalWeight * depthWeight;
                weightedColor += sampleColor * weight;
                weightSum += weight;
            }
        }

        float3 filteredColor = weightedColor / max(weightSum, 0.0001);
        resolvedColor = mix(centerColor, filteredColor, denoiseStrength);
    }

    float3 bloomColor = preview_bloom_extract(centerColor) * 0.35;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            if (x == 0 && y == 0) {
                continue;
            }

            uint2 sampleCoord = preview_clamped_coord(tid, int2(x, y), width, height);
            float3 sampleColor = max(accumulation.read(sampleCoord).rgb, float3(0.0));
            float spatialWeight = (x == 0 || y == 0) ? 0.08 : 0.05;
            bloomColor += preview_bloom_extract(sampleColor) * spatialWeight;
        }
    }
    resolvedColor += bloomColor;

    output.write(float4(preview_apply_view_transform(resolvedColor, uniforms), 1.0), tid);
}

// Software-BVH progressive sample pass: builds a BVHSceneQuery and accumulates one jittered sample.
kernel void path_tracer_first_hit(texture2d<float, access::read> previousAccumulation [[texture(0)]],
                                        texture2d<float, access::write> nextAccumulation [[texture(1)]],
                                        texture2d<float, access::write> attributes [[texture(2)]],
                                        texture2d<float, access::write> motion [[texture(4)]],
                                        texture2d<float, access::write> depth [[texture(5)]],
                                        texture2d<float, access::write> diffuseAlbedo [[texture(6)]],
                                        texture2d<float, access::write> specularAlbedo [[texture(7)]],
                                        texture2d<float, access::write> roughness [[texture(8)]],
                                        constant PathTracerTriangle* triangles [[buffer(0)]],
                                        constant PathTracerLight* lights [[buffer(1)]],
                                        constant PathTracerUniforms& uniforms [[buffer(2)]],
                                        constant PathTracerBVHNode* nodes [[buffer(3)]],
                                        texture2d<float> materialTextureAtlas [[texture(3)]],
                                        constant PathTracerTextureRegion* materialTextureRegions [[buffer(7)]],
                                        constant PathTracerEmissiveLight* emissiveLights [[buffer(8)]],
                                        const device PathTracerReservoir* prevReservoir [[buffer(9)]],
                                        device PathTracerReservoir* currentReservoir [[buffer(10)]],
                                        sampler materialSampler [[sampler(0)]],
                                        uint2 tid [[thread_position_in_grid]]) {
    uint width = nextAccumulation.get_width();
    uint height = nextAccumulation.get_height();
    if (tid.x >= width || tid.y >= height) {
        return;
    }

    uint triangleCount = (uint)round(uniforms.principalPointAndCounts.z);
    uint nodeCount = uniforms.acceleration.x;
    uint rootNodeIndex = uniforms.acceleration.y;
    BVHSceneQuery scene{triangles, triangleCount, nodes, nodeCount, rootNodeIndex};
    preview_accumulate_pixel(scene, lights, emissiveLights, uniforms, materialTextureAtlas, materialTextureRegions,
                             materialSampler, previousAccumulation, nextAccumulation, attributes, motion, depth,
                             diffuseAlbedo, specularAlbedo, roughness,
                             prevReservoir, currentReservoir,
                             tid, width, height);
}

// Metal RT traversal path. It resolves camera hits, direct-light visibility, reflected specular
// rays, and the one diffuse bounce through the TLAS.
kernel void path_tracer_metal_rt_first_hit(texture2d<float, access::read> previousAccumulation [[texture(0)]],
                                                 texture2d<float, access::write> nextAccumulation [[texture(1)]],
                                                 texture2d<float, access::write> attributes [[texture(2)]],
                                                 texture2d<float, access::write> motion [[texture(4)]],
                                                 texture2d<float, access::write> depth [[texture(5)]],
                                                 texture2d<float, access::write> diffuseAlbedo [[texture(6)]],
                                                 texture2d<float, access::write> specularAlbedo [[texture(7)]],
                                                 texture2d<float, access::write> roughness [[texture(8)]],
                                                 constant PathTracerTriangle* triangles [[buffer(0)]],
                                                 constant PathTracerLight* lights [[buffer(1)]],
                                                 constant PathTracerUniforms& uniforms [[buffer(2)]],
                                                 constant PathTracerBVHNode* nodes [[buffer(3)]],
                                                 constant uint* instancePrimitiveOffsets [[buffer(4)]],
                                                 constant uint* primitiveTriangleIndices [[buffer(5)]],
                                                 instance_acceleration_structure accelerationStructure [[buffer(6)]],
                                                 texture2d<float> materialTextureAtlas [[texture(3)]],
                                                 constant PathTracerTextureRegion* materialTextureRegions [[buffer(7)]],
                                                 constant PathTracerEmissiveLight* emissiveLights [[buffer(8)]],
                                                 const device PathTracerReservoir* prevReservoir [[buffer(9)]],
                                                 device PathTracerReservoir* currentReservoir [[buffer(10)]],
                                                 sampler materialSampler [[sampler(0)]],
                                                 uint2 tid [[thread_position_in_grid]]) {
    uint width = nextAccumulation.get_width();
    uint height = nextAccumulation.get_height();
    if (tid.x >= width || tid.y >= height) {
        return;
    }

    uint triangleCount = (uint)round(uniforms.principalPointAndCounts.z);
    RTSceneQuery scene{triangles, triangleCount, instancePrimitiveOffsets, primitiveTriangleIndices, accelerationStructure};
    preview_accumulate_pixel(scene, lights, emissiveLights, uniforms, materialTextureAtlas, materialTextureRegions,
                             materialSampler, previousAccumulation, nextAccumulation, attributes, motion, depth,
                             diffuseAlbedo, specularAlbedo, roughness,
                             prevReservoir, currentReservoir,
                             tid, width, height);
}
