#include "PathTracer/PathTracerTypes.h"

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
