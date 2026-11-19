#include <metal_stdlib>
#include "AlphaCutout.h"
using namespace metal;

// Preserve the opaque no-discard pipeline (and early depth testing) when section clipping is off.
constant bool kVelocitySectionClipping [[function_constant(0)]];

// Raster velocity / motion-vector pass.
//
// Re-draws opaque scene geometry into an rg16Float motion target with its own depth buffer
// (single-sample, independent of the multisampled forward pass — same structure as the SSR
// G-buffer prepass). Each fragment stores the screen-space pixel delta current→previous
// (`prevPixel - curPixel`, y-down pixel coordinates), matching the path tracer's motion AOV and
// the MetalFX convention exactly (see `preview_motion_and_depth` in `PathTracerShading.h`), so the
// raster and PT lanes agree on one motion encoding. `(0, 0)` for a static scene with a static
// camera.
//
// Coordinate flow: the CURRENT world position is projected through the CURRENT view-projection;
// the PREVIOUS world position — the current vertex pushed through `prevModel`, the object's
// previous-frame world transform tracked by stable `RendererObjectID` (`ObjectMotionTracker`) —
// is projected through the PREVIOUS view-projection. For static objects, new objects, and
// deformers `prevModel == model`, so motion degrades to pure camera reprojection, and with a
// static camera to zero. The clear value of the motion target is (0,0): background/sky pixels
// carry no motion, and TAA treats them as static (the sky is view-ray content; a later slice can
// reproject it analytically if needed).
//
// Uniform layout mirrors the Swift `GPUVelocityFrameUniforms` / `GPUVelocityDrawUniforms`
// (dedicated structs, so the shared forward `FrameUniforms`/`DrawUniforms` layouts are untouched).

struct VelocityFrameUniforms {
    float4x4 viewProj;      // current view-projection, JITTER-FREE (motion vectors stay jitter-free
                            // while TAA jitters the color projection — PT/MetalFX convention)
    float4x4 prevViewProj;  // previous frame's jitter-free view-projection
    float4 viewport;        // xy = motion target size in pixels, zw = reserved
};

struct VelocityDrawUniforms {
    float4x4 model;     // current object-to-world
    float4x4 prevModel; // previous-frame object-to-world (== model unless a tracked rigid mover)
    float4 clipPlane;   // world-space kept half-space; zero on exempt objects/no section cut
    float4 clipBound;   // the cut's bound: cut only where both cut; zero for none (appended)
};

struct VelocityVSIn {
    float3 position [[attribute(0)]];
};

struct VelocityInOut {
    float4 position [[position]];
    // Clip-space positions are interpolated (perspective-correct via the position's w) and
    // divided per fragment, so motion is exact per pixel rather than per vertex.
    float4 curClip;
    float4 prevClip;
    float clipDistance; // perspective-correct signed distance, matching forward fragment clipping
    float boundDistance; // the same for the cut's bound; very negative when there is none
};

// Shared projection so the scalar and instanced entry points are byte-identical per vertex.
static inline VelocityInOut velocity_project(VelocityVSIn in,
                                             constant VelocityFrameUniforms& frame,
                                             VelocityDrawUniforms draw) {
    VelocityInOut out;
    float4 world = draw.model * float4(in.position, 1.0);
    float4 prevWorld = draw.prevModel * float4(in.position, 1.0);
    out.position = frame.viewProj * world;
    out.curClip = out.position;
    out.prevClip = frame.prevViewProj * prevWorld;
    out.clipDistance = kVelocitySectionClipping ? dot(draw.clipPlane, world) : 0.0;
    out.boundDistance = kVelocitySectionClipping && any(draw.clipBound != 0.0) ? dot(draw.clipBound, world) : -1.0e30;
    return out;
}

vertex VelocityInOut v_velocity(VelocityVSIn in [[stage_in]],
                                constant VelocityFrameUniforms& frame [[buffer(1)]],
                                constant VelocityDrawUniforms& draw [[buffer(2)]]) {
    return velocity_project(in, frame, draw);
}

// Instanced variant: the per-object uniforms are a buffer indexed by `instance_id` (the scalar
// path binds a one-element buffer via setVertexBytes, so `instance_id` is 0 there). Adjacent
// same-mesh opaque items are drawn as one instanced call using the shared forward instance planner.
vertex VelocityInOut v_velocity_instanced(VelocityVSIn in [[stage_in]],
                                          constant VelocityFrameUniforms& frame [[buffer(1)]],
                                          device const VelocityDrawUniforms* draws [[buffer(2)]],
                                          uint instanceID [[instance_id]]) {
    return velocity_project(in, frame, draws[instanceID]);
}

// Alpha-cutout variants. Motion vectors must agree with what the colour pass actually drew: a masked
// texel writes no colour, so it must write no motion either, or TAA reprojects a neighbouring pixel
// through a hole that is not there. Separate entry points (and a separate vertex input carrying the
// mesh UV) so ordinary opaque geometry keeps the leaner layout above.
struct VelocityCutoutVSIn {
    float3 position [[attribute(0)]];
    float2 uv       [[attribute(3)]];
};

struct VelocityCutoutInOut {
    float4 position [[position]];
    float4 curClip;
    float4 prevClip;
    float clipDistance; // perspective-correct signed distance, matching forward fragment clipping
    float boundDistance; // the same for the cut's bound; very negative when there is none
    float2 uv;
};

static inline VelocityCutoutInOut velocity_project_cutout(VelocityCutoutVSIn in,
                                                          constant VelocityFrameUniforms& frame,
                                                          VelocityDrawUniforms draw) {
    VelocityCutoutInOut out;
    float4 world = draw.model * float4(in.position, 1.0);
    float4 prevWorld = draw.prevModel * float4(in.position, 1.0);
    out.position = frame.viewProj * world;
    out.curClip = out.position;
    out.prevClip = frame.prevViewProj * prevWorld;
    out.clipDistance = kVelocitySectionClipping ? dot(draw.clipPlane, world) : 0.0;
    out.boundDistance = kVelocitySectionClipping && any(draw.clipBound != 0.0) ? dot(draw.clipBound, world) : -1.0e30;
    out.uv = in.uv;
    return out;
}

vertex VelocityCutoutInOut v_velocity_cutout(VelocityCutoutVSIn in [[stage_in]],
                                             constant VelocityFrameUniforms& frame [[buffer(1)]],
                                             constant VelocityDrawUniforms& draw [[buffer(2)]]) {
    return velocity_project_cutout(in, frame, draw);
}

vertex VelocityCutoutInOut v_velocity_instanced_cutout(VelocityCutoutVSIn in [[stage_in]],
                                                       constant VelocityFrameUniforms& frame [[buffer(1)]],
                                                       device const VelocityDrawUniforms* draws [[buffer(2)]],
                                                       uint instanceID [[instance_id]]) {
    return velocity_project_cutout(in, frame, draws[instanceID]);
}

// Motion encoding is copied from `f_velocity` rather than shared through a helper so the two stay
// readable side by side; any change to the encoding must be made in both.
fragment float4 f_velocity_cutout(VelocityCutoutInOut in [[stage_in]],
                                  constant AlphaCutoutUniforms& cutout [[buffer(0)]],
                                  constant VelocityFrameUniforms& frame [[buffer(1)]],
                                  texture2d<float> opacitySource [[texture(0)]]) {
    if (alpha_cutout_rejects(cutout, opacitySource, in.uv)) {
        discard_fragment();
    }
    if (kVelocitySectionClipping && max(in.clipDistance, in.boundDistance) < 0.0) { discard_fragment(); }
    if (fabs(in.curClip.w) < 1e-6 || fabs(in.prevClip.w) < 1e-6) {
        return float4(0.0, 0.0, 0.0, 1.0);
    }
    float2 curNdc = in.curClip.xy / in.curClip.w;
    float2 prevNdc = in.prevClip.xy / in.prevClip.w;
    float2 curPixel = float2((curNdc.x * 0.5 + 0.5) * frame.viewport.x,
                             (0.5 - curNdc.y * 0.5) * frame.viewport.y);
    float2 prevPixel = float2((prevNdc.x * 0.5 + 0.5) * frame.viewport.x,
                              (0.5 - prevNdc.y * 0.5) * frame.viewport.y);
    return float4(prevPixel - curPixel, 0.0, 1.0);
}

fragment float4 f_velocity(VelocityInOut in [[stage_in]],
                           constant VelocityFrameUniforms& frame [[buffer(1)]]) {
    if (kVelocitySectionClipping && max(in.clipDistance, in.boundDistance) < 0.0) { discard_fragment(); }
    if (fabs(in.curClip.w) < 1e-6 || fabs(in.prevClip.w) < 1e-6) {
        return float4(0.0, 0.0, 0.0, 1.0);
    }
    float2 curNdc = in.curClip.xy / in.curClip.w;
    float2 prevNdc = in.prevClip.xy / in.prevClip.w;
    // NDC → y-down pixel coordinates (identical mapping to the PT motion AOV).
    float2 curPixel = float2((curNdc.x * 0.5 + 0.5) * frame.viewport.x,
                             (0.5 - curNdc.y * 0.5) * frame.viewport.y);
    float2 prevPixel = float2((prevNdc.x * 0.5 + 0.5) * frame.viewport.x,
                              (0.5 - prevNdc.y * 0.5) * frame.viewport.y);
    return float4(prevPixel - curPixel, 0.0, 1.0);
}
