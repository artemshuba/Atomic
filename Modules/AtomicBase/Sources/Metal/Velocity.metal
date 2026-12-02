#include <metal_stdlib>
#include "AlphaCutout.h"
using namespace metal;

// Preserve the opaque no-discard pipeline (and early depth testing) when section clipping is off.
constant bool kVelocitySectionClipping [[function_constant(0)]];
// Screen-space GI normals: the `_normals` fragment entry points also write the interpolated world
// normal to a second target. Optional, so the motion-only pipelines need not specify it.
constant bool kVelocityWritesNormalsValue [[function_constant(1)]];
constant bool kVelocityWritesNormals = is_function_constant_defined(kVelocityWritesNormalsValue)
    && kVelocityWritesNormalsValue;
// Injected reflections: the `_reflections` fragment entry points also write the reflection surface
// (the SSR G-buffer) to a third target, so the reflection trace needs no prepass of its own.
constant bool kVelocityWritesReflectionsValue [[function_constant(2)]];
constant bool kVelocityWritesReflections = is_function_constant_defined(kVelocityWritesReflectionsValue)
    && kVelocityWritesReflectionsValue;
// The vertex stage passes the world normal on when either output needs it.
constant bool kVelocityNeedsNormal = kVelocityWritesNormals || kVelocityWritesReflections;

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
    float3 normal   [[attribute(2)]]; // read only by the normals variants
};

struct VelocityInOut {
    float4 position [[position]];
    // Clip-space positions are interpolated (perspective-correct via the position's w) and
    // divided per fragment, so motion is exact per pixel rather than per vertex.
    float4 curClip;
    float4 prevClip;
    float clipDistance; // perspective-correct signed distance, matching forward fragment clipping
    float boundDistance; // the same for the cut's bound; very negative when there is none
    float3 worldNormal; // unnormalized; zero unless the normals variant is specialized
};

// Object→world normal transform without a stored normal matrix: the cofactor matrix of the model's
// linear part is det(M)·M⁻ᵀ, the inverse transpose up to scale, so non-uniform scale bends the normal
// correctly. A mirroring transform (det < 0) flips the cofactor, which the sign restores. The caller
// normalizes after interpolation.
static inline float3 velocity_world_normal(float4x4 model, float3 normal) {
    float3 c0 = model[0].xyz;
    float3 c1 = model[1].xyz;
    float3 c2 = model[2].xyz;
    float3x3 cofactor = float3x3(cross(c1, c2), cross(c2, c0), cross(c0, c1));
    float3 worldNormal = cofactor * normal;
    return dot(c0, cross(c1, c2)) < 0.0 ? -worldNormal : worldNormal;
}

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
    out.worldNormal = kVelocityNeedsNormal ? velocity_world_normal(draw.model, in.normal) : float3(0.0);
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

// Screen-space pixel delta current→previous (`prevPixel - curPixel`, y-down pixel coordinates — the
// mapping of the PT motion AOV). Shared by every velocity fragment entry point.
static inline float4 velocity_motion(float4 curClip, float4 prevClip, constant VelocityFrameUniforms& frame) {
    if (fabs(curClip.w) < 1e-6 || fabs(prevClip.w) < 1e-6) {
        return float4(0.0, 0.0, 0.0, 1.0);
    }
    float2 curNdc = curClip.xy / curClip.w;
    float2 prevNdc = prevClip.xy / prevClip.w;
    float2 curPixel = float2((curNdc.x * 0.5 + 0.5) * frame.viewport.x,
                             (0.5 - curNdc.y * 0.5) * frame.viewport.y);
    float2 prevPixel = float2((prevNdc.x * 0.5 + 0.5) * frame.viewport.x,
                              (0.5 - prevNdc.y * 0.5) * frame.viewport.y);
    return float4(prevPixel - curPixel, 0.0, 1.0);
}

// Alpha-cutout variants. Motion vectors must agree with what the colour pass actually drew: a masked
// texel writes no colour, so it must write no motion either, or TAA reprojects a neighbouring pixel
// through a hole that is not there. Separate entry points (and a separate vertex input carrying the
// mesh UV) so ordinary opaque geometry keeps the leaner layout above.
struct VelocityCutoutVSIn {
    float3 position [[attribute(0)]];
    float3 normal   [[attribute(2)]]; // read only by the normals variants
    float2 uv       [[attribute(3)]];
};

struct VelocityCutoutInOut {
    float4 position [[position]];
    float4 curClip;
    float4 prevClip;
    float clipDistance; // perspective-correct signed distance, matching forward fragment clipping
    float boundDistance; // the same for the cut's bound; very negative when there is none
    float3 worldNormal; // unnormalized; zero unless the normals variant is specialized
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
    out.worldNormal = kVelocityNeedsNormal ? velocity_world_normal(draw.model, in.normal) : float3(0.0);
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

fragment float4 f_velocity_cutout(VelocityCutoutInOut in [[stage_in]],
                                  constant AlphaCutoutUniforms& cutout [[buffer(0)]],
                                  constant VelocityFrameUniforms& frame [[buffer(1)]],
                                  texture2d<float> opacitySource [[texture(0)]]) {
    if (alpha_cutout_rejects(cutout, opacitySource, in.uv)) {
        discard_fragment();
    }
    if (kVelocitySectionClipping && max(in.clipDistance, in.boundDistance) < 0.0) { discard_fragment(); }
    return velocity_motion(in.curClip, in.prevClip, frame);
}

fragment float4 f_velocity(VelocityInOut in [[stage_in]],
                           constant VelocityFrameUniforms& frame [[buffer(1)]]) {
    if (kVelocitySectionClipping && max(in.clipDistance, in.boundDistance) < 0.0) { discard_fragment(); }
    return velocity_motion(in.curClip, in.prevClip, frame);
}

// --- Screen-space GI normals (second target) ---
//
// The SSGI gather needs the surface normal at each ray origin. Rebuilt from depth differences it is
// one flat normal per depth texel: a tessellated curve shades its bounce in facets, and a crease
// inside a texel disappears. These variants write the interpolated vertex normal instead, so the
// gather sees the same smooth normal the forward pass lights with (vertex normals only — normal maps
// and surface-shader normals are not evaluated here). The normal is turned toward the side of the
// triangle the camera sees, so a two-sided surface viewed from behind hemispheres the right way.
// World space, octahedral-encoded into an `rg16Snorm` target (`MetalVelocityPass.normalPixelFormat`).

struct VelocityNormalsOut {
    float4 motion [[color(0)]];
    float4 normal [[color(1)]];
};

// Octahedral encoding (Cigolle et al. 2014): the unit sphere folded onto the [-1, 1]² square.
static inline float2 velocity_octahedral_encode(float3 n) {
    n /= max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
    float2 signs = float2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
    return n.z >= 0.0 ? n.xy : (1.0 - abs(n.yx)) * signs;
}

static inline float4 velocity_encoded_normal(float3 worldNormal, bool frontFacing) {
    float lengthSquared = dot(worldNormal, worldNormal);
    float3 n = lengthSquared > 1e-12 ? worldNormal * rsqrt(lengthSquared) : float3(0.0, 1.0, 0.0);
    return float4(velocity_octahedral_encode(frontFacing ? n : -n), 0.0, 0.0);
}

fragment VelocityNormalsOut f_velocity_normals(VelocityInOut in [[stage_in]],
                                               bool frontFacing [[front_facing]],
                                               constant VelocityFrameUniforms& frame [[buffer(1)]]) {
    if (kVelocitySectionClipping && max(in.clipDistance, in.boundDistance) < 0.0) { discard_fragment(); }
    VelocityNormalsOut out;
    out.motion = velocity_motion(in.curClip, in.prevClip, frame);
    out.normal = velocity_encoded_normal(in.worldNormal, frontFacing);
    return out;
}

fragment VelocityNormalsOut f_velocity_cutout_normals(VelocityCutoutInOut in [[stage_in]],
                                                      bool frontFacing [[front_facing]],
                                                      constant AlphaCutoutUniforms& cutout [[buffer(0)]],
                                                      constant VelocityFrameUniforms& frame [[buffer(1)]],
                                                      texture2d<float> opacitySource [[texture(0)]]) {
    if (alpha_cutout_rejects(cutout, opacitySource, in.uv)) {
        discard_fragment();
    }
    if (kVelocitySectionClipping && max(in.clipDistance, in.boundDistance) < 0.0) { discard_fragment(); }
    VelocityNormalsOut out;
    out.motion = velocity_motion(in.curClip, in.prevClip, frame);
    out.normal = velocity_encoded_normal(in.worldNormal, frontFacing);
    return out;
}

// --- Reflection surface (third target) ---
//
// What the injected reflection trace reads (`f_reflection_trace`): the world normal turned toward the
// side the camera sees, octahedral-encoded into [0, 1] as `ssr_octa_encode` does, then the roughness of
// the material's smoothest lobe and its metallic, which the host sets once per material at buffer 3.
// Like the SSGI normals, these are vertex normals and a material's scalar roughness: the same the old
// reflection prepass (`f_gbuffer_smoothest`) wrote. Format `MetalScreenSpaceReflectionPass.gBufferPixelFormat`.

struct VelocityReflectionsOut {
    float4 motion [[color(0)]];
    float4 surface [[color(2)]];
};

struct VelocityNormalsReflectionsOut {
    float4 motion [[color(0)]];
    float4 normal [[color(1)]];
    float4 surface [[color(2)]];
};

static inline float4 velocity_reflection_surface(float3 worldNormal, bool frontFacing, float2 surface) {
    return float4(velocity_encoded_normal(worldNormal, frontFacing).xy * 0.5 + 0.5, surface.x, surface.y);
}

fragment VelocityReflectionsOut f_velocity_reflections(VelocityInOut in [[stage_in]],
                                                       bool frontFacing [[front_facing]],
                                                       constant VelocityFrameUniforms& frame [[buffer(1)]],
                                                       constant float2& surface [[buffer(3)]]) {
    if (kVelocitySectionClipping && max(in.clipDistance, in.boundDistance) < 0.0) { discard_fragment(); }
    VelocityReflectionsOut out;
    out.motion = velocity_motion(in.curClip, in.prevClip, frame);
    out.surface = velocity_reflection_surface(in.worldNormal, frontFacing, surface);
    return out;
}

fragment VelocityReflectionsOut f_velocity_cutout_reflections(VelocityCutoutInOut in [[stage_in]],
                                                              bool frontFacing [[front_facing]],
                                                              constant AlphaCutoutUniforms& cutout [[buffer(0)]],
                                                              constant VelocityFrameUniforms& frame [[buffer(1)]],
                                                              constant float2& surface [[buffer(3)]],
                                                              texture2d<float> opacitySource [[texture(0)]]) {
    if (alpha_cutout_rejects(cutout, opacitySource, in.uv)) {
        discard_fragment();
    }
    if (kVelocitySectionClipping && max(in.clipDistance, in.boundDistance) < 0.0) { discard_fragment(); }
    VelocityReflectionsOut out;
    out.motion = velocity_motion(in.curClip, in.prevClip, frame);
    out.surface = velocity_reflection_surface(in.worldNormal, frontFacing, surface);
    return out;
}

fragment VelocityNormalsReflectionsOut f_velocity_normals_reflections(
    VelocityInOut in [[stage_in]],
    bool frontFacing [[front_facing]],
    constant VelocityFrameUniforms& frame [[buffer(1)]],
    constant float2& surface [[buffer(3)]]) {
    if (kVelocitySectionClipping && max(in.clipDistance, in.boundDistance) < 0.0) { discard_fragment(); }
    VelocityNormalsReflectionsOut out;
    out.motion = velocity_motion(in.curClip, in.prevClip, frame);
    out.normal = velocity_encoded_normal(in.worldNormal, frontFacing);
    out.surface = velocity_reflection_surface(in.worldNormal, frontFacing, surface);
    return out;
}

fragment VelocityNormalsReflectionsOut f_velocity_cutout_normals_reflections(
    VelocityCutoutInOut in [[stage_in]],
    bool frontFacing [[front_facing]],
    constant AlphaCutoutUniforms& cutout [[buffer(0)]],
    constant VelocityFrameUniforms& frame [[buffer(1)]],
    constant float2& surface [[buffer(3)]],
    texture2d<float> opacitySource [[texture(0)]]) {
    if (alpha_cutout_rejects(cutout, opacitySource, in.uv)) {
        discard_fragment();
    }
    if (kVelocitySectionClipping && max(in.clipDistance, in.boundDistance) < 0.0) { discard_fragment(); }
    VelocityNormalsReflectionsOut out;
    out.motion = velocity_motion(in.curClip, in.prevClip, frame);
    out.normal = velocity_encoded_normal(in.worldNormal, frontFacing);
    out.surface = velocity_reflection_surface(in.worldNormal, frontFacing, surface);
    return out;
}
