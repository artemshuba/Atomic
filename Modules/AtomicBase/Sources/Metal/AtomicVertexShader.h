#ifndef ATOMIC_VERTEX_SHADER_H
#define ATOMIC_VERTEX_SHADER_H

#include <metal_stdlib>
#include "AtomicShaderMaterial.h"
using namespace metal;

// =============================================================================
// Atomic — public vertex-stage ABI for host `ShaderMaterial`s.
//
// A shader material is fragment-only by default: it reuses the engine's fixed forward vertex stage.
// Declaring `MetalShaderMaterialDefinition.vertexFunctionName` replaces that stage with a host
// function so geometry can be displaced on the GPU — grass and foliage sway, water surfaces, flags —
// instead of moving nodes on the CPU, which would turn static instances into per-frame movers and
// cost the whole scene's collect every frame.
//
// You write a *displacement*, not a vertex shader: `ATOMIC_SHADER_MATERIAL_VERTEX` below emits the
// entry point, and the engine keeps ownership of the object->world->clip transform, the normal
// matrix, and the varyings the fragment stage expects. For every displaced draw the engine binds:
//   buffer(0)  the vertex stream (position/color/normal/uv/uv1), via the engine vertex descriptor
//   buffer(1)  ShaderMaterialFrame     — same block the fragment sees (`AtomicShaderMaterial.h`)
//   buffer(2)  AtomicDrawUniforms[]    — per-instance draw data, indexed by [[instance_id]]
//   buffer(5)  ShaderMaterialParameters — your fixed parameters, the same block the fragment reads
//
// LIMITS — read these before shipping a large displacement:
//   * Raster forward only. Shadow maps, the velocity pass TAA reads, the SSR G-buffer prepass, and
//     the RT/PT backends all rasterize or trace the UNDISPLACED geometry. A swaying tree therefore
//     casts a still shadow and ghosts under TAA in proportion to how far it moves; small-amplitude
//     foliage is the case this is built for.
//   * Culling reads mesh bounds, which cannot know about displacement. Declare the extra reach with
//     `MeshComponent.boundsPadding` (object-space units) or geometry pops at the screen edge and
//     gets wrongly occluded by Hi-Z.
//   * The engine does not redraw for a purely time-based change on its own. A host driving an
//     on-demand view must keep it awake while a time-animated material is on screen.
// =============================================================================

/// Per-instance draw data, mirroring the engine's `DrawUniforms`. The engine binds one entry per
/// instance in the batch at buffer(2); index it with `[[instance_id]]`.
///
/// `model` is the instance's object->world matrix. It is also the natural source of per-instance
/// phase variation — hashing its translation gives each clump its own wind offset without any extra
/// per-instance channel.
struct AtomicDrawUniforms {
    float4x4 model;
    float3x3 normalMatrix;
    float4 clipControl;
};

/// The vertex-stream attributes, mirroring the engine's `VSIn`.
struct AtomicVertexIn {
    float3 position [[attribute(0)]];
    float3 color    [[attribute(1)]];
    float3 normal   [[attribute(2)]];
    float2 uv       [[attribute(3)]];
    float2 uv1      [[attribute(4)]];
    // Authored tangent (`VertexTangent`): xyz along +u, w the bitangent's sign; zero when absent.
    float4 tangent  [[attribute(5)]];
};

/// Everything a displacement is allowed to change, plus the read-only context it needs.
///
/// `position` and `normal` are in **object space** and start at the mesh's values; write them to
/// displace. Everything else is context: the instance's world transform, the frame time in seconds,
/// and the vertex's UVs and color.
struct AtomicVertexDisplacement {
    // --- writable ---
    float3 position;
    float3 normal;
    // --- read-only context ---
    float2 uv;
    float2 uv1;
    float3 color;
    float4x4 model;
    float time;
};

/// A stable per-instance value in `[0, 1)` derived from the instance's world position.
///
/// Use it to phase-shift an animation so instances sharing one mesh and material do not sway in
/// lockstep. Stable across frames because it depends only on the instance transform.
static inline float atomic_instance_phase(float4x4 model) {
    float3 origin = float3(model[3][0], model[3][1], model[3][2]);
    return fract(dot(origin, float3(0.1031, 0.1030, 0.0973)) * 43758.5453);
}

/// Declares a forward vertex entry point named `name` that applies `displaceFunction` in object
/// space and then runs the engine's standard transform.
///
/// `displaceFunction` must have the signature
/// `void f(thread AtomicVertexDisplacement& vertexData, constant ShaderMaterialParameters& params)`.
/// Pass the resulting `name` as `MetalShaderMaterialDefinition.vertexFunctionName`.
///
/// Example:
/// ```metal
/// #include "AtomicVertexShader.h"
///
/// void my_wind(thread AtomicVertexDisplacement& v, constant ShaderMaterialParameters& params) {
///     float stiffness = v.uv.y;                       // 0 at the root, 1 at the tip
///     float phase = atomic_instance_phase(v.model) * 6.2831853;
///     v.position.x += sin(v.time * params.values[0].x + phase) * params.values[0].y * stiffness;
/// }
///
/// ATOMIC_SHADER_MATERIAL_VERTEX(v_my_grass, my_wind)
/// ```
#define ATOMIC_SHADER_MATERIAL_VERTEX(name, displaceFunction)                                      \
vertex ShaderMaterialVertex name(                                                                  \
    AtomicVertexIn in [[stage_in]],                                                                \
    constant ShaderMaterialFrame& frame [[buffer(1)]],                                             \
    device const AtomicDrawUniforms* draws [[buffer(2)]],                                          \
    constant ShaderMaterialParameters& params [[buffer(5)]],                                       \
    uint instanceID [[instance_id]])                                                               \
{                                                                                                  \
    device const AtomicDrawUniforms& D = draws[instanceID];                                        \
    AtomicVertexDisplacement vertexData;                                                           \
    vertexData.position = in.position;                                                             \
    vertexData.normal = in.normal;                                                                 \
    vertexData.uv = in.uv;                                                                         \
    vertexData.uv1 = in.uv1;                                                                       \
    vertexData.color = in.color;                                                                   \
    vertexData.model = D.model;                                                                    \
    vertexData.time = frame.cameraPositionAndTime.w;                                               \
    displaceFunction(vertexData, params);                                                          \
    float4 worldPos = D.model * float4(vertexData.position, 1.0);                                  \
    ShaderMaterialVertex out;                                                                      \
    out.position = frame.viewProj * worldPos;                                                      \
    out.worldPos = worldPos.xyz;                                                                   \
    out.color = in.color;                                                                          \
    out.normal = normalize(D.normalMatrix * vertexData.normal);                                    \
    out.uv = in.uv;                                                                                \
    out.uv1 = in.uv1;                                                                              \
    float3x3 linearModel = float3x3(D.model[0].xyz, D.model[1].xyz, D.model[2].xyz);               \
    float handedness = determinant(linearModel) < 0.0 ? -1.0 : 1.0;                                \
    out.tangent = float4(linearModel * in.tangent.xyz, in.tangent.w * handedness);                 \
    return out;                                                                                    \
}

#endif // ATOMIC_VERTEX_SHADER_H
