#pragma once
#include <metal_stdlib>
using namespace metal;

// Shared declarations for the split shader translation units (Forward / Shadows / Sky /
// Environment / EditorOverlays). SwiftPM links all .metal files into one default.metallib, so
// shared structs live here and cross-file helpers are declared here (defined in one .metal file,
// resolved at link time). Keep this lean — only what is genuinely used by more than one file.

constant float pi = 3.14159265359;

// Shared anti-aliased procedural-grid sampling. Used by both the editor viewport helper grid
// and material-backed grid surfaces so line widths/layer precedence stay identical.
static inline float grid_line_alpha(float value, float widthPixels) {
    float derivative = max(fwidth(value), 1e-5);
    float distanceToLine = abs(value - round(value));
    float pixelDistance = distanceToLine / derivative;
    float halfWidth = max(widthPixels, 0.0) * 0.5;
    return 1.0 - smoothstep(halfWidth, halfWidth + 1.0, pixelDistance);
}

static inline float grid_line_alpha(float2 coordinate, float widthPixels) {
    return max(grid_line_alpha(coordinate.x, widthPixels),
               grid_line_alpha(coordinate.y, widthPixels));
}

static inline float grid_axis_alpha(float worldCoordinate, float widthPixels) {
    float derivative = max(fwidth(worldCoordinate), 1e-5);
    float pixelDistance = abs(worldCoordinate) / derivative;
    float halfWidth = max(widthPixels, 0.0) * 0.5;
    return 1.0 - smoothstep(halfWidth, halfWidth + 1.0, pixelDistance);
}

static inline float4 grid_layered_color_alpha(float minor,
                                              float major,
                                              float xAxis,
                                              float zAxis,
                                              float4 minorColorAlpha,
                                              float4 majorColorAlpha,
                                              float4 xAxisColorAlpha,
                                              float4 zAxisColorAlpha) {
    float4 color = minorColorAlpha;
    float alpha = minor;
    if (major > alpha) {
        color = majorColorAlpha;
        alpha = major;
    }
    if (xAxis > alpha) {
        color = xAxisColorAlpha;
        alpha = xAxis;
    }
    if (zAxis > alpha) {
        color = zAxisColorAlpha;
        alpha = zAxis;
    }
    return float4(color.rgb, alpha);
}

// --- Vertex input + shared per-frame/per-draw layouts (must match the Swift GPU*Uniforms) ---

struct VSIn {
    float3 position [[attribute(0)]];
    float3 color    [[attribute(1)]];
    float3 normal   [[attribute(2)]];
    float2 uv       [[attribute(3)]];
    float2 uv1      [[attribute(4)]];
    // Authored tangent (`VertexTangent`): xyz along +u, w the bitangent's sign; zero when the mesh has
    // none.
    float4 tangent  [[attribute(5)]];
};

struct VSOut {
    float4 position [[position]];
    float3 worldPos;
    float3 color;
    float3 normal;
    float2 uv;
    float2 uv1;
    // World-space authored tangent and bitangent sign, or zero: see `surface_tangent_frame`.
    float4 tangent;
};

#include "AtomicLightingABI.h"
#include "AlphaCutout.h"
struct DrawUniforms {
    float4x4 model;
    float3x3 normalMatrix;
    float4 clipControl;              // x=participates in clip (1) / opts out (0); y=cap pass (1/0); zw=reserved
};

// The section cut's two equations as the shadow passes bind them (buffer(3)): the plane and its bound,
// each `(nx, ny, nz, -distance)`; a zero bound is none. Mirrors `GPUSectionCutEquations`.
struct SectionCutEquations {
    float4 plane;
    float4 bound;
};

// Section-cut distance for a plane and its bound: `>= 0` keeps a point, `< 0` cuts it away. A point is
// cut only on the culled side of the plane and, when a bound is set, of the bound too, so the result is
// the larger of the two distances. A zero bound means none (the plane alone decides); a zero plane is no
// cut at all (its distance is 0, which keeps every point).
static inline float section_cut_distance(float4 plane, float4 bound, float3 worldPos) {
    float4 point = float4(worldPos, 1.0);
    float distance = dot(plane, point);
    return all(bound == 0.0) ? distance : max(distance, dot(bound, point));
}

// Section-cut helper: the cut distance of a world point under the frame's clip plane and its bound.
// `>= 0` keeps the fragment; `< 0` is cut away. With no plane set (frame.clipPlane == 0) this is 0 for
// every point, so the `>= 0` keep test always passes and nothing is discarded — the default (no-cut)
// path is unaffected.
static inline float clip_plane_signed_distance(float3 worldPos, constant FrameUniforms& frame) {
    return section_cut_distance(frame.clipPlane, frame.clipBound, worldPos);
}

// --- Portal-backdrop view-ray projections (shared by the raster forward pass and the path
// tracer, so both present the identical backdrop; mirrored on the CPU by
// `PortalBackdropProjection.projectedUV`). `direction` is the camera→surface ray, any length. ---

// Equirectangular camera-direction mapping: azimuth drives U, elevation V, wrapped to [0, 1].
static inline float2 portal_backdrop_equirect_uv(float3 direction) {
    float3 safeDirection = normalize(direction);
    float u = atan2(safeDirection.z, safeDirection.x) / (2.0 * pi) + 0.5;
    float v = asin(clamp(safeDirection.y, -1.0, 1.0)) / pi + 0.5;
    return float2(u, v);
}

// Flattened-direction plane projection: the up-axis component (`axisIndex` 0/1/2) is scaled by
// `upScale` before normalization, then the two remaining components (ascending axis order) index a
// repeating plane scaled by `uvScale`. The classic compressed "cloud plane" sky mapping; the
// returned UV tiles (callers apply fract when sampling).
static inline float2 portal_backdrop_flattened_uv(float3 direction,
                                                  float axisIndex,
                                                  float upScale,
                                                  float uvScale) {
    uint axis = (uint)clamp(axisIndex, 0.0, 2.0);
    float3 d = direction;
    d[axis] *= upScale;
    float len = length(d);
    if (len < 1e-6) {
        return float2(0.0);
    }
    d /= len;
    float2 planar = axis == 0 ? d.yz : (axis == 1 ? d.xz : d.xy);
    return planar * uvScale;
}

// Public custom shader-material parameter ABI. Host fragment functions registered through
// MetalRenderer use this exact layout at fragment buffer(5). Texture slots 18...21 are reserved for
// ShaderMaterial custom textures; MaterialUniforms fallback data remains at fragment buffer(0).
struct ShaderMaterialParameters {
    float4 vector0;
    float4 vector1;
    float4 vector2;
    float4 vector3;
    float4 vector4;
    float4 vector5;
    float4 vector6;
    float4 vector7;
    float4 vector8;
    float4 vector9;
    float4 vector10;
    float4 vector11;
    float4 vector12;
    float4 vector13;
    float4 vector14;
    float4 vector15;
};

// --- Cross-file functions (defined in one .metal, resolved at metallib link time) ---

// Defined in Shaders.metal (forward pass); reused by the IBL prefilter and path tracer.
float distribution_ggx(float NdotH, float roughness);
float geometry_smith(float NdotV, float NdotL, float roughness);
float fresnel_f90(float3 F0);
float3 fresnel_schlick(float cosTheta, float3 F0);

// Exposure + tone mapping for final shaded output. Defined in Shaders.metal; reused by Sky.metal.
float3 apply_view_transform(float3 linearColor, constant FrameUniforms& frame);

// Cascaded directional shadow visibility, before (`directional_shadow_visibility`) and after the shadow's strength.
// Defined in Shadows.metal; called by f_main (Shaders.metal).
// Every shadow sampler takes the screen pixel (fragCoord.xy) that seeds its PCF disk rotation.
float directional_shadow_visibility(float3 worldPos,
                                    depth2d_array<float> shadowTexture,
                                    sampler shadowSampler,
                                    constant FrameUniforms& frame,
                                    float3 surfaceNormal,
                                    float3 lightDir,
                                    float2 pixel);
float sample_directional_shadow(float3 worldPos,
                                depth2d_array<float> shadowTexture,
                                sampler shadowSampler,
                                constant FrameUniforms& frame,
                                float3 surfaceNormal,
                                float3 lightDir,
                                float2 pixel);

// Point-light cube shadow visibility. Defined in Shadows.metal; called by f_main.
float sample_point_shadow(float3 worldPos,
                          float3 surfaceNormal,
                          float3 lightPosition,
                          float range,
                          uint slice,
                          constant FrameUniforms& frame,
                          texturecube_array<float> pointShadowTexture,
                          sampler pointShadowSampler,
                          float2 pixel);

// Spot-light perspective shadow visibility. Defined in Shadows.metal; called by f_main.
float sample_spot_shadow(float3 worldPos,
                         float3 surfaceNormal,
                         float3 lightDir,
                         depth2d_array<float> spotShadowTexture,
                         sampler shadowSampler,
                         constant FrameUniforms& frame,
                         uint slice,
                         float2 pixel);

// Area-light shadow-map fallback: PCSS on the spot-like rect-center projection. Defined in
// Shadows.metal; called by the area-light branch in f_main / shade_surface.
float sample_spot_shadow_pcss(float3 worldPos,
                              float3 surfaceNormal,
                              float3 lightDir,
                              depth2d_array<float> spotShadowTexture,
                              sampler shadowSampler,
                              constant FrameUniforms& frame,
                              uint slice,
                              float sourceRadiusCoefficient,
                              float2 pixel);
