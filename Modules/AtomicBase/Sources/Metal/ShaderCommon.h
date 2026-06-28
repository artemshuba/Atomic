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
};

struct VSOut {
    float4 position [[position]];
    float3 worldPos;
    float3 color;
    float3 normal;
    float2 uv;
};

struct FrameUniforms {
    float4x4 viewProj;
    float4 cameraPositionAndTime;
    float4 ambientColorAndLightCount;
    float4 rendererOptions; // x=debug view mode, y=exposure stops, z=tone mapping mode, w=shadowed light index
    float4 environmentLighting; // rgb=linear diffuse irradiance approximation, w=intensity
    float4 environmentSpecularLighting; // rgb=linear specular radiance approximation, w=intensity
    float4x4 shadowCascadeViewProj[4]; // one light view-projection per cascade
    float4 shadowCascadeSplits; // far view-depth of each cascade (x..w)
    float4 shadowCascadeTexelSizes; // world size of one shadow texel per cascade (x..w)
    float4 shadowOptions; // x=enabled, y=texel size, z=constant bias, w=slope bias
    float4 shadowParameters; // x=strength, y=softness texels, z=cascade count, w=normal bias texels
    float4 cameraForward; // xyz = camera forward (world), for view-depth cascade selection
    float4 iblParameters; // x=diffuse IBL, y=specular IBL, z=max specular mip, w=intensity
    float4x4 spotShadowViewProj[4]; // one perspective light view-projection per shadow-casting spot
    float4 spotShadowParams; // x=texel size (1/mapSize), y=spot shadow count, z=world normal offset, w=reserved
    float4 forwardTileOptions; // x=tile size px, y=tile columns, z=tile rows, w=max lights per tile
    float4 fogColorAndDensity; // rgb=linear fog color, w=exponential density
    float4 fogParams; // x=enabled (0/1), y=start distance, z=max opacity, w=reserved
    float4 volumetricParams; // x=enabled, y=scattering, z=absorption, w=anisotropy
    float4 volumetricAmbient; // rgb=ambient in-scatter, w=intensity
    float4 volumetricOptions; // x=max distance, y=sample count, z=height falloff, w=height
    float4 specularAAOptions; // x=enabled, y=strength, z=max roughness increase, w=reserved
};

struct DrawUniforms {
    float4x4 model;
    float3x3 normalMatrix;
};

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
};

// --- Cross-file functions (defined in one .metal, resolved at metallib link time) ---

// Defined in Shaders.metal (forward pass); reused by the IBL prefilter and realistic preview.
float distribution_ggx(float NdotH, float roughness);
float geometry_smith(float NdotV, float NdotL, float roughness);
float3 fresnel_schlick(float cosTheta, float3 F0);

// Exposure + tone mapping for final shaded output. Defined in Shaders.metal; reused by Sky.metal.
float3 apply_view_transform(float3 linearColor, constant FrameUniforms& frame);

// Cascaded directional shadow visibility. Defined in Shadows.metal; called by f_main (Shaders.metal).
float sample_directional_shadow(float3 worldPos,
                                depth2d_array<float> shadowTexture,
                                sampler shadowSampler,
                                constant FrameUniforms& frame,
                                float3 surfaceNormal,
                                float3 lightDir);

// Point-light cube shadow visibility. Defined in Shadows.metal; called by f_main.
float sample_point_shadow(float3 worldPos,
                          float3 lightPosition,
                          float range,
                          uint slice,
                          float softness,
                          texturecube_array<float> pointShadowTexture,
                          sampler pointShadowSampler);

// Spot-light perspective shadow visibility. Defined in Shadows.metal; called by f_main.
float sample_spot_shadow(float3 worldPos,
                         float3 surfaceNormal,
                         float3 lightDir,
                         depth2d_array<float> spotShadowTexture,
                         sampler shadowSampler,
                         constant FrameUniforms& frame,
                         uint slice);
