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
};

struct VSOut {
    float4 position [[position]];
    float3 worldPos;
    float3 color;
    float3 normal;
    float2 uv;
    float2 uv1;
};

struct MaterialUniforms {
    float4 color;
    float4 flags; // x=hasDiffuse, y=hasSpecular, z=hasNormal, w=lightingEnabled
    float4 extra; // x=isEmissive, y=usesVertexColor, z=hasRoughness, w=hasMetallic
    float4 surface; // x=roughness, y=metallic, z=specularStrength, w=shininess
    float4 emission; // rgb=linear emission color, w=strength
    float4 clearcoat; // x=amount, y=roughness, zw=reserved
    float4 sheen; // rgb=linear tint, w=amount
    float4 anisotropy; // x=amount, y=rotation radians, z=sheen roughness, w=reserved
    float4 subsurface; // rgb=linear scattering color, w=amount
    float4 transmissionOptions; // x=ior, y=thickness, z=attenuation distance, w=reserved
    float4 attenuation; // rgb=linear attenuation color, w=reserved
    float4 textureOptions; // x=hasAmbientOcclusion, y=hasORM, z=hasDisplacement, w=transmission
    float4 uvTransform; // xy=offset, zw=scale
    float4 textureFactors; // x=roughness, y=metallic, z=aoStrength, w=displacementScale
    float4 procedural; // x=grid enabled, y=spacing, z=major interval, w=reserved
    float4 gridMinorColorAlpha;
    float4 gridMajorColorAlpha;
    float4 gridXAxisColorAlpha;
    float4 gridZAxisColorAlpha;
    float4 gridLineOptions; // x=minor px, y=major px, z=axis px, w=reserved
    float4 gridFade; // x=start distance, y=end distance, zw=reserved
    float4 backdropOptions; // x=enabled, y=projection, z=depth behavior, w=layer count
    float4 backdropLayer0Transform; // xy=offset, zw=scale
    float4 backdropLayer0ScrollOpacity; // xy=scroll velocity, z=opacity, w=has texture
    float4 backdropLayer1Transform; // xy=offset, zw=scale
    float4 backdropLayer1ScrollOpacity; // xy=scroll velocity, z=opacity, w=has texture
    float4 emissionTextureOptions; // x=has emission texture, y=baked-lighting layer count [0,4], z=emission daylight suppression, w=reserved
    float4 lightLayerWeights; // per-layer scalar weights for the baked-lighting layers (x=layer0 … w=layer3)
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
    float4 atmosphereEnabledRadii;   // x=enabled, y=bottom radius, z=top radius, w=intensity
    float4 atmosphereRayleigh;       // rgb=Rayleigh scattering, w=Rayleigh scale height
    float4 atmosphereMie;            // x=Mie scattering, y=Mie scale height, z=anisotropy g, w=Mie extinction
    float4 atmospherePlanetCenter;   // xyz=planet center (world), w unused
    float4 volumetricRender;         // x=raymarch jitter strength (0=centered steps), yzw=reserved
    float4 clipPlane;                // section cut equation (nx,ny,nz,-distance); keep if dot(clipPlane,float4(worldPos,1))>=0. .zero disables.
    float4 clipCapColorAndEnabled;   // rgb=linear cap color, w=cut enabled (1/0)
    float4 rtShadowOptions;          // x=RT shadow mask active (0/1), y=mask layer count, zw=reserved
    float4 viewTransformOptions;     // x=defer view transform to post (1=write scene-referred HDR, skip exposure+tonemap), yzw=reserved
    float4 ssgiOptions;              // x=SSGI injection active (0/1), y=intensity, zw=1/viewport size px (texture(26) = irradiance+confidence)
    float4 spotShadowAreaRadii;      // per spot-shadow slice: area-light PCSS source-radius coefficient; zero = ordinary spot PCF
};

struct DrawUniforms {
    float4x4 model;
    float3x3 normalMatrix;
    float4 clipControl;              // x=participates in clip (1) / opts out (0); y=cap pass (1/0); zw=reserved
};

// Section-cut helper: signed distance of a world point to the frame's clip plane. `>= 0` keeps the
// fragment (the plane normal points toward the kept half-space); `< 0` is cut away. With no plane set
// (frame.clipPlane == 0) this is exactly 0 for every point, so the `>= 0` keep test always passes and
// nothing is discarded — the default (no-cut) path is unaffected.
static inline float clip_plane_signed_distance(float3 worldPos, constant FrameUniforms& frame) {
    return dot(frame.clipPlane, float4(worldPos, 1.0));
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

// Area-light shadow-map fallback: PCSS on the spot-like rect-center projection. Defined in
// Shadows.metal; called by the area-light branch in f_main / shade_surface.
float sample_spot_shadow_pcss(float3 worldPos,
                              float3 surfaceNormal,
                              float3 lightDir,
                              depth2d_array<float> spotShadowTexture,
                              sampler shadowSampler,
                              constant FrameUniforms& frame,
                              uint slice,
                              float sourceRadiusCoefficient);
