//
//  Shaders.metal
//  AtomicFoundation
//
//  Created by Artem Shuba on 31/08/2025.
//

#include "ShaderCommon.h"
#include "IndirectShare.h"

// Forward raster pass for regular scene meshes. This file owns material evaluation, PBR direct
// lighting, IBL, debug views, and material-backed procedural grids. Keep host/editor-only helpers
// out of this file; they belong in EditorOverlays.metal or higher-level Swift code.

vertex VSOut v_main(VSIn in                  [[stage_in]],
                    constant FrameUniforms& F [[buffer(1)]],
                    device const DrawUniforms* draws [[buffer(2)]],
                    uint instanceID [[instance_id]])
{
    device const DrawUniforms& D = draws[instanceID];
    VSOut out;
    float4 worldPos = D.model * float4(in.position, 1.0);
    out.position = F.viewProj * worldPos;
    out.worldPos = worldPos.xyz;
    out.color = in.color;
    out.normal = normalize(D.normalMatrix * in.normal);
    out.uv = in.uv;
    out.uv1 = in.uv1;

    // The tangent moves with the model's linear part; a mirroring transform flips the bitangent.
    float3x3 linearModel = float3x3(D.model[0].xyz, D.model[1].xyz, D.model[2].xyz);
    float handedness = determinant(linearModel) < 0.0 ? -1.0 : 1.0;
    out.tangent = float4(linearModel * in.tangent.xyz, in.tangent.w * handedness);
    return out;
}

// GPU mirror of Swift `MaterialUniforms`. Channel packing is deliberate: adding fields here
// changes every draw-call payload, so prefer material variants before growing this for features
// that only one specialized material uses.
struct SceneLight {
    float4 positionAndType;     // xyz=world position, w=0 point / 1 directional / 2 spot
    float4 directionAndRange;   // xyz=world direction light travels, w=range
    float4 colorAndIntensity;   // rgb=color, w=intensity
    float4 shadowData;          // x=point cube slice (-1=none), y=spot map slice (-1=none),
                                // z=cos(inner cone), w=cos(outer cone)
    float4 volumetricData;      // x=participates in volumetrics (0/1), y=volumetric multiplier,
                                // z=distance falloff mode (0=smooth window, 1=linear), w=lighting channels (0=all)
    float4 rtShadowData;        // x=RT shadow-mask layer (-1=none, uses shadow map); point: yzw=shade transmittance
    float4 areaTangentAndHalfWidth; // area rect (type 3): xyz=world tangent (width axis), w=half-width; point: shade axis, edge
    float4 areaData;            // area rect (type 3): x=half-height, y=two-sided (0/1); point: xy=shade openings; zw=reserved
};

constant uint debugViewAlbedo = 1;
constant uint debugViewNormals = 2;
constant uint debugViewUV = 3;
constant uint debugViewLightingOnly = 4;
constant uint debugViewShadows = 5;
constant uint debugViewRoughness = 6;
constant uint debugViewMetallic = 7;
constant uint debugViewSpecular = 8;
constant uint debugViewAmbientOcclusion = 9;
constant uint toneMappingReinhard = 1;
constant uint toneMappingACESApproximation = 2;
constant uint toneMappingACESApproximationNormalized = 3;
constant uint toneMappingHighlightRolloff = 4;
// `pi` is shared via ShaderCommon.h; the forward-lighting budgets come from AtomicLightingABI.h (via
// ShaderCommon.h) so this file and the public AtomicSurfaceShader.h can no longer disagree about them.

// Derivative-based TBN calculation (Perturb Normal)
// http://www.thetenthplanet.de/archives/1180
float3x3 cotangent_frame(float3 N, float3 p, float2 uv) {
    // get edge vectors of the pixel triangle
    float3 dp1 = dfdx(p);
    float3 dp2 = dfdy(p);
    float2 duv1 = dfdx(uv);
    float2 duv2 = dfdy(uv);
    
    // solve the linear system
    float3 dp2perp = cross(dp2, N);
    float3 dp1perp = cross(N, dp1);
    float3 T = dp2perp * duv1.x + dp1perp * duv2.x;
    float3 B = dp2perp * duv1.y + dp1perp * duv2.y;
    
    // construct a scale-invariant frame
    float magnitudeSquared = max(dot(T,T), dot(B,B));
    // Missing/constant UVs provide no tangent directions. Do not turn zero derivatives into
    // NaNs via 0 * rsqrt(0); height relief then keeps UVs/geometric normals unchanged.
    if (!(magnitudeSquared > 0.0) || !isfinite(magnitudeSquared)) {
        return float3x3(float3(0.0), float3(0.0), N);
    }
    float invmax = rsqrt(magnitudeSquared);
    return float3x3(T * invmax, B * invmax, N);
}

// atomic-feature: geometry.vertex_tangents
// The tangent frame for normal maps, relief and anisotropy: the
// authored vertex tangent made orthogonal to N where the mesh has one, else the frame derived from
// the UVs. `vertexTangent` is world space, w the bitangent's sign; zero means "not authored".
float3x3 surface_tangent_frame(float3 N, float4 vertexTangent, float3 p, float2 uv) {
    float authoredSquared = dot(vertexTangent.xyz, vertexTangent.xyz);
    float3 T = vertexTangent.xyz - N * dot(N, vertexTangent.xyz);
    float lengthSquared = dot(T, T);
    // A tangent within about half a degree of N gives no direction; derive the frame instead.
    if (authoredSquared > 0.0 && lengthSquared > authoredSquared * 1e-4 && isfinite(lengthSquared)) {
        T *= rsqrt(lengthSquared);
        float bitangentSign = vertexTangent.w < 0.0 ? -1.0 : 1.0;
        return float3x3(T, cross(N, T) * bitangentSign, N);
    }

    return cotangent_frame(N, p, uv);
}

// The vertex tangent in the material's UV space: a material's negative UV scale mirrors the map,
// so the tangent turns with x and the bitangent with y.
float4 material_space_tangent(float4 vertexTangent, float2 uvScale) {
    float2 flips = sign(uvScale);
    return float4(vertexTangent.xyz * flips.x, vertexTangent.w * flips.x * flips.y);
}

// Convert authored sRGB values to linear before lighting math. Texture samples from
// sRGB Metal textures are decoded by hardware, but vertex colors are plain attributes.
float3 srgb_to_linear(float3 color) {
    float3 low = color / 12.92;
    float3 high = pow((color + 0.055) / 1.055, float3(2.4));
    return select(high, low, color <= float3(0.04045));
}

float3 aces_fitted_approximation(float3 color) {
    // Narkowicz 2015 ACES approximation for viewport display, not a full ACES pipeline.
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return saturate((color * (a * color + b)) / (color * (c * color + d) + e));
}

// White-normalized variant of the same Narkowicz rational: the curve is divided by its own value at
// the ACES white point (11.2) so it reaches display white *there* instead of crossing 1.0 near input
// 7.2. Without the normalization every value above ~7.2 saturates onto one flat plateau, and a smooth
// highlight ramp — a specular lobe, a bloom core — grows a hard visible edge at the plateau boundary.
// After it, the ramp keeps climbing to 11.2 where the curve is nearly flat, so white is approached
// gradually. Mirrored verbatim in AtomicSurfaceShader.h and PostProcess.metal; keep the three in sync.
float3 aces_fitted_approximation_normalized(float3 color) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    const float whitePoint = 11.2;
    // Compile-time constant: curve(11.2) ≈ 1.011630.
    const float whiteScale = (whitePoint * (a * whitePoint + b))
                           / (whitePoint * (c * whitePoint + d) + e);
    float3 mapped = (color * (a * color + b)) / (color * (c * color + d) + e);
    return saturate(mapped / whiteScale);
}

float3 apply_view_transform(float3 linearColor, constant FrameUniforms& frame) {
    // HDR render-space ordering: when the view transform is deferred to the post
    // composite (frame.viewTransformOptions.x >= 0.5), world-content writers (forward, sky,
    // particles, section-cut caps) emit scene-referred linear HDR unchanged. Exposure + tone
    // mapping are then applied once, at the end of the post composite, after temporal (TAA) and
    // screen-space GI accumulation and after weighted-OIT compose — so all of those happen in HDR.
    // With the flag clear (the default) each writer tone-maps inline, byte-identical to before.
    if (frame.viewTransformOptions.x >= 0.5) {
        return max(linearColor, float3(0.0));
    }
    uint toneMappingMode = (uint)round(frame.rendererOptions.z);
    float exposureMultiplier = exp2(clamp(frame.rendererOptions.y, -10.0, 10.0));
    float3 exposedColor = max(linearColor, float3(0.0)) * exposureMultiplier;

    if (toneMappingMode == toneMappingReinhard) {
        return exposedColor / (exposedColor + float3(1.0));
    }

    if (toneMappingMode == toneMappingACESApproximation) {
        return aces_fitted_approximation(exposedColor);
    }

    if (toneMappingMode == toneMappingACESApproximationNormalized) {
        return aces_fitted_approximation_normalized(exposedColor);
    }

    if (toneMappingMode == toneMappingHighlightRolloff) {
        return atomic_highlight_rolloff(exposedColor);
    }

    return exposedColor;
}



float distribution_ggx(float NdotH, float roughness) {
    // Written as (1 - cos²) + α²·cos² so the peak keeps its precision: with the 0.04 alpha floor, D at
    // N·H = 1 is 1 / (π α²) ≈ 199, and the denominator never drops below α² > 0, so no clamp is needed
    // (an earlier 1e-4 clamp on π·denom² cut that peak to 16 for every alpha under ≈ 0.075).
    float alpha = max(roughness, 0.04);
    float alpha2 = alpha * alpha;
    float cos2 = saturate(NdotH * NdotH);
    float denom = (1.0 - cos2) + alpha2 * cos2;
    return alpha2 / (pi * denom * denom);
}


float geometry_schlick_ggx(float NdotV, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    return NdotV / max(NdotV * (1.0 - k) + k, 0.0001);
}

float geometry_smith(float NdotV, float NdotL, float roughness) {
    return geometry_schlick_ggx(NdotV, roughness) * geometry_schlick_ggx(NdotL, roughness);
}

// Schlick Fresnel with a reflectance at grazing angles of `fresnel_f90(F0)`: a surface reflecting under 2% at
// normal incidence (specularStrength below 0.25) reflects proportionally less at grazing too, so
// specularStrength 0 is Lambert rather than a black rim of mirror. Same rule as UE and Filament.
float fresnel_f90(float3 F0) {
    return saturate(50.0 * dot(F0, float3(1.0 / 3.0)));
}

float3 fresnel_schlick(float cosTheta, float3 F0) {
    float clamped = saturate(1.0 - cosTheta);
    return F0 + (fresnel_f90(F0) - F0) * pow(clamped, 5.0);
}


float3 perpendicular_direction(float3 direction) {
    float3 reference = abs(direction.y) < 0.9 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    return normalize(cross(reference, direction));
}



// Blends a procedural XZ grid into the material base color before lighting. Because the grid is
// part of the same fragment as the surface, it shares the surface depth value and cannot z-fight
// with the filled ground plane. The tradeoff is intentional: grid lines are lit and shadowed like
// the surface, unlike the unlit transparent viewport overlay grid.
static void apply_procedural_grid(thread float4& baseColor,
                                  float3 worldPosition,
                                  float3 cameraPosition,
                                  constant MaterialUniforms& material) {
    if (material.procedural.x <= 0.5) {
        return;
    }

    float spacing = max(material.procedural.y, 1e-4);
    float majorEvery = max(material.procedural.z, 1.0);
    float2 world = worldPosition.xz;

    float minor = grid_line_alpha(world / spacing, material.gridLineOptions.x) * material.gridMinorColorAlpha.a;
    float major = grid_line_alpha(world / (spacing * majorEvery), material.gridLineOptions.y) * material.gridMajorColorAlpha.a;
    // Axis highlights use the non-periodic distance to the world origin (grid_axis_alpha), matching
    // the viewport overlay grid: one X line at z == 0 and one Z line at x == 0, not every grid line.
    float xAxis = grid_axis_alpha(world.y, material.gridLineOptions.z) * material.gridXAxisColorAlpha.a;
    float zAxis = grid_axis_alpha(world.x, material.gridLineOptions.z) * material.gridZAxisColorAlpha.a;

    float4 gridSample = grid_layered_color_alpha(minor,
                                                 major,
                                                 xAxis,
                                                 zAxis,
                                                 material.gridMinorColorAlpha,
                                                 material.gridMajorColorAlpha,
                                                 material.gridXAxisColorAlpha,
                                                 material.gridZAxisColorAlpha);

    if (material.gridFade.y > material.gridFade.x) {
        float cameraDistance = length(worldPosition - cameraPosition);
        gridSample.a *= 1.0 - smoothstep(material.gridFade.x, material.gridFade.y, cameraDistance);
    }

    float alpha = saturate(gridSample.a);
    baseColor.rgb = mix(baseColor.rgb, gridSample.rgb, alpha);
}

// Backdrop projection dispatch: backdropOptions.y selects the mapping (0 = equirectangular camera
// direction, 1 = flattened-direction plane with parameters in the reused `procedural` lane). The
// projection math itself lives in ShaderCommon.h, shared verbatim with the path tracer.
static float2 portal_backdrop_project(float3 direction, constant MaterialUniforms& material) {
    if (material.backdropOptions.y > 0.5) {
        return portal_backdrop_flattened_uv(direction,
                                            material.procedural.x,
                                            material.procedural.y,
                                            material.procedural.z);
    }
    return portal_backdrop_equirect_uv(direction);
}

static float4 sample_portal_backdrop_layer(texture2d<float> layerTexture,
                                           sampler textureSampler,
                                           float2 baseUV,
                                           float time,
                                           float4 transform,
                                           float4 scrollOpacity) {
    if (scrollOpacity.w <= 0.5 || scrollOpacity.z <= 0.0) {
        return float4(0.0);
    }

    float2 uv = fract(baseUV * transform.zw + transform.xy + scrollOpacity.xy * time);
    float4 sample = layerTexture.sample(textureSampler, uv);
    sample.a *= saturate(scrollOpacity.z);
    return sample;
}

static float4 evaluate_portal_backdrop(float3 worldPosition,
                                       constant FrameUniforms& frame,
                                       constant MaterialUniforms& material,
                                       texture2d<float> layer0Texture,
                                       texture2d<float> layer1Texture,
                                       sampler textureSampler) {
    float3 direction = worldPosition - frame.cameraPositionAndTime.xyz;
    if (dot(direction, direction) < 1e-8) {
        direction = frame.cameraForward.xyz;
    }

    float2 uv = portal_backdrop_project(direction, material);
    // Animation clock: renderer wall-time by default, or the host-supplied manual phase (reused
    // gridFade lane) — a pure function of the phase, so a paused host clock renders byte-identical
    // consecutive frames.
    float time = material.gridFade.x > 0.5 ? material.gridFade.y : frame.cameraPositionAndTime.w;
    float4 color = material.color;

    float4 layer0 = sample_portal_backdrop_layer(layer0Texture,
                                                 textureSampler,
                                                 uv,
                                                 time,
                                                 material.backdropLayer0Transform,
                                                 material.backdropLayer0ScrollOpacity);
    color.rgb = mix(color.rgb, layer0.rgb, layer0.a);

    float4 layer1 = sample_portal_backdrop_layer(layer1Texture,
                                                 textureSampler,
                                                 uv,
                                                 time,
                                                 material.backdropLayer1Transform,
                                                 material.backdropLayer1ScrollOpacity);
    color.rgb = mix(color.rgb, layer1.rgb, layer1.a);
    color.a = 1.0;
    return color;
}

static float sample_height_map(texture2d<float> displacementTexture,
                               sampler textureSampler,
                               float2 uv) {
    return saturate(displacementTexture.sample(textureSampler, uv).r);
}

// Shader-only height relief. This intentionally does not move geometry: silhouettes, shadow
// casters, picking, and ray-tracing acceleration structures still use the source mesh.
static float2 apply_parallax_height(float2 uv,
                                    float3 surfaceNormal,
                                    float4 vertexTangent,
                                    float3 worldPosition,
                                    float3 cameraPosition,
                                    texture2d<float> displacementTexture,
                                    sampler textureSampler,
                                    float displacementScale) {
    float3x3 TBN = surface_tangent_frame(surfaceNormal, vertexTangent, -worldPosition, uv);
    float3 viewDirection = normalize(cameraPosition - worldPosition);
    float3 tangentView = normalize(transpose(TBN) * viewDirection);
    float viewDepth = max(abs(tangentView.z), 0.2);
    float signedHeight = sample_height_map(displacementTexture, textureSampler, uv) - 0.5;
    return uv - (tangentView.xy / viewDepth) * signedHeight * displacementScale;
}

// Cheap bump fallback for height-only materials. If a normal map exists, it remains authoritative
// because combining authored normal and derived height normals correctly needs a stronger material
// pipeline than this realtime preview path currently owns.
static float3 height_bump_normal(float3 surfaceNormal,
                                 float4 vertexTangent,
                                 float3 worldPosition,
                                 float2 uv,
                                 texture2d<float> displacementTexture,
                                 sampler textureSampler,
                                 float displacementScale) {
    float width = max(float(displacementTexture.get_width()), 1.0);
    float height = max(float(displacementTexture.get_height()), 1.0);
    float2 texel = 1.0 / float2(width, height);
    float hL = sample_height_map(displacementTexture, textureSampler, uv - float2(texel.x, 0.0));
    float hR = sample_height_map(displacementTexture, textureSampler, uv + float2(texel.x, 0.0));
    float hD = sample_height_map(displacementTexture, textureSampler, uv - float2(0.0, texel.y));
    float hU = sample_height_map(displacementTexture, textureSampler, uv + float2(0.0, texel.y));
    float bumpStrength = min(displacementScale * 25.0, 2.5);
    float3 tangentNormal = normalize(float3((hL - hR) * bumpStrength,
                                            (hD - hU) * bumpStrength,
                                            1.0));
    float3x3 TBN = surface_tangent_frame(surfaceNormal, vertexTangent, -worldPosition, uv);
    return normalize(TBN * tangentNormal);
}



// MARK: - Fragment Shader

// Main shaded material evaluator. Texture channel precedence matches the asset/material
// contract: separate AO/roughness/metallic maps override the matching packed ORM channel when
// present.
// Engine forward PBR lighting composition (shade_surface + its private helpers), shared verbatim with
// host surface shaders via AtomicShaderMaterial.h so both light identically. Included here after the
// forward pass leaf helpers (BRDF, tone map, portal/parallax) and ShaderCommon.h shadow decls are in scope.
//
// Discard contract: this evaluator never calls `discard_fragment()` itself. It reports a fragment the
// caller must drop through `rejected` — one on the culled side of the section plane (`clipped`) or an
// alpha-cutout texel below its threshold — and returns early without shading it. Each fragment entry
// point then issues exactly one `discard_fragment()`. With the section-plane discard as a separate,
// earlier call, the GPU wrote the depth of fragments the later texture-dependent cutout discard
// rejected: a fully transparent card still occluded every surface drawn after it, leaving holes that
// showed whatever was drawn before (see
// `AlphaCutoutTests.testRasterMaskedTexelsDoNotOccludeSurfacesDrawnAfterThem`).
#include "AtomicForwardShading.h"
// World-space triplanar texture mapping (`MaterialTextureMapping.worldTriplanar`): each map is sampled on
// the three axis planes, x-facing through world (z, y), y-facing through (x, z), z-facing through (x, y),
// in the material's UV transform, and blended by the geometric normal to the fourth power — the mapping
// procedural surface shaders use, so a bake of one draws where its shader drew. The y-facing plane may be turned
// about the vertical (`MaterialUVTransform.horizontalRotation`: a floor laid at an angle); its maps' u then runs
// along (cos, sin) of the turn in world (x, z).
struct TriplanarMapping {
    float2 uvX;
    float2 uvY;
    float2 uvZ;
    float3 weights;
    /// Cosine and sine of the y-facing plane's turn.
    float2 turnY;
};

/// World (x, z) in the turned y-facing plane's frame: along its u and its v.
static float2 triplanar_into_turned_plane(float2 xz, float2 turn) {
    return float2(turn.x * xz.x + turn.y * xz.y, turn.x * xz.y - turn.y * xz.x);
}

/// A vector in the turned y-facing plane's frame (along u, along v) back in world (x, z).
static float2 triplanar_out_of_turned_plane(float2 uv, float2 turn) {
    return float2(turn.x * uv.x - turn.y * uv.y, turn.y * uv.x + turn.x * uv.y);
}

static TriplanarMapping triplanar_mapping(float3 worldPos, float3 geometricNormal, float4 uvTransform,
                                          float2 horizontalTurn) {
    TriplanarMapping mapping;
    mapping.turnY = horizontalTurn;
    mapping.uvX = worldPos.zy * uvTransform.zw + uvTransform.xy;
    mapping.uvY = triplanar_into_turned_plane(worldPos.xz, mapping.turnY) * uvTransform.zw + uvTransform.xy;
    mapping.uvZ = worldPos.xy * uvTransform.zw + uvTransform.xy;
    float3 weights = pow(abs(geometricNormal), float3(4.0));
    mapping.weights = weights / max(weights.x + weights.y + weights.z, 1e-5);
    return mapping;
}

/// Where a part with seed `seed` (the fraction of its `uv1.x`) starts on tiling maps, 0...1 each way.
static float2 part_texture_offset(float packedSeed) {
    float seed = fract(packedSeed);
    return fract(float2(sin(seed * 127.1 + 0.3) * 43758.5453, sin(seed * 311.7 + 1.7) * 24634.6345));
}

/// Parts store their depth in `uv1.y` offset by 8 m (`BoxMeshBuilder.partDepthOffset`); below half of it, a
/// mesh has no part frame and `uv1` holds something else.
constant float partDepthOffset = 8.0;

/// What a point's depth adds to its place across the maps, metres: the maps lie across a part's width, so
/// on its edges, where the width does not change, they go on through the thickness. An end, which looks
/// down the grain, keeps the width alone.
static float part_edge_wrap(float packedDepth, float3 normal, float3 grain) {
    if (packedDepth < partDepthOffset * 0.5) {
        return 0.0;
    }
    float endGrain = smoothstep(0.6, 0.9, abs(dot(normal, grain)) / max(length(grain), 1e-5));
    return (packedDepth - partDepthOffset) * (1.0 - endGrain);
}

/// A material map at `uv`, or blended over the three planes when `triplanar`.
static float4 sample_material_map(texture2d<float> map, sampler textureSampler, float2 uv,
                                  bool triplanar, TriplanarMapping mapping) {
    if (!triplanar) {
        return map.sample(textureSampler, uv);
    }
    return map.sample(textureSampler, mapping.uvX) * mapping.weights.x
        + map.sample(textureSampler, mapping.uvY) * mapping.weights.y
        + map.sample(textureSampler, mapping.uvZ) * mapping.weights.z;
}

/// A tangent-space normal map read through `uv`, unpacked; Z rebuilt for a two-channel map.
static float3 unpack_normal_map(texture2d<float> map, sampler textureSampler, float2 uv, bool twoChannel) {
    float3 normal = map.sample(textureSampler, uv).rgb * 2.0 - 1.0;
    if (twoChannel) {
        normal.z = sqrt(saturate(1.0 - dot(normal.xy, normal.xy)));
    }
    return normal;
}

/// A tangent-space normal map applied triplanar (whiteout blend): each plane's map is tangent +u, bitangent
/// +v, normal out of the plane, so its x and y add to the world normal's two in-plane components.
static float3 triplanar_normal(texture2d<float> map, sampler textureSampler, TriplanarMapping mapping,
                               float3 geometricNormal, bool twoChannel) {
    float3 normalX = unpack_normal_map(map, textureSampler, mapping.uvX, twoChannel);
    float3 normalY = unpack_normal_map(map, textureSampler, mapping.uvY, twoChannel);
    float3 normalZ = unpack_normal_map(map, textureSampler, mapping.uvZ, twoChannel);
    normalX = float3(normalX.xy + geometricNormal.zy, abs(normalX.z) * geometricNormal.x);
    normalY = float3(triplanar_out_of_turned_plane(normalY.xy, mapping.turnY) + geometricNormal.xz,
                     abs(normalY.z) * geometricNormal.y);
    normalZ = float3(normalZ.xy + geometricNormal.xy, abs(normalZ.z) * geometricNormal.z);
    return normalize(normalX.zyx * mapping.weights.x + normalY.xzy * mapping.weights.y
                     + normalZ.xyz * mapping.weights.z);
}

// MARK: Triplanar parallax occlusion

// Parallax occlusion for triplanar maps: the height map's relief marched along the view on each plane, so deep
// relief (bouclé's pebbles) stands out of the surface and hides what lies behind it, and the key light marched
// from the point found, so the relief shades itself. The marches fade out where a pixel covers several texels:
// there the relief is finer than the march could show, and its cost would be wasted. Every floor and wall pays
// for it, so each march takes only the samples it can show: the view march about one a pixel of the relief's
// shift on screen, the shadow march about one a texel of its reach, all at one mip level a plane.

/// View-march layers the view's angle allows, face-on and at grazing angles.
constant float parallaxMinimumSteps = 8.0;
constant float parallaxMaximumSteps = 32.0;
/// View-march layers per screen pixel the relief's full depth shifts the image, and the fewest a march takes.
constant float parallaxStepsPerPixel = 1.0;
constant float parallaxFewestSteps = 4.0;
/// Shift of the relief's full depth on screen, pixels, below which the view is not marched.
constant float parallaxMinimumShiftPixels = 0.25;
/// Texels per pixel over which the march fades out.
constant float2 parallaxFadeTexels = float2(3.0, 8.0);
/// Most taps the material sampler's anisotropic filter spreads along a footprint (its `maxAnisotropy`).
constant float parallaxAnisotropy = 8.0;
/// Plane weight below which a plane is not marched (its share of the blend is too small to see).
constant float parallaxMinimumWeight = 0.02;
/// Light-ward samples of the self-shadow march at most and at least, and how sharply relief above the ray
/// darkens it.
constant float parallaxShadowSteps = 8.0;
constant float parallaxShadowMinimumSteps = 2.0;
constant float parallaxShadowSharpness = 6.0;
/// How much less a blocker darkens at the ray's far end than at its start (8 / 9: the weight of the last of
/// eight samples once stood at a ninth).
constant float parallaxShadowFalloff = 8.0 / 9.0;
/// Reach of the shadow ray across the map, in texels, below which it is not marched.
constant float parallaxShadowMinimumReachTexels = 0.5;
/// Shallowest view or light angle (cosine) the march works at; flatter rays are clamped to it.
constant float parallaxMinimumCosine = 0.15;
/// Relief depth, in texels, below which no march runs.
constant float parallaxMinimumDepthTexels = 1.0;

/// The depth (`1 - height`) of the height map at `uv`, sampled at mip level `lod`.
static float parallax_depth(texture2d<float> heightMap, sampler textureSampler, float2 uv, float lod) {
    return 1.0 - saturate(heightMap.sample(textureSampler, uv, level(lod)).r);
}

/// The mip level a plane's marches read, once for all their samples: the level the sampler's anisotropic
/// filter would pick for the pixel's footprint (`dx`, `dy`, in UV units), its longer axis cut by the most
/// taps the filter spreads along it, but read with one tap.
static float parallax_level(float2 dx, float2 dy, float width) {
    float2 axes = float2(length(dx), length(dy)) * width;
    float major = max(axes.x, axes.y);
    float minor = min(axes.x, axes.y);
    return max(log2(max(minor, major / parallaxAnisotropy)), 0.0);
}

/// The key light's share at `hit`, `hitDepth` down the relief, once relief standing above the ray from it towards
/// `light` (in the plane's frame) has darkened it, softly; `scale` is the marched relief's depth in UV units. The
/// ray's reach across the map sets its samples, about one a texel: from near the relief's top, or under a high
/// light, it ends within a texel and nothing can stand above it.
static float parallax_shadow(float2 hit, float hitDepth, float lod, float3 light, float scale, float fade,
                             texture2d<float> heightMap, sampler textureSampler) {
    if (light.z <= 0.0) {
        return 1.0;
    }
    float hitHeight = 1.0 - hitDepth;
    float2 reach = light.xy / max(light.z, parallaxMinimumCosine) * scale * (1.0 - hitHeight);
    float reachTexels = length(reach) * float(heightMap.get_width());
    if (reachTexels < parallaxShadowMinimumReachTexels) {
        return 1.0;
    }

    float steps = clamp(ceil(reachTexels), parallaxShadowMinimumSteps, parallaxShadowSteps);
    float blocked = 0.0;
    for (float step = 1.0; step <= steps; step += 1.0) {
        float along = step / steps;
        float rayHeight = hitHeight + (1.0 - hitHeight) * along;
        float relief = 1.0 - parallax_depth(heightMap, textureSampler, hit + reach * along, lod);
        // Nearer relief darkens more: the weight falls along the ray as it did over the full eight samples.
        blocked = max(blocked, (relief - rayHeight) * (1.0 - along * parallaxShadowFalloff));
    }
    return mix(1.0, 1.0 - saturate(blocked * parallaxShadowSharpness), fade);
}

/// How far the relief's full depth shifts the image along `view` (in the plane's frame), in screen pixels: the
/// UV shift at the bottom of `scale` carried back through the inverse of the UV's screen derivatives.
static float parallax_shift_pixels(float2 dx, float2 dy, float3 view, float scale) {
    float2 shift = view.xy / max(view.z, parallaxMinimumCosine) * scale;
    float determinant = dx.x * dy.y - dy.x * dx.y;
    float2 pixels = float2(dy.y * shift.x - dy.x * shift.y, dx.x * shift.y - dx.y * shift.x);
    return length(pixels) / max(abs(determinant), 1e-20);
}

/// The point where the ray along `view` (in the plane's frame) first falls below the relief of depth `scale`
/// (UV units) under `uv`: stepped layer by layer, about one layer a pixel of the relief's shift on screen (and
/// never more than the view's angle asks for), then refined between the last two layers. `hitDepth` is the
/// relief's depth (`1 - height`) there.
static float2 parallax_march(float2 uv, float2 dx, float2 dy, float lod, float3 view, float scale,
                             texture2d<float> heightMap, sampler textureSampler, thread float& hitDepth) {
    float shiftPixels = parallax_shift_pixels(dx, dy, view, scale);
    if (shiftPixels < parallaxMinimumShiftPixels) {
        hitDepth = parallax_depth(heightMap, textureSampler, uv, lod);
        return uv;
    }

    float cosine = max(view.z, parallaxMinimumCosine);
    float angleSteps = mix(parallaxMaximumSteps, parallaxMinimumSteps, cosine);
    float steps = min(angleSteps, max(ceil(shiftPixels * parallaxStepsPerPixel), parallaxFewestSteps));
    float layer = 1.0 / steps;
    float2 shift = view.xy / cosine * scale * layer;
    float2 current = uv;
    float rayDepth = 0.0;
    float surface = parallax_depth(heightMap, textureSampler, current, lod);
    float previousSurface = surface;
    for (float step = 0.0; step < steps && rayDepth < surface; step += 1.0) {
        previousSurface = surface;
        current -= shift;
        rayDepth += layer;
        surface = parallax_depth(heightMap, textureSampler, current, lod);
    }

    float after = surface - rayDepth;
    float before = previousSurface - (rayDepth - layer);
    float blend = saturate(after / min(after - before, -1e-5));
    // The ray meets the relief where it crosses: its own depth there is the relief's.
    hitDepth = rayDepth - layer * blend;
    return mix(current, current + shift, blend);
}

/// One plane's relief. `view` and `light` are in the plane's frame (x along u, y along v, z out of the surface);
/// `depth` is the relief's full depth in UV units; `dx` and `dy` the UV's screen derivatives, taken before any
/// branch. Returns the shifted UV; `visibility` the key light's share.
static float2 parallax_plane(float2 uv, float2 dx, float2 dy, float3 view, float3 light, float depth,
                             texture2d<float> heightMap, sampler textureSampler, thread float& visibility) {
    float texels = max(length(dx), length(dy)) * float(heightMap.get_width());
    float fade = 1.0 - smoothstep(parallaxFadeTexels.x, parallaxFadeTexels.y, texels);
    visibility = 1.0;
    // Relief shallower than a texel shifts nothing the eye could see: woven cloth's yarns are left to their normals.
    if (fade <= 0.0 || depth * float(heightMap.get_width()) < parallaxMinimumDepthTexels) {
        return uv;
    }

    float scale = depth * fade;
    float lod = parallax_level(dx, dy, float(heightMap.get_width()));
    float hitDepth = 0.0;
    float2 hit = parallax_march(uv, dx, dy, lod, view, scale, heightMap, textureSampler, hitDepth);
    visibility = parallax_shadow(hit, hitDepth, lod, light, scale, fade, heightMap, textureSampler);
    return hit;
}

/// Parallax occlusion on every plane of `mapping` that shows, its UVs shifted in place. `depth` is the relief's
/// depth in UV units; `light` the key light's direction (zero for none). Returns the key light's share.
static float triplanar_parallax(thread TriplanarMapping& mapping, float3 geometricNormal, float3 view,
                                float3 light, float depth, texture2d<float> heightMap, sampler textureSampler) {
    float3 facing = sign(geometricNormal + 1e-6);
    // Derivatives first, in uniform control flow: the planes below are marched only where they show.
    float2 dxX = dfdx(mapping.uvX), dyX = dfdy(mapping.uvX);
    float2 dxY = dfdx(mapping.uvY), dyY = dfdy(mapping.uvY);
    float2 dxZ = dfdx(mapping.uvZ), dyZ = dfdy(mapping.uvZ);
    float visibility = 0.0;
    float weight = 0.0;
    if (mapping.weights.x > parallaxMinimumWeight) {
        float shade = 1.0;
        mapping.uvX = parallax_plane(mapping.uvX, dxX, dyX, float3(view.zy, view.x * facing.x),
                                     float3(light.zy, light.x * facing.x), depth, heightMap, textureSampler, shade);
        visibility += shade * mapping.weights.x;
        weight += mapping.weights.x;
    }
    if (mapping.weights.y > parallaxMinimumWeight) {
        float shade = 1.0;
        mapping.uvY = parallax_plane(mapping.uvY, dxY, dyY,
                                     float3(triplanar_into_turned_plane(view.xz, mapping.turnY), view.y * facing.y),
                                     float3(triplanar_into_turned_plane(light.xz, mapping.turnY), light.y * facing.y),
                                     depth, heightMap, textureSampler, shade);
        visibility += shade * mapping.weights.y;
        weight += mapping.weights.y;
    }
    if (mapping.weights.z > parallaxMinimumWeight) {
        float shade = 1.0;
        mapping.uvZ = parallax_plane(mapping.uvZ, dxZ, dyZ, float3(view.xy, view.z * facing.z),
                                     float3(light.xy, light.z * facing.z), depth, heightMap, textureSampler, shade);
        visibility += shade * mapping.weights.z;
        weight += mapping.weights.z;
    }
    return weight > 0.0 ? visibility / weight : 1.0;
}

static float4 shade_forward_main(VSOut in,
                                 bool frontFacing,
                                 texture2d<float> diffuseTexture,
                                 texture2d<float> specularTexture,
                                 texture2d<float> normalTexture,
                                 depth2d_array<float> shadowTexture,
                                 texture2d<float> roughnessTexture,
                                 texture2d<float> metallicTexture,
                                 texture2d<float> ambientOcclusionTexture,
                                 texture2d<float> occlusionRoughnessMetallicTexture,
                                 texturecube<float> irradianceTexture,
                                 texturecube<float> prefilteredTexture,
                                 texture2d<float> brdfLUT,
                                 texturecube_array<float> pointShadowTexture,
                                 depth2d_array<float> spotShadowTexture,
                                 texture2d<float> displacementTexture,
                                 texture2d<float> backdropLayer0Texture,
                                 texture2d<float> backdropLayer1Texture,
                                 texture2d<float> refractiveSceneTexture,
                                 texture2d<float> emissionTexture,
                                 texture2d<float> lightmapTexture,
                                 texture2d<float> lightmapLayer1Texture,
                                 texture2d<float> lightmapLayer2Texture,
                                 texture2d<float> lightmapLayer3Texture,
                                 texture2d<float> atmosphereTransmittanceLUT,
                                 texture2d<float> atmosphereMultipleScatteringLUT,
                                 texture3d<float> atmosphereAerialRadianceLUT,
                                 texture3d<float> atmosphereAerialTransmittanceLUT,
                                 texture2d_array<float> rtShadowMask,
                                 texture2d<float> ltcMatrixLUT,
                                 texture2d<float> ltcMagnitudeLUT,
                                 texture2d<float> ssgiTexture,
                                 depth2d<float> skyOcclusionTexture,
                                 texture2d<float> probeIrradianceTexture,
                                 texture2d<float> probeDepthTexture,
                                 texture2d<float> ssgiDirectionTexture,
                                 texture2d<float> reflectionTexture,
                                 texture2d<float> sceneLightmapTexture,
                                 texture2d<float> sceneLightmapLampTexture,
                                 texture2d<float> skyOcclusionRangeTexture,
                                 texture2d<float> roomLightTexture,
                                 texture2d<float> opacityTexture,
                                 texture2d<float> subsurfaceTexture,
                                 sampler textureSampler,
                                 sampler shadowSampler,
                                 constant MaterialUniforms& material,
                                 constant FrameUniforms& frame,
                                 constant SceneLight* lights,
                                 constant uint4* lightTileHeaders,
                                 constant uint* lightTileIndices,
                                 bool clipped,
                                 thread bool& rejected,
                                 uint features,
                                 thread float3* indirectShare = nullptr) {
    rejected = clipped;
    if (clipped) {
        return float4(0.0);
    }

    bool hasDiffuse  = material.flags.x > 0.5;
    bool hasSpecular = material.flags.y > 0.5;
    bool hasNormal   = material.flags.z > 0.5;
    bool lightingEnabled = material.flags.w > 0.5;
    
    bool isEmissive = material.extra.x > 0.5;
    bool usesVertexColor = material.extra.y > 0.5;
    bool hasRoughness = material.extra.z > 0.5;
    bool hasMetallic = material.extra.w > 0.5;
    bool hasAmbientOcclusion = material.textureOptions.x > 0.5;
    bool hasOcclusionRoughnessMetallic = material.textureOptions.y > 0.5;
    bool hasDisplacement = material.textureOptions.z > 0.5;
    bool hasEmissionTexture = material.emissionTextureOptions.x > 0.5;
    float transmission = saturate(material.textureOptions.w);
    bool isPortalBackdrop = material.backdropOptions.x > 0.5;
    float roughness = clamp(material.surface.x, 0.04, 1.0);
    float metallic = saturate(material.surface.y);
    float specularStrength = max(material.surface.z, 0.0);
    float3 explicitEmission = max(material.emission.rgb, float3(0.0)) * max(material.emission.w, 0.0);
    float clearcoatAmount = saturate(material.clearcoat.x);
    float clearcoatRoughness = clamp(material.clearcoat.y, 0.04, 1.0);
    float sheenAmount = saturate(material.sheen.w);
    float3 sheenTint = max(material.sheen.rgb, float3(0.0));
    float anisotropyAmount = saturate(material.anisotropy.x);
    float anisotropyRotation = material.anisotropy.y;
    float sheenRoughness = clamp(material.anisotropy.z, 0.04, 1.0);
    float ior = max(material.transmissionOptions.x, 1.0);
    float thickness = max(material.transmissionOptions.y, 0.0);
    float attenuationDistance = max(material.transmissionOptions.z, 0.0);
    float3 attenuationColor = max(material.attenuation.rgb, float3(0.0));
    float3 transmissionTint = float3(1.0);
    float3 subsurfaceColor = max(material.subsurface.rgb, float3(0.0));
    float subsurfaceAmount = saturate(material.subsurface.w) * (1.0 - metallic);
    uint debugViewMode = (uint)round(frame.rendererOptions.x);
    float2 materialUV = in.uv * material.uvTransform.zw + material.uvTransform.xy;
    float4 vertexTangent = material_space_tangent(in.tangent, material.uvTransform.zw);
    float3 N = normalize(in.normal);
    if (!frontFacing) {
        N = -N;
    }
    float3 geometricNormal = N;
    // `MaterialTextureMapping` in `anisotropy.w`: 1 maps the material's textures triplanar in world space,
    // 2 through the UVs shifted per part by the seed in `uv1.x`'s fraction.
    uint textureMapping = (uint)round(material.anisotropy.w);
    bool triplanar = textureMapping == 1;
    if (textureMapping == 2) {
        materialUV.y += part_edge_wrap(in.uv1.y, N, in.tangent.xyz) * material.uvTransform.w;
        materialUV += part_texture_offset(in.uv1.x);
    }
    TriplanarMapping triplanarMapping = triplanar_mapping(in.worldPos, N, material.uvTransform,
                                                          material.horizontalTurn.xy);
    float roughnessTextureFactor = max(material.textureFactors.x, 0.0);
    float metallicTextureFactor = max(material.textureFactors.y, 0.0);
    float ambientOcclusionStrength = saturate(material.textureFactors.z);
    float displacementScale = clamp(material.textureFactors.w, 0.0, 0.25);

    // Triplanar relief marched along the view (parallax occlusion) and towards the key light: the height map
    // holds metres over `displacementScale`, so the UV transform's scale turns it into UV units.
    float reliefVisibility = 1.0;
    if (hasDisplacement && displacementScale > 0.0 && triplanar) {
        uint keyLightIndex = (uint)round(frame.rendererOptions.w);
        uint lightCount = min((uint)frame.ambientColorAndLightCount.w, maxForwardLights);
        float3 keyLight = float3(0.0);
        if (keyLightIndex < lightCount && lights[keyLightIndex].positionAndType.w > 0.5
            && lights[keyLightIndex].positionAndType.w < 1.5) {
            keyLight = normalize(-lights[keyLightIndex].directionAndRange.xyz);
        }
        float3 view = normalize(frame.cameraPositionAndTime.xyz - in.worldPos);
        reliefVisibility = triplanar_parallax(triplanarMapping, N, view, keyLight,
                                              displacementScale * material.uvTransform.z, displacementTexture,
                                              textureSampler);
    }

    if (hasDisplacement && displacementScale > 0.0 && !triplanar) {
        materialUV = apply_parallax_height(materialUV,
                                           N,
                                           vertexTangent,
                                           in.worldPos,
                                           frame.cameraPositionAndTime.xyz,
                                           displacementTexture,
                                           textureSampler,
                                           displacementScale);
    }
    
    float4 baseColor = material.color;
    if (usesVertexColor) {
        baseColor *= float4(srgb_to_linear(in.color), 1.0);
    }

    // Baked-lighting layers: up to 4 precomputed lighting layers sampled by the secondary UV, each
    // scaled by its per-material weight, summed, then modulating the surface albedo. With lighting
    // disabled this yields albedo x (weighted baked lighting) directly. A single layer with weight 1
    // reduces to `albedo x layer0`, matching the pre-layers behaviour byte-for-byte. The weights are a
    // cheap per-frame uniform (see MaterialUniforms.lightLayerWeights); changing them touches no
    // texture and no scene identity.
    // Pre-bake diffuse tint for the additive light overlay: the overlay must add the
    // runtime light UNDER the bake (`albedo × (bake + Σ lights)`), so it is modulated by the tint
    // without the layers. Tracked from here — the value before the bake folds in — and multiplied by
    // the same diffuse texture below. When no layers are active it is replaced by the final baseColor
    // (bit-exact old value, including the procedural grid), so only baked materials change.
    float3 overlayAlbedo = baseColor.rgb;
    int lightLayerCount = (int)round(material.emissionTextureOptions.y);
    if (lightLayerCount > 0) {
        float3 bakedLighting = material.lightLayerWeights.x * lightmapTexture.sample(textureSampler, in.uv1).rgb;
        if (lightLayerCount > 1) {
            bakedLighting += material.lightLayerWeights.y * lightmapLayer1Texture.sample(textureSampler, in.uv1).rgb;
        }
        if (lightLayerCount > 2) {
            bakedLighting += material.lightLayerWeights.z * lightmapLayer2Texture.sample(textureSampler, in.uv1).rgb;
        }
        if (lightLayerCount > 3) {
            bakedLighting += material.lightLayerWeights.w * lightmapLayer3Texture.sample(textureSampler, in.uv1).rgb;
        }
        baseColor.rgb *= bakedLighting;
    }

    if (isPortalBackdrop) {
        float4 backdropColor = evaluate_portal_backdrop(in.worldPos,
                                                        frame,
                                                        material,
                                                        backdropLayer0Texture,
                                                        backdropLayer1Texture,
                                                        textureSampler);
        if (debugViewMode == debugViewLightingOnly) {
            return float4(0.0, 0.0, 0.0, backdropColor.a);
        }
        if (debugViewMode == debugViewUV) {
            float3 direction = in.worldPos - frame.cameraPositionAndTime.xyz;
            if (dot(direction, direction) < 1e-8) {
                direction = frame.cameraForward.xyz;
            }
            return float4(fract(portal_backdrop_project(direction, material)), 0.0, backdropColor.a);
        }
        return float4(apply_view_transform(backdropColor.rgb, frame), backdropColor.a);
    }
    
    // Diffuse Map
    if (hasDiffuse) {
        float4 textureColor = sample_material_map(diffuseTexture, textureSampler, materialUV, triplanar,
                                                  triplanarMapping);
        baseColor *= textureColor;
        overlayAlbedo *= textureColor.rgb;
    }

    // Alpha cutout: hard-mask the texel before any lighting work. Runs after the diffuse sample (so
    // base-colour alpha is resolved) and after parallax (so the mask follows the displaced UV). The
    // threshold is 0 on every material without the channel, which short-circuits the branch and keeps
    // the pre-cutout output byte-identical. Cutout materials stay in the opaque queue — the caller
    // discards rather than blends, so depth and shadow casting still behave like an opaque draw. The
    // rejection is returned, not discarded here: see the discard contract above.
    {
        float opacity = atomic_alpha_cutout_opacity(baseColor.a,
                                                    material.alphaMask.y > 0.5,
                                                    opacityTexture,
                                                    textureSampler,
                                                    materialUV);
        if (atomic_alpha_cutout_rejects(opacity, material.alphaMask.x)) {
            rejected = true;
            return float4(0.0);
        }
        // Blended surface (`SurfaceBlendMode.alphaBlend` or `.additive`): coverage is the resolved
        // opacity, so a dedicated opacity map blends too, not only the base colour's alpha. The
        // pipeline's blend decides what coverage does: source-over, or one × coverage added. Opaque
        // materials keep w = 0 and their output alpha as before.
        if (material.alphaMask.w > 0.5) {
            baseColor.a = opacity;
        }
    }

    // Subsurface mask: the red channel weights the scalar amount per texel (bare skin and cloth in
    // one texture). The flag is 0 on every material without the map, so the scalar path is unchanged.
    if (material.alphaMask.z > 0.5 && subsurfaceAmount > 0.0) {
        subsurfaceAmount *= saturate(subsurfaceTexture.sample(textureSampler, materialUV).r);
    }

    apply_procedural_grid(baseColor, in.worldPos, frame.cameraPositionAndTime.xyz, material);
    if (lightLayerCount <= 0) {
        overlayAlbedo = baseColor.rgb;
    }

    float ambientOcclusion = 1.0;
    if (hasOcclusionRoughnessMetallic) {
        float3 orm = saturate(sample_material_map(occlusionRoughnessMetallicTexture, textureSampler, materialUV,
                                                  triplanar, triplanarMapping).rgb);
        ambientOcclusion = mix(1.0, orm.r, ambientOcclusionStrength);
        roughness = clamp(orm.g * roughnessTextureFactor, 0.04, 1.0);
        metallic = saturate(orm.b * metallicTextureFactor);
    }

    if (hasRoughness) {
        roughness = clamp(sample_material_map(roughnessTexture, textureSampler, materialUV, triplanar,
                                              triplanarMapping).r * roughnessTextureFactor, 0.04, 1.0);
    }

    if (hasMetallic) {
        metallic = saturate(sample_material_map(metallicTexture, textureSampler, materialUV, triplanar,
                                                triplanarMapping).r * metallicTextureFactor);
    }

    if (hasAmbientOcclusion) {
        float sampledAmbientOcclusion = saturate(sample_material_map(ambientOcclusionTexture, textureSampler,
                                                                     materialUV, triplanar, triplanarMapping).r);
        ambientOcclusion = mix(1.0, sampledAmbientOcclusion, ambientOcclusionStrength);
    }

    if (hasEmissionTexture) {
        explicitEmission *= max(sample_material_map(emissionTexture, textureSampler, materialUV, triplanar,
                                                    triplanarMapping).rgb, float3(0.0));
    }

    // Normal Mapping
    if (hasNormal && triplanar) {
        N = triplanar_normal(normalTexture, textureSampler, triplanarMapping, N, material.flags.z > 1.5);
    } else if (hasNormal) {
        float3 mapNormal = normalTexture.sample(textureSampler, materialUV).rgb;
        mapNormal = mapNormal * 2.0 - 1.0; // Unpack [0,1] to [-1,1]
        if (material.flags.z > 1.5) {
            // A two-channel normal map (BC5, RG8, DXT5nm swizzled) carries X and Y only.
            mapNormal.z = sqrt(saturate(1.0 - dot(mapNormal.xy, mapNormal.xy)));
        }

        // Calculate TBN matrix on the fly
        float3x3 TBN = surface_tangent_frame(N, vertexTangent, -in.worldPos, materialUV);
        if (dot(TBN[0], TBN[0]) + dot(TBN[1], TBN[1]) > 0.0) {
            N = normalize(TBN * mapNormal);
        }
    } else if (hasDisplacement && displacementScale > 0.0 && !triplanar) {
        N = height_bump_normal(N, vertexTangent, in.worldPos, materialUV, displacementTexture, textureSampler,
                               displacementScale);
    }

    float3 cameraPosition = frame.cameraPositionAndTime.xyz;
    float3 viewDir = normalize(cameraPosition - in.worldPos);
    float NdotV = max(dot(N, viewDir), 0.0001);
    float specularRoughness = roughness;
    float clearcoatSpecularRoughness = clearcoatRoughness;
    if (hasNormal || (hasDisplacement && displacementScale > 0.0)) {
        specularRoughness = specular_antialias_roughness(roughness, N, frame);
        clearcoatSpecularRoughness = specular_antialias_roughness(clearcoatRoughness, N, frame);
    }

    if (transmission > 0.0) {
        float eta = (ior - 1.0) / max(ior + 1.0, 0.0001);
        float fresnel = fresnel_schlick(NdotV, float3(eta * eta)).x;
        baseColor.a = saturate(baseColor.a * (1.0 - transmission * (1.0 - fresnel)));

        if (thickness > 0.0 && attenuationDistance > 0.0 && attenuationDistance < 1.0e20) {
            float opticalDepth = (thickness / max(NdotV, 0.2)) / attenuationDistance;
            float3 transmittance = pow(max(attenuationColor, float3(0.0001)), float3(opticalDepth));
            transmissionTint = transmittance;
            baseColor.rgb = mix(baseColor.rgb, baseColor.rgb * transmittance, transmission);
        }
    }

    if (debugViewMode == debugViewAlbedo) {
        return float4(max(baseColor.rgb, float3(0.0)), baseColor.a);
    }

    if (debugViewMode == debugViewNormals) {
        return float4(N * 0.5 + 0.5, baseColor.a);
    }

    if (debugViewMode == debugViewUV) {
        return float4(fract(materialUV), 0.0, 1.0);
    }

    if (debugViewMode == debugViewAmbientOcclusion) {
        return float4(float3(ambientOcclusion), baseColor.a);
    }

    ForwardSurface surface;
    surface.baseColor = baseColor;
    surface.overlayAlbedo = overlayAlbedo;
    surface.N = N;
    surface.geometricNormal = geometricNormal;
    surface.viewDir = viewDir;
    surface.NdotV = NdotV;
    surface.roughness = roughness;
    surface.metallic = metallic;
    surface.specularStrength = specularStrength;
    surface.specularRoughness = specularRoughness;
    surface.clearcoatSpecularRoughness = clearcoatSpecularRoughness;
    surface.ambientOcclusion = ambientOcclusion;
    surface.keyLightRelief = reliefVisibility;
    // A rough diffuse reflection, as rough as the sampled roughness (which carries the relief the mips flattened).
    surface.diffuseRoughness = saturate(material.emissionTextureOptions.w) * saturate(roughness);
    surface.explicitEmission = explicitEmission;
    surface.clearcoatAmount = clearcoatAmount;
    surface.sheenAmount = sheenAmount;
    surface.sheenTint = sheenTint;
    surface.sheenRoughness = sheenRoughness;
    surface.anisotropyAmount = anisotropyAmount;
    surface.anisotropyRotation = anisotropyRotation;
    surface.fibreAmount = 0.0;
    surface.fibreTint = float3(0.0);
    surface.fibreDirection = float3(0.0, 0.0, 1.0);
    surface.fibreWidth = 0.2;
    surface.transmission = transmission;
    surface.transmissionTint = transmissionTint;
    surface.ior = ior;
    surface.thickness = thickness;
    surface.subsurfaceColor = subsurfaceColor;
    surface.subsurfaceAmount = subsurfaceAmount;
    surface.subsurfaceRadius = max(material.transmissionOptions.w, 0.0);
    surface.vertexTangent = vertexTangent;
    surface.materialUV = materialUV;
    surface.lightmapUV = in.uv1;
    surface.debugViewMode = debugViewMode;
    surface.isEmissive = isEmissive;
    surface.lightingEnabled = lightingEnabled;
    surface.hasSpecular = hasSpecular;
    // Stock forward draws bind the SSGI injection texture (slot 24), so they opt in; the host
    // surface-shader ABI path opts out (see ForwardSurface.allowsScreenSpaceGI).
    surface.allowsScreenSpaceGI = true;

    return shade_surface(surface,
                         in.worldPos,
                         in.position,
                         specularTexture,
                         shadowTexture,
                         irradianceTexture,
                         prefilteredTexture,
                         brdfLUT,
                         pointShadowTexture,
                         spotShadowTexture,
                         refractiveSceneTexture,
                         atmosphereTransmittanceLUT,
                         atmosphereMultipleScatteringLUT,
                         atmosphereAerialRadianceLUT,
                         atmosphereAerialTransmittanceLUT,
                         rtShadowMask,
                         ltcMatrixLUT,
                         ltcMagnitudeLUT,
                         /*ltcTablesBound=*/true,
                         ssgiTexture,
                         skyOcclusionTexture,
                         probeIrradianceTexture,
                         probeDepthTexture,
                         ssgiDirectionTexture,
                         reflectionTexture,
                         sceneLightmapTexture,
                         sceneLightmapLampTexture,
                         skyOcclusionRangeTexture,
                         roomLightTexture,
                         textureSampler,
                         shadowSampler,
                         material,
                         frame,
                         lights,
                         lightTileHeaders,
                         lightTileIndices,
                         features,
                         indirectShare);
}


struct OITFragmentOut {
    float4 accumulation [[color(0)]];
    float revealage [[color(1)]];
};

static OITFragmentOut encode_weighted_oit(float4 color, float depth) {
    float alpha = saturate(color.a);
    float depthWeight = max(0.01, pow(1.0 - saturate(depth), 3.0));
    float weight = clamp(max(alpha, 0.01) * depthWeight * 16.0, 0.01, 16.0);

    OITFragmentOut out;
    out.accumulation = float4(max(color.rgb, float3(0.0)) * alpha, alpha) * weight;
    out.revealage = alpha;
    return out;
}

// `f_main` built with `kForwardOpaqueNoDiscard` true cannot discard. Apple GPUs remove hidden surfaces
// before shading only for fragment functions that never discard; one that may (a cutout or a section
// cut) keeps every fragment of its triangle in submission order, so a surface drawn first is shaded and
// then covered. Opaque draws without a cutout, in frames without a section cut, bind this twin; cutout
// materials and section cuts keep the discarding function (`MetalPipelineFactory.makeForwardPipelineState`).
constant uint kForwardFeatures [[function_constant(3)]];
constant uint forwardFeatures = is_function_constant_defined(kForwardFeatures) ? kForwardFeatures : forwardFeaturesAll;
constant bool kForwardOpaqueNoDiscard [[function_constant(2)]];
constant bool forwardMayDiscard = !kForwardOpaqueNoDiscard;
// `kForwardBlended`: the pipeline blends into its target, so its alpha is coverage. Opaque pipelines may
// instead store the indirect share there for the post composite's AO (`viewTransformOptions.w`); a
// pipeline built without the constant keeps alpha as it was.
constant bool kForwardBlended [[function_constant(4)]];
constant bool forwardWritesIndirectShare = is_function_constant_defined(kForwardBlended) && !kForwardBlended;

fragment float4 f_main(VSOut in [[stage_in]],
                       bool frontFacing [[front_facing]],
                       texture2d<float> diffuseTexture [[texture(0)]],
                       texture2d<float> specularTexture [[texture(1)]],
                       texture2d<float> normalTexture [[texture(2)]],
                       depth2d_array<float> shadowTexture [[texture(3)]],
                       texture2d<float> roughnessTexture [[texture(4)]],
                       texture2d<float> metallicTexture [[texture(5)]],
                       texture2d<float> ambientOcclusionTexture [[texture(6)]],
                       texture2d<float> occlusionRoughnessMetallicTexture [[texture(7)]],
                       texturecube<float> irradianceTexture [[texture(8)]],
                       texturecube<float> prefilteredTexture [[texture(9)]],
                       texture2d<float> brdfLUT [[texture(10)]],
                       texturecube_array<float> pointShadowTexture [[texture(11)]],
                       depth2d_array<float> spotShadowTexture [[texture(12)]],
                       texture2d<float> displacementTexture [[texture(13)]],
                       texture2d<float> backdropLayer0Texture [[texture(14)]],
                       texture2d<float> backdropLayer1Texture [[texture(15)]],
                       texture2d<float> refractiveSceneTexture [[texture(16)]],
                       texture2d<float> emissionTexture [[texture(17)]],
                       texture2d<float> lightmapTexture [[texture(18)]],
                       texture2d<float> lightmapLayer1Texture [[texture(19)]],
                       texture2d<float> lightmapLayer2Texture [[texture(20)]],
                       texture2d<float> lightmapLayer3Texture [[texture(21)]],
                       texture2d<float> atmosphereTransmittanceLUT [[texture(22)]],
                       texture2d_array<float> rtShadowMask [[texture(23)]],
                       texture2d<float> ltcMatrixLUT [[texture(24)]],
                       texture2d<float> ltcMagnitudeLUT [[texture(25)]],
                       texture2d<float> ssgiTexture [[texture(26)]],
                       depth2d<float> skyOcclusionTexture [[texture(33)]],
                       texture2d<float> probeIrradianceTexture [[texture(34)]],
                       texture2d<float> probeDepthTexture [[texture(35)]],
                       texture2d<float> ssgiDirectionTexture [[texture(36)]],
                       texture2d<float> reflectionTexture [[texture(37)]],
                       texture2d<float> sceneLightmapTexture [[texture(38)]],
                       texture2d<float> sceneLightmapLampTexture [[texture(39)]],
                       texture2d<float> skyOcclusionRangeTexture [[texture(40)]],
                       texture2d<float> roomLightTexture [[texture(41)]],
                       texture3d<float> atmosphereAerialRadianceLUT [[texture(27)]],
                       texture3d<float> atmosphereAerialTransmittanceLUT [[texture(28)]],
                       texture2d<float> atmosphereMultipleScatteringLUT [[texture(29)]],
                       texture2d<float> opacityTexture [[texture(30)]],
                       texture2d<float> subsurfaceTexture [[texture(31)]],
                       sampler textureSampler [[sampler(0)]],
                       sampler shadowSampler [[sampler(1)]],
                       constant MaterialUniforms& material [[buffer(0)]],
                       constant FrameUniforms& frame [[buffer(1)]],
                       constant SceneLight* lights [[buffer(2)]],
                       constant uint4* lightTileHeaders [[buffer(3)]],
                       constant uint* lightTileIndices [[buffer(4)]]) {
    // Section-cut: fragments on the culled side of the clip plane are dropped. With no plane set
    // (frame.clipPlane == 0) this distance is 0 for every fragment, so nothing is cut and the default
    // (no-cut) forward output is unchanged. Opted-out and background draws bind a zeroed clip plane on
    // the CPU, so they are never cut here. The cut and the alpha cutout share the single discard below
    // (see the discard contract on `shade_forward_main`).
    float3 indirectShare = float3(1.0);
    bool writeShare = forwardWritesIndirectShare && frame.viewTransformOptions.w > 0.5;
    bool rejected;
    float4 shaded = shade_forward_main(
        in,
        frontFacing,
        diffuseTexture,
        specularTexture,
        normalTexture,
        shadowTexture,
        roughnessTexture,
        metallicTexture,
        ambientOcclusionTexture,
        occlusionRoughnessMetallicTexture,
        irradianceTexture,
        prefilteredTexture,
        brdfLUT,
        pointShadowTexture,
        spotShadowTexture,
        displacementTexture,
        backdropLayer0Texture,
        backdropLayer1Texture,
        refractiveSceneTexture,
        emissionTexture,
        lightmapTexture,
        lightmapLayer1Texture,
        lightmapLayer2Texture,
        lightmapLayer3Texture,
        atmosphereTransmittanceLUT,
        atmosphereMultipleScatteringLUT,
        atmosphereAerialRadianceLUT,
        atmosphereAerialTransmittanceLUT,
        rtShadowMask,
        ltcMatrixLUT,
        ltcMagnitudeLUT,
        ssgiTexture,
        skyOcclusionTexture,
        probeIrradianceTexture,
        probeDepthTexture,
        ssgiDirectionTexture,
        reflectionTexture,
        sceneLightmapTexture,
        sceneLightmapLampTexture,
        skyOcclusionRangeTexture,
        roomLightTexture,
        opacityTexture,
        subsurfaceTexture,
        textureSampler,
        shadowSampler,
        material,
        frame,
        lights,
        lightTileHeaders,
        lightTileIndices,
        clip_plane_signed_distance(in.worldPos, frame) < 0.0,
        rejected,
        forwardFeatures,
        writeShare ? &indirectShare : nullptr
    );
    if (forwardMayDiscard && rejected) {
        discard_fragment();
    }
    if (writeShare) {
        shaded.a = encode_indirect_share(indirectShare);
    }
    return shaded;
}

fragment OITFragmentOut f_main_oit(VSOut in [[stage_in]],
                                   bool frontFacing [[front_facing]],
                                   texture2d<float> diffuseTexture [[texture(0)]],
                                   texture2d<float> specularTexture [[texture(1)]],
                                   texture2d<float> normalTexture [[texture(2)]],
                                   depth2d_array<float> shadowTexture [[texture(3)]],
                                   texture2d<float> roughnessTexture [[texture(4)]],
                                   texture2d<float> metallicTexture [[texture(5)]],
                                   texture2d<float> ambientOcclusionTexture [[texture(6)]],
                                   texture2d<float> occlusionRoughnessMetallicTexture [[texture(7)]],
                                   texturecube<float> irradianceTexture [[texture(8)]],
                                   texturecube<float> prefilteredTexture [[texture(9)]],
                                   texture2d<float> brdfLUT [[texture(10)]],
                                   texturecube_array<float> pointShadowTexture [[texture(11)]],
                                   depth2d_array<float> spotShadowTexture [[texture(12)]],
                                   texture2d<float> displacementTexture [[texture(13)]],
                                   texture2d<float> backdropLayer0Texture [[texture(14)]],
                                   texture2d<float> backdropLayer1Texture [[texture(15)]],
                                   texture2d<float> refractiveSceneTexture [[texture(16)]],
                                   texture2d<float> emissionTexture [[texture(17)]],
                                   texture2d<float> lightmapTexture [[texture(18)]],
                       texture2d<float> lightmapLayer1Texture [[texture(19)]],
                       texture2d<float> lightmapLayer2Texture [[texture(20)]],
                       texture2d<float> lightmapLayer3Texture [[texture(21)]],
                       texture2d<float> atmosphereTransmittanceLUT [[texture(22)]],
                                   texture2d_array<float> rtShadowMask [[texture(23)]],
                                   texture2d<float> ltcMatrixLUT [[texture(24)]],
                                   texture2d<float> ltcMagnitudeLUT [[texture(25)]],
                                   texture2d<float> ssgiTexture [[texture(26)]],
                                   depth2d<float> skyOcclusionTexture [[texture(33)]],
                                   texture2d<float> probeIrradianceTexture [[texture(34)]],
                                   texture2d<float> probeDepthTexture [[texture(35)]],
                                   texture2d<float> ssgiDirectionTexture [[texture(36)]],
                                   texture2d<float> reflectionTexture [[texture(37)]],
                                   texture2d<float> sceneLightmapTexture [[texture(38)]],
                                   texture2d<float> sceneLightmapLampTexture [[texture(39)]],
                                   texture2d<float> skyOcclusionRangeTexture [[texture(40)]],
                                   texture2d<float> roomLightTexture [[texture(41)]],
                                   texture3d<float> atmosphereAerialRadianceLUT [[texture(27)]],
                                   texture3d<float> atmosphereAerialTransmittanceLUT [[texture(28)]],
                                   texture2d<float> atmosphereMultipleScatteringLUT [[texture(29)]],
                                   texture2d<float> opacityTexture [[texture(30)]],
                       texture2d<float> subsurfaceTexture [[texture(31)]],
                                   sampler textureSampler [[sampler(0)]],
                                   sampler shadowSampler [[sampler(1)]],
                                   constant MaterialUniforms& material [[buffer(0)]],
                                   constant FrameUniforms& frame [[buffer(1)]],
                                   constant SceneLight* lights [[buffer(2)]],
                                   constant uint4* lightTileHeaders [[buffer(3)]],
                                   constant uint* lightTileIndices [[buffer(4)]]) {
    // Section-cut and alpha cutout share one discard, as in f_main.
    bool rejected;
    float4 shaded = shade_forward_main(
        in,
        frontFacing,
        diffuseTexture,
        specularTexture,
        normalTexture,
        shadowTexture,
        roughnessTexture,
        metallicTexture,
        ambientOcclusionTexture,
        occlusionRoughnessMetallicTexture,
        irradianceTexture,
        prefilteredTexture,
        brdfLUT,
        pointShadowTexture,
        spotShadowTexture,
        displacementTexture,
        backdropLayer0Texture,
        backdropLayer1Texture,
        refractiveSceneTexture,
        emissionTexture,
        lightmapTexture,
        lightmapLayer1Texture,
        lightmapLayer2Texture,
        lightmapLayer3Texture,
        atmosphereTransmittanceLUT,
        atmosphereMultipleScatteringLUT,
        atmosphereAerialRadianceLUT,
        atmosphereAerialTransmittanceLUT,
        rtShadowMask,
        ltcMatrixLUT,
        ltcMagnitudeLUT,
        ssgiTexture,
        skyOcclusionTexture,
        probeIrradianceTexture,
        probeDepthTexture,
        ssgiDirectionTexture,
        reflectionTexture,
        sceneLightmapTexture,
        sceneLightmapLampTexture,
        skyOcclusionRangeTexture,
        roomLightTexture,
        opacityTexture,
        subsurfaceTexture,
        textureSampler,
        shadowSampler,
        material,
        frame,
        lights,
        lightTileHeaders,
        lightTileIndices,
        clip_plane_signed_distance(in.worldPos, frame) < 0.0,
        rejected,
        forwardFeaturesAll
    );
    if (rejected) {
        discard_fragment();
    }
    return encode_weighted_oit(shaded, in.position.z);
}

// Depth-prepass alpha cutout.
//
// The ordinary depth prepass pipeline is deliberately fragment-less (`fragmentFunction = nil`) so
// opaque geometry keeps the hardware depth-only fast path. A cutout caster cannot use it: it would
// write depth for masked texels and occlude whatever stands behind the hole. Those items are drawn
// with this fragment instead — the same `v_main` vertex stage, so no extra vertex work and no second
// vertex output layout, plus one texture fetch and one compare.
//
// Writes no colour (the prepass has no colour attachment); depth comes from the rasterizer.
fragment void f_depth_cutout(VSOut in [[stage_in]],
                             constant AlphaCutoutUniforms& cutout [[buffer(0)]],
                             texture2d<float> opacitySource [[texture(0)]])
{
    if (alpha_cutout_rejects(cutout, opacitySource, in.uv)) {
        discard_fragment();
    }
}

// --- Section-cut cap pass ---
//
// Fills the exposed cut face of a closed mesh sliced by the clip plane so the cut reads as a solid
// (a "capped" section), not a hollow shell — without a stencil buffer. Technique: draw the
// clip-participating meshes a second time with FRONT-face culling (only back-faces survive) and the
// same clip-plane discard as the forward pass. Where the forward pass removed a mesh's near/front
// surface, the nearest surviving fragment is the mesh's interior back-face; shading it flat with the
// cap color fills the opening. Depth-tested `less` against the already-drawn scene, so the cap only
// appears inside the cut region of solid geometry. Reuses `v_main`'s VSOut so no vertex work changes.
//
// Runs only when `frame.clipCapColorAndEnabled.w >= 0.5` (a cut is active); the CPU skips the whole
// pass when the scene has no clip plane, so the default path never binds this pipeline.
struct ClipCapVSOut {
    float4 position [[position]];
    float3 worldPos;
};

vertex ClipCapVSOut v_clip_cap(VSIn in                  [[stage_in]],
                               constant FrameUniforms& F [[buffer(1)]],
                               device const DrawUniforms* draws [[buffer(2)]],
                               uint instanceID [[instance_id]])
{
    device const DrawUniforms& D = draws[instanceID];
    ClipCapVSOut out;
    float4 worldPos = D.model * float4(in.position, 1.0);
    out.position = F.viewProj * worldPos;
    out.worldPos = worldPos.xyz;
    return out;
}

fragment float4 f_clip_cap(ClipCapVSOut in [[stage_in]],
                           constant FrameUniforms& frame [[buffer(1)]])
{
    // Only fill the kept side; back-faces beyond the plane are cut away like the forward pass.
    if (clip_plane_signed_distance(in.worldPos, frame) < 0.0) {
        discard_fragment();
    }
    float3 capColor = frame.clipCapColorAndEnabled.rgb;
    // Matte, unlit fill: tone-map only so the cap sits in the same display transform as shaded scene.
    return float4(apply_view_transform(capColor, frame), 1.0);
}

// Test/diagnostic shader-material entry point used by Atomic unit tests and by hosts that want a
// minimal ABI reference. Real host shaders should live in the host's metallib and be registered with
// MetalRenderer; this function proves the engine-side custom-pipeline path without adding a product
// material preset.
fragment float4 f_atomic_test_shader_material(VSOut in [[stage_in]],
                                              constant ShaderMaterialParameters& params [[buffer(5)]],
                                              texture2d<float> texture0 [[texture(18)]],
                                              sampler textureSampler [[sampler(0)]])
{
    (void)in;
    (void)texture0;
    (void)textureSampler;
    float4 color = params.vector0;
    color.a = color.a > 0.0 ? color.a : 1.0;
    return color;
}

// --- Deferred reduced-resolution volumetrics ---
//
// Evaluates the single-scattering volumetric integral in its own fullscreen pass at
// `RendererVolumetricSettings.resolutionScale x native` instead of per forward fragment, using the
// resolved opaque scene depth to reconstruct each pixel's march endpoint. The march start is jittered
// per pixel with interleaved gradient noise (frame.volumetricRender.x) so the few steps dither instead
// of banding. Outputs are consumed by `f_reduced_resolution_composite` (PostProcess.metal), which
// composites color(0) source-over (premultiplied) into the HDR scene color before the transparent
// pass, SSR, and tone mapping:
//   color(0) rgba16Float: rgb = premultiplied in-scattered radiance, a = 1 - transmittance
//   color(1) r32Float:    device depth the pixel marched to (depth-aware upsample weights)
// Sky/background pixels (device depth >= 1) march the camera ray to the medium's `maxDistance`:
// the air in front of the sky scatters like any other air, and shafts/haze must read against
// openings, not cut off at the geometry silhouette. (The inline in-fragment path runs only on
// geometry fragments and cannot reach the sky — a documented residual of that path; this pass is
// the one place every pixel is covered.) The integral itself is `integrate_volumetric_medium` —
// the same function the inline forward path applies — so deferred and inline output agree per
// pixel on geometry.

struct VolumetricVSOut {
    float4 position [[position]];
    float2 uv;
};

vertex VolumetricVSOut v_volumetric(uint vertexID [[vertex_id]]) {
    float2 positions[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };
    VolumetricVSOut out;
    out.position = float4(positions[vertexID], 0.0, 1.0);
    // Clip xy -> uv (top-left origin), matching the depth texture's sampling convention.
    out.uv = float2(positions[vertexID].x * 0.5 + 0.5, 1.0 - (positions[vertexID].y * 0.5 + 0.5));
    return out;
}

struct VolumetricPassUniforms {
    float4x4 invViewProj; // clip -> world, for reconstructing march endpoints from device depth
};

struct VolumetricFragmentOut {
    float4 scatterAndCoverage [[color(0)]];
    float marchedDepth [[color(1)]];
};

fragment VolumetricFragmentOut f_volumetric(VolumetricVSOut in [[stage_in]],
                                            depth2d<float> sceneDepth [[texture(0)]],
                                            depth2d_array<float> shadowTexture [[texture(1)]],
                                            texturecube_array<float> pointShadowTexture [[texture(2)]],
                                            depth2d_array<float> spotShadowTexture [[texture(3)]],
                                            constant VolumetricPassUniforms& U [[buffer(0)]],
                                            constant FrameUniforms& frame [[buffer(1)]],
                                            constant SceneLight* lights [[buffer(2)]],
                                            sampler textureSampler [[sampler(0)]],
                                            sampler shadowSampler [[sampler(1)]]) {
    constexpr sampler pointSampler(coord::normalized, address::clamp_to_edge, filter::nearest);

    VolumetricFragmentOut out;
    float depth = sceneDepth.sample(pointSampler, in.uv);
    out.marchedDepth = depth;
    out.scatterAndCoverage = float4(0.0);
    if (frame.volumetricParams.x < 0.5) {
        return out;
    }

    // Sky/background pixels: unproject at the far plane — `integrate_volumetric_medium` clamps the
    // march to `maxDistance`, so the sky ray gathers exactly the medium in front of it.
    float unprojectedDepth = min(depth, 0.99999);
    float2 ndc = float2(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
    float4 world = U.invViewProj * float4(ndc, unprojectedDepth, 1.0);
    if (abs(world.w) <= 0.0000001) {
        return out;
    }
    float3 worldPos = world.xyz / world.w;

    float4 medium = integrate_volumetric_medium(worldPos,
                                                volumetric_step_offset(in.position.xy, frame),
                                                in.position.xy,
                                                frame,
                                                lights,
                                                shadowTexture,
                                                pointShadowTexture,
                                                spotShadowTexture,
                                                textureSampler,
                                                shadowSampler);
    out.scatterAndCoverage = float4(medium.rgb, saturate(1.0 - medium.a));
    return out;
}

// GPU forward light culling. One thread per screen tile builds that tile's light index list from
// per-light tile AABBs precomputed on the CPU (cheap, O(lights), identical projection math). This
// replaces the CPU tile×light binning double-loop (countForwardLight/writeForwardLight), which
// profiling showed dominates raster CPU time on many-light scenes.
//
// Output is fixed-stride (tile * maxLightsPerTile), so the forward fragment shader reads
// lightTileHeaders[tile] = (indexBase, clampedCount, optionalOverflow, 0) and lightTileIndices[indexBase + slot] exactly as
// it does for the CPU path — no fragment-shader change. Each tile owns disjoint output slots, so there
// are no atomics and no races. Optional diagnostics continue counting beyond capacity without
// changing the retained indices; header z is read only after GPU completion and before slot reuse.
kernel void forwardLightCulling(
    constant uint4* lightTileBounds [[buffer(0)]],   // per light: (minTileX, minTileY, maxTileX, maxTileY); x = 0xFFFFFFFF means skip
    constant uint4& params          [[buffer(1)]],   // (columns, rows, lightCount, capacity | overflowDiagnosticBit31)
    device uint4* lightTileHeaders  [[buffer(2)]],   // per tile: (indexBase, clampedCount, optionalOverflow, 0)
    device uint* lightTileIndices   [[buffer(3)]],   // fixed stride: tile * maxLightsPerTile + slot
    uint tileIndex                  [[thread_position_in_grid]]
) {
    uint columns = params.x;
    uint lightCount = params.z;
    uint maxPerTile = params.w & 0x7FFFFFFFu;
    bool countsOverflow = (params.w & 0x80000000u) != 0;
    uint tileCount = columns * params.y;
    if (tileIndex >= tileCount) {
        return;
    }

    uint tileX = tileIndex % columns;
    uint tileY = tileIndex / columns;
    uint base = tileIndex * maxPerTile;

    uint count = 0;
    for (uint light = 0; light < lightCount && (countsOverflow || count < maxPerTile); ++light) {
        uint4 b = lightTileBounds[light];
        if (tileX >= b.x && tileX <= b.z && tileY >= b.y && tileY <= b.w) {
            if (count < maxPerTile) { lightTileIndices[base + count] = light; }
            count += 1;
        }
    }

    uint clampedCount = min(count, maxPerTile);
    lightTileHeaders[tileIndex] = uint4(base, clampedCount, countsOverflow ? count - clampedCount : 0, 0);
}
