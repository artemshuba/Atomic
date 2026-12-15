#pragma once
#include "../ShaderCommon.h"

// Packed triangle record uploaded from `SceneRenderSnapshot`. Fields are float4-aligned to keep
// Swift/Metal layout predictable and to make future Metal RT / compute backends share one source
// snapshot format.
// `normalAndLighting.w`: 1 = lit, 0 = unlit, -1 = portal backdrop. A portal-backdrop triangle
// reuses the PBR lanes it never shades with (clearcoat/sheen = layer uvTransforms, anisotropy/
// transmission = layer scroll+opacity, attenuationAndSubsurface = projection, subsurfaceColorAnd-
// Radius.x = resolved animation phase, textureSlots.xy = layer atlas slots) — the packing contract
// lives at the lane packers in MetalPathTracerPass and the readers in PathTracerMaterial.h.
struct PathTracerTriangle {
    float4 v0; // xyz = position, w = how its maps are laid on (`ptMapping…`)
    float4 v1; // xyz = position, w = the maps' scale down `v`, for a part's edges (`ptMappingPart`)
    float4 v2;
    float4 normalAndLighting;
    float4 baseColorAndRoughness;
    float4 material;
    float4 emissionColorAndStrength;
    float4 clearcoat;
    float4 sheen;
    float4 anisotropy;
    float4 uv0uv1;
    float4 uv2AndTexture;
    float4 textureSlots;
    float4 textureSlots2;
    float4 textureSlots3;
    float4 textureFactors;
    // x = transmission, y = ior, z = thickness, w = attenuation distance.
    float4 transmission;
    // rgb = linear attenuation color, w = subsurface amount.
    float4 attenuationAndSubsurface;
    // rgb = linear subsurface color, w = subsurface radius.
    float4 subsurfaceColorAndRadius;
    // Per-object motion delta = prevWorld * inverse(curWorld), the affine transform that maps this
    // frame's world-space hit point to where that same surface point sat LAST frame in world space.
    // Three rows of a 4x4; the affine bottom row is implicit [0,0,0,1]. Identity for a
    // static object (and for deformers, which fall back to camera-only motion), so a moving-camera-only
    // frame reprojects exactly as before → the motion-vector AOV stays bit-identical on static scenes.
    float4 motionRow0;
    float4 motionRow1;
    float4 motionRow2;
    // Secondary (baked-lighting) UV set, mirroring the raster path's `Vertex.uv1`:
    // xy = vertex 0 uv1, zw = vertex 1 uv1.
    float4 lightmapUV01;
    // xy = vertex 2 uv1, z = active baked-lighting layer count (0 = no baked lighting), w = diffuse
    // transmission (`pt_diffuse_transmission`).
    float4 lightmapUV2AndCount;
    // Atlas slots for baked-lighting layers 0..3, -1 when absent.
    float4 lightmapSlots;
    // Per-layer scalar weights matching `lightmapSlots`.
    float4 lightLayerWeights;
    // World-space vertex normals at v0/v1/v2 (xyz; w unused), interpolated by the hit barycentrics into
    // the shading normal — the same smooth normal the raster path interpolates. `normalAndLighting.xyz`
    // stays the geometric (face) normal: ray-origin offsets and front/back facing use that, shading
    // uses these. Before they existed every hit shaded with the face normal, so any mesh coarse enough
    // to show facets in the path tracer looked smooth in the viewport.
    float4 vertexNormal0;
    float4 vertexNormal1;
    float4 vertexNormal2;
    // The w lanes of the three: how much the base-colour map takes off white on average, linear red, green
    // and blue. White less that stands in where the map is not resident; 0 for a map that does not know.
    // World-space authored tangents at v0/v1/v2 in x/y/z, each packed as `int1010102Normalized`
    // (`VertexTangent`: xyz along +u, the bitangent's sign in the 2-bit w); zero for none. w: what camera
    // rays pass through (`ptCameraHidden`, `ptCameraCullsBackFaces`, `ptCameraCullsFrontFaces`).
    uint4 vertexTangents;
};

// `v0.w`, mirroring `MaterialTextureMapping`. A world-mapped triangle keeps its maps' offset and scale in
// `uv0uv1` instead of corner UVs, which it has no use for, and in `v2.w` the radians its up-facing plane's maps
// turn about the vertical (`MaterialUVTransform.horizontalRotation`).
constant int ptMappingUV = 0;
constant int ptMappingWorld = 1;
constant int ptMappingPart = 2;

// `vertexTangents.w` bits. Camera rays see what the raster camera draws — no hidden item, no face the
// material culls — while every other ray meets all geometry, so a room shown open to the camera is
// still closed to the light.
constant uint ptCameraHidden = 1u;
constant uint ptCameraCullsBackFaces = 2u;
constant uint ptCameraCullsFrontFaces = 4u;

// Instances a ray meets in the hardware structure: those the camera sees, or all.
constant uint ptSeenInstanceMask = 1u;
constant uint ptAllInstancesMask = 0xFFu;

// Maps a current-frame world-space point to its previous-frame world position via the per-triangle
// motion delta (identity → returns `point` unchanged, the static / camera-only path).
static inline float3 pt_previous_world_position(thread const PathTracerTriangle& triangle, float3 point) {
    float4 p = float4(point, 1.0);
    return float3(dot(triangle.motionRow0, p),
                  dot(triangle.motionRow1, p),
                  dot(triangle.motionRow2, p));
}

struct PathTracerBVHNode {
    float4 boundsMin;
    float4 boundsMax;
    uint4 data;
};

struct PathTracerLight {
    float4 positionAndType;
    float4 directionAndRange;
    float4 colorAndIntensity;
    float4 shadowData;
    float4 volumetricData; // x=participates in volumetrics (0/1), y=volumetric multiplier,
                           // z=distance falloff mode (0=smooth window, 1=linear), w=reserved
    float4 rtShadowData; // appended to match GPULight (raster RT-shadow layer); unused by the path tracer
    float4 areaTangentAndHalfWidth; // appended to match GPULight: area rect world tangent + half-width
    float4 areaData;                // appended to match GPULight: x=half-height, y=two-sided (0/1)
};

// One emissive triangle for next-event estimation (P2). World-space and self-contained so it is
// independent of acceleration-structure triangle ordering (shared by both PT backends).
struct PathTracerEmissiveLight {
    float4 v0;              // xyz: world-space triangle vertex 0; w: power CDF upper bound (fallback scan)
    float4 v1;              // xyz: world-space triangle vertex 1; w: selection pdf (power / totalPower)
    float4 v2;              // xyz: world-space triangle vertex 2; w: total emissive power (all emitters)
    float4 emissionAndArea; // rgb: emitted radiance (colour * strength), w: triangle area
    float4 aliasData;       // x: alias emitter index; y: accept threshold q in [0,1]; zw: reserved (Walker)
};

// Walker alias-table sample: O(1) power-proportional emitter selection. Draw a bucket uniformly, then a
// second uniform decides whether to keep the bucket's emitter or jump to its alias. `count` must be > 0.
static inline uint pt_sample_emitter_alias(constant PathTracerEmissiveLight* emissiveLights,
                                    uint count, float u0, float u1) {
    uint bucket = min((uint)(u0 * (float)count), count - 1u);
    float threshold = emissiveLights[bucket].aliasData.y;
    if (u1 < threshold) {
        return bucket;
    }
    return min((uint)(emissiveLights[bucket].aliasData.x), count - 1u);
}

// Per-pixel ReSTIR DI reservoir (temporal + spatial reuse). Mirrors `GPUReservoir` (MetalShaderTypes.swift).
struct PathTracerReservoir {
    float4 sample;   // x: emitter index (float), yz: barycentric (su, b1) sample params, w: M (sample count)
    float4 weight;   // x: W (contribution weight), y: target pdf at store time, z: valid (0/1), w: reserved
    float4 geometry; // xyz: store-time world shading normal, w: primary-hit distance (spatial-reuse guard)
};

struct PathTracerTextureRegion {
    float4 originAndScale;
    float4 texelSizeAndFlags;
};

// Material texture atlas pages, mirrored from Swift `MetalPathTracerTextureAtlasPage`: a region's
// `texelSizeAndFlags.w` names the page its tile lives on. The kernels bind the pages at texture(3),
// texture(9), texture(10) in this order; a page no tile uses is a 1x1 white fallback, so every slot is
// always bound. Storing 8-bit sources on 8-bit pages (with hardware sRGB decode for colour) is what
// keeps a texture-heavy interior's atlas near its source byte count instead of 8 bytes per texel.
#define PT_ATLAS_PAGE_SRGB8 0
#define PT_ATLAS_PAGE_LINEAR8 1
#define PT_ATLAS_PAGE_HALF 2

struct PathTracerTextureAtlas {
    texture2d<float> srgb8;    // rgba8Unorm_srgb: authored sRGB bytes, decoded to linear by the sampler
    texture2d<float> linear8;  // rgba8Unorm: linear 8-bit data (normals, roughness/metallic/ORM, masks)
    texture2d<float> hdr;      // rgba16Float: 16-bit sources, HDR values above one preserved
};

// One atlas texel fetch: `atlasUV` is already mapped into the region, so this only routes the sample to
// the page the region was packed on. Compute kernels have no implicit derivatives, so this is a
// level-0 bilinear fetch on every page; progressive accumulation integrates the texture over the pixel
// footprint across samples.
static inline float4 pt_atlas_sample(PathTracerTextureAtlas atlas,
                                     sampler materialSampler,
                                     PathTracerTextureRegion region,
                                     float2 atlasUV) {
    int page = int(round(region.texelSizeAndFlags.w));
    if (page == PT_ATLAS_PAGE_LINEAR8) {
        return atlas.linear8.sample(materialSampler, atlasUV);
    }
    if (page == PT_ATLAS_PAGE_HALF) {
        return atlas.hdr.sample(materialSampler, atlasUV);
    }
    return atlas.srgb8.sample(materialSampler, atlasUV);
}

// --- Alpha cutout (opacity threshold) ---
//
// Everything the traversal layer needs to reject a masked texel. Carried by the scene-query structs
// so `closestHit`/`visibility` can skip past a hole without the integrator knowing: a masked hit must
// be transparent to primary, shadow and bounce rays alike, and must NOT consume a bounce or scale
// throughput the way the transmission lobe does.
//
// A triangle packs its threshold in `uv2AndTexture.w` (0 = no cutout) and its dedicated mask slot in
// `textureSlots3.y` (-1 = read the base-colour texture's alpha instead). Both lanes were previously
// unused padding, so the record layout is unchanged.
struct PathTracerCutoutContext {
    PathTracerTextureAtlas atlas;
    constant PathTracerTextureRegion* regions;
    uint regionCount;
    sampler materialSampler;
};

/// One atlas fetch at an explicit slot, mirroring `preview_sample_texture_rgba` (which lives in
/// PathTracerMaterial.h, above this layer). Returns `fallback` for an unresolved slot, so a texture
/// that is not resident yet renders solid rather than vanishing.
static inline float4 pt_cutout_atlas_fetch(PathTracerCutoutContext cutout, float slot, float2 uv, float4 fallback) {
    int index = int(round(slot));
    if (index < 0 || index >= int(cutout.regionCount)) {
        return fallback;
    }
    PathTracerTextureRegion region = cutout.regions[index];
    if (region.originAndScale.z <= 0.0 || region.originAndScale.w <= 0.0) {
        return fallback;
    }
    float2 atlasUV = region.originAndScale.xy + fract(uv) * region.originAndScale.zw;
    return pt_atlas_sample(cutout.atlas, cutout.materialSampler, region, atlasUV);
}

/// True when the material masks this texel out. Resolves opacity exactly as the raster path does —
/// the dedicated mask's red channel when one is bound, otherwise the base-colour texture's alpha —
/// so raster and path-traced silhouettes agree. Costs one compare on a scene with no cutout material.
static inline bool pt_cutout_rejects(thread const PathTracerTriangle& triangle,
                                     float2 uv,
                                     PathTracerCutoutContext cutout) {
    float threshold = triangle.uv2AndTexture.w;
    if (threshold <= 0.0) {
        return false;
    }
    float maskSlot = triangle.textureSlots3.y;
    float opacity;
    if (int(round(maskSlot)) >= 0) {
        opacity = pt_cutout_atlas_fetch(cutout, maskSlot, uv, float4(1.0)).r;
    } else {
        opacity = pt_cutout_atlas_fetch(cutout, triangle.textureSlots.x, uv, float4(1.0)).a;
    }
    return opacity < threshold;
}

/// Bound on how many masked surfaces one ray may pass through before it is treated as blocked.
/// Layered foliage needs several; an unbounded loop would let a degenerate scene hang the GPU.
constant uint ptMaxCutoutSkips = 8;

// Share of the light a thin surface lets through to its far side, tinted by its colour
// (`SurfaceProperties.diffuseTransmission`, packed in `lightmapUV2AndCount.w`): a lampshade's fabric.
// Thin-walled: the light scatters out of the far side, nothing is seen through it, and a shadow ray does
// not cross it.
static inline float pt_diffuse_transmission(PathTracerTriangle triangle) {
    return saturate(triangle.lightmapUV2AndCount.w);
}

struct PathTracerUniforms {
    float4 cameraPosition;
    float4 cameraForward;
    float4 cameraRight;
    float4 cameraUp;
    float4 viewport;
    float4 principalPointAndCounts;
    float4 ambient;
    float4 backgroundZenith;    // rgb = zenith colour, w = background kind (0 constant, 1 gradient, 2 environment cube)
    float4 backgroundHorizon;
    float4 backgroundGround;    // rgb = ground colour, w = environment cube intensity (kind 2)
    float4 viewOptions;
    uint4 acceleration;
    uint4 accumulation;
    float4x4 viewProjection;
    float4 volumetricParams;
    float4 volumetricAmbient;
    float4 volumetricOptions;
    float4x4 previousViewProjection;
    // Sampling-quality knobs (appended, GPU-struct append-only). x: MIS mode for the single-sample-NEE
    // vs BSDF-hit emitter pair (0 = binary lobe-split, 1 = balance heuristic). y: total emissive power
    // (sum of luminance(radiance)*area over all emitters) — lets a BSDF continuation that hits an emitter
    // reconstruct that emitter's NEE selection pdf without the emitter-buffer index. z: environment
    // importance sampling (0/1). w: diagnostic — force UNIFORM emitter selection instead of the
    // power-weighted alias table (0 = alias/importance, 1 = uniform); test-only A/B baseline.
    float4 samplingParams;
    // ReSTIR reuse knobs (appended, GPU-struct append-only). x: spatial reuse enabled (0/1). y: spatial tap
    // count. z: spatial radius (pixels). w: reserved.
    float4 restirReuse;
    // Thin-lens depth-of-field knobs (appended, GPU-struct append-only). x: lens aperture radius (world
    // units; 0 = pinhole, byte-identical to the classic primary ray). y: focus-plane distance (world units,
    // along the forward axis). z: keep resolve denoise active past the live-preview early-sample window
    // (used by still renders). w: reserved.
    float4 cameraLens;
    // Environment lighting (appended): rgb = linear radiance of the surroundings as *light* — the scene's
    // `SceneEnvironment.lighting` (colour × intensity) or the image-based diffuse constant — w = 1 when
    // authored, 0 when the background colour doubles as the environment light (the legacy behaviour).
    // Camera rays that miss still see the background colour; only light transport reads this.
    float4 environmentLighting;
    // Frame slicing and light selection (appended, GPU-struct append-only). x: this frame's slice of the image,
    // y: slices per sample (0 or 1 = the whole image every frame), z: slice tile side in pixels, w: analytic
    // light sampling (0 = every light with its own shadow ray, 1 = one light per vertex, chosen by its
    // unshadowed contribution).
    uint4 frameSlice;
    float4 volumetricBoundsMin; // xyz = world-space lower corner, w = bounded medium (0/1)
    float4 volumetricBoundsMax; // xyz = upper corner, w = footprint mask enabled
    uint volumetricFootprint[32]; // X bits for each Z row
    float4 volumetricRender; // z=local-light anisotropy, as in raster
};

// Normalized pinhole view-ray direction for a pixel's view-plane coordinates (`viewX`/`viewY` already
// carry the principal-point offset and aspect scale). Shared by the depth reconstruction and the
// primary-ray generator so both stay in lockstep; the thin-lens path builds on this exact base ray.
static inline float3 pt_pinhole_ray_direction(constant PathTracerUniforms& uniforms, float viewX, float viewY) {
    return normalize(
        uniforms.cameraForward.xyz +
        uniforms.cameraRight.xyz * viewX +
        uniforms.cameraUp.xyz * viewY
    );
}

struct PathTracerDepthIn {
    float4 position [[position]];
    float2 uv;
};

struct PathTracerDepthOut {
    float depth [[depth(any)]];
};

struct PreviewHit {
    float2 barycentric;
    float distance;
    float3 position;
    // Where the *smooth* surface the vertex normals describe passes for this hit — the Phong-
    // tessellation estimate (each vertex's tangent plane, weighted by the barycentrics). Coincides
    // with `position` on a flat-shaded or finely tessellated mesh; on a coarse smooth-shaded one it
    // bulges outward, and secondary rays leave from here so a direction the shading normal admits is
    // not immediately swallowed by the neighbouring facet (the shadow terminator). Where that surface
    // is concave it lies below the facet, and this stays on the facet. Means nothing on a back face.
    float3 shadingPosition;
    // Interpolated vertex normal, facing the incoming ray's side (the shading normal before normal maps).
    float3 normal;
    // Face normal on the same side as `normal`: the surface the ray actually left or must leave — used
    // for ray-origin offsets, where a shading normal that leans away from the face would push the next
    // origin through the surface at grazing angles.
    float3 geometricNormal;
    // Whether the ray arrived on the triangle's authored front side (counter-clockwise winding, the
    // face normal pointing out of the volume). Both normals above already face the ray, so this is the
    // only record of inside/outside left — the dielectric branch needs it to know whether it is
    // entering or leaving the medium.
    bool frontFacing;
    float2 uv;
    // Interpolated secondary (baked-lighting) UV. Zero for meshes with no second UV set.
    float2 lightmapUV;
    // Interpolated world-space authored tangent (xyz) and bitangent sign (w), or zero where the mesh
    // has none: `preview_tangent_frame` then derives the frame from the triangle's UVs.
    float4 tangent;
    PathTracerTriangle triangle;
    bool didHit;
};

struct PreviewMaterialSample {
    float3 baseColor;
    float roughness;
    float metallic;
    float specularStrength;
    float clearcoat;
    float clearcoatRoughness;
    float sheen;
    float3 sheenTint;
    float sheenRoughness;
    float anisotropy;
    float anisotropyRotation;
    float ambientOcclusion;
    float3 emission;
    float3 normal;
};

struct PreviewTangentFrame {
    float3 tangent;
    float3 bitangent;
    bool valid;
};

struct PathTracerReuseSample {
    bool valid;
    float3 integrand; // f(x) = diffuseBRDF * cos * Le, unshadowed
    float target;     // p̂(x) = luminance(f(x)) at the current shading point
    float3 wi;
    float dist;
    uint light;
    float su, b1;
};
