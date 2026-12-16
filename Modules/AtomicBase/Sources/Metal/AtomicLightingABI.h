#pragma once
#include <metal_stdlib>
using namespace metal;

// Single source of truth for the two lighting-ABI uniform buffers the engine binds for every forward /
// surface draw: `MaterialUniforms` (fragment buffer(0)) and `FrameUniforms` (fragment buffer(1)).
//
// These were previously declared twice — canonically in `ShaderCommon.h` (what the engine's own `.metal`
// shaders compile against) and hand-mirrored in the public `AtomicSurfaceShader.h` (what host surface
// shaders compile against). Both views bind the *same* wire buffer, so any divergence reads garbage; yet
// each was hand-edited, so a field added to one and not the other compiled clean and only showed up as
// wrong pixels (this is exactly the parked-blob `atmosphereOzone` drift). Now `ShaderCommon.h` and
// `AtomicSurfaceShader.h` both `#include` this — there is exactly one definition, so the two can no longer
// disagree. Append-only across releases — pin host surface shaders to the engine version they build
// against. The layout must match the Swift `GPU*Uniforms` (guarded by `ShaderDataTests`).
//
// (The lean, deliberately-different `ShaderMaterialFrame` alias in `AtomicShaderMaterial.h` — a partial
// view of this buffer for custom non-surface fragments — stays separate by design; a test pins its
// atmosphere block to the byte offset it has here.)

// Forward-lighting budgets. Single-sourced here for the same reason the uniform structs are: they were
// declared twice (engine `Shaders.metal` and the public `AtomicSurfaceShader.h`) and nothing made the two
// agree, so raising one and not the other would silently light two code paths differently.
//
// These bound *loops and array reads*, not any buffer layout — the light array is a device buffer sized at
// runtime — so raising `maxForwardLights` is source-compatible. A host surface shader compiled against an
// older header keeps its old (lower) bound and simply stops shading the surplus; rebuild host shaders
// against the engine version they ship with.

/// Analytic lights one frame may submit. Bounds the `lights` buffer reads; the per-fragment cost is bounded
/// by the *per-tile* budget below, not by this number.
constant uint maxForwardLights = 512;
/// Lights one screen tile may list. The per-fragment loop bound on the tiled path, so it — not
/// `maxForwardLights` — is what fragment cost scales with. Binning retains every overlapping submitted
/// light, so the worst case reaches 512. Sparse tiles still iterate only their actual overlap count.
constant uint maxForwardLightsPerTile = 512;
/// Loop bound when no tile grid is bound (the untiled fallback iterates the submitted array directly, so it
/// has no per-tile bound to protect it). Keeping this at the historical budget stops a high-light scene from
/// silently costing 8× per fragment on a path that was never tiled; the surplus is reported the same way.
constant uint maxForwardLightsWithoutTiles = 64;
/// Loop bound inside the volumetric raymarch, which evaluates lights *per step* (up to 32) and consumes no
/// tile list. The product is what matters here, so this budget stays at the historical value independently
/// of `maxForwardLights`.
constant uint maxVolumetricLights = 64;

struct MaterialUniforms {
    float4 color;
    float4 flags; // x=hasDiffuse, y=hasSpecular, z=hasNormal, w=lightingEnabled
    float4 extra; // x=isEmissive, y=usesVertexColor, z=hasRoughness, w=hasMetallic
    float4 surface; // x=roughness, y=metallic, z=specularStrength, w=shininess
    float4 emission; // rgb=linear emission color, w=strength
    float4 clearcoat; // x=amount, y=roughness, z=unlit dynamic-light overlay enabled (0/1), w=overlay N-dot-L influence [0,1]
    float4 sheen; // rgb=linear tint, w=amount
    float4 anisotropy; // x=amount, y=rotation radians, z=sheen roughness, w=texture mapping (MaterialTextureMapping)
    float4 subsurface; // rgb=linear scattering color, w=amount
    float4 transmissionOptions; // x=ior, y=thickness, z=attenuation distance, w=subsurface radius (m)
    float4 attenuation; // rgb=linear attenuation color, w=the draw's lighting channels (0 = every channel; see atomic_lighting_channels_meet)
    float4 textureOptions; // x=hasAmbientOcclusion, y=hasORM, z=hasDisplacement, w=transmission
    float4 uvTransform; // xy=offset, zw=scale
    float4 textureFactors; // x=roughness, y=metallic, z=aoStrength, w=displacementScale
    float4 procedural; // grid: x=enabled, y=spacing, z=major interval, w=reserved; portal-backdrop draws: projection params (x=up axis, y=up scale, z=uv scale)
    float4 gridMinorColorAlpha;
    float4 gridMajorColorAlpha;
    float4 gridXAxisColorAlpha;
    float4 gridZAxisColorAlpha;
    float4 gridLineOptions; // x=minor px, y=major px, z=axis px, w=reserved
    float4 gridFade; // grid: x=start distance, y=end distance, zw=reserved; portal-backdrop draws: animation clock (x=time source 0 renderer/1 manual, y=manual phase seconds)
    float4 backdropOptions; // x=enabled, y=projection, z=depth behavior, w=layer count
    float4 backdropLayer0Transform; // xy=offset, zw=scale
    float4 backdropLayer0ScrollOpacity; // xy=scroll velocity, z=opacity, w=has texture
    float4 backdropLayer1Transform; // xy=offset, zw=scale
    float4 backdropLayer1ScrollOpacity; // xy=scroll velocity, z=opacity, w=has texture
    float4 emissionTextureOptions; // x=has emission texture, y=baked-lighting layer count [0,4], z=emission daylight suppression, w=diffuse roughness (0 = Lambert)
    float4 lightLayerWeights; // per-layer scalar weights for the baked-lighting layers (x=layer0 … w=layer3)
    float4 alphaMask; // x=opacity cutout threshold (0=off), y=has dedicated opacity map (texture 30, read .r), z=has subsurface mask (texture 31, read .r), w=blended, alpha or additive (1: output alpha is the resolved opacity)
    float4 horizontalTurn; // xy=cos, sin of the turn of the world-triplanar maps' y-facing plane about the vertical (MaterialUVTransform.horizontalRotation), zw=reserved
    float4 lightmap; // the draw's place in the scene lightmap (texture 38): atlas uv = uv1 * xy + zw; xy = 0 when the draw reads none (appended)
};

/// Decodes a lighting-channel mask (`LightingChannels.shaderValue`): 0 encodes every channel, so a
/// zero-filled light or material payload lights as before channels existed.
static inline uint atomic_lighting_channels(float encoded) {
    uint bits = uint(max(encoded, 0.0));
    return bits == 0u ? 0xFFFFFFu : bits;
}

/// Whether a light with `lightChannels` (`SceneLight.volumetricData.w`) reaches a surface with
/// `surfaceChannels` (`MaterialUniforms.attenuation.w`): they share at least one of the 24 channels.
static inline bool atomic_lighting_channels_meet(float lightChannels, float surfaceChannels) {
    return (atomic_lighting_channels(lightChannels) & atomic_lighting_channels(surfaceChannels) & 0xFFFFFFu) != 0u;
}

/// Alpha-cutout (opacity threshold) test shared by the forward pass and the depth/shadow/velocity
/// cutout prepasses. `threshold <= 0` disables the test, so a material without the channel keeps its
/// pre-cutout behaviour and the branch costs one compare. Returns true when the texel is masked out
/// and the caller must `discard_fragment()`.
static inline bool atomic_alpha_cutout_rejects(float opacity, float threshold) {
    return threshold > 0.0 && opacity < threshold;
}

/// Resolved opacity for the cutout test: the dedicated mask's red channel when one is bound,
/// otherwise the base colour's alpha. Both sources are already linear (Metal never applies the sRGB
/// transfer function to alpha, and mask maps are packed on a linear page).
static inline float atomic_alpha_cutout_opacity(float baseColorAlpha,
                                                bool hasOpacityTexture,
                                                texture2d<float> opacityTexture,
                                                sampler opacitySampler,
                                                float2 uv) {
    if (hasOpacityTexture) {
        return opacityTexture.sample(opacitySampler, uv).r;
    }
    return baseColorAlpha;
}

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
    float4 shadowOptions; // x=enabled, y=texel size, z=depth bias (texels), w=slope depth bias (kernel radii)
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
    float4 volumetricRender; // x=jitter strength, y=temporal dither frame, z=local-light anisotropy
    float4 clipPlane;                // section cut equation (nx,ny,nz,-distance); keep if dot(clipPlane,float4(worldPos,1))>=0. .zero disables.
    float4 clipCapColorAndEnabled;   // rgb=linear cap color, w=cut enabled (1/0)
    float4 rtShadowOptions;          // x=RT shadow mask active (0/1), y=mask layer count, z=surface atlas, w=map weight during fade
    float4 viewTransformOptions;     // x=defer view transform to post (1=write scene-referred HDR, skip exposure+tonemap),
                                     // yz=that transform's exposure stops and tone-map mode,
                                     // w=opaque forward draws write their indirect share to alpha (post AO)
    float4 ssgiOptions;              // x=SSGI injection active (0/1), y=intensity, zw=1/viewport size px (texture(26) = irradiance+confidence)
    float4 spotShadowAreaRadii;      // per spot-shadow slice: area-light PCSS source-radius coefficient; zero = ordinary spot PCF
    float4 atmosphereOzone;          // rgb=ozone-like absorption, w=atmosphere shell thickness (append-only)
    // --- Scene and sky inputs for shader materials (append-only) ---
    float4x4 inverseViewProj;        // clip space -> world
    float4 viewportSize;             // xy = target size in pixels, zw = reciprocal
    float4 sceneInputs;              // x = texture(16) holds the opaque scene colour behind the draw, y = texture(32) holds its depth (0 = placeholder), zw = reserved
    float4 skyZenith;                // rgb = linear sky zenith colour, w = sky kind (0 none, 1 gradient, 2 environment cube in texture(9))
    float4 skyHorizon;               // rgb = linear horizon colour, w = environment intensity
    float4 skyGround;                // rgb = linear ground colour, w = highest mip of texture(9)
    float4 skySunDirection;          // xyz = direction toward the sky's sun, w = glow exponent
    float4 skySunColor;              // rgb = linear sun colour, w = intensity
    // --- Directional cascades stored wrapped (append-only) ---
    float4 shadowCascadeWrapU;       // per cascade (x..w): added to the cascade's uv.x to reach its window in the wrapped map
    float4 shadowCascadeWrapV;       // per cascade (x..w): the same for uv.y
    // --- Section-cut bound (append-only) ---
    float4 clipBound;                // second cut plane (nx,ny,nz,-distance): cut only where both planes cut. .zero = no bound.
    // --- Sky occlusion (append-only; see `sky_occlusion_visibility`) ---
    float4x4 skyOcclusionViewProj;   // world -> clip of the top-down sky-occlusion map (texture 33)
    float4 skyOcclusionParams;       // x = enabled (0/1), y = strength [0,1], z = ray reach (m), w = world height of the map's top plane
    float4 skyOcclusionDepth;        // x = depth range (m) the map spans below its top, y = texel world size (m), z = normal offset (m), w = softness (m)
    // --- Probe volume (append-only; see `atomic_probe_volume_irradiance`) ---
    float4 probeVolumeOrigin;        // xyz = world position of probe (0,0,0), w = enabled (0/1)
    float4 probeVolumeSpacing;       // xyz = metres between probes per axis, w = distance cap of the probes' depth maps (m)
    float4 probeVolumeCounts;        // xyz = probes per axis, w = probe tiles per atlas row
    float4 probeVolumeParams;        // x = intensity open to the sky, y = intensity under cover, z = normal bias (m), w = view bias (m)
    // --- Directional casters (append-only) ---
    float4 shadowCascadeCasterReach[4]; // per cascade: where in its clip xy a lookup can meet a caster, xy = min, zw = max
    // --- Reflection injection (append-only) ---
    float4 reflectionOptions;        // x = active (0/1): texture(37) = reflected radiance + confidence, y = max roughness, zw = 1/viewport size px
    // --- Scene lightmap (append-only; `RendererLightmapSettings`) ---
    float4 lightmapParams;           // x = active (0/1): texture(38)/(39) = baked indirect irradiance, the daylight's/the lamps',
                                     // y = intensity open to the sky, z = the daylight's under cover, w = the lamps' under cover
    // --- Sky occlusion's light (append-only) ---
    float4 skyOcclusionLight;        // x = directional scale under cover, y = classified, z = sheltered channels, w = roof Y
    // --- Surface shadow regions (append-only; see `surface_shadow_region_share`) ---
    float4 surfaceShadowRegionParams; // x = box count (0 = the map weight covers the whole atlas), y = margin (m),
                                      // z = widest directional penumbra tangent, w = widest lamp radius (m)
    float4 surfaceShadowRegions[8];   // per box: [2i].xyz = lower corner, [2i + 1].xyz = upper corner
    // --- Interior daylight (append-only; see `interior_daylight`) ---
    float4 interiorDaylightParams;    // x = surface atlas layer of sky visibility (-1 none), y = 1 with a room grid bound,
                                      // plus the old light's share while it eases,
                                      // z = room lookup offset in front of a surface (m), w = grid cell size (m)
    float4 interiorDaylightGrid;      // xy = world (x, z) of the grid's origin, z = columns, w = rows
    float4 interiorDaylightHeights;   // x = world Y of the storey's floor, y = of its ceiling,
                                      // z = unused, w = the sky layer's weight: 0...1 over
                                      // the room's mean share of the sky, 1...2 over the old sky's layer after it
    float4 volumetricBoundsMin; // xyz = world-space lower corner, w = bounded medium (0/1)
    float4 volumetricBoundsMax; // xyz = upper corner, w = footprint mask enabled
    uint volumetricFootprint[32]; // X bits for each Z row
    // --- Interior light gains (append-only; `RendererInteriorLightGains`) ---
    float4 interiorDaylightGains;     // in a room: x = the sky, y = the room's bounce, z = directional lights, w = glow
};

// Punctual (point/spot) distance attenuation over the light's finite range, shared by the raster and the path
// tracer. `falloffMode` is the per-light curve selector (`LightDistanceFalloff`): 0 = smooth quadratic window
// (1 - d/r)^2, the default look; 1 = linear (1 - d/r), the classic lightmap-era falloff where a light visibly
// reaches most of its authored range; 2 = inverse square, as real light, under a window that keeps it whole until
// near the range. Every curve is exactly zero at range, so range-based light culling and tiling stay valid.
// Directional and area lights never call this.
constant float atomicInverseSquareMinDistance = 0.1; // m: nearer than a bulb's own size a point light blows up
static inline float atomic_punctual_attenuation(float distanceToLight, float range, float falloffMode) {
    float share = saturate(distanceToLight / max(range, 0.0001));
    if (falloffMode > 1.5) {
        float window = 1.0 - share * share * share * share;
        float nearest = max(distanceToLight, atomicInverseSquareMinDistance);
        return window * window / (nearest * nearest);
    }
    float window = 1.0 - share;
    return falloffMode > 0.5 ? window : window * window;
}

// The highlight roll-off (`RendererToneMappingMode.highlightRolloff`): as it is up to the knee, then eased into white,
// which it reaches only at infinity. Per channel, so a lamp's core goes white as on film.
constant float atomicHighlightKnee = 0.8;
static inline float3 atomic_highlight_rolloff(float3 color) {
    float span = 1.0 - atomicHighlightKnee;
    float3 over = max(color - atomicHighlightKnee, 0.0) / span;
    return min(color, atomicHighlightKnee) + span * over / (1.0 + over);
}

// A bounded medium may leave parts of its footprint empty. Test before sampling any lights.
static inline bool atomic_medium_contains(float3 point, float4 lower, float4 upper, constant uint* rows) {
    if (upper.w < 0.5) { return true; }
    float2 uv = (point.xz - lower.xz) / (upper.xz - lower.xz);
    uint2 cell = uint2(clamp(uv * 32.0f, 0.0f, 31.0f));
    return (rows[cell.y] & (1u << cell.x)) != 0u;
}

// Return (entry, length) along a unit primary ray. Spend all steps inside the visible medium,
// even for a distant camera. A parallel ray on a slab face must not produce 0 * infinity.
static inline float2 atomic_medium_interval(float3 origin, float3 direction, float surfaceDistance,
                                            float maxDistance, float4 lower, float4 upper) {
    if (lower.w < 0.5) {
        return float2(0.0, min(surfaceDistance, maxDistance));
    }
    float start = 0.0;
    float end = surfaceDistance;
    for (int axis = 0; axis < 3; ++axis) {
        if (abs(direction[axis]) < 1e-8f) {
            if (origin[axis] < lower[axis] || origin[axis] > upper[axis]) {
                return float2(0.0);
            }
            continue;
        }
        float a = (lower[axis] - origin[axis]) / direction[axis];
        float b = (upper[axis] - origin[axis]) / direction[axis];
        start = max(start, min(a, b));
        end = min(end, max(a, b));
    }
    return float2(start, clamp(end - start, 0.0f, maxDistance));
}

// =============================================================================
// Sky occlusion's ranges (`MetalSkyOcclusionPass`, `SkyOcclusion.metal`): per tile of this many height-map
// texels across, the lowest and the highest caster top around it, read by the forward shader.
// =============================================================================

/// Height-map texels across one tile of sky occlusion's ranges (`MetalSkyOcclusionPass.tileTexels`).
constant uint skyOcclusionTileTexels = 8;

/// A top height where the height map does not reach (`sky_occlusion_top_height`).
constant float skyOcclusionNoHeight = -1.0e6;

// =============================================================================
// Probe volume: a grid of irradiance probes, each with two octahedral tiles in two
// atlases — irradiance (rgb, alpha = the probe's state, below) in 8×8 texels and distance moments (mean, mean²) in
// 16×16 texels, a one-texel border around each tile so bilinear filtering wraps across the octahedron's
// seams. Shared by the forward shader and the probes' own update (bounces read the previous cycle).
// =============================================================================

/// A probe's state: inside geometry, under the open sky, or under a roof.
constant float atomicProbeInactive = 0.0;
constant float atomicProbeOpen = 1.0;
constant float atomicProbeSheltered = 2.0;

/// Weight of the probes a point sees from which on it takes light from no other.
constant float atomicProbeSeenWeight = 0.05;

/// For a point that takes light from any probe (``atomic_probe_volume_irradiance``'s `covered`).
constant float atomicProbeAnyCover = -1.0;

/// Texels per side of a probe's irradiance tile, border included.
constant uint atomicProbeIrradianceTile = 8;
/// Texels per side of a probe's distance tile, border included.
constant uint atomicProbeDepthTile = 16;

/// The grid of one probe volume, unpacked from the four `probeVolume*` uniforms.
struct AtomicProbeVolumeGrid {
    float3 origin;
    float3 spacing;
    int3 counts;
    uint columns;
    float maxDistance;
    float normalBias;
    float viewBias;
};

static inline AtomicProbeVolumeGrid atomic_probe_volume_grid(float4 origin, float4 spacing, float4 counts, float4 params) {
    AtomicProbeVolumeGrid grid;
    grid.origin = origin.xyz;
    grid.spacing = max(spacing.xyz, float3(1.0e-3));
    grid.counts = max(int3(counts.xyz + 0.5), int3(1));
    grid.columns = max(uint(counts.w + 0.5), 1u);
    grid.maxDistance = max(spacing.w, 1.0e-3);
    grid.normalBias = params.z;
    grid.viewBias = params.w;
    return grid;
}

static inline float2 atomic_probe_sign_not_zero(float2 v) {
    return float2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0);
}

/// Unit direction → octahedral coordinates in [-1, 1]², +Y at the centre.
static inline float2 atomic_probe_oct_encode(float3 n) {
    float3 a = abs(n);
    float2 p = n.xz / max(a.x + a.y + a.z, 1.0e-6);
    if (n.y < 0.0) {
        p = (1.0 - abs(p.yx)) * atomic_probe_sign_not_zero(p);
    }
    return p;
}

/// Octahedral coordinates in [-1, 1]² → unit direction.
static inline float3 atomic_probe_oct_decode(float2 e) {
    float3 v = float3(e.x, 1.0 - abs(e.x) - abs(e.y), e.y);
    if (v.y < 0.0) {
        v.xz = (1.0 - abs(v.zx)) * atomic_probe_sign_not_zero(v.xz);
    }
    return normalize(v);
}

static inline uint atomic_probe_index(int3 c, int3 counts) {
    return uint(c.x + counts.x * (c.z + counts.z * c.y));
}

/// The atlas texel where probe `index`'s tile starts.
static inline uint2 atomic_probe_tile_origin(uint index, uint columns, uint tile) {
    return uint2(index % columns, index / columns) * tile;
}

/// Normalised atlas coordinates of direction `dir` in probe `index`'s tile.
static inline float2 atomic_probe_atlas_uv(uint index, float3 dir, uint columns, uint tile, float2 atlasSize) {
    float interior = float(tile - 2);
    float2 texel = float2(atomic_probe_tile_origin(index, columns, tile)) + 1.0
        + (atomic_probe_oct_encode(dir) * 0.5 + 0.5) * interior;
    return texel / atlasSize;
}

/// How strongly a surface at `position` sits inside the volume: 1 up to one spacing past the outer
/// probes (a floor or ceiling just beyond the last layer is still the room's), falling to 0 one spacing
/// further.
static inline float atomic_probe_volume_coverage(float3 position, AtomicProbeVolumeGrid grid) {
    float3 extent = float3(grid.counts - 1) * grid.spacing;
    float3 outside = max(grid.origin - position, float3(0.0)) + max(position - (grid.origin + extent), float3(0.0));
    float3 fade = saturate(2.0 - outside / grid.spacing);
    return fade.x * fade.y * fade.z;
}

/// Irradiance (pre-albedo, in the units of the ambient term) a surface at `position` with normal `N`
/// receives from the probes, seen from `V` (toward the viewer). The eight probes of the surrounding
/// cell are blended trilinearly, weighted toward the probes in front of the surface and by Chebyshev
/// visibility from their distance maps, so light does not pass through walls. Inactive probes (inside
/// geometry) are skipped. `covered` is how much of a roof the point has over it (0...1): a wall thinner
/// than the probes' spacing lets probes of the other side through, so a point takes its light from probes
/// covered like itself, or from any with `atomicProbeAnyCover`. `coverage` returns how much of the result to use (0 outside the volume or
/// with no usable probe).
static inline float3 atomic_probe_volume_irradiance(float3 position,
                                             float3 N,
                                             float3 V,
                                             float covered,
                                             AtomicProbeVolumeGrid grid,
                                             texture2d<float> irradianceAtlas,
                                             texture2d<float> depthAtlas,
                                             thread float& coverage) {
    coverage = atomic_probe_volume_coverage(position, grid);
    if (coverage <= 0.0) {
        return float3(0.0);
    }
    constexpr sampler atlasSampler(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 irradianceSize = float2(irradianceAtlas.get_width(), irradianceAtlas.get_height());
    float2 depthSize = float2(depthAtlas.get_width(), depthAtlas.get_height());

    float3 biased = position + N * grid.normalBias + V * grid.viewBias;
    float3 cell = (biased - grid.origin) / grid.spacing;
    int3 base = clamp(int3(floor(cell)), int3(0), max(grid.counts - 2, int3(0)));
    float3 alpha = saturate(cell - float3(base));

    float3 sum = float3(0.0);
    float weightSum = 0.0;
    // The same without visibility, for a point none of its probes sees.
    float3 unseenSum = float3(0.0);
    float unseenWeightSum = 0.0;
    for (uint corner = 0; corner < 8; ++corner) {
        int3 offset = int3(corner & 1u, (corner >> 1) & 1u, (corner >> 2) & 1u);
        int3 c = min(base + offset, grid.counts - 1);
        uint index = atomic_probe_index(c, grid.counts);
        // The update writes identical state to the entire tile, including the replicated
        // octahedral border. Filtering never crosses tiles, so one fetch supplies RGB and state.
        float4 probeSample = irradianceAtlas.sample(atlasSampler,
            atomic_probe_atlas_uv(index, N, grid.columns, atomicProbeIrradianceTile, irradianceSize));
        float state = probeSample.a;
        if (state < 0.5) {
            continue;
        }
        float3 probePosition = grid.origin + float3(c) * grid.spacing;

        // Probes behind the surface count less, never nothing (a thin wall still gets light).
        float3 toProbe = normalize(probePosition - position);
        float facing = (dot(toProbe, N) + 1.0) * 0.5;
        float weight = facing * facing + 0.2;
        float unseenWeight = weight;

        // Chebyshev visibility: is the biased point nearer the probe than the surfaces it saw that way?
        float3 probeToPoint = biased - probePosition;
        float distance = length(probeToPoint);
        float3 direction = distance > 1.0e-5 ? probeToPoint / distance : float3(0.0, 1.0, 0.0);
        float2 moments = depthAtlas.sample(atlasSampler,
            atomic_probe_atlas_uv(index, direction, grid.columns, atomicProbeDepthTile, depthSize)).rg;
        if (distance > moments.x) {
            float variance = abs(moments.x * moments.x - moments.y);
            float excess = distance - moments.x;
            float visibility = variance / (variance + excess * excess);
            weight *= max(visibility * visibility * visibility, 0.0);
        }
        weight = max(weight, 1.0e-6);
        // Crush tiny weights so a probe that barely sees the point cannot tint it.
        const float crush = 0.2;
        if (weight < crush) {
            weight *= weight * weight / (crush * crush);
        }
        if (covered >= 0.0) {
            float sheltered = state > 1.5 ? 1.0 : 0.0;
            float match = saturate(1.0 - abs(covered - sheltered));
            weight *= match;
            unseenWeight *= match;
        }
        float3 trilinear = mix(1.0 - alpha, alpha, float3(offset));
        weight *= trilinear.x * trilinear.y * trilinear.z;
        unseenWeight *= trilinear.x * trilinear.y * trilinear.z;

        float3 irradiance = probeSample.rgb;
        // Blend in square-root space: smoother gradients between a lit and a dark probe.
        float3 root = sqrt(max(irradiance, float3(0.0)));
        sum += weight * root;
        weightSum += weight;
        unseenSum += unseenWeight * root;
        unseenWeightSum += unseenWeight;
    }
    if (unseenWeightSum <= 1.0e-6) {
        coverage = 0.0;
        return float3(0.0);
    }
    // A point hidden from all of them, behind furniture or in a narrow gap, takes the light round it.
    float seen = smoothstep(0.0, atomicProbeSeenWeight, weightSum);
    float3 blended = mix(unseenSum / unseenWeightSum, sum / max(weightSum, 1.0e-6), seen);
    return blended * blended;
}
