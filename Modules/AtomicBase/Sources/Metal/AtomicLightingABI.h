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
    float4 anisotropy; // x=amount, y=rotation radians, z=sheen roughness, w=reserved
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
    float4 emissionTextureOptions; // x=has emission texture, y=baked-lighting layer count [0,4], z=emission daylight suppression, w=reserved
    float4 lightLayerWeights; // per-layer scalar weights for the baked-lighting layers (x=layer0 … w=layer3)
    float4 alphaMask; // x=opacity cutout threshold (0=off), y=has dedicated opacity map (texture 30, read .r), z=has subsurface mask (texture 31, read .r), w=blended, alpha or additive (1: output alpha is the resolved opacity)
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
    float4 volumetricRender;         // x=raymarch jitter strength (0=centered steps), y=TAA dither frame (else 0; march + shadow PCF noise), zw=reserved
    float4 clipPlane;                // section cut equation (nx,ny,nz,-distance); keep if dot(clipPlane,float4(worldPos,1))>=0. .zero disables.
    float4 clipCapColorAndEnabled;   // rgb=linear cap color, w=cut enabled (1/0)
    float4 rtShadowOptions;          // x=RT shadow mask active (0/1), y=mask layer count, zw=reserved
    float4 viewTransformOptions;     // x=defer view transform to post (1=write scene-referred HDR, skip exposure+tonemap), yzw=reserved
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
};
