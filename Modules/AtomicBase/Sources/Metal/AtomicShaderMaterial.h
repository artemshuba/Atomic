#ifndef ATOMIC_SHADER_MATERIAL_H
#define ATOMIC_SHADER_MATERIAL_H

#include <metal_stdlib>
#include "AtomicAerialPerspective.h"
using namespace metal;

// =============================================================================
// Atomic — public ShaderMaterial ABI + reusable shading helpers.
//
// Include this from a host raster `ShaderMaterial` fragment so you do not hand-mirror engine uniform
// layouts. For every forward draw the engine binds:
//   buffer(1)        ShaderMaterialFrame      — leading FrameUniforms fields (viewProj, camera+time, ambient+light count) + atmosphere block
//   buffer(2)        SceneLight[]             — scene lights; count = uint(frame.ambientColorAndLightCount.w)
//   buffer(5)        ShaderMaterialParameters — your fixed parameters (16 float4)
//   buffer(6)        your own struct          — textures and numbers by name (ShaderMaterial.inputs), when declared:
//                        struct Inputs { texture2d<float> wear; texture2d_array<half> leaves; float depth; };
//                        constant Inputs& inputs [[buffer(6)]]
//                      Members: texture2d / texture2d_array of float or half, and float..float4, 4096 bytes in all.
//                      A texture that is missing samples opaque white, a number that is missing is 0.
//   texture(18..21)  — your custom textures by slot (ShaderMaterial.textureReferences, in order)
//   texture(22)      — atmosphere transmittance LUT
//   texture(27)/(28) — atmosphere aerial radiance/transmittance froxel LUTs
//   texture(29)      — atmosphere multiple-scattering LUT
//   texture(9)       — texturecube: the prefiltered environment (when frame.skyZenith.w == 2)
//   texture(16)      — the opaque scene colour behind the draw (transparent pass; frame.sceneInputs.x)
//   texture(32)      — depth2d: the opaque scene depth behind the draw (transparent pass;
//                      frame.sceneInputs.y). Copied only in frames whose transparent shader materials
//                      read it, so declare it only where you use it.
//   sampler(0)       — a linear sampler
// Your fragment receives `ShaderMaterialVertex` via [[stage_in]].
//
// The structs below match the engine's internal definitions (a parity test guards drift) and are
// append-only across releases — pin this header to the engine version you build against. The helpers are
// generic building blocks (water, flags, glints, …), NOT a domain material: compose your own look.
// =============================================================================

struct ShaderMaterialVertex {
    float4 position [[position]];
    float3 worldPos;
    float3 color;
    float3 normal;
    float2 uv;
    float2 uv1;
    // World-space authored tangent (xyz along +u) and bitangent sign (w), or zero where the mesh has
    // none. Pass it to `surface_tangent_frame` for normal maps. A host vertex function that builds
    // this struct itself must set it, to zero when it has no tangent.
    float4 tangent;
};

struct ShaderMaterialFrame {
    float4x4 viewProj;
    float4 cameraPositionAndTime;     // xyz = camera world position, w = time (seconds)
    float4 ambientColorAndLightCount; // rgb = ambient color, w = active light count
    // --- Atmosphere block (additive) ---
    // The engine binds the *full* frame-uniform buffer at buffer(1); these fields alias the trailing
    // atmosphere parameters at their real byte offsets. Everything between the header above and the
    // atmosphere block is reserved padding you never read — it lets a custom transparent fragment call
    // `atomic_aerial_perspective` (below) without hand-mirroring the entire engine uniform layout. When
    // the atmosphere is disabled `atmosphereEnabledRadii.x < 0.5` and the helper is a no-op, so this
    // block is inert for hosts that ignore it.
    float4 _reservedForwardBlock[49]; // engine-internal fields (renderer/shadows/IBL/fog/volumetrics/…)
    float4 atmosphereEnabledRadii;    // x=enabled, y=bottom radius, z=top radius, w=intensity
    float4 atmosphereRayleigh;        // rgb=Rayleigh scattering, w=Rayleigh scale height
    float4 atmosphereMie;             // x=Mie scattering, y=Mie scale height, z=anisotropy g, w=Mie extinction
    float4 atmospherePlanetCenter;    // xyz=planet center (world), w unused
    float4 volumetricRender; // x=jitter strength, y=temporal dither frame, z=local-light anisotropy
    float4 clipPlane;                 // section-cut plane (nx,ny,nz,-distance); .zero = no cut (appended, inert for hosts)
    float4 clipCapColorAndEnabled;    // rgb=linear cap color, w=cut enabled (appended, inert for hosts)
    float4 rtShadowOptions;           // x=RT shadow mask active (0/1), y=mask layer count, z=surface atlas, w=map weight during fade (appended, inert for hosts)
    // x=1: engine applies exposure+tone map in post (HDR ordering) — emit scene-referred linear
    // color; x=0: emit final display-referred color. When x=1 the engine also publishes the transform
    // it will apply, so a fragment that authors a *display-referred* look can invert it and survive the
    // deferral unchanged (see `atomic_invert_view_transform`): y = exposure in stops (raw; the composite
    // clamps to [-10,10] and exp2's it), z = tone-mapping mode (0 none / 1 Reinhard / 2 ACES
    // approximation / 3 ACES normalized white). w=reserved. Display-referred frames leave the whole
    // vector zero. Naming previously-reserved lanes — no layout change.
    float4 viewTransformOptions;
    float4 ssgiOptions;               // engine screen-space GI injection state (appended, inert for hosts)
    float4 spotShadowAreaRadii;       // engine area-light shadow-map PCSS state (appended, inert for hosts)
    float4 atmosphereOzone;           // rgb=ozone-like absorption, w=shell thickness (appended)
    // --- Scene and sky inputs (appended; see the slot map above and the helpers below) ---
    float4x4 inverseViewProj;         // clip space -> world
    float4 viewportSize;              // xy = target size in pixels, zw = reciprocal
    float4 sceneInputs;               // x = texture(16) is the opaque scene colour behind, y = texture(32) its depth (0 = placeholder)
    float4 skyZenith;                 // rgb = linear zenith colour, w = sky kind (0 none, 1 gradient, 2 cube in texture(9))
    float4 skyHorizon;                // rgb = linear horizon colour, w = environment intensity
    float4 skyGround;                 // rgb = linear ground colour, w = highest mip of texture(9)
    float4 skySunDirection;           // xyz = toward the sky's sun, w = glow exponent
    float4 skySunColor;               // rgb = linear sun colour, w = intensity
    float4 shadowCascadeWrapU;        // engine directional-cascade storage offsets (appended, inert for hosts)
    float4 shadowCascadeWrapV;        // engine directional-cascade storage offsets (appended, inert for hosts)
    float4 clipBound;                 // section-cut bound plane; .zero = no bound (appended, inert for hosts)
    float4x4 skyOcclusionViewProj;    // engine sky-occlusion map transform (appended, inert for hosts)
    float4 skyOcclusionParams;        // engine sky-occlusion parameters (appended, inert for hosts)
    float4 skyOcclusionDepth;         // engine sky-occlusion depth terms (appended, inert for hosts)
    float4 probeVolumeOrigin;         // engine probe-volume grid (appended, inert for hosts)
    float4 probeVolumeSpacing;        // engine probe-volume grid (appended, inert for hosts)
    float4 probeVolumeCounts;         // engine probe-volume grid (appended, inert for hosts)
    float4 probeVolumeParams;         // engine probe-volume parameters (appended, inert for hosts)
    float4 shadowCascadeCasterReach[4]; // engine directional-caster extents (appended, inert for hosts)
    float4 reflectionOptions;         // engine reflection injection (appended, inert for hosts)
    float4 lightmapParams;            // engine scene lightmap (appended, inert for hosts)
    float4 skyOcclusionLight;         // engine sky occlusion's light (appended, inert for hosts)
    float4 surfaceShadowRegionParams; // engine surface shadow regions (appended, inert for hosts)
    float4 surfaceShadowRegions[8];   // engine surface shadow regions (appended, inert for hosts)
    float4 interiorDaylightParams;    // engine interior daylight (appended, inert for hosts)
    float4 interiorDaylightGrid;      // engine interior daylight (appended, inert for hosts)
    float4 interiorDaylightHeights;   // engine interior daylight (appended, inert for hosts)
    float4 volumetricBoundsMin; // xyz = world-space lower corner, w = bounded medium (0/1)
    float4 volumetricBoundsMax; // xyz = upper corner, w = footprint mask enabled
    uint volumetricFootprint[32]; // X bits for each Z row
};

struct SceneLight {
    float4 positionAndType;     // xyz=world position, w=0 point / 1 directional / 2 spot
    float4 directionAndRange;   // xyz=world direction the light travels, w=range
    float4 colorAndIntensity;   // rgb=color, w=intensity
    float4 shadowData;
    float4 volumetricData;      // x=participates in volumetrics (0/1), y=volumetric multiplier,
                                // z=distance falloff mode (0=smooth window, 1=linear), w=lighting channels (0=all)
    float4 rtShadowData;        // x=RT shadow-mask layer (-1=none); point: yzw=shade transmittance (appended, inert for hosts)
    float4 areaTangentAndHalfWidth; // area rect (type 3): xyz=world tangent (width axis), w=half-width; point: xyz=shade axis, w=shade edge half-width (0=no shade) (appended, inert for hosts)
    float4 areaData;            // area rect (type 3): x=half-height, y=two-sided (0/1); point: xy=shade bottom/top opening half-angles; zw=reserved (appended, inert for hosts)
};

struct ShaderMaterialParameters {
    float4 vector0;  float4 vector1;  float4 vector2;  float4 vector3;
    float4 vector4;  float4 vector5;  float4 vector6;  float4 vector7;
    float4 vector8;  float4 vector9;  float4 vector10; float4 vector11;
    float4 vector12; float4 vector13; float4 vector14; float4 vector15;
};

// --- Reusable shading building blocks (generic; not domain-specific) ---

/// The scene's key (first) directional light. Returns true and sets `dir` (normalized, toward the
/// light) / `radiance` when a directional light is present; otherwise a straight-up fallback. Pass
/// `count = uint(frame.ambientColorAndLightCount.w)`.
static inline bool atomic_primary_directional_light(constant SceneLight* lights, uint count,
                                            thread float3& dir, thread float3& radiance) {
    for (uint i = 0; i < count; ++i) {
        if (lights[i].positionAndType.w == 1.0) {
            dir = normalize(-lights[i].directionAndRange.xyz);
            radiance = max(lights[i].colorAndIntensity.rgb, float3(0.0)) * max(lights[i].colorAndIntensity.w, 0.0);
            return true;
        }
    }
    dir = float3(0.0, 1.0, 0.0);
    radiance = float3(0.0);
    return false;
}

/// Schlick Fresnel reflectance from the view angle (`NdotV` in [0,1]); `F0` = normal-incidence reflectance.
static inline float atomic_fresnel_schlick(float NdotV, float F0) {
    float m = clamp(1.0 - NdotV, 0.0, 1.0);
    float m2 = m * m;
    return F0 + (1.0 - F0) * (m2 * m2 * m);
}

/// Specular "glint" toward a light: a Blinn-Phong highlight of `power` sharpness. N, V, L normalized.
static inline float atomic_specular_glint(float3 N, float3 V, float3 L, float power) {
    float3 H = normalize(L + V);
    return pow(saturate(dot(N, H)), max(power, 1.0));
}

/// Two crossing animated waves perturbing `normal` for water-like ripples (also flags, jelly, heat-haze).
/// `waveParams`: x=slope strength, y=primary frequency, z=secondary frequency.
/// `animationParams`: x=primary scroll speed, y=secondary scroll speed. `time` in seconds.
static inline float3 atomic_ripple_normal(float3 normal, float2 uv,
                                        float4 waveParams, float4 animationParams, float time) {
    constexpr float tau = 6.28318530718;
    float strength = max(waveParams.x, 0.0);
    float primary = max(waveParams.y, 1.0);
    float secondary = max(waveParams.z, 1.0);
    float primaryOffset = time * animationParams.x;
    float secondaryOffset = time * animationParams.y;

    float3 reference = abs(normal.y) < 0.95 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    float3 tangent = normalize(cross(reference, normal));
    float3 bitangent = normalize(cross(normal, tangent));

    float phaseA = (uv.x * primary + uv.y * primary * 0.37 + primaryOffset) * tau;
    float phaseB = (uv.x * -secondary * 0.61 + uv.y * secondary + secondaryOffset) * tau;
    float slopeU = (cos(phaseA) + 0.45 * cos(phaseB)) * strength;
    float slopeV = (0.37 * cos(phaseA) - 0.45 * sin(phaseB)) * strength;

    return normalize(normal + tangent * slopeU + bitangent * slopeV);
}

/// Deterministic 2D hash in [0,1] (texture-free), used by the value-noise helper.
static inline float atomic_hash21(float2 p) {
    p = fract(p * float2(123.34, 345.45));
    p += dot(p, p + 34.345);
    return fract(p.x * p.y);
}

/// Smooth 2D value noise in [0,1] (bilinear smoothstep over a hashed lattice).
static inline float atomic_value_noise(float2 p) {
    float2 i = floor(p);
    float2 f = fract(p);
    float2 u = f * f * (3.0 - 2.0 * f);
    float a = atomic_hash21(i + float2(0.0, 0.0));
    float b = atomic_hash21(i + float2(1.0, 0.0));
    float c = atomic_hash21(i + float2(0.0, 1.0));
    float d = atomic_hash21(i + float2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

/// Fractal Brownian motion in ~[0,1]: `octaves` (clamped 1…8) layers of value noise at doubling
/// frequency / halving amplitude. Scroll `p` by time for animated cloud/coverage fields.
static inline float atomic_fbm(float2 p, int octaves) {
    int count = clamp(octaves, 1, 8);
    float value = 0.0;
    float amplitude = 0.5;
    float totalAmplitude = 0.0;
    for (int i = 0; i < count; ++i) {
        value += amplitude * atomic_value_noise(p);
        totalAmplitude += amplitude;
        p *= 2.0;
        amplitude *= 0.5;
    }
    return value / max(totalAmplitude, 1e-4);
}

/// Coverage mask in [0,1] from a density field (e.g. `atomic_fbm`): higher `coverage` → more covered
/// area, `softness` widens the threshold edge. Drive `coverage` from a parameter and light the resulting
/// surface with `atomic_primary_directional_light` for incidence-consistent lighting (e.g. a cloud shell).
static inline float atomic_coverage_mask(float density, float coverage, float softness) {
    float threshold = 1.0 - clamp(coverage, 0.0, 1.0);
    float edge = max(softness, 1e-3);
    return smoothstep(threshold, threshold + edge, density);
}

// --- Deferred view transform: inverse, for display-referred authored content ---

/// Converts a **display-referred** color into the scene-referred value that the engine's deferred view
/// transform will map back to it, so `composite(exposure * result) == displayColor`. Returns
/// `displayColor` untouched when the transform is not deferred (`viewTransformOptions.x < 0.5`), which is
/// every frame on the display-referred path — so wrapping a fragment's final color in this call is a
/// no-op there.
///
/// Why this exists: most content is *scene-referred* — it emits radiance and wants exposure and the tone
/// curve applied to it. But some content is authored as a finished image at a reference exposure and is
/// deliberately **exposure-invariant**: baked deep-sky backdrops (a Milky Way panorama), star fields, and
/// schematic map glyphs. Those fragments historically wrote their final color straight to a
/// display-referred target, bypassing the view transform entirely. Under HDR ordering the composite would
/// apply exposure + tone mapping to that already-finished value, and any scene whose exposure differs from
/// the authoring reference (say a body far from the star, carrying a large solar-distance compensation)
/// washes the backdrop out toward white. Inverting here keeps the authored look bit-for-bit while still
/// letting everything else in the frame enjoy scene-referred compositing.
///
/// Precision: each branch clamps its input away from the operator's asymptote, because the inverse grows
/// without bound as display white is approached — Reinhard at `y → 1`, the ACES rational at `y → a/c`.
/// A display value *at* white therefore maps to a large-but-finite scene value (for the ACES modes,
/// ≈ the 11.2 white point), not to infinity. That is the intended behavior: authored white stays white
/// through the round trip, and content that reaches it lands just above a scene-referred bloom threshold,
/// which is why authored star cores acquire a small physically-sensible glow rather than staying inert.
static inline float3 atomic_invert_view_transform(float3 displayColor,
                                                  constant ShaderMaterialFrame& frame) {
    if (frame.viewTransformOptions.x < 0.5) {
        return displayColor;
    }
    float exposureMultiplier = exp2(clamp(frame.viewTransformOptions.y, -10.0, 10.0));
    float3 y = max(displayColor, float3(0.0));
    uint toneMappingMode = (uint)round(frame.viewTransformOptions.z);

    if (toneMappingMode == 1) { // Reinhard: y = x / (x + 1)  ->  x = y / (1 - y)
        y = min(y, float3(0.9995));
        return (y / max(float3(1.0) - y, float3(1e-6))) / exposureMultiplier;
    }
    if (toneMappingMode == 2 || toneMappingMode == 3) {
        // Narkowicz ACES rational: y = (x(ax + b)) / (x(cx + d) + e). Solving for x gives the quadratic
        // (a - y*c)x^2 + (b - y*d)x - y*e = 0, whose positive root is the inverse. Mode 3 normalises the
        // forward curve by its value at the ACES white point, so undo that scale first.
        const float a = 2.51;
        const float b = 0.03;
        const float c = 2.43;
        const float d = 0.59;
        const float e = 0.14;
        if (toneMappingMode == 3) {
            const float whitePoint = 11.2;
            const float whiteScale = (whitePoint * (a * whitePoint + b))
                                   / (whitePoint * (c * whitePoint + d) + e);
            y *= whiteScale;
        }
        // Below the asymptote a/c, where the quadratic's leading coefficient stays positive.
        y = min(y, float3(a / c - 1e-4));
        float3 leading = a - y * c;
        float3 linear = b - y * d;
        float3 discriminant = max(linear * linear + 4.0 * leading * (y * e), float3(0.0));
        float3 x = (-linear + sqrt(discriminant)) / max(2.0 * leading, float3(1e-6));
        return max(x, float3(0.0)) / exposureMultiplier;
    }
    // Mode 0 (no tone map): the composite only clamps, so the inverse is the exposure division alone.
    return y / exposureMultiplier;
}

// --- Volumetric building blocks (generic; nebulae, fog volumes, dust, smoke) ---

/// Deterministic 3D hash in [0,1], used by the 3D value-noise helper.
static inline float atomic_hash31(float3 p) {
    p = fract(p * float3(123.34, 345.45, 567.56));
    p += dot(p, p + 34.345);
    return fract(p.x * p.y * p.z);
}

/// Smooth 3D value noise in [0,1] (trilinear smoothstep over a hashed lattice).
static inline float atomic_value_noise_3d(float3 p) {
    float3 i = floor(p);
    float3 f = fract(p);
    float3 u = f * f * (3.0 - 2.0 * f);
    float c000 = atomic_hash31(i + float3(0.0, 0.0, 0.0));
    float c100 = atomic_hash31(i + float3(1.0, 0.0, 0.0));
    float c010 = atomic_hash31(i + float3(0.0, 1.0, 0.0));
    float c110 = atomic_hash31(i + float3(1.0, 1.0, 0.0));
    float c001 = atomic_hash31(i + float3(0.0, 0.0, 1.0));
    float c101 = atomic_hash31(i + float3(1.0, 0.0, 1.0));
    float c011 = atomic_hash31(i + float3(0.0, 1.0, 1.0));
    float c111 = atomic_hash31(i + float3(1.0, 1.0, 1.0));
    float x00 = mix(c000, c100, u.x);
    float x10 = mix(c010, c110, u.x);
    float x01 = mix(c001, c101, u.x);
    float x11 = mix(c011, c111, u.x);
    return mix(mix(x00, x10, u.y), mix(x01, x11, u.y), u.z);
}

/// 3D fractal Brownian motion in ~[0,1]: `octaves` (clamped 1…8) layers of 3D value noise. Scroll/offset
/// `p` by time for drifting volumes.
static inline float atomic_fbm_3d(float3 p, int octaves) {
    int count = clamp(octaves, 1, 8);
    float value = 0.0;
    float amplitude = 0.5;
    float totalAmplitude = 0.0;
    for (int i = 0; i < count; ++i) {
        value += amplitude * atomic_value_noise_3d(p);
        totalAmplitude += amplitude;
        p *= 2.0;
        amplitude *= 0.5;
    }
    return value / max(totalAmplitude, 1e-4);
}

/// Ray vs axis-aligned box (slab test), in the box's space. Returns true and the `[tNear, tFar]` hit
/// interval ahead of the origin (`tNear` clamped to 0 when the origin is inside). Use it to find the
/// entry/exit of a bounding volume before raymarching it.
static inline bool atomic_ray_box(float3 origin, float3 dir, float3 boxMin, float3 boxMax,
                                  thread float& tNear, thread float& tFar) {
    float3 invDir = 1.0 / dir;
    float3 t0 = (boxMin - origin) * invDir;
    float3 t1 = (boxMax - origin) * invDir;
    float3 tsmaller = min(t0, t1);
    float3 tbigger = max(t0, t1);
    tNear = max(max(tsmaller.x, tsmaller.y), tsmaller.z);
    tFar = min(min(tbigger.x, tbigger.y), tbigger.z);
    tNear = max(tNear, 0.0);
    return tFar > tNear;
}

/// One front-to-back emission/absorption integration step for volume raymarching. `density` (≥0) is the
/// local field value (e.g. `atomic_fbm_3d`), `emission` the local emitted color, `absorption` the
/// extinction coefficient, `stepSize` the ray-segment length. Accumulates into `color` and reduces
/// `transmittance`; march near→far and stop early once `transmittance` is small. 3D parallax comes for
/// free when the ray is built in world space.
static inline void atomic_volume_integrate_step(thread float3& color, thread float& transmittance,
                                                float density, float3 emission, float absorption,
                                                float stepSize) {
    float d = max(density, 0.0);
    float step = max(stepSize, 0.0);
    float extinction = d * max(absorption, 0.0) * step;
    color += transmittance * emission * d * step;
    transmittance *= exp(-extinction);
}

// --- Aerial perspective (atmospheric in-scatter + extinction) ---
// The integration itself lives in the shared, struct-free `AtomicAerialPerspective.h`
// (`atomic_aerial_perspective_core`), which the engine forward path calls too — same math, no drift.

/// Aerial perspective for a custom transparent / final-color fragment. Call it so
/// a translucent layer above an atmosphere-bearing surface picks up the same limb hue-shift / extinction
/// as the opaque surface beneath it, instead of reading as a crisp decal. Composite as:
///   float3 transmittance;
///   float3 inscatter = atomic_aerial_perspective(camPos, in.worldPos, frame,
///                                                sunDir, sunRadiance, transmittanceLUT,
///                                                multipleScatteringLUT, transmittance);
///   color.rgb = color.rgb * transmittance + inscatter;
/// `camPos` = `frame.cameraPositionAndTime.xyz`; `sunDir`/`sunRadiance` come from
/// `atomic_primary_directional_light`. `transmittanceLUT`/`multipleScatteringLUT` are bound at
/// `texture(22)`/`texture(29)`. When the atmosphere is disabled this returns zero inscatter and
/// transmittance 1, leaving `color` byte-identical.
static inline float3 atomic_aerial_perspective(float3 camPos, float3 worldPos,
                                               constant ShaderMaterialFrame& frame,
                                               float3 sunDir, float3 sunRadiance,
                                               texture2d<float> transmittanceLUT,
                                               texture2d<float> multipleScatteringLUT,
                                               thread float3& outTransmittance) {
    return atomic_aerial_perspective_core(camPos, worldPos,
                                          frame.atmosphereEnabledRadii, frame.atmosphereRayleigh,
                                          frame.atmosphereMie, frame.atmosphereOzone,
                                          frame.atmospherePlanetCenter.xyz,
                                          sunDir, sunRadiance, transmittanceLUT,
                                          multipleScatteringLUT, outTransmittance);
}

/// Atmosphere V2 segment transport for custom final-color shaders. Declare the engine-bound transport
/// textures at slots 22/27/28/29 and prefer this helper; 1³ froxel placeholders fall back to the inline
/// integration using the 2D transport LUTs.
static inline float3 atomic_aerial_perspective_lut(
    float3 camPos, float3 worldPos,
    constant ShaderMaterialFrame& frame,
    float3 sunDir, float3 sunRadiance,
    texture2d<float> transmittanceLUT,
    texture2d<float> multipleScatteringLUT,
    texture3d<float> aerialRadianceLUT,
    texture3d<float> aerialTransmittanceLUT,
    thread float3& outTransmittance) {
    return atomic_aerial_perspective_lut_core(
        camPos, worldPos,
        frame.atmosphereEnabledRadii, frame.atmosphereRayleigh,
        frame.atmosphereMie, frame.atmosphereOzone, frame.atmospherePlanetCenter.xyz,
        sunDir, sunRadiance, transmittanceLUT, multipleScatteringLUT,
        aerialRadianceLUT, aerialTransmittanceLUT, outTransmittance);
}

// --- Weighted order-independent transparency (OIT) output ---

/// Fragment output for a host shader material that participates in the engine's weighted-OIT transparent
/// pass. Register it via `MetalShaderMaterialDefinition.oitFragmentFunctionName` so transparent custom
/// fragments composite order-independently instead of falling back to fallback-surface shading.
struct AtomicOITFragmentOut {
    float4 accumulation [[color(0)]];
    float revealage [[color(1)]];
};

/// Encodes a resolved `color` (rgb + alpha) at screen `depth` (`in.position.z`, in [0,1]) into the
/// engine's weighted-OIT accumulation/revealage targets. Use the *same* color your opaque/alpha-blend
/// fragment would output; the engine's resolve pass composites it. Matches the engine's built-in
/// `f_main_oit` weighting exactly, so custom and stock transparent materials blend consistently.
static inline AtomicOITFragmentOut atomic_encode_weighted_oit(float4 color, float depth) {
    float alpha = saturate(color.a);
    float depthWeight = max(0.01, pow(1.0 - saturate(depth), 3.0));
    float weight = clamp(max(alpha, 0.01) * depthWeight * 16.0, 0.01, 16.0);

    AtomicOITFragmentOut out;
    out.accumulation = float4(max(color.rgb, float3(0.0)) * alpha, alpha) * weight;
    out.revealage = alpha;
    return out;
}

// --- Scene and sky inputs (water, soft particles, glass): what lies behind, and the sky above ---

/// The fragment's position on the target in [0,1] (top-left origin), the uv of `texture(16)`.
static inline float2 atomic_screen_uv(float4 fragPosition, constant ShaderMaterialFrame& frame) {
    return fragPosition.xy * frame.viewportSize.zw;
}

/// The world position at screen `uv` and depth-buffer value `depth`.
static inline float3 atomic_world_position_from_depth(float2 uv, float depth,
                                                      constant ShaderMaterialFrame& frame) {
    float4 world = frame.inverseViewProj * float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    return world.xyz / world.w;
}

/// Distance from the camera to the opaque surface behind this fragment (`texture(32)`), or `fallback`
/// where there is none: the sky, or a pass without scene depth (`frame.sceneInputs.y == 0`). The
/// water a ray crosses is this minus the fragment's own distance to the camera.
static inline float atomic_scene_distance_behind(float4 fragPosition, depth2d<float> sceneDepth,
                                                 constant ShaderMaterialFrame& frame, float fallback) {
    if (frame.sceneInputs.y < 0.5) {
        return fallback;
    }
    uint2 size = uint2(sceneDepth.get_width(), sceneDepth.get_height());
    uint2 pixel = min(uint2(fragPosition.xy), size - 1);
    float depth = sceneDepth.read(pixel);
    if (depth >= 1.0) {
        return fallback;
    }
    float3 behind = atomic_world_position_from_depth(atomic_screen_uv(fragPosition, frame), depth, frame);
    return distance(behind, frame.cameraPositionAndTime.xyz);
}

/// The frame's sky seen along `direction` (linear radiance): the procedural sky's gradient and sun, a
/// solid background's colour, or the environment cubemap (`texture(9)`) at a mip for `roughness`.
/// Black when the frame has no sky. A rougher surface widens the sun's glow.
static inline float3 atomic_sky_radiance(float3 direction, float roughness,
                                         constant ShaderMaterialFrame& frame,
                                         texturecube<float> environment, sampler environmentSampler) {
    float kind = frame.skyZenith.w;
    float3 dir = normalize(direction);
    if (kind > 1.5) {
        float mip = saturate(roughness) * frame.skyGround.w;
        return environment.sample(environmentSampler, dir, level(mip)).rgb * frame.skyHorizon.w;
    }
    if (kind < 0.5) {
        return float3(0.0);
    }
    float up = dir.y;
    float3 color = up >= 0.0
        ? mix(frame.skyHorizon.rgb, frame.skyZenith.rgb, sqrt(saturate(up)))
        : mix(frame.skyHorizon.rgb, frame.skyGround.rgb, saturate(-up * 2.0));
    float smoothness = 1.0 - saturate(roughness);
    float exponent = max(frame.skySunDirection.w * smoothness * smoothness * smoothness * smoothness, 1.0);
    float glow = pow(saturate(dot(dir, normalize(frame.skySunDirection.xyz + float3(0.0, 1e-6, 0.0)))), exponent);
    return color + frame.skySunColor.rgb * frame.skySunColor.w * glow;
}

#endif // ATOMIC_SHADER_MATERIAL_H
