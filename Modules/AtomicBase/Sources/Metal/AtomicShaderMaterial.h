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
//   texture(18..21)  — your custom textures (ShaderMaterial.textureReferences, in order)
//   texture(22)      — atmosphere transmittance LUT
//   texture(27)/(28) — atmosphere aerial radiance/transmittance froxel LUTs
//   texture(29)      — atmosphere multiple-scattering LUT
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
    float4 volumetricRender;          // x=volumetric raymarch jitter strength, yzw=reserved (appended)
    float4 clipPlane;                 // section-cut plane (nx,ny,nz,-distance); .zero = no cut (appended, inert for hosts)
    float4 clipCapColorAndEnabled;    // rgb=linear cap color, w=cut enabled (appended, inert for hosts)
    float4 rtShadowOptions;           // x=RT shadow mask active (0/1), y=mask layer count, zw=reserved (appended, inert for hosts)
    float4 viewTransformOptions;      // x=1: engine applies exposure+tone map in post (HDR ordering) — emit scene-referred linear color; x=0: emit final display-referred color. yzw=reserved (appended)
    float4 ssgiOptions;               // engine screen-space GI injection state (appended, inert for hosts)
    float4 spotShadowAreaRadii;       // engine area-light shadow-map PCSS state (appended, inert for hosts)
    float4 atmosphereOzone;           // rgb=ozone-like absorption, w=shell thickness (appended)
};

struct SceneLight {
    float4 positionAndType;     // xyz=world position, w=0 point / 1 directional / 2 spot
    float4 directionAndRange;   // xyz=world direction the light travels, w=range
    float4 colorAndIntensity;   // rgb=color, w=intensity
    float4 shadowData;
    float4 volumetricData;      // x=participates in volumetrics (0/1), y=volumetric multiplier,
                                // z=distance falloff mode (0=smooth window, 1=linear), w=reserved
    float4 rtShadowData;        // x=RT shadow-mask layer (-1=none), yzw=reserved (appended, inert for hosts)
    float4 areaTangentAndHalfWidth; // area rect (type 3): xyz=world tangent (width axis), w=half-width (appended, inert for hosts)
    float4 areaData;            // area rect (type 3): x=half-height, y=two-sided (0/1), zw=reserved (appended, inert for hosts)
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

#endif // ATOMIC_SHADER_MATERIAL_H
