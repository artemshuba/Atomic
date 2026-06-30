#ifndef ATOMIC_SHADER_MATERIAL_H
#define ATOMIC_SHADER_MATERIAL_H

#include <metal_stdlib>
using namespace metal;

// =============================================================================
// Atomic — public ShaderMaterial ABI + reusable shading helpers.
//
// Include this from a host raster `ShaderMaterial` fragment so you do not hand-mirror engine uniform
// layouts. For every forward draw the engine binds:
//   buffer(1)        ShaderMaterialFrame      — leading FrameUniforms fields (viewProj, camera+time, ambient+light count)
//   buffer(2)        SceneLight[]             — scene lights; count = uint(frame.ambientColorAndLightCount.w)
//   buffer(5)        ShaderMaterialParameters — your fixed parameters (8 float4)
//   texture(18..21)  — your custom textures (ShaderMaterial.textureReferences, in order)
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
};

struct SceneLight {
    float4 positionAndType;     // xyz=world position, w=0 point / 1 directional / 2 spot
    float4 directionAndRange;   // xyz=world direction the light travels, w=range
    float4 colorAndIntensity;   // rgb=color, w=intensity
    float4 shadowData;
    float4 volumetricData;
};

struct ShaderMaterialParameters {
    float4 vector0; float4 vector1; float4 vector2; float4 vector3;
    float4 vector4; float4 vector5; float4 vector6; float4 vector7;
};

// --- Reusable shading building blocks (generic; not domain-specific) ---

/// The scene's key directional light (the "sun"). Returns true and sets `dir` (normalized, toward the
/// light) / `radiance` when a directional light is present; otherwise a straight-up fallback. Pass
/// `count = uint(frame.ambientColorAndLightCount.w)`.
static inline bool atomic_primary_sun_light(constant SceneLight* lights, uint count,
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
static inline float atomic_sun_glint(float3 N, float3 V, float3 L, float power) {
    float3 H = normalize(L + V);
    return pow(saturate(dot(N, H)), max(power, 1.0));
}

/// Two crossing animated waves perturbing `normal` for water-like ripples (also flags, jelly, heat-haze).
/// `waveParams`: x=slope strength, y=primary frequency, z=secondary frequency.
/// `animationParams`: x=primary scroll speed, y=secondary scroll speed. `time` in seconds.
static inline float3 atomic_wave_normal(float3 normal, float2 uv,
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

/// Cloud coverage mask in [0,1] from a density field (e.g. `atomic_fbm`): higher `coverage` → more
/// cloud, `softness` widens the threshold edge. Drive `coverage` from a parameter and light the
/// resulting shell with `atomic_primary_sun_light` for terminator-consistent cloud lighting.
static inline float atomic_cloud_coverage(float density, float coverage, float softness) {
    float threshold = 1.0 - clamp(coverage, 0.0, 1.0);
    float edge = max(softness, 1e-3);
    return smoothstep(threshold, threshold + edge, density);
}

#endif // ATOMIC_SHADER_MATERIAL_H
