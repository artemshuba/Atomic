#ifndef ATOMIC_AERIAL_PERSPECTIVE_H
#define ATOMIC_AERIAL_PERSPECTIVE_H

#include <metal_stdlib>
using namespace metal;

// =============================================================================
// Atomic — shared aerial-perspective integration (single source of truth).
//
// The single-scattering in-scatter + view-extinction march along the camera->fragment ray where it
// crosses a planetary atmosphere shell. Written with plain parameters (no uniform-struct dependency) so
// the engine forward path (`atmosphere_aerial_perspective`, via `FrameUniforms`) and the public
// ShaderMaterial ABI helper (`atomic_aerial_perspective`, via `ShaderMaterialFrame`) call the *identical*
// math — no copy-paste, no drift. This header defines no ABI structs, so it is safe to include from any
// compilation unit (engine and host alike) without symbol collisions.
// =============================================================================

/// Core aerial-perspective integration. Returns in-scattered radiance; writes camera->fragment
/// transmittance to `outTransmittance` (multiply the surface/layer radiance by it). Disabled
/// (`enabledRadii.x < 0.5`) → zero inscatter, transmittance 1. `enabledRadii` = (enabled, bottomRadius,
/// topRadius, intensity); `rayleigh` = (betaR.rgb, scaleHeight); `mie` = (scatter, scaleHeight,
/// anisotropyG, extinction). `sunDir` points toward the light; `transmittanceLUT` is the precomputed
/// atmosphere transmittance LUT (bound at texture(22) in the forward pass).
static inline float3 atomic_aerial_perspective_core(float3 camPos, float3 worldPos,
                                                    float4 enabledRadii, float4 rayleigh, float4 mie,
                                                    float3 planetCenter,
                                                    float3 sunDir, float3 sunRadiance,
                                                    texture2d<float> transmittanceLUT,
                                                    thread float3& outTransmittance) {
    outTransmittance = float3(1.0);
    if (enabledRadii.x < 0.5) { return float3(0.0); }
    constexpr sampler lutSampler(coord::normalized, address::clamp_to_edge, filter::linear);
    constexpr float kPi = 3.14159265359;
    const int kSteps = 16;

    float bottom = enabledRadii.y;
    float top = enabledRadii.z;
    float intensity = enabledRadii.w;
    float3 betaR = rayleigh.rgb;
    float Hr = rayleigh.w;
    float betaMScat = mie.x;
    float Hm = mie.y;
    float g = mie.z;
    float betaMExt = mie.w;

    float3 origin = camPos - planetCenter;
    float3 toFrag = worldPos - camPos;
    float fragDist = length(toFrag);
    if (fragDist < 1e-4) { return float3(0.0); }
    float3 rayDir = toFrag / fragDist;

    float b = dot(origin, rayDir);
    float discTop = b * b - (dot(origin, origin) - top * top);
    if (discTop <= 0.0) { return float3(0.0); }
    float sq = sqrt(discTop);
    float tEnter = max(0.0, -b - sq);
    float tEnd = min(fragDist, -b + sq);
    if (tEnd <= tEnter) { return float3(0.0); }

    float segment = (tEnd - tEnter) / float(kSteps);
    float mu = dot(rayDir, sunDir);
    float phaseR = (3.0 / (16.0 * kPi)) * (1.0 + mu * mu);
    float denom = pow(max(1.0 + g * g - 2.0 * g * mu, 1e-4), 1.5);
    float phaseM = (3.0 / (8.0 * kPi)) * ((1.0 - g * g) * (1.0 + mu * mu)) / ((2.0 + g * g) * denom);

    float3 inscatterR = float3(0.0);
    float3 inscatterM = float3(0.0);
    float3 od = float3(0.0);
    for (int i = 0; i < kSteps; ++i) {
        float t = tEnter + (float(i) + 0.5) * segment;
        float3 p = origin + rayDir * t;
        float radius = length(p);
        float h = max(0.0, radius - bottom);
        float dR = exp(-h / Hr) * segment;
        float dM = exp(-h / Hm) * segment;
        od += betaR * dR + float3(betaMExt) * dM;
        float3 tv = exp(-od);
        float muSun = dot(p / max(radius, 1e-4), sunDir);
        float2 uv = float2(muSun * 0.5 + 0.5, saturate((radius - bottom) / max(top - bottom, 1e-4)));
        float3 w = tv * transmittanceLUT.sample(lutSampler, uv).rgb;
        inscatterR += dR * w;
        inscatterM += dM * w;
    }
    outTransmittance = exp(-od);
    float3 rad = (inscatterR * betaR * phaseR + inscatterM * betaMScat * phaseM) * sunRadiance * intensity;
    return max(rad, float3(0.0));
}

#endif // ATOMIC_AERIAL_PERSPECTIVE_H
