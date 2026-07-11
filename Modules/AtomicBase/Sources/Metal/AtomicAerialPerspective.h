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
/// anisotropyG, extinction); `ozone` = (absorption.rgb, atmosphere thickness). `sunDir` points toward
/// the light. `transmittanceLUT` and `multipleScatteringLUT` are the same precomputed transport LUTs
/// used by the sky/froxel integrators (bound at texture(22)/(29) in the forward pass).
static inline float3 atomic_aerial_perspective_core(float3 camPos, float3 worldPos,
                                                    float4 enabledRadii, float4 rayleigh, float4 mie,
                                                    float4 ozone,
                                                    float3 planetCenter,
                                                    float3 sunDir, float3 sunRadiance,
                                                    texture2d<float> transmittanceLUT,
                                                    texture2d<float> multipleScatteringLUT,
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
    float3 ozoneAbsorption = ozone.rgb;
    float atmosphereThickness = ozone.w;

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

    // Ozone participates in view extinction, and the bounded higher-order LUT contributes a source
    // alongside Rayleigh/Mie single scattering. The LUT contains hemisphere-averaged energy even for
    // samples on the planet's deep night side; using it unbounded there washes an opaque night surface
    // grey. Fade only the higher-order source across the local solar horizon. Daylight samples
    // (muSun >= 0.08) retain the LUT exactly, while single scattering and extinction remain unchanged.
    float3 radiance = float3(0.0);
    float3 opticalDepth = float3(0.0);
    for (int i = 0; i < kSteps; ++i) {
        float t = tEnter + (float(i) + 0.5) * segment;
        float3 p = origin + rayDir * t;
        float radius = length(p);
        float h = max(0.0, radius - bottom);
        float dR = exp(-h / Hr);
        float dM = exp(-h / Hm);
        float dO = saturate(1.0 - abs(h - atmosphereThickness * 0.42)
                                    / max(atmosphereThickness * 0.25, 1e-4));
        float3 extinction = betaR * dR + float3(betaMExt * dM) + ozoneAbsorption * dO;
        opticalDepth += extinction * segment;
        float3 transView = exp(-opticalDepth);
        float muSun = dot(p / max(radius, 1e-4), sunDir);
        float2 uv = float2(muSun * 0.5 + 0.5, saturate((radius - bottom) / max(top - bottom, 1e-4)));
        float3 transSun = transmittanceLUT.sample(lutSampler, uv).rgb;
        float3 multiple = multipleScatteringLUT.sample(lutSampler, uv).rgb;
        float3 singleSource = transSun * (betaR * dR * phaseR
                              + float3(betaMScat * dM * phaseM));
        float multipleDaylight = smoothstep(-0.08, 0.08, muSun);
        float3 multipleSource = multipleDaylight * multiple
            * (betaR * dR + float3(betaMScat * dM));
        radiance += transView * (singleSource + multipleSource) * segment;
    }
    outTransmittance = exp(-opticalDepth);
    return max(radiance * sunRadiance * intensity, float3(0.0));
}

/// Atmosphere V2 froxel lookup. The paired 3D LUTs contain unit-white-Sun radiance and RGB segment
/// transmittance in camera-relative spherical coordinates. A 1³ placeholder falls back to the bounded
/// inline integrator above, keeping disabled/unprepared frames safe.
///
/// The froxel parameterization is endo-atmospheric only: rays are indexed by azimuth about camera-up
/// and elevation μ = dot(ray, up), and the LUTs are baked for one quantized camera radius and one
/// Sun-zenith angle. That is valid near/inside the shell but degenerate from orbit — the whole planet
/// disk collapses into a fraction of one μ row (a cone converging at nadir) and the single baked
/// Sun-zenith erases the day/night terminator. At/above the atmosphere top this delegates to
/// `atomic_aerial_perspective_core`, which integrates per sample at the actual world positions and is
/// correct from space. A thin blend band just above the top cross-fades the two so a descending camera
/// does not pop as it crosses the shell.
static inline float3 atomic_aerial_perspective_lut_core(
    float3 camPos, float3 worldPos,
    float4 enabledRadii, float4 rayleigh, float4 mie, float4 ozone, float3 planetCenter,
    float3 sunDir, float3 sunRadiance,
    texture2d<float> transmittanceLUT,
    texture2d<float> multipleScatteringLUT,
    texture3d<float> aerialRadianceLUT,
    texture3d<float> aerialTransmittanceLUT,
    thread float3& outTransmittance) {
    if (enabledRadii.x < 0.5) {
        outTransmittance = float3(1.0);
        return float3(0.0);
    }
    if (aerialRadianceLUT.get_width() <= 1 || aerialTransmittanceLUT.get_width() <= 1) {
        return atomic_aerial_perspective_core(
            camPos, worldPos, enabledRadii, rayleigh, mie, ozone, planetCenter,
            sunDir, sunRadiance, transmittanceLUT, multipleScatteringLUT, outTransmittance);
    }

    float3 relativeCamera = camPos - planetCenter;
    float cameraRadius = length(relativeCamera);
    float3 toFragment = worldPos - camPos;
    float fragmentDistance = length(toFragment);
    if (cameraRadius <= 1e-5 || fragmentDistance <= 1e-5) {
        outTransmittance = float3(1.0);
        return float3(0.0);
    }
    float3 up = relativeCamera / cameraRadius;
    float3 rayDir = toFragment / fragmentDistance;
    sunDir = normalize(sunDir);

    float b = dot(relativeCamera, rayDir);
    float top = enabledRadii.z;

    // Exo-atmosphere gate. The froxel LUTs are endo-atmospheric only (see the function comment): from
    // orbit their azimuth/μ parameterization degenerates into a nadir cone and a single baked
    // Sun-zenith, so above the shell we hand off to the per-sample core integrator instead. Blend over
    // a thin band [top, top·1.15] — LUT weight 1 at the top shell, 0 at 1.15·top, smoothstep between —
    // so a descending camera crosses in without a seam. The LUT bake clamps its baked camera radius to
    // the atmosphere top, so inside the band the LUT side reads "as seen from the top shell", which is
    // approximately right there and keeps the cross-fade sane. Above the band: core path only, exactly.
    float lutWeight = 1.0 - smoothstep(top, top * 1.15, cameraRadius);
    if (lutWeight <= 0.0) {
        return atomic_aerial_perspective_core(
            camPos, worldPos, enabledRadii, rayleigh, mie, ozone, planetCenter,
            sunDir, sunRadiance, transmittanceLUT, multipleScatteringLUT, outTransmittance);
    }

    float discTop = b * b - (dot(relativeCamera, relativeCamera) - top * top);
    if (discTop <= 0.0) {
        outTransmittance = float3(1.0);
        return float3(0.0);
    }
    float rootTop = sqrt(discTop);
    float tStart = max(0.0, -b - rootTop);
    float tExit = -b + rootTop;
    if (fragmentDistance <= tStart || tExit <= tStart) {
        outTransmittance = float3(1.0);
        return float3(0.0);
    }
    float bottom = enabledRadii.y;
    float discGround = b * b - (dot(relativeCamera, relativeCamera) - bottom * bottom);
    if (discGround > 0.0) {
        float rootGround = sqrt(discGround);
        float nearGround = -b - rootGround;
        float farGround = -b + rootGround;
        float groundHit = nearGround > tStart ? nearGround : farGround;
        if (groundHit > tStart) { tExit = min(tExit, groundHit); }
    }
    float depthFraction = saturate((min(fragmentDistance, tExit) - tStart) / max(tExit - tStart, 1e-5));

    float3 sunTangent = sunDir - up * dot(sunDir, up);
    if (dot(sunTangent, sunTangent) < 1e-6) {
        sunTangent = normalize(cross(abs(up.y) < 0.99 ? float3(0.0, 1.0, 0.0)
                                                       : float3(1.0, 0.0, 0.0), up));
    } else {
        sunTangent = normalize(sunTangent);
    }
    float3 bitangent = normalize(cross(up, sunTangent));
    float azimuth = atan2(dot(rayDir, bitangent), dot(rayDir, sunTangent));
    float3 uvw = float3(azimuth / (2.0 * 3.14159265359) + 0.5,
                        dot(rayDir, up) * 0.5 + 0.5,
                        depthFraction);
    constexpr sampler froxelSampler(coord::normalized,
                                     s_address::repeat,
                                     t_address::clamp_to_edge,
                                     r_address::clamp_to_edge,
                                     filter::linear);
    float3 normalizedRadiance = aerialRadianceLUT.sample(froxelSampler, uvw).rgb;
    float3 lutTransmittance = clamp(aerialTransmittanceLUT.sample(froxelSampler, uvw).rgb, 0.0, 1.0);
    float3 lutRadiance = max(normalizedRadiance * sunRadiance * enabledRadii.w, float3(0.0));

    // Inside the blend band (0 < lutWeight < 1) cross-fade the froxel lookup with the per-sample core
    // path so the endo→exo hand-off is seamless. Blend BOTH the in-scatter radiance and the view
    // extinction. (The degenerate early-outs above return zero inscatter / unit transmittance, which is
    // exactly what the core path yields when the ray misses the shell, so they need no blend.)
    if (lutWeight < 1.0) {
        float3 coreTransmittance;
        float3 coreRadiance = atomic_aerial_perspective_core(
            camPos, worldPos, enabledRadii, rayleigh, mie, ozone, planetCenter,
            sunDir, sunRadiance, transmittanceLUT, multipleScatteringLUT, coreTransmittance);
        outTransmittance = mix(coreTransmittance, lutTransmittance, lutWeight);
        return mix(coreRadiance, lutRadiance, lutWeight);
    }

    outTransmittance = lutTransmittance;
    return lutRadiance;
}

#endif // ATOMIC_AERIAL_PERSPECTIVE_H
