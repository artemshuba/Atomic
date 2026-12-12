// atomic-feature: path_tracing.light_sampling

#pragma once
#include "PathTracerTypes.h"

static inline float preview_halton(uint index, uint base) {
    float result = 0.0;
    float invBase = 1.0 / float(base);
    float fraction = invBase;
    uint value = index;
    while (value > 0u) {
        result += float(value % base) * fraction;
        value /= base;
        fraction *= invBase;
    }
    return result;
}

static inline float2 preview_pixel_jitter(uint sampleIndex) {
    if (sampleIndex == 0u) {
        return float2(0.0);
    }
    return float2(
        preview_halton(sampleIndex, 2u) - 0.5,
        preview_halton(sampleIndex, 3u) - 0.5
    );
}

static inline float preview_fract(float value) {
    return value - floor(value);
}

static inline float preview_hash_unit(uint value) {
    uint state = value;
    state = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    state = (state >> 22u) ^ state;
    return float(state) / float(0xffffffffu);
}

static inline float2 preview_hash2(uint value) {
    return float2(
        preview_hash_unit(value * 747796405u + 2891336453u),
        preview_hash_unit(value * 277803737u + 1013904223u)
    );
}

static inline float3 preview_perpendicular(float3 direction) {
    float3 reference = abs(direction.y) < 0.9 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    return normalize(cross(reference, direction));
}

static inline float3 preview_cosine_weighted_hemisphere_direction(float3 normal,
                                                           uint sampleIndex,
                                                           uint pixelSeed) {
    float3 N = normalize(normal);
    float3 tangent = preview_perpendicular(N);
    float3 bitangent = normalize(cross(N, tangent));
    float2 rotation = preview_hash2(pixelSeed * 1664525u + sampleIndex * 1013904223u);
    float u = preview_fract(preview_halton(sampleIndex + 1u, 5u) + rotation.x);
    float v = preview_fract(preview_halton(sampleIndex + 1u, 7u) + rotation.y);
    float radius = sqrt(u);
    float angle = 2.0 * pi * v;
    float localX = cos(angle) * radius;
    float localZ = sin(angle) * radius;
    float localY = sqrt(max(0.0, 1.0 - u));
    return normalize(tangent * localX + N * localY + bitangent * localZ);
}

static inline float3 preview_sampled_directional_light_direction(float3 baseDirection,
                                                          uint sampleIndex,
                                                          uint pixelSeed) {
    constexpr float directionalLightAngularRadiusRadians = 0.035;
    if (sampleIndex == 0u || directionalLightAngularRadiusRadians <= 0.0) {
        return normalize(baseDirection);
    }

    float3 direction = normalize(baseDirection);
    float3 tangent = preview_perpendicular(direction);
    float3 bitangent = normalize(cross(direction, tangent));
    float2 rotation = preview_hash2(pixelSeed);
    float u = preview_fract(preview_halton(sampleIndex, 2u) + rotation.x);
    float v = preview_fract(preview_halton(sampleIndex, 3u) + rotation.y);
    float diskRadius = sqrt(u) * tan(directionalLightAngularRadiusRadians);
    float angle = 2.0 * pi * v;
    float3 offset = tangent * (cos(angle) * diskRadius) + bitangent * (sin(angle) * diskRadius);
    return normalize(direction + offset);
}

static inline float3 preview_sampled_local_light_position(float3 lightPosition,
                                                   float3 directionToLight,
                                                   float sourceRadius,
                                                   uint sampleIndex,
                                                   uint pixelSeed) {
    if (sampleIndex == 0u || sourceRadius <= 0.0) {
        return lightPosition;
    }

    float3 diskNormal = normalize(directionToLight);
    float3 tangent = preview_perpendicular(diskNormal);
    float3 bitangent = normalize(cross(diskNormal, tangent));
    float2 rotation = preview_hash2(pixelSeed);
    float u = preview_fract(preview_halton(sampleIndex, 5u) + rotation.x);
    float v = preview_fract(preview_halton(sampleIndex, 7u) + rotation.y);
    float diskRadius = sqrt(u) * sourceRadius;
    float angle = 2.0 * pi * v;
    return lightPosition + tangent * (cos(angle) * diskRadius) + bitangent * (sin(angle) * diskRadius);
}

// --- P1: GGX microfacet specular via VNDF importance sampling (Heitz 2018) ---------------------
// `roughness` is the GGX alpha directly (matching distribution_ggx). The exact Smith masking-
// shadowing is used here — not the raster Schlick-GGX approximation — so the sampling weight is
// energy-conserving: for VNDF the BRDF*cos/pdf reduces to F * G2(V,L) / G1(V).

static inline float pt_ggx_lambda(float NdotX, float alpha) {
    float cosTheta = clamp(abs(NdotX), 1e-4, 1.0);
    float cos2 = cosTheta * cosTheta;
    float tan2 = max(1.0 - cos2, 0.0) / cos2;
    return 0.5 * (-1.0 + sqrt(1.0 + alpha * alpha * tan2));
}

// The lobe a reflection continuation samples, for a surface of `roughness` (GGX alpha, floored at
// `SurfaceProperties.minimumRoughness`, 0.04). The floor keeps highlights from aliasing, but as a reflection it is
// a blur of a few centimetres a metre: a polished floor or a lacquered table would never mirror anything. So, as
// the transmission lobe does, a reflection re-bases the bottom of the range: the floor is a near mirror and the
// lobe widens back to the authored roughness by `ptReflectionRebaseTop`, above which it is unchanged.
constant float ptReflectionFloor = 0.04;
constant float ptReflectionRebaseTop = 0.08;
constant float ptMirrorAlpha = 0.002;

static inline float pt_reflection_alpha(float roughness) {
    float r = max(roughness, ptReflectionFloor);
    if (r >= ptReflectionRebaseTop) {
        return r;
    }
    float share = (r - ptReflectionFloor) / (ptReflectionRebaseTop - ptReflectionFloor);
    return mix(ptMirrorAlpha, ptReflectionRebaseTop, share);
}

static inline float pt_ggx_g1(float NdotX, float alpha) {
    return 1.0 / (1.0 + pt_ggx_lambda(NdotX, alpha));
}

// Height-correlated Smith G2.
static inline float pt_ggx_g2(float NdotV, float NdotL, float alpha) {
    return 1.0 / (1.0 + pt_ggx_lambda(NdotV, alpha) + pt_ggx_lambda(NdotL, alpha));
}

// GGX reflection in solid angle. VNDF sampling contributes D * G1(V) * (V.H) / (N.V)
// in half-vector space. The reflection Jacobian cancels V.H, leaving D * G1(V) / (4 N.V).
// Keep the PT mirror alpha here: the raster distribution clamps to 0.04.
static inline float pt_ggx_d_over_4nv(float NdotH, float NdotV, float alpha) {
    float a2 = alpha * alpha;
    float c2 = saturate(NdotH * NdotH);
    float d = (1.0 - c2) + a2 * c2;
    return a2 / (4.0 * pi * NdotV * d * d);
}

// Sample a visible microfacet normal in the tangent frame (+Z = surface normal).
static inline float3 pt_sample_ggx_vndf(float3 Ve, float alpha, float u1, float u2) {
    float3 Vh = normalize(float3(alpha * Ve.x, alpha * Ve.y, Ve.z));
    float lensq = Vh.x * Vh.x + Vh.y * Vh.y;
    float3 T1 = lensq > 0.0 ? float3(-Vh.y, Vh.x, 0.0) * rsqrt(lensq) : float3(1.0, 0.0, 0.0);
    float3 T2 = cross(Vh, T1);
    float r = sqrt(u1);
    float phi = 2.0 * pi * u2;
    float t1 = r * cos(phi);
    float t2 = r * sin(phi);
    float s = 0.5 * (1.0 + Vh.z);
    t2 = (1.0 - s) * sqrt(max(0.0, 1.0 - t1 * t1)) + s * t2;
    float3 Nh = t1 * T1 + t2 * T2 + sqrt(max(0.0, 1.0 - t1 * t1 - t2 * t2)) * Vh;
    return normalize(float3(alpha * Nh.x, alpha * Nh.y, max(1e-6, Nh.z)));
}

// Unpolarized dielectric Fresnel reflectance (exact), with `etaI`/`etaT` the IORs the ray travels
// from/into. Returns 1 at total internal reflection.
static inline float pt_dielectric_fresnel(float cosThetaI, float etaI, float etaT) {
    cosThetaI = clamp(cosThetaI, 0.0, 1.0);
    float sinThetaT = (etaI / etaT) * sqrt(max(0.0, 1.0 - cosThetaI * cosThetaI));
    if (sinThetaT >= 1.0) {
        return 1.0;
    }
    float cosThetaT = sqrt(max(0.0, 1.0 - sinThetaT * sinThetaT));
    float Rs = (etaT * cosThetaI - etaI * cosThetaT) / (etaT * cosThetaI + etaI * cosThetaT);
    float Rp = (etaI * cosThetaI - etaT * cosThetaT) / (etaI * cosThetaI + etaT * cosThetaT);
    return 0.5 * (Rs * Rs + Rp * Rp);
}

// Environment importance sampling for a diffuse surface: cosine-weighted hemisphere sampling, whose pdf
// `cos/pi` matches the diffuse BRDF*cos integrand. That is all a smooth environment (the zenith/horizon/ground
// gradient) needs; the host's environment cube (`preview_environment_cube_radiance`) is gathered the same way,
// unbiased, and a luminance alias table over it is where further variance reduction lies (see the GI design
// doc's env-IS note). Returns the sampled direction and its solid-angle pdf; the caller evaluates
// `preview_environment_radiance(wi)`, shadow-checks, and MIS-combines with the background-miss BSDF partner.
static inline float3 pt_sample_environment_direction(float3 normal, uint sampleIndex, uint seed, thread float& pdf) {
    float3 wi = preview_cosine_weighted_hemisphere_direction(normal, sampleIndex, seed);
    pdf = max(dot(normal, wi), 0.0) * (1.0 / 3.14159265);
    return wi;
}

// Maps a unit-square sample to a point on the unit disk via Shirley's concentric mapping. Lower area
// distortion than the naive `(sqrt(u), 2*pi*v)` polar map, so lens bokeh stays even across the disk.
static inline float2 pt_concentric_sample_disk(float2 u) {
    float2 offset = 2.0 * u - 1.0;
    if (offset.x == 0.0 && offset.y == 0.0) {
        return float2(0.0);
    }
    float theta;
    float radius;
    if (fabs(offset.x) > fabs(offset.y)) {
        radius = offset.x;
        theta = (pi / 4.0) * (offset.y / offset.x);
    } else {
        radius = offset.y;
        theta = (pi / 2.0) - (pi / 4.0) * (offset.x / offset.y);
    }
    return radius * float2(cos(theta), sin(theta));
}
