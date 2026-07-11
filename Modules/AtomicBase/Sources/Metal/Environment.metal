#include "ShaderCommon.h"

// Image-based lighting precompute (split-sum), extracted from Shaders.metal. These compute
// kernels run once per loaded HDR to build the environment cubemap, the cosine-convolved diffuse
// irradiance cube, the GGX-prefiltered specular mip cube, and the one-time BRDF LUT. Helpers here
// are file-local; `pi` and the GGX distribution come from ShaderCommon.h.

// Cubemap face + face-local UV in [-1,1] -> world direction (standard Metal/D3D
// cube convention). Used when *writing* cube faces; hardware sampling by
// direction is the inverse, so writers and samplers stay consistent.
static float3 ibl_cube_direction(uint face, float2 uv) {
    switch (face) {
        case 0:  return normalize(float3( 1.0,  -uv.y, -uv.x)); // +X
        case 1:  return normalize(float3(-1.0,  -uv.y,  uv.x)); // -X
        case 2:  return normalize(float3( uv.x,  1.0,   uv.y)); // +Y
        case 3:  return normalize(float3( uv.x, -1.0,  -uv.y)); // -Y
        case 4:  return normalize(float3( uv.x, -uv.y,  1.0));  // +Z
        default: return normalize(float3(-uv.x, -uv.y, -1.0));  // -Z
    }
}

// Matches f_sky's equirect mapping so IBL agrees with the visible background.
static float2 ibl_dir_to_equirect(float3 d) {
    float u = atan2(d.z, d.x) * (0.5 / pi) + 0.5;
    float v = acos(clamp(d.y, -1.0, 1.0)) / pi;
    return float2(u, v);
}

// Equirectangular HDR -> environment cubemap (mip 0; mips are blit-generated).
kernel void ibl_equirect_to_cube(texture2d<float, access::sample>   equirect [[texture(0)]],
                                 texturecube<float, access::write>  cube     [[texture(1)]],
                                 uint3 gid [[thread_position_in_grid]]) {
    uint size = cube.get_width();
    if (gid.x >= size || gid.y >= size) { return; }
    constexpr sampler s(coord::normalized, address::repeat, filter::linear);
    float2 st = (float2(gid.xy) + 0.5) / float(size);
    float3 dir = ibl_cube_direction(gid.z, st * 2.0 - 1.0);
    float3 color = equirect.sample(s, ibl_dir_to_equirect(dir)).rgb;
    cube.write(float4(color, 1.0), gid.xy, gid.z);
}

// Host-supplied environment cubemap -> the renderer's standard-size environment cubemap (mip 0).
// Resamples by face direction so the downstream convolution cost is independent of the host cube's
// resolution, and so a host cube without mips/usage flags never has to be sampled directly. The
// direction convention matches `ibl_equirect_to_cube`, so the equirect and cube inputs produce an
// identical environment cube for the irradiance/prefilter stages.
kernel void ibl_cube_to_env(texturecube<float, access::sample> source [[texture(0)]],
                            texturecube<float, access::write>  cube   [[texture(1)]],
                            uint3 gid [[thread_position_in_grid]]) {
    uint size = cube.get_width();
    if (gid.x >= size || gid.y >= size) { return; }
    constexpr sampler s(coord::normalized, filter::linear, mip_filter::linear);
    float2 st = (float2(gid.xy) + 0.5) / float(size);
    float3 dir = ibl_cube_direction(gid.z, st * 2.0 - 1.0);
    float3 color = source.sample(s, dir).rgb;
    cube.write(float4(color, 1.0), gid.xy, gid.z);
}

// Cosine-weighted hemisphere convolution -> diffuse irradiance cubemap. The
// stored value folds the pi factor so the shader uses `irradiance * albedo`.
kernel void ibl_irradiance(texturecube<float, access::sample> env [[texture(0)]],
                           texturecube<float, access::write>  irr [[texture(1)]],
                           uint3 gid [[thread_position_in_grid]]) {
    uint size = irr.get_width();
    if (gid.x >= size || gid.y >= size) { return; }
    constexpr sampler s(coord::normalized, filter::linear, mip_filter::linear);
    float2 st = (float2(gid.xy) + 0.5) / float(size);
    float3 N = ibl_cube_direction(gid.z, st * 2.0 - 1.0);

    // Orthonormal tangent basis around N.
    float3 up = abs(N.y) < 0.999 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    float3 right = normalize(cross(up, N));
    up = normalize(cross(N, right));

    float3 irradiance = float3(0.0);
    float samples = 0.0;
    const float twoPi = 2.0 * pi;
    const float halfPi = 0.5 * pi;
    const float dPhi = twoPi / 72.0;
    const float dTheta = halfPi / 18.0;
    for (float phi = 0.0; phi < twoPi; phi += dPhi) {
        for (float theta = 0.0; theta < halfPi; theta += dTheta) {
            float3 t = float3(sin(theta) * cos(phi), sin(theta) * sin(phi), cos(theta));
            float3 worldDir = t.x * right + t.y * up + t.z * N;
            irradiance += env.sample(s, worldDir).rgb * cos(theta) * sin(theta);
            samples += 1.0;
        }
    }
    irradiance = pi * irradiance / max(samples, 1.0);
    irr.write(float4(irradiance, 1.0), gid.xy, gid.z);
}

// --- Specular prefilter + BRDF integration (split-sum), Karis/Epic. ---

struct IBLPrefilterParams {
    float roughness;
    uint mipSize;     // edge length of the mip being written
    uint mipLevel;    // destination mip in the prefiltered cube
    uint envBaseSize; // edge length of the environment cube's base mip (for firefly LOD)
};

// Van der Corput radical inverse -> low-discrepancy Hammersley sequence.
static float ibl_radical_inverse_vdc(uint bits) {
    bits = (bits << 16u) | (bits >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    return float(bits) * 2.3283064365386963e-10;
}

static float2 ibl_hammersley(uint i, uint n) {
    return float2(float(i) / float(n), ibl_radical_inverse_vdc(i));
}

// GGX importance-sampled half vector around N for the given roughness.
static float3 ibl_importance_sample_ggx(float2 Xi, float3 N, float roughness) {
    float a = roughness * roughness;
    float phi = 2.0 * pi * Xi.x;
    float cosTheta = sqrt((1.0 - Xi.y) / (1.0 + (a * a - 1.0) * Xi.y));
    float sinTheta = sqrt(max(1.0 - cosTheta * cosTheta, 0.0));
    float3 H = float3(cos(phi) * sinTheta, sin(phi) * sinTheta, cosTheta);
    float3 up = abs(N.z) < 0.999 ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0);
    float3 tangent = normalize(cross(up, N));
    float3 bitangent = cross(N, tangent);
    return normalize(tangent * H.x + bitangent * H.y + N * H.z);
}

// Smith geometry with the IBL k = a^2/2 (distinct from the direct-light k).
static float ibl_geometry_schlick_ggx(float NdotV, float roughness) {
    float a = roughness;
    float k = (a * a) / 2.0;
    return NdotV / max(NdotV * (1.0 - k) + k, 0.0001);
}

static float ibl_geometry_smith(float NdotV, float NdotL, float roughness) {
    return ibl_geometry_schlick_ggx(NdotV, roughness) * ibl_geometry_schlick_ggx(NdotL, roughness);
}

// Environment cube -> one prefiltered specular mip (roughness fixed per mip). The
// reflection lobe is assumed isotropic (V = R = N), the standard prefilter approximation.
kernel void ibl_prefilter(texturecube<float, access::sample> env         [[texture(0)]],
                          texturecube<float, access::write>  prefiltered [[texture(1)]],
                          constant IBLPrefilterParams& params            [[buffer(0)]],
                          uint3 gid [[thread_position_in_grid]]) {
    if (gid.x >= params.mipSize || gid.y >= params.mipSize) { return; }
    constexpr sampler s(coord::normalized, filter::linear, mip_filter::linear);

    float2 st = (float2(gid.xy) + 0.5) / float(params.mipSize);
    float3 N = ibl_cube_direction(gid.z, st * 2.0 - 1.0);
    // Standard prefilter approximation: assume the view and reflection align with the normal.
    float3 V = N;

    const uint sampleCount = 256u;
    float totalWeight = 0.0;
    float3 prefilteredColor = float3(0.0);
    float saTexel = 4.0 * pi / (6.0 * float(params.envBaseSize) * float(params.envBaseSize));

    for (uint i = 0u; i < sampleCount; ++i) {
        float2 Xi = ibl_hammersley(i, sampleCount);
        float3 H = ibl_importance_sample_ggx(Xi, N, params.roughness);
        float3 L = normalize(2.0 * dot(V, H) * H - V);
        float NdotL = dot(N, L);
        if (NdotL > 0.0) {
            // Sample a blurred mip proportional to the sample's solid angle (kills fireflies).
            float NdotH = max(dot(N, H), 0.0);
            float HdotV = max(dot(H, V), 0.0);
            float D = distribution_ggx(NdotH, params.roughness);
            float pdf = (D * NdotH / max(4.0 * HdotV, 0.0001)) + 0.0001;
            float saSample = 1.0 / (float(sampleCount) * pdf + 0.0001);
            float mipBias = params.roughness < 0.001 ? 0.0 : 0.5 * log2(saSample / saTexel);
            prefilteredColor += env.sample(s, L, level(max(mipBias, 0.0))).rgb * NdotL;
            totalWeight += NdotL;
        }
    }

    prefilteredColor /= max(totalWeight, 0.0001);
    prefiltered.write(float4(prefilteredColor, 1.0), gid.xy, gid.z, params.mipLevel);
}

// Environment-independent split-sum BRDF integration -> rg LUT over (NdotV, roughness).
kernel void ibl_brdf_lut(texture2d<float, access::write> lut [[texture(0)]],
                         uint2 gid [[thread_position_in_grid]]) {
    uint width = lut.get_width();
    uint height = lut.get_height();
    if (gid.x >= width || gid.y >= height) { return; }

    float NdotV = max((float(gid.x) + 0.5) / float(width), 0.0001);
    float roughness = (float(gid.y) + 0.5) / float(height);
    float3 V = float3(sqrt(1.0 - NdotV * NdotV), 0.0, NdotV);
    float3 N = float3(0.0, 0.0, 1.0);

    const uint sampleCount = 1024u;
    float a = 0.0;
    float b = 0.0;
    for (uint i = 0u; i < sampleCount; ++i) {
        float2 Xi = ibl_hammersley(i, sampleCount);
        float3 H = ibl_importance_sample_ggx(Xi, N, roughness);
        float3 L = normalize(2.0 * dot(V, H) * H - V);
        float NdotL = max(L.z, 0.0);
        float NdotH = max(H.z, 0.0);
        float VdotH = max(dot(V, H), 0.0);
        if (NdotL > 0.0) {
            float G = ibl_geometry_smith(NdotV, NdotL, roughness);
            float gVis = (G * VdotH) / max(NdotH * NdotV, 0.0001);
            float Fc = pow(1.0 - VdotH, 5.0);
            a += (1.0 - Fc) * gVis;
            b += Fc * gVis;
        }
    }
    lut.write(float4(a / float(sampleCount), b / float(sampleCount), 0.0, 0.0), gid.xy);
}

// MARK: - Atmospheric scattering

// Transmittance-LUT parameters. Mirrored by `AtmosphereLUTParams` in MetalAtmosphereLUTPass.swift.
struct AtmosphereLUTParams {
    // x = bottom radius, y = top radius, z = Rayleigh scale height, w = Mie scale height.
    float4 radiiAndScaleHeights;
    // rgb = Rayleigh scattering coefficient (per world unit), w = integration step count.
    float4 rayleighAndSteps;
    // x = Mie extinction (scattering + absorption), yzw reserved.
    float4 mie;
    // rgb = ozone-like absorption coefficient; w = atmosphere thickness.
    float4 ozone;
};

// Radius at distance `t` along a ray starting at radius `r` with view-zenith cosine `mu`.
static float atmosphere_radius_at(float r, float mu, float t) {
    return sqrt(max(0.0, t * t + 2.0 * r * mu * t + r * r));
}

// Optical-depth integral -> transmittance to the top of the atmosphere along a view ray.
// LUT axes: x = view-zenith cosine mu in [-1, 1], y = altitude r in [bottom, top].
// Rayleigh + Mie + an ozone-like upper-atmosphere absorption layer.
kernel void atmosphere_transmittance_lut(texture2d<float, access::write> lut [[texture(0)]],
                                         constant AtmosphereLUTParams& params [[buffer(0)]],
                                         uint2 gid [[thread_position_in_grid]]) {
    uint width = lut.get_width();
    uint height = lut.get_height();
    if (gid.x >= width || gid.y >= height) { return; }

    float bottom = params.radiiAndScaleHeights.x;
    float top = params.radiiAndScaleHeights.y;
    float Hr = params.radiiAndScaleHeights.z;
    float Hm = params.radiiAndScaleHeights.w;
    float3 rayleigh = params.rayleighAndSteps.rgb;
    int steps = max(2, int(params.rayleighAndSteps.w));
    float mieExt = params.mie.x;
    float3 ozoneAbsorption = params.ozone.rgb;
    float atmosphereThickness = max(params.ozone.w, 1e-4);

    float mu = clamp(2.0 * (float(gid.x) + 0.5) / float(width) - 1.0, -1.0, 1.0);
    float r = mix(bottom, top, (float(gid.y) + 0.5) / float(height));

    // Distance to the top-of-atmosphere boundary along (r, mu).
    float disc = r * r * (mu * mu - 1.0) + top * top;
    float distToTop = max(0.0, -r * mu + sqrt(max(0.0, disc)));
    float segment = distToTop / float(steps);

    float3 opticalDepth = float3(0.0);
    for (int i = 0; i < steps; ++i) {
        float t = (float(i) + 0.5) * segment;
        float h = max(0.0, atmosphere_radius_at(r, mu, t) - bottom);
        // Broad triangular layer: Earth defaults peak near 25 km, while zero absorption is a free
        // no-layer representation for planets without ozone-like absorbers.
        float ozoneDensity = saturate(1.0 - abs(h - atmosphereThickness * 0.42)
                                           / max(atmosphereThickness * 0.25, 1e-4));
        opticalDepth += (rayleigh * exp(-h / Hr)
                       + float3(mieExt) * exp(-h / Hm)
                       + ozoneAbsorption * ozoneDensity) * segment;
    }
    lut.write(float4(exp(-opticalDepth), 1.0), gid);
}

// Parameters shared by multiple-scattering, sky-view, and aerial-perspective LUT generation.
// Mirrored by `MetalAtmosphereLUTPass.AtmosphereScatteringParams`.
struct AtmosphereScatteringParams {
    float4 radiiAndScaleHeights;
    float4 rayleighAndSteps;
    // x = Mie scattering, y = Mie extinction, z = anisotropy, w = integration steps.
    float4 mie;
    // rgb = ozone-like absorption, w = atmosphere thickness.
    float4 ozone;
    // rgb = ground albedo.
    float4 groundAlbedo;
    // x = canonical camera radius, y = Sun zenith cosine.
    float4 view;
};

static float atmosphere_ozone_density(float altitude, float thickness) {
    return saturate(1.0 - abs(altitude - thickness * 0.42) / max(thickness * 0.25, 1e-4));
}

static float2 atmosphere_lut_uv(float3 point, float3 direction, float bottom, float top) {
    float radius = max(length(point), 1e-4);
    float mu = dot(point / radius, direction);
    return float2(mu * 0.5 + 0.5, saturate((radius - bottom) / max(top - bottom, 1e-4)));
}

static bool atmosphere_ray_interval(float3 origin, float3 direction, float bottom, float top,
                                    thread float& tStart, thread float& tEnd) {
    float b = dot(origin, direction);
    float discTop = b * b - (dot(origin, origin) - top * top);
    if (discTop <= 0.0) { return false; }
    float rootTop = sqrt(discTop);
    tStart = max(0.0, -b - rootTop);
    tEnd = -b + rootTop;
    if (tEnd <= tStart) { return false; }

    float discGround = b * b - (dot(origin, origin) - bottom * bottom);
    if (discGround > 0.0) {
        float rootGround = sqrt(discGround);
        float nearGround = -b - rootGround;
        float farGround = -b + rootGround;
        float groundHit = nearGround > tStart ? nearGround : farGround;
        if (groundHit > tStart) { tEnd = min(tEnd, groundHit); }
    }
    return tEnd > tStart;
}

static float3 atmosphere_canonical_sun(float sunZenithCosine) {
    float z = clamp(sunZenithCosine, -1.0, 1.0);
    return float3(sqrt(max(0.0, 1.0 - z * z)), 0.0, z);
}

static float3 atmosphere_canonical_ray(uint2 gid, uint width, uint height) {
    float phi = ((float(gid.x) + 0.5) / float(width)) * (2.0 * M_PI_F) - M_PI_F;
    float mu = clamp(2.0 * (float(gid.y) + 0.5) / float(height) - 1.0, -1.0, 1.0);
    float tangent = sqrt(max(0.0, 1.0 - mu * mu));
    return float3(cos(phi) * tangent, sin(phi) * tangent, mu);
}

// Compact isotropic multiple-scattering approximation. It preserves spectral single-scattering albedo,
// adds bounded ground bounce, and is evaluated in canonical spherical coordinates, so the result is
// independent of world translation and light intensity.
kernel void atmosphere_multiple_scattering_lut(
    texture2d<float, access::write> output [[texture(0)]],
    texture2d<float> transmittanceLUT [[texture(1)]],
    constant AtmosphereScatteringParams& params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]) {
    uint width = output.get_width();
    uint height = output.get_height();
    if (gid.x >= width || gid.y >= height) { return; }
    constexpr sampler lutSampler(coord::normalized, address::clamp_to_edge, filter::linear);

    float muSun = 2.0 * (float(gid.x) + 0.5) / float(width) - 1.0;
    float altitude01 = (float(gid.y) + 0.5) / float(height);
    float bottom = params.radiiAndScaleHeights.x;
    float top = params.radiiAndScaleHeights.y;
    float altitude = altitude01 * (top - bottom);
    float dR = exp(-altitude / params.radiiAndScaleHeights.z);
    float dM = exp(-altitude / params.radiiAndScaleHeights.w);
    float dO = atmosphere_ozone_density(altitude, params.ozone.w);
    float3 sigmaS = params.rayleighAndSteps.rgb * dR + float3(params.mie.x * dM);
    float3 sigmaT = params.rayleighAndSteps.rgb * dR
                  + float3(params.mie.y * dM) + params.ozone.rgb * dO;
    float3 albedo = clamp(sigmaS / max(sigmaT, float3(1e-5)), 0.0, 0.995);
    float3 transSun = transmittanceLUT.sample(
        lutSampler, float2(muSun * 0.5 + 0.5, altitude01)).rgb;
    float3 escaped = 1.0 - transSun;
    float groundWeight = (1.0 - altitude01) * smoothstep(-0.2, 0.5, muSun);
    // This LUT feeds another path integral, so it stores a conservative higher-order source term,
    // not accumulated display radiance. Large coefficients here veil the terminator at solar lux.
    float3 groundBounce = params.groundAlbedo.rgb * groundWeight * 0.015;
    float3 energy = escaped * albedo * (0.008 + groundBounce);
    float3 multiple = energy / max(float3(1.0) - albedo * 0.15, float3(0.35));
    output.write(float4(clamp(multiple, 0.0, 0.08), 1.0), gid);
}

static void atmosphere_integrate_segment(
    float3 origin, float3 rayDirection, float tStart, float tEnd, int steps,
    float3 sunDirection, constant AtmosphereScatteringParams& params,
    texture2d<float> transmittanceLUT, texture2d<float> multipleScatteringLUT,
    thread float3& radiance, thread float3& transmittance) {
    constexpr sampler lutSampler(coord::normalized, address::clamp_to_edge, filter::linear);
    float bottom = params.radiiAndScaleHeights.x;
    float top = params.radiiAndScaleHeights.y;
    float Hr = params.radiiAndScaleHeights.z;
    float Hm = params.radiiAndScaleHeights.w;
    float3 betaR = params.rayleighAndSteps.rgb;
    float betaMScat = params.mie.x;
    float betaMExt = params.mie.y;
    float g = params.mie.z;
    float mu = dot(rayDirection, sunDirection);
    float phaseR = (3.0 / (16.0 * M_PI_F)) * (1.0 + mu * mu);
    float phaseDenom = pow(max(1.0 + g * g - 2.0 * g * mu, 1e-4), 1.5);
    float phaseM = (3.0 / (8.0 * M_PI_F))
                 * ((1.0 - g * g) * (1.0 + mu * mu)) / ((2.0 + g * g) * phaseDenom);
    float segment = max(0.0, tEnd - tStart) / float(max(steps, 1));
    float3 opticalDepth = float3(0.0);
    radiance = float3(0.0);

    for (int i = 0; i < steps; ++i) {
        float t = tStart + (float(i) + 0.5) * segment;
        float3 p = origin + rayDirection * t;
        float radius = length(p);
        float altitude = max(0.0, radius - bottom);
        float dR = exp(-altitude / Hr);
        float dM = exp(-altitude / Hm);
        float dO = atmosphere_ozone_density(altitude, params.ozone.w);
        float3 extinction = betaR * dR + float3(betaMExt * dM) + params.ozone.rgb * dO;
        opticalDepth += extinction * segment;
        float3 transView = exp(-opticalDepth);
        float2 sunUV = atmosphere_lut_uv(p, sunDirection, bottom, top);
        float3 transSun = transmittanceLUT.sample(lutSampler, sunUV).rgb;
        float3 multiple = multipleScatteringLUT.sample(lutSampler, sunUV).rgb;
        float3 singleSource = transSun * (betaR * dR * phaseR + float3(betaMScat * dM * phaseM));
        // The precomputed source is daylight scattered through the atmosphere, not an emissive night
        // term. Match the inline aerial-perspective path so the froxel LUT cannot relight the dark side.
        float multipleDaylight = smoothstep(-0.08, 0.08, dot(p / max(radius, 1e-4), sunDirection));
        float3 multipleSource = multipleDaylight * multiple
                              * (betaR * dR + float3(betaMScat * dM));
        radiance += transView * (singleSource + multipleSource) * segment;
    }
    transmittance = exp(-opticalDepth);
}

kernel void atmosphere_sky_view_lut(
    texture2d<float, access::write> output [[texture(0)]],
    texture2d<float> transmittanceLUT [[texture(1)]],
    texture2d<float> multipleScatteringLUT [[texture(2)]],
    constant AtmosphereScatteringParams& params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]) {
    uint width = output.get_width();
    uint height = output.get_height();
    if (gid.x >= width || gid.y >= height) { return; }
    float3 origin = float3(0.0, 0.0, params.view.x);
    float3 rayDirection = atmosphere_canonical_ray(gid, width, height);
    float3 sunDirection = atmosphere_canonical_sun(params.view.y);
    float tStart;
    float tEnd;
    if (!atmosphere_ray_interval(origin, rayDirection,
                                 params.radiiAndScaleHeights.x,
                                 params.radiiAndScaleHeights.y,
                                 tStart, tEnd)) {
        output.write(float4(0.0), gid);
        return;
    }
    float3 radiance;
    float3 transmittance;
    atmosphere_integrate_segment(
        origin, rayDirection, tStart, tEnd, max(2, int(params.mie.w)), sunDirection, params,
        transmittanceLUT, multipleScatteringLUT, radiance, transmittance);
    output.write(float4(max(radiance, float3(0.0)), 1.0), gid);
}

kernel void atmosphere_aerial_perspective_lut(
    texture3d<float, access::write> radianceOutput [[texture(0)]],
    texture3d<float, access::write> transmittanceOutput [[texture(1)]],
    texture2d<float> transmittanceLUT [[texture(2)]],
    texture2d<float> multipleScatteringLUT [[texture(3)]],
    constant AtmosphereScatteringParams& params [[buffer(0)]],
    uint3 gid [[thread_position_in_grid]]) {
    uint width = radianceOutput.get_width();
    uint height = radianceOutput.get_height();
    uint depth = radianceOutput.get_depth();
    if (gid.x >= width || gid.y >= height || gid.z >= depth) { return; }
    float3 origin = float3(0.0, 0.0, params.view.x);
    float3 rayDirection = atmosphere_canonical_ray(gid.xy, width, height);
    float3 sunDirection = atmosphere_canonical_sun(params.view.y);
    float tStart;
    float tExit;
    if (!atmosphere_ray_interval(origin, rayDirection,
                                 params.radiiAndScaleHeights.x,
                                 params.radiiAndScaleHeights.y,
                                 tStart, tExit)) {
        radianceOutput.write(float4(0.0), gid);
        transmittanceOutput.write(float4(1.0), gid);
        return;
    }
    float depthFraction = (float(gid.z) + 0.5) / float(depth);
    float tEnd = mix(tStart, tExit, depthFraction);
    float3 radiance;
    float3 transmittance;
    atmosphere_integrate_segment(
        origin, rayDirection, tStart, tEnd, max(2, int(params.mie.w)), sunDirection, params,
        transmittanceLUT, multipleScatteringLUT, radiance, transmittance);
    radianceOutput.write(float4(max(radiance, float3(0.0)), 1.0), gid);
    transmittanceOutput.write(float4(clamp(transmittance, 0.0, 1.0), 1.0), gid);
}
