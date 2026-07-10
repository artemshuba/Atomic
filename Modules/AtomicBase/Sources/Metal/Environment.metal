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
