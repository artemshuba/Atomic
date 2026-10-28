// atomic-feature: environment.sky_environment

#include "ShaderCommon.h"

// Procedural gradient sky + optional equirectangular HDR background, extracted from
// Shaders.metal. Drawn as a fullscreen triangle before the forward pass. Uses pi,
// FrameUniforms, and apply_view_transform from ShaderCommon.h.

struct SkyUniforms {
    float4x4 inverseViewProj;
    float4 cameraPosition;   // xyz
    float4 zenithColor;      // linear rgb
    float4 horizonColor;     // linear rgb
    float4 groundColor;      // linear rgb
    float4 sunDirection;     // xyz = normalized direction toward sun, w = glow exponent
    float4 sunColor;         // rgb linear, w = intensity
    float4 environment;      // x = sample environment texture (0/1), y = intensity, z = is cubemap (0/1)
    float4 stars;            // x = enabled, y = density, z = brightness, w = size
    float4 starColorSeed;    // rgb linear, w = seed
    float4 noiseLayer0;      // x = enabled, y = scale, z = opacity, w = coverage
    float4 noiseLayer0ColorMode; // rgb linear, w = blend mode
    float4 noiseLayer0MotionSeedSoftness; // xy = drift, z = seed, w = softness
    float4 noiseLayer1;
    float4 noiseLayer1ColorMode;
    float4 noiseLayer1MotionSeedSoftness;
    float4 atmosphereEnabledRadii;   // x = enabled, y = bottom radius, z = top radius, w = intensity
    float4 atmosphereRayleigh;       // rgb = Rayleigh scattering, w = Rayleigh scale height
    float4 atmosphereMie;            // x = Mie scattering, y = Mie scale height, z = anisotropy g, w = Mie extinction
    float4 atmospherePlanetCenter;   // xyz = planet center (world), w unused
    float4 atmosphereOzone;          // rgb = ozone-like absorption, w = atmosphere thickness (appended)
};

struct SkyOut {
    float4 position [[position]];
    float2 ndc;
};

vertex SkyOut v_sky(uint vertexID [[vertex_id]]) {
    float2 positions[3] = {
        float2(-1.0, -1.0),
        float2( 3.0, -1.0),
        float2(-1.0,  3.0)
    };
    SkyOut out;
    // z = 1 (far plane): the sky sits behind all geometry. It is drawn first with depth
    // writes off, so scene geometry overwrites it wherever it exists.
    out.position = float4(positions[vertexID], 1.0, 1.0);
    out.ndc = positions[vertexID];
    return out;
}

static float sky_hash21(float2 p, float seed) {
    float3 p3 = fract(float3(p.xyx) * 0.1031 + seed * 0.0137);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

static float sky_value_noise(float2 p, float seed) {
    float2 i = floor(p);
    float2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);

    float a = sky_hash21(i, seed);
    float b = sky_hash21(i + float2(1.0, 0.0), seed);
    float c = sky_hash21(i + float2(0.0, 1.0), seed);
    float d = sky_hash21(i + float2(1.0, 1.0), seed);
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

static float sky_fbm(float2 p, float seed) {
    float value = 0.0;
    float amplitude = 0.5;
    float frequency = 1.0;
    for (int octave = 0; octave < 4; ++octave) {
        value += amplitude * sky_value_noise(p * frequency, seed + float(octave) * 17.0);
        frequency *= 2.07;
        amplitude *= 0.5;
    }
    return saturate(value);
}

static float3 procedural_sky_noise_layer(float3 baseColor,
                                         float2 uv,
                                         float time,
                                         float4 params,
                                         float4 colorMode,
                                         float4 motionSeedSoftness) {
    if (params.x <= 0.5 || params.z <= 0.0) {
        return baseColor;
    }

    float2 animatedUV = uv + motionSeedSoftness.xy * time;
    float noiseValue = sky_fbm(animatedUV * max(params.y, 0.1), motionSeedSoftness.z);
    float coverage = saturate(params.w);
    float softness = max(motionSeedSoftness.w, 0.001);
    float mask = smoothstep(coverage, min(1.0, coverage + softness), noiseValue);
    float amount = mask * params.z;
    float mode = colorMode.w;

    if (mode < 0.5) {
        return mix(baseColor, colorMode.rgb, saturate(amount));
    } else if (mode < 1.5) {
        return baseColor + colorMode.rgb * amount;
    } else {
        return baseColor * mix(float3(1.0), colorMode.rgb, saturate(amount));
    }
}

static float3 procedural_sky_stars(float2 uv, constant SkyUniforms& sky) {
    if (sky.stars.x <= 0.5 || sky.stars.y <= 0.0 || sky.stars.z <= 0.0) {
        return float3(0.0);
    }

    float2 gridResolution = float2(512.0, 256.0);
    float2 grid = uv * gridResolution;
    float2 cell = floor(grid);
    float2 local = fract(grid) - 0.5;
    float seed = sky.starColorSeed.w;

    float starGate = sky_hash21(cell, seed);
    if (starGate > saturate(sky.stars.y)) {
        return float3(0.0);
    }

    float2 jitter = float2(
        sky_hash21(cell + float2(17.0, 3.0), seed),
        sky_hash21(cell + float2(5.0, 29.0), seed)
    ) - 0.5;
    float distanceFromStar = length(local - jitter * 0.72);
    float radius = clamp(sky.stars.w, 0.01, 0.45);
    float core = 1.0 - smoothstep(radius * 0.22, radius, distanceFromStar);
    float sparkle = mix(0.45, 1.0, sky_hash21(cell + float2(11.0, 19.0), seed));
    return sky.starColorSeed.rgb * sky.stars.z * core * sparkle;
}

// Per-ray sky radiance for an enabled planetary atmosphere. This mirrors the sky-view LUT's transport:
// Rayleigh + Mie single scattering, bounded multiple scattering, and ozone-like view extinction. The
// shared precomputed LUTs provide the sample->sun and multiple-scattering terms. Returns linear radiance
// to add over the background; zero when the ray misses the atmosphere.
static float3 atmosphere_sky_radiance(float3 rayDir, constant SkyUniforms& sky,
                                      texture2d<float> transmittanceLUT,
                                      texture2d<float> multipleScatteringLUT) {
    if (sky.atmosphereEnabledRadii.x < 0.5) { return float3(0.0); }

    constexpr sampler lutSampler(coord::normalized, address::clamp_to_edge, filter::linear);
    const int kSteps = 24;

    float bottom = sky.atmosphereEnabledRadii.y;
    float top = sky.atmosphereEnabledRadii.z;
    float intensity = sky.atmosphereEnabledRadii.w;
    float3 betaR = sky.atmosphereRayleigh.rgb;
    float Hr = sky.atmosphereRayleigh.w;
    float betaMScat = sky.atmosphereMie.x;
    float Hm = sky.atmosphereMie.y;
    float g = sky.atmosphereMie.z;
    float betaMExt = sky.atmosphereMie.w;
    float3 ozoneAbsorption = sky.atmosphereOzone.rgb;
    float atmosphereThickness = sky.atmosphereOzone.w;

    float3 origin = sky.cameraPosition.xyz - sky.atmospherePlanetCenter.xyz;
    float3 sunDir = normalize(sky.sunDirection.xyz);
    float3 sunRadiance = sky.sunColor.rgb * sky.sunColor.w;

    // Ray vs the top (outer) sphere.
    float b = dot(origin, rayDir);
    float discTop = b * b - (dot(origin, origin) - top * top);
    if (discTop <= 0.0) { return float3(0.0); }
    float sqrtTop = sqrt(discTop);
    float tEnter = max(0.0, -b - sqrtTop);
    float tExit = -b + sqrtTop;
    if (tExit <= tEnter) { return float3(0.0); }

    // Ray vs the ground (inner) sphere: stop the march at the surface if it is hit ahead.
    float tEnd = tExit;
    float discGround = b * b - (dot(origin, origin) - bottom * bottom);
    if (discGround > 0.0) {
        float tGround = -b - sqrt(discGround);
        if (tGround > tEnter) { tEnd = min(tEnd, tGround); }
    }
    float segment = (tEnd - tEnter) / float(kSteps);
    if (segment <= 0.0) { return float3(0.0); }

    float mu = dot(rayDir, sunDir);
    float phaseR = (3.0 / (16.0 * pi)) * (1.0 + mu * mu);
    float denom = pow(max(1.0 + g * g - 2.0 * g * mu, 1e-4), 1.5);
    float phaseM = (3.0 / (8.0 * pi)) * ((1.0 - g * g) * (1.0 + mu * mu)) / ((2.0 + g * g) * denom);

    float3 radiance = float3(0.0);
    float3 opticalDepthView = float3(0.0);
    for (int i = 0; i < kSteps; ++i) {
        float t = tEnter + (float(i) + 0.5) * segment;
        float3 p = origin + rayDir * t;
        float radius = length(p);
        float h = max(0.0, radius - bottom);
        float densR = exp(-h / Hr);
        float densM = exp(-h / Hm);
        float densOzone = saturate(1.0 - abs(h - atmosphereThickness * 0.42)
                                        / max(atmosphereThickness * 0.25, 1e-4));

        opticalDepthView += (betaR * densR + float3(betaMExt * densM)
                          + ozoneAbsorption * densOzone) * segment;
        float3 transView = exp(-opticalDepthView);

        float muSun = dot(p / max(radius, 1e-4), sunDir);
        float2 uv = float2(muSun * 0.5 + 0.5, saturate((radius - bottom) / max(top - bottom, 1e-4)));
        float3 transSun = transmittanceLUT.sample(lutSampler, uv).rgb;
        float3 multiple = multipleScatteringLUT.sample(lutSampler, uv).rgb;
        float3 singleSource = transSun * (betaR * densR * phaseR
                              + float3(betaMScat * densM * phaseM));
        // Multiple scattering is transported daylight. Gate it with the local solar elevation just like
        // inline/froxel aerial perspective, otherwise the sky LUT paints the night hemisphere grey.
        float multipleDaylight = smoothstep(-0.08, 0.08, muSun);
        float3 multipleSource = multipleDaylight * multiple
                              * (betaR * densR + float3(betaMScat * densM));
        radiance += transView * (singleSource + multipleSource) * segment;
    }

    return max(radiance * sunRadiance * intensity, float3(0.0));
}

// Samples the camera/Sun-relative sky-view LUT. The LUT is normalized for a unit white Sun; live
// light color/intensity and atmosphere exposure are applied here, so neither invalidates precompute.
static float3 atmosphere_sky_view_radiance(float3 rayDir, constant SkyUniforms& sky,
                                           texture2d<float> skyViewLUT) {
    if (sky.atmosphereEnabledRadii.x < 0.5
        || skyViewLUT.get_width() <= 1 || skyViewLUT.get_height() <= 1) {
        return float3(0.0);
    }
    constexpr sampler lutSampler(coord::normalized, address::repeat, filter::linear);
    float3 relativeCamera = sky.cameraPosition.xyz - sky.atmospherePlanetCenter.xyz;
    float cameraRadius = length(relativeCamera);
    if (cameraRadius <= 1e-5) { return float3(0.0); }
    float3 up = relativeCamera / cameraRadius;
    float3 sunDir = normalize(sky.sunDirection.xyz);
    float3 sunTangent = sunDir - up * dot(sunDir, up);
    if (dot(sunTangent, sunTangent) < 1e-6) {
        sunTangent = normalize(cross(abs(up.y) < 0.99 ? float3(0.0, 1.0, 0.0)
                                                       : float3(1.0, 0.0, 0.0), up));
    } else {
        sunTangent = normalize(sunTangent);
    }
    float3 bitangent = normalize(cross(up, sunTangent));
    float azimuth = atan2(dot(rayDir, bitangent), dot(rayDir, sunTangent));
    float2 uv = float2(azimuth / (2.0 * pi) + 0.5, dot(rayDir, up) * 0.5 + 0.5);
    float3 normalizedRadiance = skyViewLUT.sample(lutSampler, uv).rgb;
    return normalizedRadiance * sky.sunColor.rgb * sky.sunColor.w * sky.atmosphereEnabledRadii.w;
}

fragment float4 f_sky(SkyOut in [[stage_in]],
                      constant FrameUniforms& frame [[buffer(0)]],
                      constant SkyUniforms& sky [[buffer(1)]],
                      texture2d<float> environmentTexture [[texture(0)]],
                      texturecube<float> environmentCubeTexture [[texture(1)]],
                      texture2d<float> atmosphereTransmittanceLUT [[texture(2)]],
                      texture2d<float> atmosphereSkyViewLUT [[texture(3)]],
                      texture2d<float> atmosphereMultipleScatteringLUT [[texture(4)]]) {
    // Reconstruct the world-space view ray for this pixel from its NDC position.
    float4 farPoint = sky.inverseViewProj * float4(in.ndc, 1.0, 1.0);
    farPoint /= farPoint.w;
    float3 dir = normalize(farPoint.xyz - sky.cameraPosition.xyz);

    float u = atan2(dir.z, dir.x) * (0.5 / pi) + 0.5;
    float v = acos(clamp(dir.y, -1.0, 1.0)) / pi;
    float2 skyUV = float2(u, v);

    // HDR environment background, if one is bound. A cubemap is sampled directly by view direction
    // (crisp, no pole/seam distortion); an equirectangular texture uses the lat-long mapping.
    if (sky.environment.x > 0.5) {
        constexpr sampler envSampler(coord::normalized, address::repeat, filter::linear, mip_filter::linear);
        float3 envColor;
        if (sky.environment.z > 0.5) {
            envColor = environmentCubeTexture.sample(envSampler, dir).rgb * sky.environment.y;
        } else {
            envColor = environmentTexture.sample(envSampler, skyUV).rgb * sky.environment.y;
        }
        return float4(apply_view_transform(envColor, frame), 1.0);
    }

    // Vertical gradient: ground below the horizon, horizon->zenith above it.
    float up = dir.y;
    float3 color;
    if (up >= 0.0) {
        color = mix(sky.horizonColor.rgb, sky.zenithColor.rgb, sqrt(saturate(up)));
    } else {
        color = mix(sky.horizonColor.rgb, sky.groundColor.rgb, saturate(-up * 2.0));
    }

    // Soft sun glow toward the sun direction.
    float sunAmount = pow(saturate(dot(dir, normalize(sky.sunDirection.xyz))), max(sky.sunDirection.w, 1.0));
    color += sky.sunColor.rgb * sky.sunColor.w * sunAmount;
    color = procedural_sky_noise_layer(
        color,
        skyUV,
        frame.cameraPositionAndTime.w,
        sky.noiseLayer0,
        sky.noiseLayer0ColorMode,
        sky.noiseLayer0MotionSeedSoftness
    );
    color = procedural_sky_noise_layer(
        color,
        skyUV,
        frame.cameraPositionAndTime.w,
        sky.noiseLayer1,
        sky.noiseLayer1ColorMode,
        sky.noiseLayer1MotionSeedSoftness
    );
    color += procedural_sky_stars(skyUV, sky);

    // The sky-view LUT uses the same endo-atmospheric camera-up parameterization as the aerial froxels.
    // From orbit the planet-facing cone collapses into too few elevation rows, so blend to the per-ray
    // integrator across [top, 1.15*top] and use it exclusively above the band. This also makes the view LUT
    // genuinely invisible in core-only orbit, allowing its cache identity to stay canonical while the
    // camera yaws/pitches instead of re-baking three LUTs per quantized Sun-zenith change.
    float3 relativeAtmosphereCamera = sky.cameraPosition.xyz - sky.atmospherePlanetCenter.xyz;
    float atmosphereCameraRadius = length(relativeAtmosphereCamera);
    float atmosphereTop = sky.atmosphereEnabledRadii.z;
    float skyLUTWeight = 0.0;
    if (sky.atmosphereEnabledRadii.x >= 0.5 && atmosphereTop > 1e-5) {
        skyLUTWeight = 1.0 - smoothstep(atmosphereTop, atmosphereTop * 1.15,
                                       atmosphereCameraRadius);
        // The LUT stores elevation at texel centres, so its first/last rows cannot represent an exact
        // radial ray (mu = +/-1); clamping there also assigns an arbitrary azimuth at the pole. Blend
        // those under-resolved rows to the per-ray integrator, whose transport now matches the LUT.
        float3 atmosphereUp = relativeAtmosphereCamera
            / max(atmosphereCameraRadius, 1e-5);
        float poleDistance = 1.0 - abs(dot(dir, atmosphereUp));
        float elevationTexelSpan = 2.0 / float(max(atmosphereSkyViewLUT.get_height(), 1u));
        float angularLUTWeight = smoothstep(
            elevationTexelSpan * 0.5, elevationTexelSpan * 2.0, poleDistance);
        skyLUTWeight *= angularLUTWeight;
    }
    float3 inlineSky = float3(0.0);
    if (skyLUTWeight < 1.0 || atmosphereSkyViewLUT.get_width() <= 1) {
        inlineSky = atmosphere_sky_radiance(
            dir, sky, atmosphereTransmittanceLUT, atmosphereMultipleScatteringLUT);
    }
    if (atmosphereSkyViewLUT.get_width() > 1 && skyLUTWeight > 0.0) {
        float3 lutSky = atmosphere_sky_view_radiance(dir, sky, atmosphereSkyViewLUT);
        color += mix(inlineSky, lutSky, skyLUTWeight);
    } else {
        color += inlineSky;
    }

    // Match the scene's exposure + tone mapping so the background and geometry agree.
    return float4(apply_view_transform(color, frame), 1.0);
}
