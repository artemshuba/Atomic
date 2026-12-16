#ifndef ATOMIC_FORWARD_SHADING_H
#define ATOMIC_FORWARD_SHADING_H

#include <metal_stdlib>
#include "AtomicAerialPerspective.h"
using namespace metal;

// =============================================================================
// Atomic — engine forward PBR lighting composition (single source of truth).
//
// This header holds `shade_surface` (clustered direct lights, directional/point/spot shadows, IBL,
// subsurface/sheen/anisotropy, aerial-perspective atmosphere, fog, tone mapping, screen-space refraction)
// plus the forward-pass-private helpers it calls. It is included by BOTH the engine forward pass
// (`Shaders.metal`) and host "surface shaders" (`AtomicShaderMaterial.h`), so stock materials and
// procedural surface shaders are lit by the *same* code — no drift.
//
// It is NOT standalone-compilable: the includer must already have defined the shared ABI structs
// (`FrameUniforms`, `MaterialUniforms`, `SceneLight`), the forward constants (`pi`, `maxForwardLights`,
// `maxForwardLightsPerTile`, `debugView*`, `toneMapping*`) and the leaf helpers (`distribution_ggx`,
// `geometry_smith`, `fresnel_schlick`, `apply_view_transform`, `surface_tangent_frame`,
// `perpendicular_direction`, `sample_directional_shadow`, `sample_point_shadow`, `sample_spot_shadow`,
// `sample_spot_shadow_pcss`).
// The engine provides these via `ShaderCommon.h` + `Shaders.metal`; hosts provide them via
// `AtomicShaderMaterial.h` before including this file.
// =============================================================================

// Atmospheric distance fog. Blends linear shaded radiance toward the fog color by world-space
// camera distance, with an exponential-squared falloff past `startDistance` clamped to `maxOpacity`.
// Applied before `apply_view_transform` (i.e. in linear HDR, before exposure/tone mapping). Returns
// the input unchanged when disabled (`fogParams.x < 0.5`), keeping the no-fog path byte-identical.
float3 apply_fog(float3 linearColor, float3 worldPos, constant FrameUniforms& frame) {
    if (frame.fogParams.x < 0.5) {
        return linearColor;
    }
    float density = max(frame.fogColorAndDensity.w, 0.0);
    float startDistance = max(frame.fogParams.y, 0.0);
    float maxOpacity = clamp(frame.fogParams.z, 0.0, 1.0);
    float distance = length(worldPos - frame.cameraPositionAndTime.xyz);
    float scaled = max(distance - startDistance, 0.0) * density;
    float fogFactor = min(1.0 - exp(-scaled * scaled), maxOpacity);
    return mix(linearColor, frame.fogColorAndDensity.rgb, fogFactor);
}

// Punctual (point/spot) distance attenuation over the light's finite range. `falloffMode` is the
// per-light curve selector (SceneLight.volumetricData.z): 0 = smooth quadratic window (1 - d/r)^2,
// the default look; 1 = linear (1 - d/r), the classic lightmap-era falloff where a light visibly
// reaches most of its authored range. Both curves are exactly zero at range, so range-based light
// culling and tiling stay valid for every mode. Directional and area lights never call this.
static inline float punctual_distance_attenuation(float distanceToLight, float range, float falloffMode) {
    float window = 1.0 - saturate(distanceToLight / max(range, 0.0001));
    return falloffMode > 0.5 ? window : window * window;
}

// A point light's shade (`LightShade`): its light leaves whole through the shade's two openings round its axis
// and through the fabric at the shade's transmittance, with edges as soft as the bulb looks from the rims.
// `lightToSurface` is the unit direction from the light to the surface. Packed in `SceneLight` for a point
// light: `areaTangentAndHalfWidth` = axis and edge half-width in radians (0 = no shade), `areaData.xy` = the
// bottom and top openings' half-angles round the axis, `rtShadowData.yzw` = transmittance.
static inline float3 point_light_shade(SceneLight light, float3 lightToSurface) {
    float edge = light.areaTangentAndHalfWidth.w;
    if (edge <= 0.0) {
        return float3(1.0);
    }
    float fromTop = acos(clamp(dot(lightToSurface, light.areaTangentAndHalfWidth.xyz), -1.0, 1.0));
    float fromBottom = pi - fromTop;
    float throughTop = 1.0 - smoothstep(light.areaData.y - edge, light.areaData.y + edge, fromTop);
    float throughBottom = 1.0 - smoothstep(light.areaData.x - edge, light.areaData.x + edge, fromBottom);
    return mix(max(light.rtShadowData.yzw, float3(0.0)), float3(1.0), max(throughTop, throughBottom));
}

static float volumetric_density_at(float3 worldPos, constant FrameUniforms& frame) {
    if (!atomic_medium_contains(worldPos, frame.volumetricBoundsMin, frame.volumetricBoundsMax,
                                frame.volumetricFootprint)) {
        return 0.0;
    }
    float heightFalloff = max(frame.volumetricOptions.z, 0.0);
    if (heightFalloff <= 0.0) {
        return 1.0;
    }
    float altitude = max(worldPos.y - frame.volumetricOptions.w, 0.0);
    return exp(-altitude * heightFalloff);
}

static float volumetric_hg_phase(float cosTheta, float anisotropy) {
    float g = clamp(anisotropy, -0.95, 0.95);
    float g2 = g * g;
    float denominator = max(1.0 + g2 - 2.0 * g * clamp(cosTheta, -1.0, 1.0), 0.001);
    return (1.0 - g2) / max(4.0 * pi * pow(denominator, 1.5), 0.0001);
}

static float3 volumetric_light_radiance(float3 samplePosition,
                                        float3 viewRayDirection,
                                        float2 pixel,
                                        uint lightIndex,
                                        constant FrameUniforms& frame,
                                        constant SceneLight* lights,
                                        depth2d_array<float> shadowTexture,
                                        texturecube_array<float> pointShadowTexture,
                                        depth2d_array<float> spotShadowTexture,
                                        sampler textureSampler,
                                        sampler shadowSampler) {
    SceneLight light = lights[lightIndex];
    float volumetricMultiplier = max(light.volumetricData.y, 0.0);
    if (light.volumetricData.x <= 0.5 || volumetricMultiplier <= 0.0 || light.colorAndIntensity.w <= 0.0) {
        return float3(0.0);
    }

    float lightType = light.positionAndType.w;
    bool isDirectional = lightType > 0.5 && lightType < 1.5;
    bool isSpot = lightType > 1.5 && lightType < 2.5;
    if (lightType > 2.5) {
        return float3(0.0);
    }

    float3 lightDirection;
    float attenuation = 1.0;
    if (isDirectional) {
        lightDirection = normalize(-light.directionAndRange.xyz);
    } else {
        float3 toLight = light.positionAndType.xyz - samplePosition;
        float distanceToLight = length(toLight);
        if (distanceToLight <= 0.0001) {
            return float3(0.0);
        }
        lightDirection = toLight / distanceToLight;
        attenuation = punctual_distance_attenuation(distanceToLight, light.directionAndRange.w,
                                                    light.volumetricData.z);
        if (isSpot) {
            float3 spotAxis = normalize(light.directionAndRange.xyz);
            float cosAngle = dot(spotAxis, -lightDirection);
            attenuation *= smoothstep(light.shadowData.w, light.shadowData.z, cosAngle);
        }
    }

    if (attenuation <= 0.0) {
        return float3(0.0);
    }

    float visibility = 1.0;
    uint shadowedLightIndex = (uint)round(frame.rendererOptions.w);
    if (isDirectional) {
        if (lightIndex == shadowedLightIndex) {
            visibility = sample_directional_shadow(samplePosition,
                                                   shadowTexture,
                                                   shadowSampler,
                                                   frame,
                                                   lightDirection,
                                                   lightDirection,
                                                   pixel);
        }
    } else if (isSpot) {
        if (light.shadowData.y >= 0.0) {
            visibility = sample_spot_shadow(samplePosition,
                                            lightDirection,
                                            lightDirection,
                                            spotShadowTexture,
                                            shadowSampler,
                                            frame,
                                            uint(light.shadowData.y),
                                            pixel);
        }
    } else if (light.shadowData.x >= 0.0) {
        visibility = sample_point_shadow(samplePosition,
                                         lightDirection,
                                         light.positionAndType.xyz,
                                         light.directionAndRange.w,
                                         uint(light.shadowData.x),
                                         frame,
                                         pointShadowTexture,
                                         textureSampler,
                                         pixel);
    }

    // Photon travel is -lightDirection on arrival and -viewRayDirection towards the eye.
    float anisotropy = isDirectional ? frame.volumetricParams.w : frame.volumetricRender.z;
    float phase = volumetric_hg_phase(dot(lightDirection, viewRayDirection), anisotropy);
    return max(light.colorAndIntensity.rgb, float3(0.0))
        * max(light.colorAndIntensity.w, 0.0)
        * volumetricMultiplier
        * attenuation
        * (isDirectional || isSpot ? float3(1.0) : point_light_shade(light, -lightDirection))
        * visibility
        * phase;
}

// Interleaved gradient noise (Jimenez 2014): a per-pixel value in [0,1) with high neighbor
// contrast, used to jitter the volumetric march start so its few steps dither into unstructured
// noise instead of aliasing into visible layer bands.
static inline float interleaved_gradient_noise(float2 pixel) {
    return fract(52.9829189 * fract(dot(pixel, float2(0.06711056, 0.00583715))));
}

// Volumetric march-start offset within one step, in [0,1): 0.5 = centered (the original unjittered
// behavior), otherwise interleaved gradient noise blended in by `frame.volumetricRender.x`.
// `frame.volumetricRender.y` is the temporal dither frame (Jimenez's animated IGN): non-zero only
// under TAA, it slides the pattern each frame so the history averages the march noise away; zero
// keeps the pattern static (and TAA-off output byte-identical).
static inline float volumetric_step_offset(float2 pixel, constant FrameUniforms& frame) {
    float strength = clamp(frame.volumetricRender.x, 0.0, 1.0);
    pixel += 5.588238 * frame.volumetricRender.y;
    return mix(0.5, interleaved_gradient_noise(pixel), strength);
}

// Single-scattering volumetric integral along camera -> worldPos: Beer-style extinction, constant
// ambient in-scatter, per-light phase/shadowed injection, optional exponential height falloff.
// `stepOffset01` places each sample within its step (0.5 = centered; see volumetric_step_offset);
// `pixel` is the screen pixel, which seeds the shadow lookups' PCF disk rotation.
// Returns float4(in-scattered radiance, surface transmittance). Shared by the inline forward path
// (`apply_volumetric_medium`) and the deferred reduced-resolution pass (`f_volumetric`), so both
// evaluate the identical integral.
static float4 integrate_volumetric_medium(float3 worldPos,
                                          float stepOffset01,
                                          float2 pixel,
                                          constant FrameUniforms& frame,
                                          constant SceneLight* lights,
                                          depth2d_array<float> shadowTexture,
                                          texturecube_array<float> pointShadowTexture,
                                          depth2d_array<float> spotShadowTexture,
                                          sampler textureSampler,
                                          sampler shadowSampler) {
    float3 cameraPosition = frame.cameraPositionAndTime.xyz;
    float3 ray = worldPos - cameraPosition;
    float surfaceDistance = length(ray);
    if (surfaceDistance <= 0.0001) {
        return float4(0.0, 0.0, 0.0, 1.0);
    }

    float3 rayDirection = ray / surfaceDistance;
    float2 interval = atomic_medium_interval(cameraPosition, rayDirection, surfaceDistance,
        max(frame.volumetricOptions.x, 0.001), frame.volumetricBoundsMin, frame.volumetricBoundsMax);
    int sampleCount = clamp((int)round(frame.volumetricOptions.y), 1, 32);
    float stepLength = interval.y / max((float)sampleCount, 1.0);
    float scattering = max(frame.volumetricParams.y, 0.0);
    float absorption = max(frame.volumetricParams.z, 0.0);
    float extinction = scattering + absorption;
    if (extinction <= 0.0 || stepLength <= 0.0) {
        return float4(0.0, 0.0, 0.0, 1.0);
    }

    float transmittance = 1.0;
    float3 inScatter = float3(0.0);
    float3 ambientScatter = max(frame.volumetricAmbient.rgb, float3(0.0)) * max(frame.volumetricAmbient.w, 0.0);
    // Volumetrics evaluates every light at *every* raymarch step and reads no tile list, so its bound is
    // the dedicated (lower) volumetric budget rather than the submitted-light budget.
    uint lightCount = min((uint)frame.ambientColorAndLightCount.w, maxVolumetricLights);

    for (int i = 0; i < sampleCount; ++i) {
        float travel = interval.x + (float(i) + stepOffset01) * stepLength;
        float3 samplePosition = cameraPosition + rayDirection * travel;
        float density = volumetric_density_at(samplePosition, frame);
        if (density <= 0.00001) {
            continue;
        }

        float3 source = ambientScatter;
        for (uint lightIndex = 0; lightIndex < lightCount; ++lightIndex) {
            source += volumetric_light_radiance(samplePosition,
                                                rayDirection,
                                                pixel,
                                                lightIndex,
                                                frame,
                                                lights,
                                                shadowTexture,
                                                pointShadowTexture,
                                                spotShadowTexture,
                                                textureSampler,
                                                shadowSampler);
        }

        // Energy-conserving per-step integration (Hillaire, "Physically Based and Unified
        // Volumetric Rendering in Frostbite", SIGGRAPH 2015): the in-scatter across the step is
        // integrated analytically against the step's own extinction —
        // ∫₀^Δ S·σs·ρ·e^(−σt·ρ·x) dx = S·σs·ρ·(1 − e^(−σt·ρ·Δ)) / (σt·ρ) — then attenuated by the
        // transmittance accumulated in front of the step. The rectangle rule this replaces ignored
        // within-step extinction and overshot the closed form by ~12% at 8 samples / ~3% at 32 on
        // a 24 m march, so fog brightness drifted with the quality setting; the analytic form is
        // exact for piecewise-constant density at any sample count
        // (VolumetricIntegralCorrectnessTests pins it against the closed form).
        float sigmaT = extinction * density;
        float stepTransmittance = exp(-sigmaT * stepLength);
        float scatterIntegral = sigmaT > 0.00001
            ? (1.0 - stepTransmittance) / sigmaT
            : stepLength;
        inScatter += source * scattering * density * scatterIntegral * transmittance;
        transmittance *= stepTransmittance;
    }

    return float4(inScatter, transmittance);
}

static float3 apply_volumetric_medium(float3 linearColor,
                                      float3 worldPos,
                                      float stepOffset01,
                                      float2 pixel,
                                      constant FrameUniforms& frame,
                                      constant SceneLight* lights,
                                      depth2d_array<float> shadowTexture,
                                      texturecube_array<float> pointShadowTexture,
                                      depth2d_array<float> spotShadowTexture,
                                      sampler textureSampler,
                                      sampler shadowSampler) {
    if (frame.volumetricParams.x < 0.5) {
        return linearColor;
    }

    float4 medium = integrate_volumetric_medium(worldPos,
                                                stepOffset01,
                                                pixel,
                                                frame,
                                                lights,
                                                shadowTexture,
                                                pointShadowTexture,
                                                spotShadowTexture,
                                                textureSampler,
                                                shadowSampler);
    return linearColor * medium.a + medium.rgb;
}

float distribution_ggx_anisotropic(float3 N, float3 H, float3 T, float3 B, float roughness, float anisotropy) {
    float alpha = max(roughness, 0.04);
    float aspect = sqrt(max(0.1, 1.0 - 0.9 * saturate(anisotropy)));
    float alphaX = max(alpha / aspect, 0.001);
    float alphaY = max(alpha * aspect, 0.001);
    float TdotH = dot(T, H);
    float BdotH = dot(B, H);
    float NdotH = max(dot(N, H), 0.0);
    float denominator = (TdotH * TdotH) / (alphaX * alphaX)
        + (BdotH * BdotH) / (alphaY * alphaY)
        + NdotH * NdotH;
    return 1.0 / max(pi * alphaX * alphaY * denominator * denominator, 0.0001);
}

// Karis's analytic fit of the split-sum GGX terms (A, B) for `perceptualRoughness` (alpha = r²): the
// directional albedo is F0·A + f90·B. Used where the precomputed LUT may not be bound.
float2 env_brdf_approx(float NdotV, float perceptualRoughness) {
    const float4 c0 = float4(-1.0, -0.0275, -0.572, 0.022);
    const float4 c1 = float4(1.0, 0.0425, 1.04, -0.04);
    float4 r = perceptualRoughness * c0 + c1;
    float a004 = min(r.x * r.x, exp2(-9.28 * NdotV)) * r.x + r.y;
    return float2(-1.04, 1.04) * a004 + r.zw;
}

// Roughness-aware Fresnel for IBL: rough surfaces keep less grazing reflectance.
float3 fresnel_schlick_roughness(float cosTheta, float3 F0, float roughness) {
    float3 Fr = max(float3((1.0 - roughness) * fresnel_f90(F0)), F0);
    return F0 + (Fr - F0) * pow(saturate(1.0 - cosTheta), 5.0);
}

static void rotated_anisotropy_frame(float3 N,
                                     float4 vertexTangent,
                                     float3 worldPosition,
                                     float2 uv,
                                     float rotation,
                                     thread float3& tangent,
                                     thread float3& bitangent) {
    float3x3 frame = surface_tangent_frame(N, vertexTangent, -worldPosition, uv);
    float3 T = frame[0];
    float3 B = frame[1];
    if (!(dot(T, T) > 0.000001) || !(dot(B, B) > 0.000001)) {
        T = perpendicular_direction(N);
        B = normalize(cross(N, T));
    } else {
        T = normalize(T);
        B = normalize(B);
    }

    float s = sin(rotation);
    float c = cos(rotation);
    tangent = normalize(T * c + B * s);
    bitangent = normalize(-T * s + B * c);
}

float3 sheen_brdf(float sheenAmount,
                  float3 sheenTint,
                  float sheenRoughness,
                  float HdotV,
                  float metallic) {
    float exponent = mix(5.0, 2.0, saturate(sheenRoughness));
    float glancing = pow(saturate(1.0 - HdotV), exponent);
    return max(sheenTint, float3(0.0)) * saturate(sheenAmount) * glancing * (1.0 - metallic);
}

/// The subsurface highlight of fibres seen through a clear finish (Marschner, Westin, Arbree & Moon,
/// "Measuring and modeling the appearance of finished wood", 2005), the term Liu, Marschner & Dye's
/// procedural wood uses. Light refracts into the finish, scatters off fibres running along `fibre` into a
/// cone around them, and leaves again: a Gaussian of width `width` (radians) in the half angle between
/// the two directions' inclinations to the fibre, over the squared cosine of half their difference. Where
/// fibres dive in and out of the surface (figure), the highlight moves as the eye does: chatoyance.
static float fibre_highlight(float3 N, float3 L, float3 V, float3 fibre, float width) {
    const float finishIOR = 1.5;
    float3 inL = -refract(-L, N, 1.0 / finishIOR);
    float3 inV = -refract(-V, N, 1.0 / finishIOR);
    float psiI = asin(clamp(dot(inL, fibre), -1.0, 1.0));
    float psiR = asin(clamp(dot(inV, fibre), -1.0, 1.0));
    float psiH = psiI + psiR;
    float psiD = psiR - psiI;
    float beta = max(width, 0.02);
    float gaussian = exp(-0.5 * psiH * psiH / (beta * beta)) / (2.5066283 * beta);
    float halfDifference = cos(0.5 * psiD);
    return gaussian / max(halfDifference * halfDifference, 0.1);
}

// Specular occlusion from a scalar visibility (Lagarde & de Rousiers 2014, "Moving Frostbite to
// PBR", §4.10.2): the share of the reflection lobe that still sees the environment, given the
// hemisphere visibility `visibility`. A rough lobe follows the visibility; a smooth lobe at normal
// incidence stays open longer, and grazing view occludes it sooner. Visibility 1 returns exactly 1.
static inline float specular_occlusion_from_visibility(float NdotV, float visibility, float roughness) {
    return saturate(pow(NdotV + visibility, exp2(-16.0 * roughness - 1.0)) - 1.0 + visibility);
}

static float specular_antialias_roughness(float roughness,
                                          float3 normal,
                                          constant FrameUniforms& frame) {
    if (frame.specularAAOptions.x <= 0.5 || frame.specularAAOptions.y <= 0.0) {
        return roughness;
    }

    float3 resolvedNormal = normalize(normal);
    float3 dndx = dfdx(resolvedNormal);
    float3 dndy = dfdy(resolvedNormal);
    float normalVariance = max(dot(dndx, dndx), dot(dndy, dndy));
    float widened = sqrt(roughness * roughness + saturate(normalVariance * frame.specularAAOptions.y));
    float maxRoughness = min(1.0, roughness + max(frame.specularAAOptions.z, 0.0));
    return clamp(widened, roughness, maxRoughness);
}

static float3 sample_refracted_scene_color(texture2d<float> sceneColor,
                                           float4 fragmentPosition,
                                           float3 worldPosition,
                                           float3 normal,
                                           float3 viewDir,
                                           float ior,
                                           float thickness,
                                           constant FrameUniforms& frame) {
    constexpr sampler refractionSampler(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 sceneSize = float2(sceneColor.get_width(), sceneColor.get_height());
    // Approximate a parallel slab: trace from the visible interface to the exit plane and
    // project its position into the opaque scene. At equal indices the ray stays on the pixel.
    // The transparent pass has no second depth layer, so zero thickness uses a nominal slab.
    float2 screenOffset = float2(0.0);
    if (ior > 1.0 && dot(normal, viewDir) > 0.0) {
        float3 transmitted = refract(-viewDir, normal, 1.0 / ior);
        float distance = (thickness > 0.0 ? thickness : 0.18) / max(-dot(normal, transmitted), 0.1);
        float4 currentClip = frame.viewProj * float4(worldPosition, 1.0);
        float4 exitClip = currentClip + frame.viewProj * float4(transmitted * distance, 0.0);
        if (min(currentClip.w, exitClip.w) > 0.0001) {
            float2 shift = exitClip.xy / exitClip.w - currentClip.xy / currentClip.w;
            screenOffset = clamp(shift * float2(0.5, -0.5), float2(-0.08), float2(0.08));
        }
    }

    float2 screenUV = fragmentPosition.xy / sceneSize;
    return sceneColor.sample(refractionSampler, screenUV + screenOffset).rgb;
}

// Aerial perspective: single-scattering in-scatter + view extinction along the camera->fragment ray
// where it crosses the planetary atmosphere shell (parallels the sky march in Sky.metal, bounded to
// the fragment). Returns in-scattered radiance; writes camera->fragment transmittance to
// `outTransmittance` (multiply the surface radiance by it). Default-off via atmosphereEnabledRadii.x.
static float3 atmosphere_aerial_perspective(float3 camPos, float3 worldPos,
                                            constant FrameUniforms& frame,
                                            float3 sunDir, float3 sunRadiance,
                                            texture2d<float> transmittanceLUT,
                                            texture2d<float> multipleScatteringLUT,
                                            texture3d<float> aerialRadianceLUT,
                                            texture3d<float> aerialTransmittanceLUT,
                                            thread float3& outTransmittance) {
    // Delegates to the shared, struct-free integration in AtomicAerialPerspective.h so the engine forward
    // path and the public ShaderMaterial ABI helper (`atomic_aerial_perspective`) stay bit-for-bit
    // identical.
    return atomic_aerial_perspective_lut_core(
        camPos, worldPos,
        frame.atmosphereEnabledRadii, frame.atmosphereRayleigh,
        frame.atmosphereMie, frame.atmosphereOzone, frame.atmospherePlanetCenter.xyz,
        sunDir, sunRadiance, transmittanceLUT, multipleScatteringLUT,
        aerialRadianceLUT, aerialTransmittanceLUT, outTransmittance);
}

// Primary (first) directional light. Shared by aerial perspective and light-gated emission so they
// agree on which light defines the incidence boundary. Returns true and sets `dir` (normalized, toward
// the light) / `radiance` when a directional light is present.
static bool primary_directional_light(constant SceneLight* lights, uint count,
                              thread float3& dir, thread float3& radiance) {
    for (uint i = 0; i < count; ++i) {
        if (lights[i].positionAndType.w == 1.0) {
            dir = normalize(-lights[i].directionAndRange.xyz);
            radiance = max(lights[i].colorAndIntensity.rgb, float3(0.0))
                * max(lights[i].colorAndIntensity.w, 0.0);
            return true;
        }
    }
    dir = float3(0.0, 1.0, 0.0);
    radiance = float3(0.0);
    return false;
}

// Smooth incidence factor in [0,1]: ~1 where the key directional light faces the surface (N·L > 0),
// ~0 where it is shadowed from it, blended across the boundary. Shared by light-gated emission.
/// Micro-shadowing (Chan 2018, "Material Advances in Call of Duty: WWII", as Unreal's AO on direct light): a
/// crevice a surface's ambient occlusion marks is shadowed from direct light too, the more the light grazes
/// it. The occlusion read as a cone of open sky (aperture cos^2 = AO): light inside the cone reaches, light
/// outside it doesn't. A surface without occlusion (AO 1) is left as it is.
static inline float forward_micro_shadow(float NdotL, float ambientOcclusion) {
    return saturate(NdotL + 2.0 * ambientOcclusion * ambientOcclusion - 1.0);
}

/// Energy-preserving Oren-Nayar diffuse (Portsmouth, Kutz and Hill 2024, "EON", OpenPBR's diffuse): a rough
/// surface's single scattering, lighter towards the light and darker where light grazes, plus the multiple
/// scattering that restores the energy plain Oren-Nayar loses. `roughness` in `0...1`; 0 is Lambert. Returns the
/// BRDF (to be multiplied by N.L), for `L`, `V` and `N` in world space.
constant float eonConstant1 = 0.5 - 2.0 / (3.0 * pi);
constant float eonConstant2 = 2.0 / 3.0 - 28.0 / (15.0 * pi);

/// The directional albedo of the single-scattering lobe for a unit albedo, fitted (EON's `E_FON_approx`).
static inline float eon_directional_albedo(float cosine, float roughness) {
    float complement = 1.0 - cosine;
    float gOverPi = complement * (0.0571085289 + complement * (0.491881867
        + complement * (-0.332181442 + complement * 0.0714429953)));
    return (1.0 + roughness * gOverPi) / (1.0 + eonConstant1 * roughness);
}

static inline float3 eon_diffuse(float3 albedo, float roughness, float NdotL, float NdotV, float LdotV) {
    float s = LdotV - NdotL * NdotV;
    float sOverT = s > 0.0 ? s / max(max(NdotL, NdotV), 1e-4) : s;
    float a = 1.0 / (1.0 + eonConstant1 * roughness);
    float3 single = albedo / pi * a * (1.0 + roughness * sOverT);
    float albedoOut = eon_directional_albedo(NdotV, roughness);
    float albedoIn = eon_directional_albedo(NdotL, roughness);
    float averageAlbedo = a * (1.0 + eonConstant2 * roughness);
    float3 multipleAlbedo = albedo * albedo * averageAlbedo / max(float3(1.0) - albedo * (1.0 - averageAlbedo), float3(1e-4));
    float3 multiple = multipleAlbedo / pi * max(1e-7, 1.0 - albedoOut) * max(1e-7, 1.0 - albedoIn)
        / max(1e-7, 1.0 - averageAlbedo);
    return max(single + multiple, float3(0.0));
}

static inline float directional_light_incidence(float NdotL) {
    return smoothstep(-0.1, 0.1, NdotL);
}

// =============================================================================
// LTC rect area lights.
//
// Analytic polygonal-light shading with Linearly Transformed Cosines (Heitz et al., SIGGRAPH 2016),
// the exact polygon-clipping variant: the rect's corners are transformed into the shading frame,
// multiplied by the fitted inverse matrix `Minv` (which maps the GGX lobe to a clamped cosine),
// clipped against the horizon plane z = 0 (Sutherland-Hodgman, 4 -> up to 5 vertices), and the
// clamped-cosine integral is evaluated exactly with the analytic edge integral. Diffuse uses the
// identity transform (pure clamped cosine); specular uses `Minv` from the 64x64 baked fit table
// (x = perceptual roughness, y = view angle theta/(pi/2)) plus the fitted BRDF magnitude.
// =============================================================================

// Analytic clamped-cosine edge integral (vector z-component form). `v1`/`v2` are unit vectors from
// the shading point to two adjacent polygon vertices in the shading frame.
static inline float ltc_integrate_edge(float3 v1, float3 v2) {
    float cosTheta = clamp(dot(v1, v2), -0.9999, 0.9999);
    float theta = acos(cosTheta);
    return cross(v1, v2).z * theta / sin(theta);
}

// Clips the transformed rect (L[0..3], shading-frame positions, not normalized) against the
// horizon plane z = 0. Returns the clipped vertex count (0, 3, 4 or 5); L[4] holds the fifth
// vertex when one corner is cut off. Standard LTC ClipQuadToHorizon (config enumeration).
static uint ltc_clip_quad_to_horizon(thread float3* L) {
    // Detect which corners are above the horizon.
    uint config = 0;
    if (L[0].z > 0.0) config += 1;
    if (L[1].z > 0.0) config += 2;
    if (L[2].z > 0.0) config += 4;
    if (L[3].z > 0.0) config += 8;

    uint n = 0;
    switch (config) {
    case 0: // clip all
        break;
    case 1: // V1 clip V2 V3 V4
        n = 3;
        L[1] = -L[1].z * L[0] + L[0].z * L[1];
        L[2] = -L[3].z * L[0] + L[0].z * L[3];
        break;
    case 2: // V2 clip V1 V3 V4
        n = 3;
        L[0] = -L[0].z * L[1] + L[1].z * L[0];
        L[2] = -L[2].z * L[1] + L[1].z * L[2];
        break;
    case 3: // V1 V2 clip V3 V4
        n = 4;
        L[2] = -L[2].z * L[1] + L[1].z * L[2];
        L[3] = -L[3].z * L[0] + L[0].z * L[3];
        break;
    case 4: // V3 clip V1 V2 V4
        n = 3;
        L[0] = -L[3].z * L[2] + L[2].z * L[3];
        L[1] = -L[1].z * L[2] + L[2].z * L[1];
        break;
    case 5: // V1 V3 (impossible)
        n = 0;
        break;
    case 6: // V2 V3 clip V1 V4
        n = 4;
        L[0] = -L[0].z * L[1] + L[1].z * L[0];
        L[3] = -L[3].z * L[2] + L[2].z * L[3];
        break;
    case 7: // V1 V2 V3 clip V4
        n = 5;
        L[4] = -L[3].z * L[0] + L[0].z * L[3];
        L[3] = -L[3].z * L[2] + L[2].z * L[3];
        break;
    case 8: // V4 clip V1 V2 V3
        n = 3;
        L[0] = -L[0].z * L[3] + L[3].z * L[0];
        L[1] = -L[2].z * L[3] + L[3].z * L[2];
        L[2] = L[3];
        break;
    case 9: // V1 V4 clip V2 V3
        n = 4;
        L[1] = -L[1].z * L[0] + L[0].z * L[1];
        L[2] = -L[2].z * L[3] + L[3].z * L[2];
        break;
    case 10: // V2 V4 (impossible)
        n = 0;
        break;
    case 11: // V1 V2 V4 clip V3
        n = 5;
        L[4] = L[3];
        L[3] = -L[2].z * L[3] + L[3].z * L[2];
        L[2] = -L[2].z * L[1] + L[1].z * L[2];
        break;
    case 12: // V3 V4 clip V1 V2
        n = 4;
        L[1] = -L[1].z * L[2] + L[2].z * L[1];
        L[0] = -L[0].z * L[3] + L[3].z * L[0];
        break;
    case 13: // V1 V3 V4 clip V2
        n = 5;
        L[4] = L[3];
        L[3] = L[2];
        L[2] = -L[1].z * L[2] + L[2].z * L[1];
        L[1] = -L[1].z * L[0] + L[0].z * L[1];
        break;
    case 14: // V2 V3 V4 clip V1
        n = 5;
        L[4] = -L[0].z * L[3] + L[3].z * L[0];
        L[0] = -L[0].z * L[1] + L[1].z * L[0];
        break;
    case 15: // V1 V2 V3 V4: no clipping needed
        n = 4;
        break;
    }
    if (n == 3) {
        L[3] = L[0];
    }
    if (n == 4) {
        L[4] = L[0];
    }
    return n;
}

// Evaluates the normalized clamped-cosine integral of the transformed rect: builds the shading
// frame (T1 = view direction projected off N, T2 = N x T1), applies `Minv`, clips to the horizon,
// and sums the analytic edge integrals. Returns the normalized irradiance-like scalar in [0, 1]
// (the polygon's cosine-weighted solid angle / 2*pi). `points[4]` are the rect corners in world
// space, counter-clockwise as seen from the emitting side.
static float ltc_evaluate(float3 N,
                          float3 V,
                          float3 P,
                          float3x3 Minv,
                          thread const float3* points,
                          bool twoSided) {
    // Orthonormal frame around N aligned with the view direction. At normal incidence (V ~ N) the
    // projection degenerates; any perpendicular axis is then valid (the LTC fit is isotropic there).
    float3 T1 = V - N * dot(V, N);
    float T1LengthSquared = dot(T1, T1);
    T1 = T1LengthSquared > 1e-8 ? T1 * rsqrt(T1LengthSquared) : perpendicular_direction(N);
    float3 T2 = cross(N, T1);

    // Rows are the frame axes: transforms world -> shading frame, then applies Minv.
    float3x3 frameTranspose = transpose(float3x3(T1, T2, N));
    float3x3 M = Minv * frameTranspose;

    float3 L[5];
    L[0] = M * (points[0] - P);
    L[1] = M * (points[1] - P);
    L[2] = M * (points[2] - P);
    L[3] = M * (points[3] - P);
    L[4] = L[3];

    uint n = ltc_clip_quad_to_horizon(L);
    if (n == 0) {
        return 0.0;
    }

    L[0] = normalize(L[0]);
    L[1] = normalize(L[1]);
    L[2] = normalize(L[2]);
    L[3] = normalize(L[3]);
    L[4] = normalize(L[4]);

    float sum = 0.0;
    sum += ltc_integrate_edge(L[0], L[1]);
    sum += ltc_integrate_edge(L[1], L[2]);
    sum += ltc_integrate_edge(L[2], L[3]);
    if (n >= 4) {
        sum += ltc_integrate_edge(L[3], L[4]);
    }
    if (n == 5) {
        sum += ltc_integrate_edge(L[4], L[0]);
    }

    // One-sided rects emit only along their normal: the sign of the summed form factor encodes
    // which face the shading point sees.
    sum = twoSided ? abs(sum) : max(0.0, sum);
    return sum * (0.5 / pi);
}

// LTC LUT coordinates for (perceptual roughness, view angle), with the 63/64 + half-texel
// correction so cell centers are sampled exactly.
static inline float2 ltc_lut_coords(float roughness, float NdotV) {
    float angleCoordinate = sqrt(1.0 - saturate(NdotV));
    float2 coords = float2(clamp(roughness, 0.0, 1.0), angleCoordinate);
    return coords * (63.0 / 64.0) + (0.5 / 64.0);
}

// Additive dynamic-light overlay for surfaces on the unlit path (lighting disabled or emissive):
// accumulates local punctual lights (point/spot) *on top of* the already-composed base color — the
// classic "runtime dynamic lights added onto a baked lightmap" model, generic over any unlit/baked
// surface. Per light: albedo * color * intensity * distance-attenuation (per-light falloff mode) *
// spot-cone * shadow * orientation, where orientation = mix(1, saturate(N.L), normalInfluence): 0 is
// orientation-independent (the light also reaches back-facing surfaces — the period-correct baked-era
// bleed), 1 is Lambert-gated. Directional and area lights are skipped: on a baked surface an
// infinite/analytic-rect source reads as part of the static (baked) scene, and skipping them keeps
// the overlay exactly zero when no local light is in range — the at-rest look is untouched. Shadows
// follow the light's own assignment (RT mask layer or shadow-map slice), like the lit path.
// Returns the albedo-tinted radiance to add; writes the untinted light sum to `overlayLighting`
// (consumed by the lighting-only debug view). Uses the same per-tile light lists as the lit path.
static float3 additive_light_overlay(float3 albedo,
                                     float3 N,
                                     float3 worldPos,
                                     float4 fragCoord,
                                     float normalInfluence,
                                     constant FrameUniforms& frame,
                                     constant SceneLight* lights,
                                     constant uint4* lightTileHeaders,
                                     constant uint* lightTileIndices,
                                     texturecube_array<float> pointShadowTexture,
                                     depth2d_array<float> spotShadowTexture,
                                     texture2d_array<float> rtShadowMask,
                                     sampler textureSampler,
                                     sampler shadowSampler,
                                     float surfaceChannels,
                                     thread float3& overlayLighting) {
    uint submittedLightCount = min((uint)frame.ambientColorAndLightCount.w, maxForwardLights);
    bool rtShadowsActive = frame.rtShadowOptions.x > 0.5 && frame.rtShadowOptions.z < 0.5;

    bool hasTileGrid = frame.forwardTileOptions.x > 0.5
        && frame.forwardTileOptions.y > 0.5
        && frame.forwardTileOptions.z > 0.5;
    uint tileLightBase = 0;
    // Untiled fallback: this walks the submitted array directly, so it is bounded by the untiled budget.
    // Only the tiled path below is allowed to scale with `maxForwardLights`.
    uint tileLightCount = min(submittedLightCount, maxForwardLightsWithoutTiles);
    if (hasTileGrid) {
        uint tileSize = max((uint)round(frame.forwardTileOptions.x), 1u);
        uint tileColumns = max((uint)round(frame.forwardTileOptions.y), 1u);
        uint tileRows = max((uint)round(frame.forwardTileOptions.z), 1u);
        uint tileX = min((uint)(fragCoord.x / float(tileSize)), tileColumns - 1u);
        uint tileY = min((uint)(fragCoord.y / float(tileSize)), tileRows - 1u);
        uint4 tileHeader = lightTileHeaders[tileY * tileColumns + tileX];
        tileLightBase = tileHeader.x;
        tileLightCount = min(tileHeader.y, maxForwardLightsPerTile);
    }

    float3 overlay = float3(0.0);
    overlayLighting = float3(0.0);
    for (uint tileSlot = 0; tileSlot < tileLightCount; ++tileSlot) {
        uint lightIndex = hasTileGrid ? lightTileIndices[tileLightBase + tileSlot] : tileSlot;
        if (lightIndex >= submittedLightCount) {
            continue;
        }

        SceneLight light = lights[lightIndex];
        if (!atomic_lighting_channels_meet(light.volumetricData.w, surfaceChannels)) {
            continue;
        }
        float lightType = light.positionAndType.w; // 0 point, 1 directional, 2 spot, 3 area rect
        bool isPoint = lightType < 0.5;
        bool isSpot = lightType > 1.5 && lightType < 2.5;
        bool isArea = lightType > 2.5;
        // Directional stays excluded by design: an infinite source reads as part of the static (baked)
        // scene. Local rect area lights DO participate — a host recovering fixtures from
        // emissive surfaces represents them as rects, and an unlit-base surface has no other path for
        // them to light the world.
        if (!isPoint && !isSpot && !isArea) {
            continue;
        }

        if (isArea) {
            // Diffuse-only LTC rect evaluation. The identity-Minv integral samples no fit LUT, so the
            // overlay needs no bindings beyond what it already has (the lit path's LUT gate applies to
            // its specular term only). Geometry/radiance/shadow setup mirrors the lit path's area block
            // — keep the two in sync.
            float3 rectCenter = light.positionAndType.xyz;
            float3 rectNormal = normalize(light.directionAndRange.xyz);
            float3 rectTangent = light.areaTangentAndHalfWidth.xyz;
            float halfWidth = max(light.areaTangentAndHalfWidth.w, 1e-4);
            float halfHeight = max(light.areaData.x, 1e-4);
            bool rectTwoSided = light.areaData.y > 0.5;

            // Same finite-range window as the lit path (the LTC integral carries the physical
            // falloff; the window only enforces the tile-culling range contract).
            float range = max(light.directionAndRange.w, 0.0001);
            float rectDistance = length(rectCenter - worldPos);
            float normalizedDistance = saturate(rectDistance / range);
            float distanceWindow = 1.0 - normalizedDistance * normalizedDistance;
            distanceWindow *= distanceWindow;

            float3 rectRadiance = light.colorAndIntensity.rgb * light.colorAndIntensity.w * distanceWindow;
            if (max(rectRadiance.r, max(rectRadiance.g, rectRadiance.b)) <= 0.0) {
                continue;
            }

            float rectShadowVisibility = 1.0;
            int rectRTLayer = rtShadowsActive ? int(light.rtShadowData.x) : -1;
            float3 toRectCenter = normalize(rectCenter - worldPos);
            if (rectRTLayer >= 0) {
                rectShadowVisibility = rtShadowMask.read(uint2(fragCoord.xy), uint(rectRTLayer)).r;
            } else if (light.shadowData.y >= 0.0) {
                uint spotSlice = uint(light.shadowData.y);
                rectShadowVisibility = sample_spot_shadow_pcss(
                    worldPos, N, toRectCenter, spotShadowTexture, shadowSampler, frame, spotSlice,
                    frame.spotShadowAreaRadii[spotSlice], fragCoord.xy);
            }
            if (rectShadowVisibility <= 0.0) {
                continue;
            }
            rectRadiance *= rectShadowVisibility;

            float3 du = rectTangent * halfWidth;
            float3 dv = cross(rectTangent, rectNormal) * halfHeight;
            float3 rectCorners[4];
            rectCorners[0] = rectCenter - du - dv;
            rectCorners[1] = rectCenter + du - dv;
            rectCorners[2] = rectCenter + du + dv;
            rectCorners[3] = rectCenter - du + dv;

            float3 viewDir = normalize(frame.cameraPositionAndTime.xyz - worldPos);
            float3x3 identity = float3x3(float3(1, 0, 0), float3(0, 1, 0), float3(0, 0, 1));
            // `normalInfluence` keeps its punctual semantics: 1 = Lambert-integrated against the real
            // normal; 0 = orientation-independent, evaluated as if the surface faced the rect (the
            // horizon clip then never removes the light). Both ends are the identity-Minv integral.
            float influence = saturate(normalInfluence);
            float ltcDiffuse;
            if (influence >= 0.999) {
                ltcDiffuse = ltc_evaluate(N, viewDir, worldPos, identity, rectCorners, rectTwoSided);
            } else {
                float facing = ltc_evaluate(toRectCenter, viewDir, worldPos, identity, rectCorners,
                                            rectTwoSided);
                float lambert = influence > 0.001
                    ? ltc_evaluate(N, viewDir, worldPos, identity, rectCorners, rectTwoSided)
                    : 0.0;
                ltcDiffuse = mix(facing, lambert, influence);
            }
            if (ltcDiffuse <= 0.0) {
                continue;
            }

            float3 areaRadiance = rectRadiance * ltcDiffuse;
            overlayLighting += areaRadiance;
            overlay += albedo * areaRadiance;
            continue;
        }

        float3 toLight = light.positionAndType.xyz - worldPos;
        float distanceToLight = length(toLight);
        float3 lightDir = distanceToLight > 0.0001 ? toLight / distanceToLight : float3(0, 1, 0);
        float attenuation = punctual_distance_attenuation(distanceToLight, light.directionAndRange.w,
                                                          light.volumetricData.z);
        if (isSpot) {
            float3 spotAxis = normalize(light.directionAndRange.xyz);
            float cosAngle = dot(spotAxis, -lightDir);
            attenuation *= smoothstep(light.shadowData.w, light.shadowData.z, cosAngle);
        }
        attenuation *= mix(1.0, saturate(dot(N, lightDir)), saturate(normalInfluence));
        if (attenuation <= 0.0) {
            continue;
        }

        float shadowVisibility = 1.0;
        int rtLayer = rtShadowsActive ? int(light.rtShadowData.x) : -1;
        if (rtLayer >= 0) {
            shadowVisibility = rtShadowMask.read(uint2(fragCoord.xy), uint(rtLayer)).r;
        } else if (isSpot) {
            if (light.shadowData.y >= 0.0) {
                shadowVisibility = sample_spot_shadow(worldPos, N, lightDir, spotShadowTexture,
                                                      shadowSampler, frame, uint(light.shadowData.y),
                                                      fragCoord.xy);
            }
        } else if (light.shadowData.x >= 0.0) {
            shadowVisibility = sample_point_shadow(worldPos, N, light.positionAndType.xyz,
                                                   light.directionAndRange.w, uint(light.shadowData.x),
                                                   frame, pointShadowTexture, textureSampler, fragCoord.xy);
        }

        float3 radiance = max(light.colorAndIntensity.rgb, float3(0.0))
            * max(light.colorAndIntensity.w, 0.0)
            * attenuation
            * (isPoint ? point_light_shade(light, -lightDir) : float3(1.0))
            * shadowVisibility;
        overlayLighting += radiance;
        overlay += albedo * radiance;
    }
    return overlay;
}

// Feature groups a forward shade can do without. A pipeline built for a frame that needs only some of
// them compiles the rest out (`kForwardFeatures` in Shaders.metal); every other caller passes
// `forwardFeaturesAll`. A bit may be dropped only when the code it guards cannot change any pixel of
// the draws that pipeline covers.
constant uint forwardFeaturePointSpotLights = 1u << 0;
constant uint forwardFeatureAreaLights = 1u << 1;
constant uint forwardFeatureRayTracedShadows = 1u << 2;
constant uint forwardFeatureSkyOcclusion = 1u << 3;
constant uint forwardFeatureProbeVolume = 1u << 4;
constant uint forwardFeatureScreenSpaceGI = 1u << 5;
constant uint forwardFeatureVolumetrics = 1u << 6;
constant uint forwardFeatureAtmosphere = 1u << 7;
constant uint forwardFeatureSurfaceLobes = 1u << 8;   // clearcoat, sheen, fibre, anisotropy
constant uint forwardFeatureSubsurface = 1u << 9;
constant uint forwardFeatureTransmission = 1u << 10;
constant uint forwardFeatureImageBasedLighting = 1u << 11;
constant uint forwardFeatureDebugViews = 1u << 12;
constant uint forwardFeatureUnlitOverlay = 1u << 13;
constant uint forwardFeatureReflections = 1u << 14;   // traced reflections in the specular lobes
constant uint forwardFeatureLightmap = 1u << 15;      // the scene lightmap's baked indirect light
constant uint forwardFeatureInteriorDaylight = 1u << 16; // the sky layer and the room grid
constant uint forwardFeaturesAll = 0xFFFFFFFFu;

// Screen-space GI relief: how squarely the stored direction must face the geometric normal to be trusted, and
// the least and most a shading normal may take of the bounce the geometric normal got.
constant float ssgiMinGeometricShare = 0.15;
constant float ssgiMinRelief = 0.1;
constant float ssgiMaxRelief = 3.0;

// Least clear coat that makes the coat, not the surface under it, what a traced reflection follows.
constant float reflectionMinCoat = 0.05;

// A fully gathered surface handed to the engine's forward PBR lighting (`shade_surface`). `shade_forward_main`
// resolves textures/normal/parallax/debug-view state into these channels, then `shade_surface` applies
// direct lights, shadows, IBL, atmosphere, fog and tone mapping. Splitting the two lets a host "surface
// shader" fill the same channels procedurally and reuse the identical lighting path (no drift). Fields are
// the derived values the lighting body reads — not the raw MaterialUniforms.
struct ForwardSurface {
    float4 baseColor;
    // Albedo the additive light overlay modulates: the diffuse tint (color × vertex color × texture)
    // WITHOUT the baked-lighting layers. `baseColor` already contains the layers, so modulating the
    // overlay by it multiplied the runtime light by the bake it was meant to add to —
    // `texture × bake × (1 + Σ lights)` instead of the classic `texture × (bake + Σ lights)` — and a
    // dark-baked texel could never be lit. Equals `baseColor.rgb` on materials without
    // baked layers, which keeps every non-baked path byte-identical.
    float3 overlayAlbedo;
    float3 N;
    // The surface's own normal, without what a normal map or a host shader adds to it, turned to N's side:
    // what the screen-space GI gather took its light around.
    float3 geometricNormal;
    float3 viewDir;
    float NdotV;
    float roughness;
    float metallic;
    float specularStrength;
    float specularRoughness;
    float clearcoatSpecularRoughness;
    float ambientOcclusion;
    // Share of the shadowed directional light the surface's own marched relief lets reach this point
    // (parallax self-shadowing); 1 for a surface without relief to march.
    float keyLightRelief;
    // How rough the diffuse reflection is (energy-preserving Oren-Nayar, `eon_diffuse`); 0 is Lambert.
    float diffuseRoughness;
    float3 explicitEmission;
    float clearcoatAmount;
    float sheenAmount;
    float3 sheenTint;
    float sheenRoughness;
    float anisotropyAmount;
    float anisotropyRotation;
    // Subsurface highlight of fibres under a finish (`fibre_highlight`): wood's grain shimmer. Zero amount
    // (every stock material) skips it.
    float fibreAmount;
    float3 fibreTint;
    float3 fibreDirection;  // world-space, unit; may tilt out of the surface
    float fibreWidth;       // the highlight cone's angular width, radians
    float transmission;
    float3 transmissionTint;
    float ior;
    float thickness;
    float3 subsurfaceColor;
    float subsurfaceAmount;
    // Metres light travels under the surface. Above zero it switches subsurface scattering to the
    // radius-aware model; zero keeps the legacy added term.
    float subsurfaceRadius;
    // World-space authored tangent and bitangent sign, or zero to derive the anisotropy frame from
    // the UVs.
    float4 vertexTangent;
    float2 materialUV;
    // The mesh's second UV set (`Vertex.uv1`): where the surface lies in the scene lightmap once mapped by
    // `MaterialUniforms.lightmap`.
    float2 lightmapUV;
    uint debugViewMode;
    bool isEmissive;
    bool lightingEnabled;
    bool hasSpecular;
    // Screen-space GI injection opt-in: true on the engine's stock forward path and for opaque
    // host surface shaders, which both bind the SSGI texture at slot 26; false for translucent host
    // surfaces, which may draw at reduced resolution and keep ambient/IBL. Gates the `ssgiTexture`
    // sample in `shade_surface`.
    bool allowsScreenSpaceGI;
};

// Engine forward PBR lighting for a gathered `ForwardSurface`: clustered direct lights, directional/point/
// spot shadows, IBL (irradiance + prefiltered + BRDF LUT), subsurface/sheen/anisotropy, aerial-perspective
// atmosphere, fog, tone mapping and screen-space refraction. Split out of `shade_forward_main` verbatim so
// stock materials and host "surface shaders" share one lighting path.
// `shade_surface` takes only the resources the lighting body actually reads (the channel-gather
// textures stay in the engine fragment). These are the exact slots the engine binds for a forward draw,
// so a host surface-shader fragment declares the same set and forwards them here:
//   texture(1) specular  texture(3) directional-shadow  texture(8) irradiance  texture(9) prefiltered
//   texture(10) BRDF LUT  texture(11) point-shadow cube  texture(12) spot-shadow  texture(16) refraction
//   texture(22) atmosphere-transmittance LUT  texture(24)/(25) LTC matrix/magnitude LUTs
//   texture(29) atmosphere multiple-scattering LUT
//   sampler(0) texture  sampler(1) shadow
//   buffer(0) MaterialUniforms  buffer(1) FrameUniforms  buffer(2) lights  buffer(3)/(4) light tiles
// `ltcTablesBound` gates analytic rect area lights: the engine forward pass binds the baked LTC fit
// tables and passes true; a caller passing false (e.g. the pre-area-light host surface-shader ABI,
// which hands in null textures) skips `.area` lights entirely so the LTC LUTs are never sampled.
// MARK: - Radius-aware subsurface scattering
// atomic-feature: materials.radius_subsurface

// The widest wrap, in units of N·L: beyond it the scattered diffuse would reach all the way round.
constant float subsurfaceMaximumWidth = 1.0;

// Per channel, how far the diffuse wraps past the terminator: the radius over the surface's radius of
// curvature (screen-space change of the normal over the change of position), scaled per channel by
// `color` normalised to its largest channel, so the channel that scatters furthest (red, for skin)
// wraps widest. Call from a fragment function, outside divergent control flow.
static inline float3 subsurface_scatter_width(float3 N, float3 worldPos, float radius, float3 color) {
    float curvature = length(fwidth(N)) / max(length(fwidth(worldPos)), 1e-5);
    float3 profile = color / max(max(color.r, max(color.g, color.b)), 1e-4);
    return min(float3(radius * curvature) * profile, float3(subsurfaceMaximumWidth));
}

// Energy-normalised wrap lighting: `max(N·L + w, 0) / (1 + w)²` integrates over the sphere to the same
// irradiance as Lambert's `max(N·L, 0)`, so softening the terminator adds no light.
static inline float3 subsurface_wrapped_diffuse(float NdotLSigned, float3 width) {
    float3 onePlusWidth = 1.0 + width;
    return max(float3(NdotLSigned) + width, float3(0.0)) / (onePlusWidth * onePlusWidth);
}

// World distance from `worldPos` back toward the shadowed directional light to the first surface its
// shadow map holds: the thickness light crosses to reach a face turned away from it. Infinite where
// the map has nothing to say (shadows off, outside every cascade), so nothing transmits there.
static inline float directional_shadow_thickness(float3 worldPos, depth2d_array<float> shadowTexture,
                                                 constant FrameUniforms& frame) {
    if (frame.shadowOptions.x <= 0.5) {
        return INFINITY;
    }

    float viewDepth = dot(worldPos - frame.cameraPositionAndTime.xyz, frame.cameraForward.xyz);
    int cascadeCount = max(int(frame.shadowParameters.z), 1);
    int cascade = cascadeCount - 1;
    for (int c = 0; c < cascadeCount; ++c) {
        if (viewDepth <= frame.shadowCascadeSplits[c]) {
            cascade = c;
            break;
        }
    }

    float4x4 viewProjection = frame.shadowCascadeViewProj[cascade];
    float4 position = viewProjection * float4(worldPos, 1.0);
    float3 projected = position.xyz / max(position.w, 0.00001);
    if (any(abs(projected.xy) > 1.0) || projected.z < 0.0 || projected.z > 1.0) {
        return INFINITY;
    }

    float2 uv = float2(projected.x * 0.5 + 0.5, 0.5 - projected.y * 0.5);
    // The cascade's window in the wrapped map (`sample_shadow_cascade`).
    uv = fract(uv + float2(frame.shadowCascadeWrapU[cascade], frame.shadowCascadeWrapV[cascade]));
    uint2 size = uint2(shadowTexture.get_width(), shadowTexture.get_height());
    uint2 texel = min(uint2(uv * float2(size)), size - 1);
    float occluderDepth = shadowTexture.read(texel, uint(cascade));

    // The cascades are orthographic: depth is linear in world distance along the light, at the rate
    // of the projection's z row.
    float depthPerMetre = length(float3(viewProjection[0][2], viewProjection[1][2], viewProjection[2][2]));
    return max(projected.z - occluderDepth, 0.0) / max(depthPerMetre, 1e-6);
}

// How far out along the way a surface faces it must be covered to count as covered, metres: past a sill or an eave.
constant float skyOcclusionFacingReach = 0.4;
// How far from a roof's edge a surface counts as covered, metres: the outer part of a window's reveal does not.
constant float skyOcclusionEdge = 0.09;
// How far above a surface what covers it must be, metres.
constant float skyOcclusionCoverStep = 0.03;

// Sky occlusion's ranges for one tile of its map (texture 40, `MetalSkyOcclusionPass`): the lowest caster top within
// a surface's near taps and the highest within its rays' reach, and the highest each slanted ray may meet.
struct SkyOcclusionRanges {
    float2 range;          // x = lowest near, y = highest within the rays' reach
    float4 raysTopLow;     // rays 0-3
    float4 raysTopHigh;    // rays 4-7
    float4 raysFarTopLow;  // rays 0-3 past their first probe
    float4 raysFarTopHigh; // rays 4-7 past their first probe
};

// A top above anything: a ray with it is never taken as open.
constant float skyOcclusionAnyTop = 1.0e30;

// Sky occlusion (top-down height map, texture 33): the world height of the highest shadow caster
// above `position`'s ground point, or a very low value where the map holds nothing or does not reach.
static float sky_occlusion_top_height(float3 position,
                                      depth2d<float> skyOcclusionTexture,
                                      constant FrameUniforms& frame) {
    constexpr sampler heightSampler(coord::normalized, address::clamp_to_edge, filter::linear);
    float4 clip = frame.skyOcclusionViewProj * float4(position, 1.0);
    float2 uv = clip.xy * 0.5 + 0.5;
    uv.y = 1.0 - uv.y;
    if (any(uv < float2(0.0)) || any(uv > float2(1.0))) {
        return -1.0e6;
    }
    float depth = skyOcclusionTexture.sample(heightSampler, uv);
    return frame.skyOcclusionParams.w - depth * frame.skyOcclusionDepth.x;
}

// Whether something stands above `origin`, 0...1 with the map's soft step.
static float sky_occlusion_blocked(float3 origin,
                                   depth2d<float> skyOcclusionTexture,
                                   constant FrameUniforms& frame) {
    float softness = max(frame.skyOcclusionDepth.w, 0.001);
    return smoothstep(-softness, softness, sky_occlusion_top_height(origin, skyOcclusionTexture, frame) - origin.y);
}

// How much of the sky a surface sees, 0...1, from the top-down height map of the shadow casters: one
// ray straight up and eight rays at 45 degrees, each probed four times and blocked where the map rises
// above it within `reach`, weighted by how much the ray faces the surface. A room under a ceiling sees none; a wall
// outside sees the half of the sky in front of it; the ground at a wall's foot loses the half the wall
// hides. Deterministic and smooth (no sampling noise): the blocking is a soft step of `softness` metres.
// A surface facing down sees the sky only when nothing is above it.
//
// `ranges` hold the highest caster top each ray may meet, all of it and past its first probe: a ray that meets nothing
// is open without its probes, and one that meets nothing past its first takes that probe alone.
static float sky_occlusion_visibility(float3 worldPos,
                                      float3 N,
                                      depth2d<float> skyOcclusionTexture,
                                      thread const SkyOcclusionRanges& ranges,
                                      constant FrameUniforms& frame) {
    if (frame.skyOcclusionParams.x < 0.5) {
        return 1.0;
    }
    float softness = max(frame.skyOcclusionDepth.w, 0.001);
    float reach = max(frame.skyOcclusionParams.z, 0.05);
    float3 origin = worldPos + N * frame.skyOcclusionDepth.z;

    // Out of every ray's reach of the map nothing is known to stand: the ground round a house, most of the picture.
    float4x4 toMap = frame.skyOcclusionViewProj;
    float2 reachInMap = reach * float2(length(float3(toMap[0][0], toMap[1][0], toMap[2][0])),
                                       length(float3(toMap[0][1], toMap[1][1], toMap[2][1])));
    if (any(abs((toMap * float4(origin, 1.0)).xy) > 1.0 + reachInMap)) {
        return 1.0;
    }

    float upBlocked = sky_occlusion_blocked(origin, skyOcclusionTexture, frame);
    // Under cover on the side it faces too: every ray is blocked at its first probe. A wall under a sill or an eave is
    // not.
    if (upBlocked >= 1.0
        && (abs(N.y) > 0.7 || sky_occlusion_blocked(origin + float3(N.x, 0.0, N.z) * skyOcclusionFacingReach,
                                                    skyOcclusionTexture, frame) >= 1.0)) {
        return 1.0 - saturate(frame.skyOcclusionParams.y);
    }
    float upWeight = max(N.y, 0.0);
    float visibility = upWeight * (1.0 - upBlocked);
    float weight = upWeight;

    const float slant = 0.70710678; // cos and sin of the 45-degree rays
    for (uint ray = 0; ray < 8; ++ray) {
        float angle = float(ray) * (pi / 4.0);
        float2 across = float2(cos(angle), sin(angle));
        float rayWeight = max(dot(N, float3(across.x * slant, slant, across.y * slant)), 0.0);
        if (rayWeight <= 0.0) {
            continue;
        }
        // Nothing along the ray rises to the surface, and the ray only climbs: every probe would find it open.
        float rayTop = ray < 4 ? ranges.raysTopLow[ray] : ranges.raysTopHigh[ray - 4];
        if (rayTop - origin.y <= -softness) {
            visibility += rayWeight;
            weight += rayWeight;
            continue;
        }
        float farTop = ray < 4 ? ranges.raysFarTopLow[ray] : ranges.raysFarTopHigh[ray - 4];
        uint probes = farTop - origin.y <= -softness ? 1 : 3;

        float blocked = 0.0;
        // Probes crowd near the surface (cubic spacing; at a 2.5 m reach the first is 4 cm out): a ray
        // from just under a thin ceiling must meet it before it climbs past the ceiling's top, or the
        // top of every wall under a ceiling shows a lit strip. Quadratic spacing put the first probe
        // 16 cm out, past the top of a 10-20 cm ceiling slab. A fourth probe, at the reach, would fade to
        // nothing: the farthest that counts is (3/4)³ of the reach out (`MetalSkyOcclusionPass.rayFarthestProbe`).
        for (uint probe = 1; probe <= probes; ++probe) {
            float fraction = float(probe) / 4.0;
            float travelled = reach * fraction * fraction * fraction;
            float3 position = origin + float3(across.x, 0.0, across.y) * travelled;
            // The 45-degree ray has climbed as far as it has travelled.
            float rayHeight = origin.y + travelled;
            float height = sky_occlusion_top_height(position, skyOcclusionTexture, frame);
            // What blocks farther away counts less, down to nothing at the reach: the rays are eight, and the step of
            // each would show on the ground as another outline of the house.
            float fade = 1.0 - travelled / reach;
            blocked = max(blocked, smoothstep(-softness, softness, height - rayHeight) * fade);
            // A fully blocked ray stays blocked: indoors the first probe meets the ceiling, so a room
            // costs one probe per ray instead of four.
            if (blocked >= 0.9) {
                break;
            }
        }
        visibility += rayWeight * (1.0 - blocked);
        weight += rayWeight;
    }

    float seen = weight > 1.0e-4 ? visibility / weight : 1.0 - upBlocked;
    return mix(1.0, seen, saturate(frame.skyOcclusionParams.y));
}

// Whether something stands over `origin`, 0...1. The step is all above it, so that a wall's top is in the open and the
// wall just under it is not.
static float sky_occlusion_stands_over(float3 origin,
                                       depth2d<float> skyOcclusionTexture,
                                       constant FrameUniforms& frame) {
    return smoothstep(0.0, skyOcclusionCoverStep, sky_occlusion_top_height(origin, skyOcclusionTexture, frame) - origin.y);
}

// Whether a surface is indoors as far as the sky-occlusion height map tells, 0...1: something stands above it, a step
// out on the side it faces and round it. Unlike `sky_occlusion_visibility` it ignores the slanted rays, so a wall
// outside counts as open although it sees only half the sky, under a sill or an eave too.
static float sky_occlusion_covered(float3 worldPos,
                                   float3 N,
                                   depth2d<float> skyOcclusionTexture,
                                   constant FrameUniforms& frame) {
    float3 origin = worldPos + N * frame.skyOcclusionDepth.z;
    float covered = sky_occlusion_stands_over(origin, skyOcclusionTexture, frame);
    if (covered <= 0.0) {
        return 0.0;
    }

    float2 facing = N.xz;
    float upright = length(facing);
    if (upright > 0.7) {
        // Along the surface only: behind a thin outer wall's inner face is the outside.
        facing /= upright;
        float3 along = float3(-facing.y, 0.0, facing.x) * skyOcclusionEdge;
        covered = min(covered, sky_occlusion_stands_over(origin + float3(facing.x, 0.0, facing.y) * skyOcclusionFacingReach,
                                                     skyOcclusionTexture, frame));
        covered = min(covered, sky_occlusion_stands_over(origin + along, skyOcclusionTexture, frame));
        covered = min(covered, sky_occlusion_stands_over(origin - along, skyOcclusionTexture, frame));
    } else {
        for (uint side = 0; side < 4; ++side) {
            float2 offset = side < 2 ? float2(side == 0 ? 1.0 : -1.0, 0.0) : float2(0.0, side == 2 ? 1.0 : -1.0);
            covered = min(covered, sky_occlusion_stands_over(origin + float3(offset.x, 0.0, offset.y) * skyOcclusionEdge,
                                                         skyOcclusionTexture, frame));
        }
    }
    return covered;
}

// The ranges of the tile `origin` falls in; false off the map.
static bool sky_occlusion_ranges(float3 origin,
                                 depth2d<float> skyOcclusionTexture,
                                 texture2d<float> skyOcclusionRangeTexture,
                                 constant FrameUniforms& frame,
                                 thread SkyOcclusionRanges& ranges) {
    float4 clip = frame.skyOcclusionViewProj * float4(origin, 1.0);
    float2 uv = float2(clip.x * 0.5 + 0.5, 0.5 - clip.y * 0.5);
    if (any(uv < float2(0.0)) || any(uv >= float2(1.0))) {
        return false;
    }

    // The tile holding the height-map texel `origin` falls in; five blocks of tiles side by side.
    float2 mapTexels = float2(skyOcclusionTexture.get_width(), skyOcclusionTexture.get_height());
    uint tiles = skyOcclusionRangeTexture.get_height();
    uint2 tile = min(uint2(uv * mapTexels) / skyOcclusionTileTexels, uint2(tiles - 1));
    ranges.range = skyOcclusionRangeTexture.read(tile).xy;
    ranges.raysTopLow = skyOcclusionRangeTexture.read(tile + uint2(tiles, 0));
    ranges.raysTopHigh = skyOcclusionRangeTexture.read(tile + uint2(tiles * 2, 0));
    ranges.raysFarTopLow = skyOcclusionRangeTexture.read(tile + uint2(tiles * 3, 0));
    ranges.raysFarTopHigh = skyOcclusionRangeTexture.read(tile + uint2(tiles * 4, 0));
    return true;
}

// What the ranges settle for a surface whose sky-occlusion origin stands at `originY`, the answers
// `sky_occlusion_visibility` and `sky_occlusion_covered` would give: deep in a room, where every caster top within
// their near taps stands above it, it sees the ambient's indoor share and is covered; out in the open, where nothing
// within the rays' reach rises to it, it sees the whole sky and is not. False near openings, roof edges and walls
// outside: the taps decide there.
static bool sky_occlusion_settled(float originY,
                                  float2 range,
                                  constant FrameUniforms& frame,
                                  thread float& visibility,
                                  thread float& covered) {
    float softness = max(frame.skyOcclusionDepth.w, 0.001);
    if (range.y - originY <= -softness) {
        visibility = 1.0;
        covered = 0.0;
        return true;
    }
    if (range.x - originY >= max(softness, skyOcclusionCoverStep)) {
        visibility = 1.0 - saturate(frame.skyOcclusionParams.y);
        covered = 1.0;
        return true;
    }
    return false;
}

static float rt_shadow_visibility(texture2d_array<float> mask, uint layer, bool cached,
                                  float2 uv, float4 chart, float2 pixel) {
    if (!cached) return mask.read(uint2(pixel), layer).r;
    constexpr sampler atlas(coord::normalized, address::clamp_to_edge, filter::linear);
    return mask.sample(atlas, uv * chart.xy + chart.zw, layer, level(0)).r;
}

// How much `[lower, upper]` must grow on every side for the ray from `origin` along unit `direction`,
// `reach` long, to touch it: zero or less when it already does. Per axis the ray lies within the grown
// slab for t in [(near - grow)/|d|, (far + grow)/|d|]; each pair of those intervals and [0, reach] must
// overlap. Mirrors `SurfaceShadowRegions.gap`.
static float surface_shadow_box_gap(float3 origin, float3 direction, float reach, float3 lower, float3 upper) {
    float3 magnitude = abs(direction);
    bool3 forward = direction >= 0.0;
    float3 nearSide = select(origin - upper, lower - origin, forward);
    float3 farSide = select(origin - lower, upper - origin, forward);
    float3 toEnd = nearSide - reach * magnitude;
    float gap = max(max(max(toEnd.x, toEnd.y), toEnd.z), max(max(-farSide.x, -farSide.y), -farSide.z));
    for (uint a = 0; a < 3; ++a) {
        for (uint b = 0; b < 3; ++b) {
            float sum = magnitude[a] + magnitude[b];
            if (a != b && sum > 1.0e-6) {
                gap = max(gap, (nearSide[a] * magnitude[b] - farSide[b] * magnitude[a]) / sum);
            }
        }
    }
    return gap;
}

// The share of the shadow maps over the cached surface shadows for a light `reach` away toward unit
// `toLight`: whole where a ray to it, widened by the light's penumbra, passes within the margin of a box
// around casters that moved since the atlas was traced, falling to none over the margin beyond. With no
// boxes, the map weight covers the whole atlas. Mirrors `SurfaceShadowRegions.share`.
static float surface_shadow_region_share(constant FrameUniforms& frame, float3 worldPos, float3 toLight,
                                         float reach, bool isDirectional) {
    uint count = min(uint(frame.surfaceShadowRegionParams.x), 4u);
    if (count == 0u) return 1.0;
    float margin = frame.surfaceShadowRegionParams.y;
    float cone = isDirectional ? frame.surfaceShadowRegionParams.z
                               : frame.surfaceShadowRegionParams.w / max(reach, 1.0e-3);
    float share = 0.0;
    for (uint i = 0; i < count; ++i) {
        float3 lower = frame.surfaceShadowRegions[2 * i].xyz;
        float3 upper = frame.surfaceShadowRegions[2 * i + 1].xyz;
        float gap = surface_shadow_box_gap(worldPos, toLight, reach, lower, upper);
        float along = clamp(dot((lower + upper) * 0.5 - worldPos, toLight) + length(upper - lower) * 0.5, 0.0, reach);
        float allowed = margin + cone * along;
        share = max(share, 1.0 - smoothstep(allowed, allowed + margin, gap));
    }
    return share;
}

// Sets a wall's cells apart in the sky share's channel (`RendererRoomLightGrid.Cell.wallMark`): added to it within a
// wall; at or below its negative, a room's edge under an outer wall.
constant float interiorWallMark = 2.0;
// How far behind its surface a thing's own room is looked up, in metres: past a wall's cells for one set flush
// against the wall, within them for a door's leaf and for what hangs on the wall.
constant float interiorBodyDepth = 0.06;

// The room grid's cell at `probe`, as stored; a < 0 outside the grid or the storey too. Nearest cell: a filtered
// lookup would carry one room's light through the wall into the next.
static float4 interior_room_cell(constant FrameUniforms& frame, texture2d<float> roomLightTexture, float3 probe) {
    float4 outside = float4(0.0, 0.0, 0.0, -1.0);
    if (probe.y < frame.interiorDaylightHeights.x || probe.y > frame.interiorDaylightHeights.y) return outside;
    float2 cell = floor((probe.xz - frame.interiorDaylightGrid.xy) / max(frame.interiorDaylightParams.w, 1.0e-3));
    float2 counts = frame.interiorDaylightGrid.zw;
    if (any(cell < 0.0) || any(cell >= counts)) return outside;
    float4 room = roomLightTexture.read(uint2(cell));
    // The light before the last change, below the grid, while the new one eases in.
    float oldShare = frame.interiorDaylightParams.y - 1.0;
    return oldShare > 0.0 ? mix(room, roomLightTexture.read(uint2(cell + float2(0.0, counts.y))), oldShare) : room;
}

// The room a surface is in (`RendererRoomLightGrid`): rgb = the light the room bounces, a = its share of the sky for
// surfaces outside the atlas; a < 0 outside every room.
// A surface on the atlas (`isShell`: a wall, a floor) is looked up `faceOffset` along its normal, so each face of a
// wall reads the room it faces, and a floor under an outer wall the room it belongs to. Anything else is in the room its body stands in: looked up in front of itself, what
// stands close to a wall would read what lies behind that wall. Only what stands within a wall, a door or a window's
// frame, belongs to the room it faces; where that is outside and the thing is not (a skirting's end against the outer
// wall), to the one it is in.
static float4 interior_room_light(constant FrameUniforms& frame, texture2d<float> roomLightTexture,
                                  float3 worldPos, float3 N, bool isShell) {
    if (frame.interiorDaylightParams.y < 0.5) return float4(0.0, 0.0, 0.0, -1.0);
    if (!isShell) {
        float4 body = interior_room_cell(frame, roomLightTexture, worldPos - N * interiorBodyDepth);
        if (body.a >= 0.0 && body.a < interiorWallMark) return body;
    }
    float4 room = interior_room_cell(frame, roomLightTexture, worldPos + N * frame.interiorDaylightParams.z);
    if (!isShell && room.a < 0.0) {
        room = interior_room_cell(frame, roomLightTexture, worldPos);
    }
    if (room.a >= interiorWallMark) {
        room.a -= interiorWallMark;
    } else if (isShell && room.a <= -interiorWallMark) {
        room.a = -room.a - interiorWallMark;
    }
    return room;
}

static float4 shade_surface(ForwardSurface surface,
                            float3 worldPos,
                            float4 fragCoord,
                            texture2d<float> specularTexture,
                            depth2d_array<float> shadowTexture,
                            texturecube<float> irradianceTexture,
                            texturecube<float> prefilteredTexture,
                            texture2d<float> brdfLUT,
                            texturecube_array<float> pointShadowTexture,
                            depth2d_array<float> spotShadowTexture,
                            texture2d<float> refractiveSceneTexture,
                            texture2d<float> atmosphereTransmittanceLUT,
                            texture2d<float> atmosphereMultipleScatteringLUT,
                            texture3d<float> atmosphereAerialRadianceLUT,
                            texture3d<float> atmosphereAerialTransmittanceLUT,
                            texture2d_array<float> rtShadowMask,
                            texture2d<float> ltcMatrixLUT,
                            texture2d<float> ltcMagnitudeLUT,
                            bool ltcTablesBound,
                            texture2d<float> ssgiTexture,
                            depth2d<float> skyOcclusionTexture,
                            texture2d<float> probeIrradianceTexture,
                            texture2d<float> probeDepthTexture,
                            texture2d<float> ssgiDirectionTexture,
                            texture2d<float> reflectionTexture,
                            texture2d<float> sceneLightmapTexture,
                            texture2d<float> sceneLightmapLampTexture,
                            texture2d<float> skyOcclusionRangeTexture,
                            texture2d<float> roomLightTexture,
                            sampler textureSampler,
                            sampler shadowSampler,
                            constant MaterialUniforms& material,
                            constant FrameUniforms& frame,
                            constant SceneLight* lights,
                            constant uint4* lightTileHeaders,
                            constant uint* lightTileIndices,
                            uint features,
                            thread float3* indirectShare = nullptr) {
    // `indirectShare` receives the share of the shaded radiance that is ambient / environment / baked
    // light, the only part screen-space AO may darken: direct light carries its own shadows and emission
    // is light leaving the surface. Paths that light nothing (unlit, emissive, debug views) leave it 0.
    if (indirectShare != nullptr) {
        *indirectShare = 0.0;
    }
    float4 baseColor = surface.baseColor;
    bool surfaceShadows = frame.rtShadowOptions.z > 0.5;
    // A draw reading another mesh's place has none where that mesh has no such face (`Mesh.readingLightmap`).
    bool onSurfaceAtlas = material.lightmap.x > 0.0 && surface.lightmapUV.x >= 0.0;
    float mapWeight = frame.rtShadowOptions.w;
    bool rtShadowsActive = (features & forwardFeatureRayTracedShadows) != 0 && frame.rtShadowOptions.x > 0.5
        && (!surfaceShadows || onSurfaceAtlas);
    float3 N = surface.N;
    float3 viewDir = surface.viewDir;
    float NdotV = surface.NdotV;
    float roughness = surface.roughness;
    float metallic = surface.metallic;
    float specularStrength = surface.specularStrength;
    float specularRoughness = surface.specularRoughness;
    float clearcoatSpecularRoughness = surface.clearcoatSpecularRoughness;
    float ambientOcclusion = surface.ambientOcclusion;
    float diffuseRoughness = surface.diffuseRoughness;
    float3 explicitEmission = surface.explicitEmission;
    bool allowsLobes = (features & forwardFeatureSurfaceLobes) != 0;
    float clearcoatAmount = allowsLobes ? surface.clearcoatAmount : 0.0;
    float sheenAmount = allowsLobes ? surface.sheenAmount : 0.0;
    float3 sheenTint = surface.sheenTint;
    float sheenRoughness = surface.sheenRoughness;
    float anisotropyAmount = allowsLobes ? surface.anisotropyAmount : 0.0;
    float anisotropyRotation = surface.anisotropyRotation;
    float fibreAmount = allowsLobes ? surface.fibreAmount : 0.0;
    float transmission = (features & forwardFeatureTransmission) != 0 ? surface.transmission : 0.0;
    float3 transmissionTint = surface.transmissionTint;
    float ior = surface.ior;
    float thickness = surface.thickness;
    float3 subsurfaceColor = surface.subsurfaceColor;
    float subsurfaceAmount = (features & forwardFeatureSubsurface) != 0 ? surface.subsurfaceAmount : 0.0;
    // Radius-aware scattering replaces part of the diffuse; radius zero keeps the legacy added term.
    bool scattersByRadius = subsurfaceAmount > 0.0 && surface.subsurfaceRadius > 0.0;
    float3 scatterWidth = scattersByRadius
        ? subsurface_scatter_width(N, worldPos, surface.subsurfaceRadius, subsurfaceColor) : float3(0.0);
    float2 materialUV = surface.materialUV;
    uint debugViewMode = (features & forwardFeatureDebugViews) != 0 ? surface.debugViewMode : 0u;
    bool isEmissive = surface.isEmissive;
    bool lightingEnabled = surface.lightingEnabled;
    bool hasSpecular = surface.hasSpecular;

    uint submittedLightCount = min((uint)frame.ambientColorAndLightCount.w, maxForwardLights);
    uint shadowedLightIndex = (uint)round(frame.rendererOptions.w);

    // Light-gated emission: suppress the emission term where the key directional light illuminates the
    // fragment, so an emissive surface glows only where it faces away from that light. Reuses the key
    // light + N·L terminator helper. material.emissionTextureOptions.z = key-light suppression in [0,1]
    // (0 = unconditional). The host assigns any domain meaning (e.g. night-side) to this.
    float emissionKeyLightSuppression = saturate(material.emissionTextureOptions.z);
    if (emissionKeyLightSuppression > 0.0) {
        float3 keyLightDir;
        float3 keyLightRadiance;
        if (primary_directional_light(lights, submittedLightCount, keyLightDir, keyLightRadiance)) {
            float litFactor = directional_light_incidence(dot(N, keyLightDir));
            explicitEmission *= mix(1.0, 1.0 - litFactor, emissionKeyLightSuppression);
        }
    }

    if (debugViewMode == debugViewShadows) {
        float3 shadowLightDir = float3(0.0, 1.0, 0.0);
        if (shadowedLightIndex < submittedLightCount && lights[shadowedLightIndex].positionAndType.w > 0.5) {
            shadowLightDir = normalize(-lights[shadowedLightIndex].directionAndRange.xyz);
        }
        float shadowVisibility = sample_directional_shadow(
            worldPos,
            shadowTexture,
            shadowSampler,
            frame,
            N,
            shadowLightDir,
            fragCoord.xy
        );
        return float4(float3(shadowVisibility), baseColor.a);
    }

    float specularIntensity = specularStrength;
    if (hasSpecular) {
        specularIntensity *= specularTexture.sample(textureSampler, materialUV).r;
    }
    bool refracting = transmission > 0.0 && refractiveSceneTexture.get_width() > 1
        && refractiveSceneTexture.get_height() > 1;
    float3 dielectricF0 = float3(0.08 * specularIntensity);
    float refractionWeight = 0.0;
    if (refracting) {
        float eta = (ior - 1.0) / (ior + 1.0);
        dielectricF0 = mix(dielectricF0, float3(eta * eta), transmission);
        float fresnel = ior > 1.0 ? fresnel_schlick(NdotV, float3(eta * eta)).x : 0.0;
        refractionWeight = transmission * (1.0 - fresnel) * (1.0 - metallic);
    }
    float3 F0 = mix(dielectricF0, baseColor.rgb, metallic);

    if (debugViewMode == debugViewRoughness) {
        return float4(float3(roughness), baseColor.a);
    }

    if (debugViewMode == debugViewMetallic) {
        return float4(float3(metallic), baseColor.a);
    }

    if (debugViewMode == debugViewSpecular) {
        return float4(F0, baseColor.a);
    }

    // If emissive or lighting disabled, return base color — plus, when the material opts in
    // (clearcoat.z, see DynamicLightOverlay), the additive dynamic-light overlay: local punctual
    // lights accumulated on top of the unlit/baked base. Zero when no local light reaches the
    // surface, so the opt-in never changes the at-rest look.
    if (isEmissive || !lightingEnabled) {
        float3 overlay = float3(0.0);
        float3 overlayLighting = float3(0.0);
        if ((features & forwardFeatureUnlitOverlay) != 0 && material.clearcoat.z > 0.5) {
            // The overlay modulates by the pre-bake albedo: composed with the unlit base
            // (albedo × bake) this yields exactly `albedo × (bake + Σ lights)` — the light adds to
            // the bake instead of being multiplied by it.
            overlay = additive_light_overlay(surface.overlayAlbedo, N, worldPos, fragCoord,
                                             material.clearcoat.w, frame, lights,
                                             lightTileHeaders, lightTileIndices,
                                             pointShadowTexture, spotShadowTexture, rtShadowMask,
                                             textureSampler, shadowSampler, material.attenuation.w,
                                             overlayLighting);
        }
        if (debugViewMode == debugViewLightingOnly) {
            return float4(max(overlayLighting, float3(0.0)), baseColor.a);
        }
        float3 emissiveBase = baseColor.rgb + explicitEmission + overlay;
        float3 emissiveShaded = (features & forwardFeatureVolumetrics) == 0 ? emissiveBase
            : apply_volumetric_medium(emissiveBase,
                                                        worldPos,
                                                        volumetric_step_offset(fragCoord.xy, frame),
                                                        fragCoord.xy,
                                                        frame,
                                                        lights,
                                                        shadowTexture,
                                                        pointShadowTexture,
                                                        spotShadowTexture,
                                                        textureSampler,
                                                        shadowSampler);
        emissiveShaded = apply_fog(emissiveShaded, worldPos, frame);
        return float4(apply_view_transform(emissiveShaded, frame), baseColor.a);
    }

    // Only the diffuse substrate loses its energy to transmission. Reflections already
    // include Fresnel. Multiplying the entire shaded surface by Fresnel again erases highlights.
    if (refracting) {
        baseColor.rgb *= 1.0 - transmission;
    }
    float3 anisotropicTangent = float3(1.0, 0.0, 0.0);
    float3 anisotropicBitangent = float3(0.0, 1.0, 0.0);
    if (anisotropyAmount > 0.0) {
        rotated_anisotropy_frame(
            N,
            surface.vertexTangent,
            worldPos,
            materialUV,
            anisotropyRotation,
            anisotropicTangent,
            anisotropicBitangent
        );
    }

    // ---- Indirect lighting: constant ambient + scalar probe, or HDR image-based lighting. ----
    constexpr sampler iblSampler(coord::normalized, filter::linear, mip_filter::linear);
    float3 fresnelIBL = fresnel_schlick_roughness(NdotV, F0, specularRoughness);

    // Incoming diffuse irradiance (pre-albedo): constant ambient + scalar env, plus the HDR
    // irradiance cube sampled along N when diffuse IBL is active.
    float3 diffuseIrradiance = frame.ambientColorAndLightCount.rgb + max(frame.environmentLighting.rgb, float3(0.0));
    if ((features & forwardFeatureImageBasedLighting) != 0 && frame.iblParameters.x > 0.5) {
        diffuseIrradiance += max(irradianceTexture.sample(iblSampler, N).rgb, float3(0.0)) * frame.iblParameters.w;
    }

    // Sky occlusion: the ambient and environment terms stand for the sky, so only the share of it the
    // surface sees reaches it — a room under its ceiling keeps none. Off: visibility is exactly 1.
    // The ranges settle most surfaces with one lookup (`sky_occlusion_settled`); the rest tap the map.
    bool classifiedSky = frame.skyOcclusionLight.y > 0.5;
    bool skyOcclusionActive = classifiedSky
        || ((features & forwardFeatureSkyOcclusion) != 0 && frame.skyOcclusionParams.x > 0.5);
    float skyVisibility = 1.0;
    float settledCover = 0.0;
    SkyOcclusionRanges skyRanges = { float2(-skyOcclusionAnyTop, skyOcclusionAnyTop), float4(skyOcclusionAnyTop),
                                     float4(skyOcclusionAnyTop), float4(skyOcclusionAnyTop),
                                     float4(skyOcclusionAnyTop) };
    bool skyOcclusionSettled = (features & forwardFeatureSkyOcclusion) != 0 && !classifiedSky && skyOcclusionActive
        && sky_occlusion_ranges(worldPos + N * frame.skyOcclusionDepth.z, skyOcclusionTexture,
                                skyOcclusionRangeTexture, frame, skyRanges)
        && sky_occlusion_settled(worldPos.y + N.y * frame.skyOcclusionDepth.z, skyRanges.range, frame,
                                 skyVisibility, settledCover);
    if (classifiedSky) {
        bool indoors = (uint(material.attenuation.w) & uint(frame.skyOcclusionLight.z)) != 0u;
        settledCover = indoors && worldPos.y < frame.skyOcclusionLight.w ? 1.0 : 0.0;
        skyVisibility = 1.0 - settledCover * frame.skyOcclusionParams.y;
        skyOcclusionSettled = true;
    }
    if (skyOcclusionActive && !skyOcclusionSettled) {
        skyVisibility = sky_occlusion_visibility(worldPos, N, skyOcclusionTexture, skyRanges, frame);
    }
    float3 openSky = diffuseIrradiance;
    if (skyOcclusionActive) {
        diffuseIrradiance *= skyVisibility;
    }

    // Interior daylight (`RendererInteriorDaylightSettings`): in a room the sky reaches a surface only through the
    // openings it sees — traced on the surface atlas, else the room's mean — and the room adds the light its
    // surfaces bounce. A surface with a place in the atlas outside every room still sees only the sky it traced.
    bool interiorSky = false;
    // The daylight's gain in a room (`daylightGain`): the sky, the bounce and the directional lights, as a camera
    // exposed for the rooms.
    float interiorGain = 1.0;
    // What the room's surfaces send back, for the reflections.
    float3 roomRadiance = float3(0.0);
    if ((features & forwardFeatureInteriorDaylight) != 0) {
        float4 room = interior_room_light(frame, roomLightTexture, worldPos, N,
                                          material.lightmap.x > 0.0);
        int skyLayer = int(frame.interiorDaylightParams.x);
        if (skyLayer >= 0 && surfaceShadows && onSurfaceAtlas) {
            float traced = rt_shadow_visibility(rtShadowMask, uint(skyLayer), true, surface.lightmapUV,
                                                material.lightmap, fragCoord.xy);
            // A layer just traced eases in over what stood in for it: the sky as it was traced before, or the room's
            // mean share of it.
            float weight = frame.interiorDaylightHeights.w;
            if (weight > 1.0 && weight < 2.0) {
                float before = rt_shadow_visibility(rtShadowMask, uint(skyLayer) + 1u, true, surface.lightmapUV,
                                                    material.lightmap, fragCoord.xy);
                traced = mix(before, traced, weight - 1.0);
            } else if (weight < 1.0) {
                traced = mix(room.a >= 0.0 ? room.a : skyVisibility, traced, weight);
            }
            skyVisibility = traced;
            interiorSky = true;
        } else if (room.a >= 0.0) {
            skyVisibility = room.a;
            interiorSky = true;
        }
        if (interiorSky) {
            diffuseIrradiance = openSky * skyVisibility;
        }
        if (room.a >= 0.0) {
            interiorGain = frame.interiorDaylightHeights.z;
            diffuseIrradiance = (diffuseIrradiance + room.rgb) * interiorGain;
            roomRadiance = room.rgb * interiorGain;
        }
    }

    // Scene lightmap (`RendererLightmapSettings`): a draw with a place in the atlas reads the baked indirect
    // light there (the sky through openings, every bounce of the sun and the lamps) in place of the ambient,
    // the probes and SSGI. Decided first, so the probes and SSGI leave such a surface alone.
    bool lightmapActive = (features & forwardFeatureLightmap) != 0 && frame.lightmapParams.x > 0.5
        && onSurfaceAtlas;

    // Probe volume: inside the volume the probes' irradiance — sky through openings,
    // the sun's bounce, emissive surfaces — replaces the ambient and environment terms, scaled by the
    // host's intensity for open surfaces and for surfaces under a roof (sky occlusion's height map).
    // Off: nothing here runs.
    bool probeVolumeActive = (features & forwardFeatureProbeVolume) != 0 && frame.probeVolumeOrigin.w > 0.5
        && !lightmapActive;

    // Whether the surface stands under a roof, 0...1, for the light scaled by it: the probes', the lightmap's
    // and the directional lights' (`skyOcclusionLight.x`, 1 = alike everywhere).
    bool sunShelterActive = skyOcclusionActive && frame.skyOcclusionLight.x != 1.0;
    // Under a roof the sun's shadow is whole (the light loop): a softened one there lets the sun through the ceiling.
    bool sunShadowCoverActive = skyOcclusionActive && frame.shadowOptions.x > 0.5;
    float covered = settledCover;
    if (skyOcclusionActive && !skyOcclusionSettled
        && (probeVolumeActive || lightmapActive || sunShelterActive || sunShadowCoverActive)) {
        covered = sky_occlusion_covered(worldPos, N, skyOcclusionTexture, frame);
    }

    float3 probeIrradiance = float3(0.0);
    float probeCoverage = 0.0;
    if (probeVolumeActive) {
        AtomicProbeVolumeGrid probeGrid = atomic_probe_volume_grid(frame.probeVolumeOrigin, frame.probeVolumeSpacing,
                                                                   frame.probeVolumeCounts, frame.probeVolumeParams);
        probeIrradiance = atomic_probe_volume_irradiance(worldPos, N, viewDir,
                                                         skyOcclusionActive ? covered : atomicProbeAnyCover, probeGrid,
                                                         probeIrradianceTexture, probeDepthTexture, probeCoverage);
        probeIrradiance *= mix(frame.probeVolumeParams.x, frame.probeVolumeParams.y, covered);
        diffuseIrradiance = mix(diffuseIrradiance, probeIrradiance, probeCoverage);
    }

    // The lightmap's irradiance, scaled like the probes' for open surfaces and for those under a roof: the
    // daylight's (the sky, the sun, glowing surfaces) and the lamps' each by its own scale under a roof.
    float3 lightmapIrradiance = float3(0.0);
    if (lightmapActive) {
        constexpr sampler lightmapSampler(coord::normalized, address::clamp_to_edge, filter::linear);
        float2 atlasUV = surface.lightmapUV * material.lightmap.xy + material.lightmap.zw;
        float3 daylight = max(sceneLightmapTexture.sample(lightmapSampler, atlasUV).rgb, float3(0.0));
        float3 lamps = max(sceneLightmapLampTexture.sample(lightmapSampler, atlasUV).rgb, float3(0.0));
        lightmapIrradiance = daylight * mix(frame.lightmapParams.y, frame.lightmapParams.z, covered)
            + lamps * mix(frame.lightmapParams.y, frame.lightmapParams.w, covered);
        diffuseIrradiance = lightmapIrradiance;
    }

    // Screen-space GI injection: where the SSGI gather has data (rays hit lit
    // geometry — confidence in .a), that fraction of the hemisphere is occluded from the constant
    // ambient / environment, so the measured bounce radiance *replaces* the ambient/IBL irradiance
    // by confidence; misses/offscreen keep the ambient/IBL fallback (energy consistency). The
    // injected value is last frame's temporally accumulated, depth-aware-upsampled gather (one
    // frame of latency — absorbed by the temporal accumulation; see SSGI.metal). Skipped entirely
    // (byte-identical) while `ssgiOptions.x == 0`.
    bool screenSpaceGIActive = (features & forwardFeatureScreenSpaceGI) != 0 && frame.ssgiOptions.x > 0.5
        && surface.allowsScreenSpaceGI && !lightmapActive;
    float3 ssgiBounce = float3(0.0);
    float ssgiConfidence = 0.0;
    if (screenSpaceGIActive) {
        constexpr sampler ssgiSampler(coord::normalized, address::clamp_to_edge, filter::linear);
        float4 ssgi = ssgiTexture.sample(ssgiSampler, fragCoord.xy * frame.ssgiOptions.zw);
        ssgiBounce = max(ssgi.rgb, float3(0.0)) * max(frame.ssgiOptions.y, 0.0);
        ssgiConfidence = saturate(ssgi.a);
        // Relief in the bounce: the gather took it around the geometric normal, and stored the vector it
        // comes from (irradiance is linear in the normal, `E(n) = dot(n, V)`), so the shading normal gets its
        // own share. Exactly 1 where the two normals agree; a lone direction mixed over a crease says nothing.
        float3 bounceDirection = ssgiDirectionTexture.sample(ssgiSampler, fragCoord.xy * frame.ssgiOptions.zw).xyz
            * 2.0 - 1.0;
        float geometricShare = dot(surface.geometricNormal, bounceDirection);
        float relief = geometricShare > ssgiMinGeometricShare
            ? clamp(dot(N, bounceDirection) / geometricShare, ssgiMinRelief, ssgiMaxRelief)
            : 1.0;
        diffuseIrradiance = mix(diffuseIrradiance, ssgiBounce * relief, ssgiConfidence);
    }

    // Outgoing specular: prefiltered-environment split-sum when specular IBL is active, else
    // the legacy flat scalar approximation. `specularReflectance` drives diffuse energy split;
    // `specularLobeWeight` is the environment-to-outgoing factor of every lobe, so the SSGI
    // specular occlusion below can swap the radiance a lobe sees without re-deriving its BRDF.
    float3 indirectSpecular;
    float3 specularReflectance;
    float3 specularLobeWeight;
    if ((features & forwardFeatureImageBasedLighting) != 0 && frame.iblParameters.y > 0.5) {
        float3 reflection = reflect(-viewDir, N);
        float3 prefiltered = prefilteredTexture.sample(iblSampler, reflection, level(specularRoughness * frame.iblParameters.z)).rgb * frame.iblParameters.w;
        float2 brdf = brdfLUT.sample(iblSampler, float2(NdotV, specularRoughness)).rg;
        specularLobeWeight = fresnelIBL * brdf.x + fresnel_f90(F0) * brdf.y;
        indirectSpecular = prefiltered * specularLobeWeight;
        // What the diffuse loses is the dielectric layer's reflection (glTF's mix of a dielectric and a
        // metal): the metallic share is removed by (1 - metallic) below, not again through F0.
        specularReflectance = fresnel_schlick_roughness(NdotV, dielectricF0, specularRoughness);

        if (clearcoatAmount > 0.0) {
            float3 clearcoatFresnel = fresnel_schlick_roughness(NdotV, float3(0.04), clearcoatSpecularRoughness);
            float3 clearcoatPrefiltered = prefilteredTexture.sample(
                iblSampler,
                reflection,
                level(clearcoatSpecularRoughness * frame.iblParameters.z)
            ).rgb * frame.iblParameters.w;
            float2 clearcoatBRDF = brdfLUT.sample(iblSampler, float2(NdotV, clearcoatSpecularRoughness)).rg;
            // Products keep their historical order: the SSGI-off output stays byte-identical.
            indirectSpecular += clearcoatPrefiltered
                * (clearcoatFresnel * clearcoatBRDF.x + clearcoatBRDF.y)
                * clearcoatAmount;
            specularLobeWeight += (clearcoatFresnel * clearcoatBRDF.x + clearcoatBRDF.y) * clearcoatAmount;
            specularReflectance = min(specularReflectance + clearcoatFresnel * clearcoatAmount, float3(1.0));
        }
    } else {
        indirectSpecular = F0 * max(frame.environmentSpecularLighting.rgb, float3(0.0)) * (1.0 - specularRoughness * 0.75);
        specularLobeWeight = F0 * (1.0 - specularRoughness * 0.75);
        if (clearcoatAmount > 0.0) {
            float3 clearcoatFresnel = fresnel_schlick_roughness(NdotV, float3(0.04), clearcoatSpecularRoughness);
            indirectSpecular += clearcoatFresnel
                * max(frame.environmentSpecularLighting.rgb, float3(0.0))
                * (1.0 - clearcoatSpecularRoughness * 0.75)
                * clearcoatAmount;
            specularLobeWeight += clearcoatFresnel * (1.0 - clearcoatSpecularRoughness * 0.75) * clearcoatAmount;
        }
        specularReflectance = float3(0.0); // legacy path preserves the previous diffuse look
    }

    // Sky occlusion of the environment reflection (the same Lagarde mapping as below): a floor under a
    // ceiling stops mirroring the sky.
    if (skyOcclusionActive || interiorSky) {
        float skySpecularVisibility = specular_occlusion_from_visibility(NdotV, skyVisibility, specularRoughness);
        indirectSpecular *= skySpecularVisibility;
        // The rest of the lobe meets the room's own surfaces: metal in a room would be black without them.
        indirectSpecular += roomRadiance * specularLobeWeight * (1.0 - skySpecularVisibility);
    }
    // Under cover the probes stand in for the sky the lobe no longer sees: a floor indoors keeps a
    // soft sheen of the room's light instead of going flat.
    if (probeVolumeActive && probeCoverage > 0.0) {
        float probeSpecularVisibility = skyOcclusionActive
            ? specular_occlusion_from_visibility(NdotV, skyVisibility, specularRoughness) : 1.0;
        indirectSpecular += probeIrradiance * specularLobeWeight * (1.0 - probeSpecularVisibility) * probeCoverage;
    }
    // The lightmap stands in for the sky in the lobe the same way.
    if (lightmapActive) {
        float lightmapSpecularVisibility = skyOcclusionActive
            ? specular_occlusion_from_visibility(NdotV, skyVisibility, specularRoughness) : 1.0;
        indirectSpecular += lightmapIrradiance * specularLobeWeight * (1.0 - lightmapSpecularVisibility);
    }

    // SSGI specular occlusion: the gather's hit confidence is the share of the hemisphere that
    // sees nearby geometry instead of the environment, so the environment reflection must not
    // reach the lobe there — an interior otherwise mirrors the sky. Lagarde's visibility→lobe
    // mapping decides how much of the lobe is blocked; the blocked share reflects the measured
    // bounce radiance (what the occluders actually send) instead of going black, exactly as the
    // diffuse injection above does. Confidence 0 leaves the specular term untouched.
    if (screenSpaceGIActive) {
        float specularVisibility = specular_occlusion_from_visibility(NdotV, 1.0 - ssgiConfidence, specularRoughness);
        indirectSpecular = indirectSpecular * specularVisibility
            + ssgiBounce * specularLobeWeight * (1.0 - specularVisibility);
    }

    // Traced reflections: where a mirror ray met lit geometry, what it sends replaces the environment the
    // lobes would see through it, in the lobes' own weights. This frame's trace, so it lies on the surface
    // it was made for; at half size and premultiplied, so a neighbour without one only weakens it. Rough
    // surfaces keep the environment: the trace follows the smoothest lobe, and a neighbour's would bleed in.
    if ((features & forwardFeatureReflections) != 0 && frame.reflectionOptions.x > 0.5
        && surface.allowsScreenSpaceGI) {
        float smoothest = clearcoatAmount > reflectionMinCoat ? min(roughness, surface.clearcoatSpecularRoughness)
            : roughness;
        if (smoothest < frame.reflectionOptions.y) {
            constexpr sampler reflectionSampler(coord::normalized, address::clamp_to_edge, filter::linear);
            float4 traced = reflectionTexture.sample(reflectionSampler, fragCoord.xy * frame.reflectionOptions.zw);
            float confidence = saturate(traced.a);
            indirectSpecular = indirectSpecular * (1.0 - confidence)
                + max(traced.rgb, float3(0.0)) * specularLobeWeight;
        }
    }

    // Diffuse outgoing radiance: energy-conserving (1 - specular) * non-metal albedo * irradiance.
    float3 iblDiffuseFactor = (1.0 - specularReflectance) * (1.0 - metallic);
    float3 indirectDiffuse = iblDiffuseFactor * baseColor.rgb * diffuseIrradiance * ambientOcclusion;
    indirectSpecular *= ambientOcclusion;

    float3 litColor = indirectDiffuse + indirectSpecular;
    float3 lightingOnlyColor = diffuseIrradiance * ambientOcclusion + indirectSpecular;

    if (subsurfaceAmount > 0.0 && !scattersByRadius) {
        float3 subsurfaceIBL = subsurfaceColor
            * diffuseIrradiance
            * ambientOcclusion
            * subsurfaceAmount
            * 0.35;
        litColor += subsurfaceIBL;
        lightingOnlyColor += subsurfaceIBL;
    }

    if (sheenAmount > 0.0) {
        float3 sheenIBL = sheen_brdf(sheenAmount, sheenTint, sheenRoughness, NdotV, metallic)
            * diffuseIrradiance
            * ambientOcclusion;
        litColor += sheenIBL;
        lightingOnlyColor += sheenIBL;
    }

    // Fibre highlight from the environment: the cone of directions it reflects towards the eye is
    // dot(L, fibre) = -dot(V, fibre); sample it where it comes nearest the mirror direction.
    if (fibreAmount > 0.0 && frame.iblParameters.y > 0.5) {
        float3 fibre = surface.fibreDirection;
        float3 mirror = reflect(-viewDir, N);
        float coneHeight = -dot(viewDir, fibre);
        float3 around = mirror - dot(mirror, fibre) * fibre;
        if (dot(around, around) > 1e-6) {
            float3 coneDirection = coneHeight * fibre + sqrt(saturate(1.0 - coneHeight * coneHeight)) * normalize(around);
            float coneNdotL = dot(N, coneDirection);
            if (coneNdotL > 0.0) {
                float coneMip = saturate(surface.fibreWidth * 2.0) * frame.iblParameters.z;
                float3 environment = prefilteredTexture.sample(iblSampler, coneDirection, level(coneMip)).rgb
                    * frame.iblParameters.w;
                float3 fibreIBL = surface.fibreTint * fibreAmount * environment * ambientOcclusion
                    * fibre_highlight(N, coneDirection, viewDir, fibre, surface.fibreWidth)
                    * coneNdotL * surface.fibreWidth;
                litColor += fibreIBL;
                lightingOnlyColor += fibreIBL;
            }
        }
    }

    // Everything lit so far is indirect: ambient, environment, probes, lightmap, SSGI, reflections.
    float3 indirectLit = litColor;

    bool hasTileGrid = frame.forwardTileOptions.x > 0.5
        && frame.forwardTileOptions.y > 0.5
        && frame.forwardTileOptions.z > 0.5;
    uint tileLightBase = 0;
    // Untiled fallback: this walks the submitted array directly, so it is bounded by the untiled budget.
    // Only the tiled path below is allowed to scale with `maxForwardLights`.
    uint tileLightCount = min(submittedLightCount, maxForwardLightsWithoutTiles);
    if (hasTileGrid) {
        uint tileSize = max((uint)round(frame.forwardTileOptions.x), 1u);
        uint tileColumns = max((uint)round(frame.forwardTileOptions.y), 1u);
        uint tileRows = max((uint)round(frame.forwardTileOptions.z), 1u);
        uint tileX = min((uint)(fragCoord.x / float(tileSize)), tileColumns - 1u);
        uint tileY = min((uint)(fragCoord.y / float(tileSize)), tileRows - 1u);
        uint tileIndex = tileY * tileColumns + tileX;
        uint4 tileHeader = lightTileHeaders[tileIndex];
        tileLightBase = tileHeader.x;
        tileLightCount = min(tileHeader.y, maxForwardLightsPerTile);
    }

    for (uint tileSlot = 0; tileSlot < tileLightCount; ++tileSlot) {
        uint lightIndex = hasTileGrid ? lightTileIndices[tileLightBase + tileSlot] : tileSlot;
        if (lightIndex >= submittedLightCount) {
            continue;
        }

        SceneLight light = lights[lightIndex];
        // Lighting channels: a light lights only the surfaces it shares a channel with.
        if (!atomic_lighting_channels_meet(light.volumetricData.w, material.attenuation.w)) {
            continue;
        }
        float lightType = light.positionAndType.w; // 0 point, 1 directional, 2 spot, 3 area rect
        bool isDirectional = lightType > 0.5 && lightType < 1.5;
        bool isSpot = (features & forwardFeaturePointSpotLights) != 0 && lightType > 1.5 && lightType < 2.5;
        bool isArea = (features & forwardFeatureAreaLights) != 0 && lightType > 2.5;
        // Dropped light kinds cannot be in the frame; skipping by kind lets their code compile out.
        if ((features & forwardFeaturePointSpotLights) == 0 && !isDirectional && lightType < 2.5) { continue; }
        if ((features & forwardFeatureAreaLights) == 0 && lightType > 2.5) { continue; }

        if (isArea) {
            // Analytic LTC rect area light: soft wrap diffuse + shape-correct stretched specular.
            // Skipped entirely when the fit tables are not bound (pre-area-light host surface-shader
            // ABI), so the LUTs below are provably never sampled on that path.
            if (!ltcTablesBound) {
                continue;
            }
            float3 rectCenter = light.positionAndType.xyz;
            float3 rectNormal = normalize(light.directionAndRange.xyz);
            float3 rectTangent = light.areaTangentAndHalfWidth.xyz;
            float halfWidth = max(light.areaTangentAndHalfWidth.w, 1e-4);
            float halfHeight = max(light.areaData.x, 1e-4);
            bool rectTwoSided = light.areaData.y > 0.5;

            // The LTC integral carries the physical solid-angle falloff; this smooth window only
            // enforces the finite `range` culling contract (tiles beyond range never see the light,
            // so shading must also reach zero there — no popping at tile borders).
            float range = max(light.directionAndRange.w, 0.0001);
            float rectDistance = length(rectCenter - worldPos);
            float normalizedDistance = saturate(rectDistance / range);
            float distanceWindow = 1.0 - normalizedDistance * normalizedDistance;
            distanceWindow *= distanceWindow;

            float3 rectRadiance = light.colorAndIntensity.rgb * light.colorAndIntensity.w * distanceWindow;
            if (max(rectRadiance.r, max(rectRadiance.g, rectRadiance.b)) <= 0.0) {
                continue;
            }

            // Shadows: a `.rayTraced` area light samples its traced mask (rect-area shadow-ray
            // sampling — penumbra matches the LTC footprint); the shadow-map fallback samples the
            // light's spot-like projection map rendered from the rect center (documented
            // approximation). No slice assigned = unshadowed, like other light types.
            float rectShadowVisibility = 1.0;
            int rectRTLayer = rtShadowsActive ? int(light.rtShadowData.x) : -1;
            float rectMapWeight = mapWeight;
            if (rectRTLayer >= 0 && mapWeight > 0.0 && surfaceShadows) {
                float3 toRect = rectCenter - worldPos;
                float rectDistance = max(length(toRect), 1.0e-4);
                rectMapWeight *= surface_shadow_region_share(frame, worldPos, toRect / rectDistance, rectDistance, false);
            }
            if ((rectRTLayer < 0 || rectMapWeight > 0.0) && light.shadowData.y >= 0.0) {
                uint spotSlice = uint(light.shadowData.y);
                float3 toRectCenter = normalize(rectCenter - worldPos);
                rectShadowVisibility = sample_spot_shadow_pcss(
                    worldPos, N, toRectCenter, spotShadowTexture, shadowSampler, frame, spotSlice,
                    frame.spotShadowAreaRadii[spotSlice], fragCoord.xy);
            }
            if (rectRTLayer >= 0) {
                float traced = rt_shadow_visibility(rtShadowMask, uint(rectRTLayer), surfaceShadows,
                                                    surface.lightmapUV, material.lightmap, fragCoord.xy);
                rectShadowVisibility = mix(traced, rectShadowVisibility, rectMapWeight);
            }
            if (rectShadowVisibility <= 0.0) {
                continue;
            }
            rectRadiance *= rectShadowVisibility;

            // Corners counter-clockwise as seen from the emitting side (`bitangent = tangent x
            // normal` makes the one-sided edge-integral sign positive for shading points the
            // forward axis points toward).
            float3 du = rectTangent * halfWidth;
            float3 dv = cross(rectTangent, rectNormal) * halfHeight;
            float3 rectCorners[4];
            rectCorners[0] = rectCenter - du - dv;
            rectCorners[1] = rectCenter + du - dv;
            rectCorners[2] = rectCenter + du + dv;
            rectCorners[3] = rectCenter - du + dv;

            float ltcDiffuse = ltc_evaluate(N, viewDir, worldPos,
                                            float3x3(float3(1, 0, 0), float3(0, 1, 0), float3(0, 0, 1)),
                                            rectCorners, rectTwoSided);

            // The fit table's roughness axis is perceptual roughness (alpha = r^2); the engine's
            // GGX treats material roughness as alpha directly, so index the LUT with sqrt(alpha).
            constexpr sampler ltcSampler(filter::linear, address::clamp_to_edge);
            float2 lutUV = ltc_lut_coords(sqrt(specularRoughness), NdotV);
            float4 t1 = ltcMatrixLUT.sample(ltcSampler, lutUV);
            float ltcMagnitude = ltcMagnitudeLUT.sample(ltcSampler, lutUV).x;
            // Minv columns from the packed (m00, m20, m11, m02) texel — sparse
            // [[m00, 0, m02], [0, m11, 0], [m20, 0, 1]].
            float3x3 ltcMinv = float3x3(
                float3(t1.x, 0.0, t1.y),
                float3(0.0, t1.z, 0.0),
                float3(t1.w, 0.0, 1.0));
            float ltcSpecular = ltc_evaluate(N, viewDir, worldPos, ltcMinv, rectCorners, rectTwoSided);

            // Fresnel averaged over the lobe's microfacets (F0·A + f90·B over A + B, Karis's analytic
            // split-sum fit) rather than at N·V: at grazing views F(N·V) overstated a glossy rect
            // highlight by up to 40%. The diffuse keeps the dielectric's view Fresnel, as the path tracer.
            float2 dfg = env_brdf_approx(NdotV, sqrt(specularRoughness));
            float3 F = (F0 * dfg.x + fresnel_f90(F0) * dfg.y) / max(dfg.x + dfg.y, 1.0e-4);
            float3 kD = (1.0 - fresnel_schlick(NdotV, dielectricF0)) * (1.0 - metallic);
            float3 contribution = kD * baseColor.rgb * rectRadiance * ltcDiffuse
                + F * rectRadiance * (ltcSpecular * ltcMagnitude);

            litColor += contribution;
            lightingOnlyColor += contribution;
            continue;
        }

        float3 lightDir;
        float attenuation = 1.0;
        if (isDirectional) {
            lightDir = normalize(-light.directionAndRange.xyz);
        } else {
            float3 toLight = light.positionAndType.xyz - worldPos;
            float distanceToLight = length(toLight);
            lightDir = distanceToLight > 0.0001 ? toLight / distanceToLight : float3(0, 1, 0);
            attenuation = punctual_distance_attenuation(distanceToLight, light.directionAndRange.w,
                                                        light.volumetricData.z);
            if (isSpot) {
                // Cone falloff: full intensity inside the inner half-angle, smoothly to zero at the
                // outer. `spotAxis` is the direction the light travels; -lightDir points light→fragment.
                float3 spotAxis = normalize(light.directionAndRange.xyz);
                float cosAngle = dot(spotAxis, -lightDir);
                attenuation *= smoothstep(light.shadowData.w, light.shadowData.z, cosAngle);
            }
        }

        float NdotL = max(dot(N, lightDir), 0.0);
        // Skip lights that provably add nothing here, before the shadow lookup (up to 32 PCF taps
        // or 16 cube samples) and the BRDF. Both tests are exact, not approximations: zero
        // attenuation (beyond range, outside the cone) zeroes `radiance` and therefore every lobe;
        // a back-facing light reaches only the subsurface wrap/back-scatter term, so it is skipped
        // only when that term is off. Matters most where screen tiles list many lights a fragment
        // is out of range of — inside a lit interior.
        if (attenuation <= 0.0 || (NdotL <= 0.0 && subsurfaceAmount <= 0.0)) {
            continue;
        }
        float3 radiance = light.colorAndIntensity.rgb * light.colorAndIntensity.w * attenuation;
        if (!isDirectional && !isSpot) {
            radiance *= point_light_shade(light, -lightDir);
        }
        if (isDirectional) {
            radiance *= interiorGain;
        }
        if (isDirectional && sunShelterActive) {
            // The sun through a window counts as daylight under the roof, scaled as the sky is there.
            radiance *= mix(1.0, frame.skyOcclusionLight.x, covered);
        }
        float shadowVisibility = 1.0;
        // Ray-traced shadows (Hybrid RT-on-raster): a light with a valid RT mask-layer index samples
        // the traced visibility at this pixel or surface UV. Uncharted receivers in surface
        // mode keep the normal shadow-map path.
        int rtLayer = rtShadowsActive ? int(light.rtShadowData.x) : -1;
        float lightMapWeight = mapWeight;
        if (rtLayer >= 0 && mapWeight > 0.0 && surfaceShadows) {
            float reach = isDirectional ? 1.0e5 : length(light.positionAndType.xyz - worldPos);
            lightMapWeight *= surface_shadow_region_share(frame, worldPos, lightDir, reach, isDirectional);
        }
        if (rtLayer < 0 || lightMapWeight > 0.0) {
            if (isDirectional) {
                if (lightIndex == shadowedLightIndex) {
                    // The shadow's strength softens it in the open; under a roof, as sky occlusion tells, it is whole, or
                    // the sun shines through ceilings, walls and furniture into a closed room.
                    float strength = saturate(frame.shadowParameters.x);
                    if (sunShadowCoverActive) {
                        strength = mix(strength, 1.0, covered);
                    }
                    shadowVisibility = mix(1.0 - strength, 1.0,
                                           directional_shadow_visibility(worldPos, shadowTexture, shadowSampler, frame, N,
                                                                         lightDir, fragCoord.xy));
                }
            } else if (isSpot) {
                if (light.shadowData.y >= 0.0) {
                    shadowVisibility = sample_spot_shadow(worldPos, N, lightDir, spotShadowTexture,
                                                          shadowSampler, frame, uint(light.shadowData.y),
                                                          fragCoord.xy);
                }
            } else if (light.shadowData.x >= 0.0) {
                shadowVisibility = sample_point_shadow(worldPos, N, light.positionAndType.xyz,
                                                       light.directionAndRange.w, uint(light.shadowData.x),
                                                       frame, pointShadowTexture, textureSampler, fragCoord.xy);
            }
        }
        if (rtLayer >= 0) {
            float traced = rt_shadow_visibility(rtShadowMask, uint(rtLayer), surfaceShadows,
                                                surface.lightmapUV, material.lightmap, fragCoord.xy);
            shadowVisibility = mix(traced, shadowVisibility, lightMapWeight);
        }
        float3 unshadowedRadiance = radiance;
        radiance *= shadowVisibility * forward_micro_shadow(NdotL, ambientOcclusion);
        if (lightIndex == shadowedLightIndex) {
            radiance *= surface.keyLightRelief;
        }

        if (scattersByRadius) {
            // Part of the Lambert diffuse becomes the wrapped one: its terminator softens per channel.
            float NdotLSigned = dot(N, lightDir);
            float3 wrapped = subsurface_wrapped_diffuse(NdotLSigned, scatterWidth);
            float3 scattered = (1.0 - metallic) * baseColor.rgb / pi * radiance * subsurfaceAmount
                * (wrapped - float3(NdotL));
            // Light through thin parts: only the shadowed sun knows the thickness it crosses.
            if (isDirectional && lightIndex == shadowedLightIndex && rtLayer < 0 && NdotLSigned < 0.0) {
                float crossed = directional_shadow_thickness(worldPos, shadowTexture, frame);
                float transmittance = exp(-crossed / surface.subsurfaceRadius);
                scattered += subsurfaceColor * unshadowedRadiance * subsurfaceAmount * transmittance
                    * (-NdotLSigned) / pi;
            }
            litColor += scattered;
            lightingOnlyColor += scattered;
        } else if (subsurfaceAmount > 0.0) {
            float wrappedNdotL = saturate((dot(N, lightDir) + 0.45) / 1.45);
            float backScatter = pow(saturate(dot(viewDir, -lightDir)), 2.0) * (1.0 - saturate(NdotL));
            float scatterWeight = wrappedNdotL * 0.35 + backScatter * 0.55;
            float3 subsurfaceDirect = subsurfaceColor * radiance * subsurfaceAmount * scatterWeight;
            litColor += subsurfaceDirect;
            lightingOnlyColor += subsurfaceDirect;
        }

        if (NdotL > 0.0) {
            float3 halfVector = normalize(lightDir + viewDir);
            float NdotH = max(dot(N, halfVector), 0.0);
            float HdotV = max(dot(halfVector, viewDir), 0.0);

            float D = anisotropyAmount > 0.0
                ? distribution_ggx_anisotropic(
                    N,
                    halfVector,
                    anisotropicTangent,
                    anisotropicBitangent,
                    specularRoughness,
                    anisotropyAmount
                )
                : distribution_ggx(NdotH, specularRoughness);
            float G = geometry_smith(NdotV, NdotL, specularRoughness);
            float3 F = fresnel_schlick(HdotV, F0);

            float3 specularBRDF = (D * G * F) / max(4.0 * NdotV * NdotL, 0.0001);
            float3 kD = (1.0 - fresnel_schlick(HdotV, dielectricF0)) * (1.0 - metallic);
            float3 diffuseBRDF = diffuseRoughness > 0.0
                ? kD * eon_diffuse(baseColor.rgb, diffuseRoughness, NdotL, NdotV, dot(lightDir, viewDir))
                : kD * baseColor.rgb / pi;
            float3 contribution = (diffuseBRDF + specularBRDF) * radiance * NdotL;

            if (clearcoatAmount > 0.0) {
                float Dcc = distribution_ggx(NdotH, clearcoatSpecularRoughness);
                float Gcc = geometry_smith(NdotV, NdotL, clearcoatSpecularRoughness);
                float3 Fcc = fresnel_schlick(HdotV, float3(0.04));
                float3 clearcoatBRDF = (Dcc * Gcc * Fcc) / max(4.0 * NdotV * NdotL, 0.0001);
                contribution += clearcoatBRDF * radiance * NdotL * clearcoatAmount;
            }

            if (sheenAmount > 0.0) {
                contribution += sheen_brdf(sheenAmount, sheenTint, sheenRoughness, HdotV, metallic)
                    * radiance
                    * NdotL;
            }

            if (fibreAmount > 0.0) {
                contribution += surface.fibreTint * fibreAmount
                    * fibre_highlight(N, lightDir, viewDir, surface.fibreDirection, surface.fibreWidth)
                    * radiance
                    * NdotL;
            }

            litColor += contribution;
            lightingOnlyColor += contribution;
        }
    }
    if (debugViewMode == debugViewLightingOnly) {
        return float4(max(lightingOnlyColor, float3(0.0)), baseColor.a);
    }
    if (indirectShare != nullptr) {
        float3 total = max(litColor + explicitEmission, float3(1e-6));
        *indirectShare = saturate(indirectLit / total);
    }
    // Fog the surface's own lit radiance in linear HDR before tone mapping; the refracted scene
    // behind glass is sampled from an already-fogged scene texture, so it needs no extra fog here.
    float3 shaded = (features & forwardFeatureVolumetrics) == 0 ? litColor + explicitEmission
        : apply_volumetric_medium(litColor + explicitEmission,
                                            worldPos,
                                            volumetric_step_offset(fragCoord.xy, frame),
                                            fragCoord.xy,
                                            frame,
                                            lights,
                                            shadowTexture,
                                            pointShadowTexture,
                                            spotShadowTexture,
                                            textureSampler,
                                            shadowSampler);
    shaded = apply_fog(shaded, worldPos, frame);
    if ((features & forwardFeatureAtmosphere) != 0 && frame.atmosphereEnabledRadii.x > 0.5) {
        float3 apSunDir;
        float3 apSunRadiance;
        primary_directional_light(lights, submittedLightCount, apSunDir, apSunRadiance);
        float3 apTransmittance;
        float3 apInscatter = atmosphere_aerial_perspective(
            frame.cameraPositionAndTime.xyz, worldPos, frame,
            apSunDir, apSunRadiance, atmosphereTransmittanceLUT,
            atmosphereMultipleScatteringLUT,
            atmosphereAerialRadianceLUT, atmosphereAerialTransmittanceLUT,
            apTransmittance);
        shaded = shaded * apTransmittance + apInscatter;
    }
    float3 outputColor = apply_view_transform(shaded, frame);
    if (refracting) {
        float3 refractedColor = sample_refracted_scene_color(
            refractiveSceneTexture,
            fragCoord,
            worldPos,
            N,
            viewDir,
            ior,
            thickness,
            frame
        ) * transmissionTint;
        outputColor += refractedColor * refractionWeight;
        baseColor.a = max(baseColor.a, refractionWeight);
        if (indirectShare != nullptr) {
            *indirectShare *= 1.0 - refractionWeight; // the scene seen through glass was occluded where it lies
        }
    }
    return float4(outputColor, baseColor.a);
}

#endif // ATOMIC_FORWARD_SHADING_H
