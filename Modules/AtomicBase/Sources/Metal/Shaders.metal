//
//  Shaders.metal
//  AtomicFoundation
//
//  Created by Artem Shuba on 31/08/2025.
//

#include "ShaderCommon.h"

// Forward raster pass for regular scene meshes. This file owns material evaluation, PBR direct
// lighting, IBL, debug views, and material-backed procedural grids. Keep host/editor-only helpers
// out of this file; they belong in EditorOverlays.metal or higher-level Swift code.

vertex VSOut v_main(VSIn in                  [[stage_in]],
                    constant FrameUniforms& F [[buffer(1)]],
                    constant DrawUniforms&  D [[buffer(2)]])
{
    VSOut out;
    float4 worldPos = D.model * float4(in.position, 1.0);
    out.position = F.viewProj * worldPos;
    out.worldPos = worldPos.xyz;
    out.color = in.color;
    out.normal = normalize(D.normalMatrix * in.normal);
    out.uv = in.uv;
    out.uv1 = in.uv1;
    return out;
}

// GPU mirror of Swift `MaterialUniforms`. Channel packing is deliberate: adding fields here
// changes every draw-call payload, so prefer material variants before growing this for features
// that only one specialized material uses.
struct SceneLight {
    float4 positionAndType;     // xyz=world position, w=0 point / 1 directional / 2 spot
    float4 directionAndRange;   // xyz=world direction light travels, w=range
    float4 colorAndIntensity;   // rgb=color, w=intensity
    float4 shadowData;          // x=point cube slice (-1=none), y=spot map slice (-1=none),
                                // z=cos(inner cone), w=cos(outer cone)
    float4 volumetricData;      // x=participates in volumetrics (0/1), yzw=reserved
};

constant uint debugViewAlbedo = 1;
constant uint debugViewNormals = 2;
constant uint debugViewUV = 3;
constant uint debugViewLightingOnly = 4;
constant uint debugViewShadows = 5;
constant uint debugViewRoughness = 6;
constant uint debugViewMetallic = 7;
constant uint debugViewSpecular = 8;
constant uint debugViewAmbientOcclusion = 9;
constant uint toneMappingReinhard = 1;
constant uint toneMappingACESApproximation = 2;
constant uint maxForwardLights = 64;
constant uint maxForwardLightsPerTile = 64;
// `pi` is shared via ShaderCommon.h.

// Derivative-based TBN calculation (Perturb Normal)
// http://www.thetenthplanet.de/archives/1180
float3x3 cotangent_frame(float3 N, float3 p, float2 uv) {
    // get edge vectors of the pixel triangle
    float3 dp1 = dfdx(p);
    float3 dp2 = dfdy(p);
    float2 duv1 = dfdx(uv);
    float2 duv2 = dfdy(uv);
    
    // solve the linear system
    float3 dp2perp = cross(dp2, N);
    float3 dp1perp = cross(N, dp1);
    float3 T = dp2perp * duv1.x + dp1perp * duv2.x;
    float3 B = dp2perp * duv1.y + dp1perp * duv2.y;
    
    // construct a scale-invariant frame
    float invmax = rsqrt(max(dot(T,T), dot(B,B)));
    return float3x3(T * invmax, B * invmax, N);
}

// Convert authored sRGB values to linear before lighting math. Texture samples from
// sRGB Metal textures are decoded by hardware, but vertex colors are plain attributes.
float3 srgb_to_linear(float3 color) {
    float3 low = color / 12.92;
    float3 high = pow((color + 0.055) / 1.055, float3(2.4));
    return select(high, low, color <= float3(0.04045));
}

float3 aces_fitted_approximation(float3 color) {
    // Narkowicz 2015 ACES approximation for viewport display, not a full ACES pipeline.
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return saturate((color * (a * color + b)) / (color * (c * color + d) + e));
}

float3 apply_view_transform(float3 linearColor, constant FrameUniforms& frame) {
    uint toneMappingMode = (uint)round(frame.rendererOptions.z);
    float exposureMultiplier = exp2(clamp(frame.rendererOptions.y, -10.0, 10.0));
    float3 exposedColor = max(linearColor, float3(0.0)) * exposureMultiplier;

    if (toneMappingMode == toneMappingReinhard) {
        return exposedColor / (exposedColor + float3(1.0));
    }

    if (toneMappingMode == toneMappingACESApproximation) {
        return aces_fitted_approximation(exposedColor);
    }

    return exposedColor;
}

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

static float volumetric_density_at(float3 worldPos, constant FrameUniforms& frame) {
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
                                        uint lightIndex,
                                        constant FrameUniforms& frame,
                                        constant SceneLight* lights,
                                        depth2d_array<float> shadowTexture,
                                        texturecube_array<float> pointShadowTexture,
                                        depth2d_array<float> spotShadowTexture,
                                        sampler textureSampler,
                                        sampler shadowSampler) {
    SceneLight light = lights[lightIndex];
    if (light.volumetricData.x <= 0.5 || light.colorAndIntensity.w <= 0.0) {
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
        float range = max(light.directionAndRange.w, 0.0001);
        float normalizedDistance = saturate(distanceToLight / range);
        attenuation = (1.0 - normalizedDistance) * (1.0 - normalizedDistance);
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
                                                   lightDirection);
        }
    } else if (isSpot) {
        if (light.shadowData.y >= 0.0) {
            visibility = sample_spot_shadow(samplePosition,
                                            lightDirection,
                                            lightDirection,
                                            spotShadowTexture,
                                            shadowSampler,
                                            frame,
                                            uint(light.shadowData.y));
        }
    } else if (light.shadowData.x >= 0.0) {
        visibility = sample_point_shadow(samplePosition,
                                         light.positionAndType.xyz,
                                         light.directionAndRange.w,
                                         uint(light.shadowData.x),
                                         frame.shadowParameters.y,
                                         pointShadowTexture,
                                         textureSampler);
    }

    float phase = volumetric_hg_phase(dot(lightDirection, -viewRayDirection), frame.volumetricParams.w);
    return max(light.colorAndIntensity.rgb, float3(0.0))
        * max(light.colorAndIntensity.w, 0.0)
        * attenuation
        * visibility
        * phase;
}

static float3 apply_volumetric_medium(float3 linearColor,
                                      float3 worldPos,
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

    float3 cameraPosition = frame.cameraPositionAndTime.xyz;
    float3 ray = worldPos - cameraPosition;
    float surfaceDistance = length(ray);
    if (surfaceDistance <= 0.0001) {
        return linearColor;
    }

    float3 rayDirection = ray / surfaceDistance;
    float marchDistance = min(surfaceDistance, max(frame.volumetricOptions.x, 0.001));
    int sampleCount = clamp((int)round(frame.volumetricOptions.y), 1, 32);
    float stepLength = marchDistance / max((float)sampleCount, 1.0);
    float scattering = max(frame.volumetricParams.y, 0.0);
    float absorption = max(frame.volumetricParams.z, 0.0);
    float extinction = scattering + absorption;
    if (extinction <= 0.0 || stepLength <= 0.0) {
        return linearColor;
    }

    float opticalDepth = 0.0;
    float3 inScatter = float3(0.0);
    float3 ambientScatter = max(frame.volumetricAmbient.rgb, float3(0.0)) * max(frame.volumetricAmbient.w, 0.0);
    uint lightCount = min((uint)frame.ambientColorAndLightCount.w, maxForwardLights);

    for (int i = 0; i < sampleCount; ++i) {
        float travel = (float(i) + 0.5) * stepLength;
        float3 samplePosition = cameraPosition + rayDirection * travel;
        float density = volumetric_density_at(samplePosition, frame);
        if (density <= 0.00001) {
            continue;
        }

        float transmittance = exp(-extinction * opticalDepth);
        float3 source = ambientScatter;
        for (uint lightIndex = 0; lightIndex < lightCount; ++lightIndex) {
            source += volumetric_light_radiance(samplePosition,
                                                rayDirection,
                                                lightIndex,
                                                frame,
                                                lights,
                                                shadowTexture,
                                                pointShadowTexture,
                                                spotShadowTexture,
                                                textureSampler,
                                                shadowSampler);
        }

        inScatter += source * scattering * density * transmittance * stepLength;
        opticalDepth += density * stepLength;
    }

    float surfaceTransmittance = exp(-extinction * opticalDepth);
    return linearColor * surfaceTransmittance + inScatter;
}

float distribution_ggx(float NdotH, float roughness) {
    float alpha = max(roughness, 0.04);
    float alpha2 = alpha * alpha;
    float denom = (NdotH * NdotH) * (alpha2 - 1.0) + 1.0;
    return alpha2 / max(pi * denom * denom, 0.0001);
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

float geometry_schlick_ggx(float NdotV, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    return NdotV / max(NdotV * (1.0 - k) + k, 0.0001);
}

float geometry_smith(float NdotV, float NdotL, float roughness) {
    return geometry_schlick_ggx(NdotV, roughness) * geometry_schlick_ggx(NdotL, roughness);
}

float3 fresnel_schlick(float cosTheta, float3 F0) {
    float clamped = saturate(1.0 - cosTheta);
    return F0 + (1.0 - F0) * pow(clamped, 5.0);
}

// Roughness-aware Fresnel for IBL: rough surfaces keep less grazing reflectance.
float3 fresnel_schlick_roughness(float cosTheta, float3 F0, float roughness) {
    float3 Fr = max(float3(1.0 - roughness), F0);
    return F0 + (Fr - F0) * pow(saturate(1.0 - cosTheta), 5.0);
}

float3 perpendicular_direction(float3 direction) {
    float3 reference = abs(direction.y) < 0.9 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    return normalize(cross(reference, direction));
}

static void rotated_anisotropy_frame(float3 N,
                                     float3 worldPosition,
                                     float2 uv,
                                     float rotation,
                                     thread float3& tangent,
                                     thread float3& bitangent) {
    float3x3 frame = cotangent_frame(N, -worldPosition, uv);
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

// Blends a procedural XZ grid into the material base color before lighting. Because the grid is
// part of the same fragment as the surface, it shares the surface depth value and cannot z-fight
// with the filled ground plane. The tradeoff is intentional: grid lines are lit and shadowed like
// the surface, unlike the unlit transparent viewport overlay grid.
static void apply_procedural_grid(thread float4& baseColor,
                                  float3 worldPosition,
                                  float3 cameraPosition,
                                  constant MaterialUniforms& material) {
    if (material.procedural.x <= 0.5) {
        return;
    }

    float spacing = max(material.procedural.y, 1e-4);
    float majorEvery = max(material.procedural.z, 1.0);
    float2 world = worldPosition.xz;

    float minor = grid_line_alpha(world / spacing, material.gridLineOptions.x) * material.gridMinorColorAlpha.a;
    float major = grid_line_alpha(world / (spacing * majorEvery), material.gridLineOptions.y) * material.gridMajorColorAlpha.a;
    float xAxis = grid_line_alpha(world.y / spacing, material.gridLineOptions.z) * material.gridXAxisColorAlpha.a;
    float zAxis = grid_line_alpha(world.x / spacing, material.gridLineOptions.z) * material.gridZAxisColorAlpha.a;

    float4 gridSample = grid_layered_color_alpha(minor,
                                                 major,
                                                 xAxis,
                                                 zAxis,
                                                 material.gridMinorColorAlpha,
                                                 material.gridMajorColorAlpha,
                                                 material.gridXAxisColorAlpha,
                                                 material.gridZAxisColorAlpha);

    if (material.gridFade.y > material.gridFade.x) {
        float cameraDistance = length(worldPosition - cameraPosition);
        gridSample.a *= 1.0 - smoothstep(material.gridFade.x, material.gridFade.y, cameraDistance);
    }

    float alpha = saturate(gridSample.a);
    baseColor.rgb = mix(baseColor.rgb, gridSample.rgb, alpha);
}

static float2 portal_backdrop_uv(float3 direction) {
    float3 safeDirection = normalize(direction);
    float u = atan2(safeDirection.z, safeDirection.x) / (2.0 * pi) + 0.5;
    float v = asin(clamp(safeDirection.y, -1.0, 1.0)) / pi + 0.5;
    return float2(u, v);
}

static float4 sample_portal_backdrop_layer(texture2d<float> layerTexture,
                                           sampler textureSampler,
                                           float2 baseUV,
                                           float time,
                                           float4 transform,
                                           float4 scrollOpacity) {
    if (scrollOpacity.w <= 0.5 || scrollOpacity.z <= 0.0) {
        return float4(0.0);
    }

    float2 uv = fract(baseUV * transform.zw + transform.xy + scrollOpacity.xy * time);
    float4 sample = layerTexture.sample(textureSampler, uv);
    sample.a *= saturate(scrollOpacity.z);
    return sample;
}

static float4 evaluate_portal_backdrop(float3 worldPosition,
                                       constant FrameUniforms& frame,
                                       constant MaterialUniforms& material,
                                       texture2d<float> layer0Texture,
                                       texture2d<float> layer1Texture,
                                       sampler textureSampler) {
    float3 direction = worldPosition - frame.cameraPositionAndTime.xyz;
    if (dot(direction, direction) < 1e-8) {
        direction = frame.cameraForward.xyz;
    }

    float2 uv = portal_backdrop_uv(direction);
    float time = frame.cameraPositionAndTime.w;
    float4 color = material.color;

    float4 layer0 = sample_portal_backdrop_layer(layer0Texture,
                                                 textureSampler,
                                                 uv,
                                                 time,
                                                 material.backdropLayer0Transform,
                                                 material.backdropLayer0ScrollOpacity);
    color.rgb = mix(color.rgb, layer0.rgb, layer0.a);

    float4 layer1 = sample_portal_backdrop_layer(layer1Texture,
                                                 textureSampler,
                                                 uv,
                                                 time,
                                                 material.backdropLayer1Transform,
                                                 material.backdropLayer1ScrollOpacity);
    color.rgb = mix(color.rgb, layer1.rgb, layer1.a);
    color.a = 1.0;
    return color;
}

static float sample_height_map(texture2d<float> displacementTexture,
                               sampler textureSampler,
                               float2 uv) {
    return saturate(displacementTexture.sample(textureSampler, uv).r);
}

// Shader-only height relief. This intentionally does not move geometry: silhouettes, shadow
// casters, picking, and ray-tracing acceleration structures still use the source mesh.
static float2 apply_parallax_height(float2 uv,
                                    float3 surfaceNormal,
                                    float3 worldPosition,
                                    float3 cameraPosition,
                                    texture2d<float> displacementTexture,
                                    sampler textureSampler,
                                    float displacementScale) {
    float3x3 TBN = cotangent_frame(surfaceNormal, -worldPosition, uv);
    float3 viewDirection = normalize(cameraPosition - worldPosition);
    float3 tangentView = normalize(transpose(TBN) * viewDirection);
    float viewDepth = max(abs(tangentView.z), 0.2);
    float signedHeight = sample_height_map(displacementTexture, textureSampler, uv) - 0.5;
    return uv - (tangentView.xy / viewDepth) * signedHeight * displacementScale;
}

// Cheap bump fallback for height-only materials. If a normal map exists, it remains authoritative
// because combining authored normal and derived height normals correctly needs a stronger material
// pipeline than this realtime preview path currently owns.
static float3 height_bump_normal(float3 surfaceNormal,
                                 float3 worldPosition,
                                 float2 uv,
                                 texture2d<float> displacementTexture,
                                 sampler textureSampler,
                                 float displacementScale) {
    float width = max(float(displacementTexture.get_width()), 1.0);
    float height = max(float(displacementTexture.get_height()), 1.0);
    float2 texel = 1.0 / float2(width, height);
    float hL = sample_height_map(displacementTexture, textureSampler, uv - float2(texel.x, 0.0));
    float hR = sample_height_map(displacementTexture, textureSampler, uv + float2(texel.x, 0.0));
    float hD = sample_height_map(displacementTexture, textureSampler, uv - float2(0.0, texel.y));
    float hU = sample_height_map(displacementTexture, textureSampler, uv + float2(0.0, texel.y));
    float bumpStrength = min(displacementScale * 25.0, 2.5);
    float3 tangentNormal = normalize(float3((hL - hR) * bumpStrength,
                                            (hD - hU) * bumpStrength,
                                            1.0));
    float3x3 TBN = cotangent_frame(surfaceNormal, -worldPosition, uv);
    return normalize(TBN * tangentNormal);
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
                                           float transmission,
                                           float roughness,
                                           float thickness,
                                           constant FrameUniforms& frame) {
    constexpr sampler refractionSampler(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 sceneSize = float2(sceneColor.get_width(), sceneColor.get_height());
    if (sceneSize.x <= 1.0 || sceneSize.y <= 1.0 || transmission <= 0.0) {
        return float3(0.0);
    }

    float fallbackThickness = mix(0.025, 0.18, saturate(transmission));
    float opticalThickness = thickness > 0.0 ? thickness : fallbackThickness;
    float distortionScale = saturate(transmission)
        * (1.0 - saturate(roughness) * 0.75)
        * clamp(opticalThickness, 0.01, 0.55);

    float4 currentClip = frame.viewProj * float4(worldPosition, 1.0);
    float4 offsetClip = frame.viewProj * float4(worldPosition + normal * distortionScale, 1.0);
    float2 screenOffset = float2(0.0);
    if (abs(currentClip.w) > 0.0001 && abs(offsetClip.w) > 0.0001) {
        float2 currentNDC = currentClip.xy / currentClip.w;
        float2 offsetNDC = offsetClip.xy / offsetClip.w;
        float2 ndcOffset = clamp(offsetNDC - currentNDC, float2(-0.08), float2(0.08));
        screenOffset = float2(ndcOffset.x * 0.5, -ndcOffset.y * 0.5);
    }

    float2 screenUV = fragmentPosition.xy / sceneSize;
    return sceneColor.sample(refractionSampler, screenUV + screenOffset).rgb;
}

// MARK: - Fragment Shader

// Main shaded material evaluator. Texture channel precedence matches the asset/material
// contract: separate AO/roughness/metallic maps override the matching packed ORM channel when
// present.
// Aerial perspective: single-scattering in-scatter + view extinction along the camera->fragment ray
// where it crosses the planetary atmosphere shell (parallels the sky march in Sky.metal, bounded to
// the fragment). Returns in-scattered radiance; writes camera->fragment transmittance to
// `outTransmittance` (multiply the surface radiance by it). Default-off via atmosphereEnabledRadii.x.
static float3 atmosphere_aerial_perspective(float3 camPos, float3 worldPos,
                                            constant FrameUniforms& frame,
                                            float3 sunDir, float3 sunRadiance,
                                            texture2d<float> transmittanceLUT,
                                            thread float3& outTransmittance) {
    outTransmittance = float3(1.0);
    if (frame.atmosphereEnabledRadii.x < 0.5) { return float3(0.0); }
    constexpr sampler lutSampler(coord::normalized, address::clamp_to_edge, filter::linear);
    const int kSteps = 16;

    float bottom = frame.atmosphereEnabledRadii.y;
    float top = frame.atmosphereEnabledRadii.z;
    float intensity = frame.atmosphereEnabledRadii.w;
    float3 betaR = frame.atmosphereRayleigh.rgb;
    float Hr = frame.atmosphereRayleigh.w;
    float betaMScat = frame.atmosphereMie.x;
    float Hm = frame.atmosphereMie.y;
    float g = frame.atmosphereMie.z;
    float betaMExt = frame.atmosphereMie.w;

    float3 origin = camPos - frame.atmospherePlanetCenter.xyz;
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
    float phaseR = (3.0 / (16.0 * pi)) * (1.0 + mu * mu);
    float denom = pow(max(1.0 + g * g - 2.0 * g * mu, 1e-4), 1.5);
    float phaseM = (3.0 / (8.0 * pi)) * ((1.0 - g * g) * (1.0 + mu * mu)) / ((2.0 + g * g) * denom);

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
static inline float directional_light_incidence(float NdotL) {
    return smoothstep(-0.1, 0.1, NdotL);
}

static float4 shade_forward_main(VSOut in,
                                 bool frontFacing,
                                 texture2d<float> diffuseTexture,
                                 texture2d<float> specularTexture,
                                 texture2d<float> normalTexture,
                                 depth2d_array<float> shadowTexture,
                                 texture2d<float> roughnessTexture,
                                 texture2d<float> metallicTexture,
                                 texture2d<float> ambientOcclusionTexture,
                                 texture2d<float> occlusionRoughnessMetallicTexture,
                                 texturecube<float> irradianceTexture,
                                 texturecube<float> prefilteredTexture,
                                 texture2d<float> brdfLUT,
                                 texturecube_array<float> pointShadowTexture,
                                 depth2d_array<float> spotShadowTexture,
                                 texture2d<float> displacementTexture,
                                 texture2d<float> backdropLayer0Texture,
                                 texture2d<float> backdropLayer1Texture,
                                 texture2d<float> refractiveSceneTexture,
                                 texture2d<float> emissionTexture,
                                 texture2d<float> lightmapTexture,
                                 texture2d<float> atmosphereTransmittanceLUT,
                                 sampler textureSampler,
                                 sampler shadowSampler,
                                 constant MaterialUniforms& material,
                                 constant FrameUniforms& frame,
                                 constant SceneLight* lights,
                                 constant uint4* lightTileHeaders,
                                 constant uint* lightTileIndices) {
    
    bool hasDiffuse  = material.flags.x > 0.5;
    bool hasSpecular = material.flags.y > 0.5;
    bool hasNormal   = material.flags.z > 0.5;
    bool lightingEnabled = material.flags.w > 0.5;
    
    bool isEmissive = material.extra.x > 0.5;
    bool usesVertexColor = material.extra.y > 0.5;
    bool hasRoughness = material.extra.z > 0.5;
    bool hasMetallic = material.extra.w > 0.5;
    bool hasAmbientOcclusion = material.textureOptions.x > 0.5;
    bool hasOcclusionRoughnessMetallic = material.textureOptions.y > 0.5;
    bool hasDisplacement = material.textureOptions.z > 0.5;
    bool hasEmissionTexture = material.emissionTextureOptions.x > 0.5;
    float transmission = saturate(material.textureOptions.w);
    bool isPortalBackdrop = material.backdropOptions.x > 0.5;
    float roughness = clamp(material.surface.x, 0.04, 1.0);
    float metallic = saturate(material.surface.y);
    float specularStrength = max(material.surface.z, 0.0);
    float3 explicitEmission = max(material.emission.rgb, float3(0.0)) * max(material.emission.w, 0.0);
    float clearcoatAmount = saturate(material.clearcoat.x);
    float clearcoatRoughness = clamp(material.clearcoat.y, 0.04, 1.0);
    float sheenAmount = saturate(material.sheen.w);
    float3 sheenTint = max(material.sheen.rgb, float3(0.0));
    float anisotropyAmount = saturate(material.anisotropy.x);
    float anisotropyRotation = material.anisotropy.y;
    float sheenRoughness = clamp(material.anisotropy.z, 0.04, 1.0);
    float ior = max(material.transmissionOptions.x, 1.0);
    float thickness = max(material.transmissionOptions.y, 0.0);
    float attenuationDistance = max(material.transmissionOptions.z, 0.0);
    float3 attenuationColor = max(material.attenuation.rgb, float3(0.0));
    float3 transmissionTint = float3(1.0);
    float3 subsurfaceColor = max(material.subsurface.rgb, float3(0.0));
    float subsurfaceAmount = saturate(material.subsurface.w) * (1.0 - metallic);
    uint debugViewMode = (uint)round(frame.rendererOptions.x);
    float2 materialUV = in.uv * material.uvTransform.zw + material.uvTransform.xy;
    float3 N = normalize(in.normal);
    if (!frontFacing) {
        N = -N;
    }
    float roughnessTextureFactor = max(material.textureFactors.x, 0.0);
    float metallicTextureFactor = max(material.textureFactors.y, 0.0);
    float ambientOcclusionStrength = saturate(material.textureFactors.z);
    float displacementScale = clamp(material.textureFactors.w, 0.0, 0.25);

    if (hasDisplacement && displacementScale > 0.0) {
        materialUV = apply_parallax_height(materialUV,
                                           N,
                                           in.worldPos,
                                           frame.cameraPositionAndTime.xyz,
                                           displacementTexture,
                                           textureSampler,
                                           displacementScale);
    }
    
    float4 baseColor = material.color;
    if (usesVertexColor) {
        baseColor *= float4(srgb_to_linear(in.color), 1.0);
    }

    // Lightmap: precomputed irradiance modulating the surface albedo, sampled by the secondary UV.
    // With lighting disabled (e.g. baked-lit Quake BSP) this yields albedo x lightmap directly.
    bool hasLightmap = material.emissionTextureOptions.y > 0.5;
    if (hasLightmap) {
        baseColor.rgb *= lightmapTexture.sample(textureSampler, in.uv1).rgb;
    }

    if (isPortalBackdrop) {
        float4 backdropColor = evaluate_portal_backdrop(in.worldPos,
                                                        frame,
                                                        material,
                                                        backdropLayer0Texture,
                                                        backdropLayer1Texture,
                                                        textureSampler);
        if (debugViewMode == debugViewLightingOnly) {
            return float4(0.0, 0.0, 0.0, backdropColor.a);
        }
        if (debugViewMode == debugViewUV) {
            float3 direction = in.worldPos - frame.cameraPositionAndTime.xyz;
            if (dot(direction, direction) < 1e-8) {
                direction = frame.cameraForward.xyz;
            }
            return float4(fract(portal_backdrop_uv(direction)), 0.0, backdropColor.a);
        }
        return float4(apply_view_transform(backdropColor.rgb, frame), backdropColor.a);
    }
    
    // Diffuse Map
    if (hasDiffuse) {
        float4 textureColor = diffuseTexture.sample(textureSampler, materialUV);
        baseColor *= textureColor;
    }

    apply_procedural_grid(baseColor, in.worldPos, frame.cameraPositionAndTime.xyz, material);

    float ambientOcclusion = 1.0;
    if (hasOcclusionRoughnessMetallic) {
        float3 orm = saturate(occlusionRoughnessMetallicTexture.sample(textureSampler, materialUV).rgb);
        ambientOcclusion = mix(1.0, orm.r, ambientOcclusionStrength);
        roughness = clamp(orm.g * roughnessTextureFactor, 0.04, 1.0);
        metallic = saturate(orm.b * metallicTextureFactor);
    }

    if (hasRoughness) {
        roughness = clamp(roughnessTexture.sample(textureSampler, materialUV).r * roughnessTextureFactor, 0.04, 1.0);
    }

    if (hasMetallic) {
        metallic = saturate(metallicTexture.sample(textureSampler, materialUV).r * metallicTextureFactor);
    }

    if (hasAmbientOcclusion) {
        float sampledAmbientOcclusion = saturate(ambientOcclusionTexture.sample(textureSampler, materialUV).r);
        ambientOcclusion = mix(1.0, sampledAmbientOcclusion, ambientOcclusionStrength);
    }

    if (hasEmissionTexture) {
        explicitEmission *= max(emissionTexture.sample(textureSampler, materialUV).rgb, float3(0.0));
    }

    // Normal Mapping
    if (hasNormal) {
        float3 mapNormal = normalTexture.sample(textureSampler, materialUV).rgb;
        mapNormal = mapNormal * 2.0 - 1.0; // Unpack [0,1] to [-1,1]

        // Calculate TBN matrix on the fly
        float3x3 TBN = cotangent_frame(N, -in.worldPos, materialUV);
        N = normalize(TBN * mapNormal);
    } else if (hasDisplacement && displacementScale > 0.0) {
        N = height_bump_normal(N, in.worldPos, materialUV, displacementTexture, textureSampler, displacementScale);
    }

    float3 cameraPosition = frame.cameraPositionAndTime.xyz;
    float3 viewDir = normalize(cameraPosition - in.worldPos);
    float NdotV = max(dot(N, viewDir), 0.0001);
    float specularRoughness = roughness;
    float clearcoatSpecularRoughness = clearcoatRoughness;
    if (hasNormal || (hasDisplacement && displacementScale > 0.0)) {
        specularRoughness = specular_antialias_roughness(roughness, N, frame);
        clearcoatSpecularRoughness = specular_antialias_roughness(clearcoatRoughness, N, frame);
    }

    if (transmission > 0.0) {
        float eta = (ior - 1.0) / max(ior + 1.0, 0.0001);
        float fresnel = fresnel_schlick(NdotV, float3(eta * eta)).x;
        baseColor.a = saturate(baseColor.a * (1.0 - transmission * (1.0 - fresnel)));

        if (thickness > 0.0 && attenuationDistance > 0.0 && attenuationDistance < 1.0e20) {
            float opticalDepth = (thickness / max(NdotV, 0.2)) / attenuationDistance;
            float3 transmittance = pow(max(attenuationColor, float3(0.0001)), float3(opticalDepth));
            transmissionTint = transmittance;
            baseColor.rgb = mix(baseColor.rgb, baseColor.rgb * transmittance, transmission);
        }
    }

    if (debugViewMode == debugViewAlbedo) {
        return float4(max(baseColor.rgb, float3(0.0)), baseColor.a);
    }

    if (debugViewMode == debugViewNormals) {
        return float4(N * 0.5 + 0.5, baseColor.a);
    }

    if (debugViewMode == debugViewUV) {
        return float4(fract(materialUV), 0.0, 1.0);
    }

    if (debugViewMode == debugViewAmbientOcclusion) {
        return float4(float3(ambientOcclusion), baseColor.a);
    }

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
            in.worldPos,
            shadowTexture,
            shadowSampler,
            frame,
            N,
            shadowLightDir
        );
        return float4(float3(shadowVisibility), baseColor.a);
    }

    float specularIntensity = specularStrength;
    if (hasSpecular) {
        specularIntensity *= specularTexture.sample(textureSampler, materialUV).r;
    }
    float3 dielectricF0 = float3(0.08 * specularIntensity);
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
    
    // If emissive or lighting disabled, return base color
    if (isEmissive || !lightingEnabled) {
        if (debugViewMode == debugViewLightingOnly) {
            return float4(0.0, 0.0, 0.0, baseColor.a);
        }
        float3 emissiveShaded = apply_volumetric_medium(baseColor.rgb + explicitEmission,
                                                        in.worldPos,
                                                        frame,
                                                        lights,
                                                        shadowTexture,
                                                        pointShadowTexture,
                                                        spotShadowTexture,
                                                        textureSampler,
                                                        shadowSampler);
        emissiveShaded = apply_fog(emissiveShaded, in.worldPos, frame);
        return float4(apply_view_transform(emissiveShaded, frame), baseColor.a);
    }
    
    float3 anisotropicTangent = float3(1.0, 0.0, 0.0);
    float3 anisotropicBitangent = float3(0.0, 1.0, 0.0);
    if (anisotropyAmount > 0.0) {
        rotated_anisotropy_frame(
            N,
            in.worldPos,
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
    if (frame.iblParameters.x > 0.5) {
        diffuseIrradiance += max(irradianceTexture.sample(iblSampler, N).rgb, float3(0.0)) * frame.iblParameters.w;
    }

    // Outgoing specular: prefiltered-environment split-sum when specular IBL is active, else
    // the legacy flat scalar approximation. `specularReflectance` drives diffuse energy split.
    float3 indirectSpecular;
    float3 specularReflectance;
    if (frame.iblParameters.y > 0.5) {
        float3 reflection = reflect(-viewDir, N);
        float3 prefiltered = prefilteredTexture.sample(iblSampler, reflection, level(specularRoughness * frame.iblParameters.z)).rgb * frame.iblParameters.w;
        float2 brdf = brdfLUT.sample(iblSampler, float2(NdotV, specularRoughness)).rg;
        indirectSpecular = prefiltered * (fresnelIBL * brdf.x + brdf.y);
        specularReflectance = fresnelIBL;

        if (clearcoatAmount > 0.0) {
            float3 clearcoatFresnel = fresnel_schlick_roughness(NdotV, float3(0.04), clearcoatSpecularRoughness);
            float3 clearcoatPrefiltered = prefilteredTexture.sample(
                iblSampler,
                reflection,
                level(clearcoatSpecularRoughness * frame.iblParameters.z)
            ).rgb * frame.iblParameters.w;
            float2 clearcoatBRDF = brdfLUT.sample(iblSampler, float2(NdotV, clearcoatSpecularRoughness)).rg;
            indirectSpecular += clearcoatPrefiltered
                * (clearcoatFresnel * clearcoatBRDF.x + clearcoatBRDF.y)
                * clearcoatAmount;
            specularReflectance = min(specularReflectance + clearcoatFresnel * clearcoatAmount, float3(1.0));
        }
    } else {
        indirectSpecular = F0 * max(frame.environmentSpecularLighting.rgb, float3(0.0)) * (1.0 - specularRoughness * 0.75);
        if (clearcoatAmount > 0.0) {
            float3 clearcoatFresnel = fresnel_schlick_roughness(NdotV, float3(0.04), clearcoatSpecularRoughness);
            indirectSpecular += clearcoatFresnel
                * max(frame.environmentSpecularLighting.rgb, float3(0.0))
                * (1.0 - clearcoatSpecularRoughness * 0.75)
                * clearcoatAmount;
        }
        specularReflectance = float3(0.0); // legacy path preserves the previous diffuse look
    }

    // Diffuse outgoing radiance: energy-conserving (1 - specular) * non-metal albedo * irradiance.
    float3 iblDiffuseFactor = (1.0 - specularReflectance) * (1.0 - metallic);
    float3 indirectDiffuse = iblDiffuseFactor * baseColor.rgb * diffuseIrradiance * ambientOcclusion;
    indirectSpecular *= ambientOcclusion;

    float3 litColor = indirectDiffuse + indirectSpecular;
    float3 lightingOnlyColor = diffuseIrradiance * ambientOcclusion + indirectSpecular;

    if (subsurfaceAmount > 0.0) {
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

    bool hasTileGrid = frame.forwardTileOptions.x > 0.5
        && frame.forwardTileOptions.y > 0.5
        && frame.forwardTileOptions.z > 0.5;
    uint tileLightBase = 0;
    uint tileLightCount = submittedLightCount;
    if (hasTileGrid) {
        uint tileSize = max((uint)round(frame.forwardTileOptions.x), 1u);
        uint tileColumns = max((uint)round(frame.forwardTileOptions.y), 1u);
        uint tileRows = max((uint)round(frame.forwardTileOptions.z), 1u);
        uint tileX = min((uint)(in.position.x / float(tileSize)), tileColumns - 1u);
        uint tileY = min((uint)(in.position.y / float(tileSize)), tileRows - 1u);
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
        float lightType = light.positionAndType.w; // 0 point, 1 directional, 2 spot
        bool isDirectional = lightType > 0.5 && lightType < 1.5;
        bool isSpot = lightType > 1.5;

        float3 lightDir;
        float attenuation = 1.0;
        if (isDirectional) {
            lightDir = normalize(-light.directionAndRange.xyz);
        } else {
            float3 toLight = light.positionAndType.xyz - in.worldPos;
            float distanceToLight = length(toLight);
            lightDir = distanceToLight > 0.0001 ? toLight / distanceToLight : float3(0, 1, 0);
            float range = max(light.directionAndRange.w, 0.0001);
            float normalizedDistance = saturate(distanceToLight / range);
            attenuation = (1.0 - normalizedDistance) * (1.0 - normalizedDistance);
            if (isSpot) {
                // Cone falloff: full intensity inside the inner half-angle, smoothly to zero at the
                // outer. `spotAxis` is the direction the light travels; -lightDir points light→fragment.
                float3 spotAxis = normalize(light.directionAndRange.xyz);
                float cosAngle = dot(spotAxis, -lightDir);
                attenuation *= smoothstep(light.shadowData.w, light.shadowData.z, cosAngle);
            }
        }

        float NdotL = max(dot(N, lightDir), 0.0);
        float3 radiance = light.colorAndIntensity.rgb * light.colorAndIntensity.w * attenuation;
        float shadowVisibility = 1.0;
        if (isDirectional) {
            if (lightIndex == shadowedLightIndex) {
                shadowVisibility = sample_directional_shadow(in.worldPos, shadowTexture, shadowSampler, frame, N, lightDir);
            }
        } else if (isSpot) {
            if (light.shadowData.y >= 0.0) {
                shadowVisibility = sample_spot_shadow(in.worldPos, N, lightDir, spotShadowTexture,
                                                      shadowSampler, frame, uint(light.shadowData.y));
            }
        } else if (light.shadowData.x >= 0.0) {
            shadowVisibility = sample_point_shadow(in.worldPos, light.positionAndType.xyz,
                                                   light.directionAndRange.w, uint(light.shadowData.x),
                                                   frame.shadowParameters.y,
                                                   pointShadowTexture, textureSampler);
        }
        radiance *= shadowVisibility;

        if (subsurfaceAmount > 0.0) {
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
            float3 kD = (1.0 - F) * (1.0 - metallic);
            float3 diffuseBRDF = kD * baseColor.rgb / pi;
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

            litColor += contribution;
            lightingOnlyColor += contribution;
        }
    }
    if (debugViewMode == debugViewLightingOnly) {
        return float4(max(lightingOnlyColor, float3(0.0)), baseColor.a);
    }
    // Fog the surface's own lit radiance in linear HDR before tone mapping; the refracted scene
    // behind glass is sampled from an already-fogged scene texture, so it needs no extra fog here.
    float3 shaded = apply_volumetric_medium(litColor + explicitEmission,
                                            in.worldPos,
                                            frame,
                                            lights,
                                            shadowTexture,
                                            pointShadowTexture,
                                            spotShadowTexture,
                                            textureSampler,
                                            shadowSampler);
    shaded = apply_fog(shaded, in.worldPos, frame);
    if (frame.atmosphereEnabledRadii.x > 0.5) {
        float3 apSunDir;
        float3 apSunRadiance;
        primary_directional_light(lights, submittedLightCount, apSunDir, apSunRadiance);
        float3 apTransmittance;
        float3 apInscatter = atmosphere_aerial_perspective(
            frame.cameraPositionAndTime.xyz, in.worldPos, frame,
            apSunDir, apSunRadiance, atmosphereTransmittanceLUT, apTransmittance);
        shaded = shaded * apTransmittance + apInscatter;
    }
    float3 outputColor = apply_view_transform(shaded, frame);
    if (transmission > 0.0
        && refractiveSceneTexture.get_width() > 1
        && refractiveSceneTexture.get_height() > 1) {
        float eta = (ior - 1.0) / max(ior + 1.0, 0.0001);
        float fresnel = fresnel_schlick(NdotV, float3(eta * eta)).x;
        float refractionWeight = saturate(transmission * (1.0 - fresnel) * (1.0 - metallic) * (1.0 - roughness * 0.5));
        float3 refractedColor = sample_refracted_scene_color(
            refractiveSceneTexture,
            in.position,
            in.worldPos,
            N,
            transmission,
            roughness,
            thickness,
            frame
        ) * transmissionTint;
        outputColor = mix(outputColor, refractedColor, refractionWeight);
        baseColor.a = max(baseColor.a, refractionWeight);
    }
    return float4(outputColor, baseColor.a);
}

struct OITFragmentOut {
    float4 accumulation [[color(0)]];
    float revealage [[color(1)]];
};

static OITFragmentOut encode_weighted_oit(float4 color, float depth) {
    float alpha = saturate(color.a);
    float depthWeight = max(0.01, pow(1.0 - saturate(depth), 3.0));
    float weight = clamp(max(alpha, 0.01) * depthWeight * 16.0, 0.01, 16.0);

    OITFragmentOut out;
    out.accumulation = float4(max(color.rgb, float3(0.0)) * alpha, alpha) * weight;
    out.revealage = alpha;
    return out;
}

fragment float4 f_main(VSOut in [[stage_in]],
                       bool frontFacing [[front_facing]],
                       texture2d<float> diffuseTexture [[texture(0)]],
                       texture2d<float> specularTexture [[texture(1)]],
                       texture2d<float> normalTexture [[texture(2)]],
                       depth2d_array<float> shadowTexture [[texture(3)]],
                       texture2d<float> roughnessTexture [[texture(4)]],
                       texture2d<float> metallicTexture [[texture(5)]],
                       texture2d<float> ambientOcclusionTexture [[texture(6)]],
                       texture2d<float> occlusionRoughnessMetallicTexture [[texture(7)]],
                       texturecube<float> irradianceTexture [[texture(8)]],
                       texturecube<float> prefilteredTexture [[texture(9)]],
                       texture2d<float> brdfLUT [[texture(10)]],
                       texturecube_array<float> pointShadowTexture [[texture(11)]],
                       depth2d_array<float> spotShadowTexture [[texture(12)]],
                       texture2d<float> displacementTexture [[texture(13)]],
                       texture2d<float> backdropLayer0Texture [[texture(14)]],
                       texture2d<float> backdropLayer1Texture [[texture(15)]],
                       texture2d<float> refractiveSceneTexture [[texture(16)]],
                       texture2d<float> emissionTexture [[texture(17)]],
                       texture2d<float> lightmapTexture [[texture(18)]],
                       texture2d<float> atmosphereTransmittanceLUT [[texture(22)]],
                       sampler textureSampler [[sampler(0)]],
                       sampler shadowSampler [[sampler(1)]],
                       constant MaterialUniforms& material [[buffer(0)]],
                       constant FrameUniforms& frame [[buffer(1)]],
                       constant SceneLight* lights [[buffer(2)]],
                       constant uint4* lightTileHeaders [[buffer(3)]],
                       constant uint* lightTileIndices [[buffer(4)]]) {
    return shade_forward_main(
        in,
        frontFacing,
        diffuseTexture,
        specularTexture,
        normalTexture,
        shadowTexture,
        roughnessTexture,
        metallicTexture,
        ambientOcclusionTexture,
        occlusionRoughnessMetallicTexture,
        irradianceTexture,
        prefilteredTexture,
        brdfLUT,
        pointShadowTexture,
        spotShadowTexture,
        displacementTexture,
        backdropLayer0Texture,
        backdropLayer1Texture,
        refractiveSceneTexture,
        emissionTexture,
        lightmapTexture,
        atmosphereTransmittanceLUT,
        textureSampler,
        shadowSampler,
        material,
        frame,
        lights,
        lightTileHeaders,
        lightTileIndices
    );
}

fragment OITFragmentOut f_main_oit(VSOut in [[stage_in]],
                                   bool frontFacing [[front_facing]],
                                   texture2d<float> diffuseTexture [[texture(0)]],
                                   texture2d<float> specularTexture [[texture(1)]],
                                   texture2d<float> normalTexture [[texture(2)]],
                                   depth2d_array<float> shadowTexture [[texture(3)]],
                                   texture2d<float> roughnessTexture [[texture(4)]],
                                   texture2d<float> metallicTexture [[texture(5)]],
                                   texture2d<float> ambientOcclusionTexture [[texture(6)]],
                                   texture2d<float> occlusionRoughnessMetallicTexture [[texture(7)]],
                                   texturecube<float> irradianceTexture [[texture(8)]],
                                   texturecube<float> prefilteredTexture [[texture(9)]],
                                   texture2d<float> brdfLUT [[texture(10)]],
                                   texturecube_array<float> pointShadowTexture [[texture(11)]],
                                   depth2d_array<float> spotShadowTexture [[texture(12)]],
                                   texture2d<float> displacementTexture [[texture(13)]],
                                   texture2d<float> backdropLayer0Texture [[texture(14)]],
                                   texture2d<float> backdropLayer1Texture [[texture(15)]],
                                   texture2d<float> refractiveSceneTexture [[texture(16)]],
                                   texture2d<float> emissionTexture [[texture(17)]],
                                   texture2d<float> lightmapTexture [[texture(18)]],
                       texture2d<float> atmosphereTransmittanceLUT [[texture(22)]],
                                   sampler textureSampler [[sampler(0)]],
                                   sampler shadowSampler [[sampler(1)]],
                                   constant MaterialUniforms& material [[buffer(0)]],
                                   constant FrameUniforms& frame [[buffer(1)]],
                                   constant SceneLight* lights [[buffer(2)]],
                                   constant uint4* lightTileHeaders [[buffer(3)]],
                                   constant uint* lightTileIndices [[buffer(4)]]) {
    float4 shaded = shade_forward_main(
        in,
        frontFacing,
        diffuseTexture,
        specularTexture,
        normalTexture,
        shadowTexture,
        roughnessTexture,
        metallicTexture,
        ambientOcclusionTexture,
        occlusionRoughnessMetallicTexture,
        irradianceTexture,
        prefilteredTexture,
        brdfLUT,
        pointShadowTexture,
        spotShadowTexture,
        displacementTexture,
        backdropLayer0Texture,
        backdropLayer1Texture,
        refractiveSceneTexture,
        emissionTexture,
        lightmapTexture,
        atmosphereTransmittanceLUT,
        textureSampler,
        shadowSampler,
        material,
        frame,
        lights,
        lightTileHeaders,
        lightTileIndices
    );
    return encode_weighted_oit(shaded, in.position.z);
}

// Test/diagnostic shader-material entry point used by Atomic unit tests and by hosts that want a
// minimal ABI reference. Real host shaders should live in the host's metallib and be registered with
// MetalRenderer; this function proves the engine-side custom-pipeline path without adding a product
// material preset.
fragment float4 f_atomic_test_shader_material(VSOut in [[stage_in]],
                                              constant ShaderMaterialParameters& params [[buffer(5)]],
                                              texture2d<float> texture0 [[texture(18)]],
                                              sampler textureSampler [[sampler(0)]])
{
    (void)in;
    (void)texture0;
    (void)textureSampler;
    float4 color = params.vector0;
    color.a = color.a > 0.0 ? color.a : 1.0;
    return color;
}

// GPU forward light culling. One thread per screen tile builds that tile's light index list from
// per-light tile AABBs precomputed on the CPU (cheap, O(lights), identical projection math). This
// replaces the CPU tile×light binning double-loop (countForwardLight/writeForwardLight), which
// profiling showed dominates raster CPU time on many-light scenes.
//
// Output is fixed-stride (tile * maxLightsPerTile), so the forward fragment shader reads
// lightTileHeaders[tile] = (indexBase, count, 0, 0) and lightTileIndices[indexBase + slot] exactly as
// it does for the CPU path — no fragment-shader change. Each tile owns disjoint output slots, so there
// are no atomics and no races.
kernel void forwardLightCulling(
    constant uint4* lightTileBounds [[buffer(0)]],   // per light: (minTileX, minTileY, maxTileX, maxTileY); x = 0xFFFFFFFF means skip
    constant uint4& params          [[buffer(1)]],   // (tileColumns, tileRows, lightCount, maxLightsPerTile)
    device uint4* lightTileHeaders  [[buffer(2)]],   // per tile: (indexBase, count, 0, 0)
    device uint* lightTileIndices   [[buffer(3)]],   // fixed stride: tile * maxLightsPerTile + slot
    uint tileIndex                  [[thread_position_in_grid]]
) {
    uint columns = params.x;
    uint lightCount = params.z;
    uint maxPerTile = params.w;
    uint tileCount = columns * params.y;
    if (tileIndex >= tileCount) {
        return;
    }

    uint tileX = tileIndex % columns;
    uint tileY = tileIndex / columns;
    uint base = tileIndex * maxPerTile;

    uint count = 0;
    for (uint light = 0; light < lightCount && count < maxPerTile; ++light) {
        uint4 b = lightTileBounds[light];
        if (tileX >= b.x && tileX <= b.z && tileY >= b.y && tileY <= b.w) {
            lightTileIndices[base + count] = light;
            count += 1;
        }
    }

    lightTileHeaders[tileIndex] = uint4(base, count, 0, 0);
}
