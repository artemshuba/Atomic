//
//  Shaders.metal
//  AtomicFoundation
//
//  Created by Artem Shuba on 31/08/2025.
//

#include <metal_stdlib>
using namespace metal;

struct VSIn {
    float3 position [[attribute(0)]];
    float3 color    [[attribute(1)]];
    float3 normal   [[attribute(2)]];
    float2 uv       [[attribute(3)]];
};

struct VSOut {
    float4 position [[position]];
    float3 worldPos;
    float3 color;
    float3 normal;
    float2 uv;
};

struct FrameUniforms {
    float4x4 viewProj;
    float4 cameraPositionAndTime;
    float4 ambientColorAndLightCount;
    float4 rendererOptions; // x=debug view mode, y=exposure stops, z=tone mapping mode, w=shadowed light index
    float4 environmentLighting; // rgb=linear diffuse irradiance approximation, w=intensity
    float4 environmentSpecularLighting; // rgb=linear specular radiance approximation, w=intensity
    float4x4 shadowCascadeViewProj[4]; // one light view-projection per cascade
    float4 shadowCascadeSplits; // far view-depth of each cascade (x..w)
    float4 shadowCascadeTexelSizes; // world size of one shadow texel per cascade (x..w)
    float4 shadowOptions; // x=enabled, y=texel size, z=constant bias, w=slope bias
    float4 shadowParameters; // x=strength, y=softness texels, z=cascade count, w=normal bias texels
    float4 cameraForward; // xyz = camera forward (world), for view-depth cascade selection
    float4 iblParameters; // x=diffuse IBL, y=specular IBL, z=max specular mip, w=intensity
};

struct DrawUniforms {
    float4x4 model;
    float3x3 normalMatrix;
};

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
    return out;
}

vertex float4 v_shadow(VSIn in [[stage_in]],
                       constant float4x4& cascadeViewProjection [[buffer(1)]],
                       constant DrawUniforms& D [[buffer(2)]]) {
    float4 worldPos = D.model * float4(in.position, 1.0);
    return cascadeViewProjection * worldPos;
}

struct ViewportGridVertex {
    float3 position;
    float4 color;
};

struct ViewportGridOut {
    float4 position [[position]];
    float4 color;
};

vertex ViewportGridOut v_viewport_grid(uint vertexID [[vertex_id]],
                                       const device ViewportGridVertex* vertices [[buffer(0)]],
                                       constant FrameUniforms& F [[buffer(1)]]) {
    ViewportGridVertex gridVertex = vertices[vertexID];
    ViewportGridOut out;
    out.position = F.viewProj * float4(gridVertex.position, 1.0);
    out.color = gridVertex.color;
    return out;
}

fragment float4 f_viewport_grid(ViewportGridOut in [[stage_in]]) {
    return in.color;
}

struct ViewportIconVertex {
    float2 position;
    float4 color;
};

struct ViewportIconOut {
    float4 position [[position]];
    float4 color;
};

vertex ViewportIconOut v_viewport_icon(uint vertexID [[vertex_id]],
                                       const device ViewportIconVertex* vertices [[buffer(0)]]) {
    ViewportIconVertex iconVertex = vertices[vertexID];
    ViewportIconOut out;
    out.position = float4(iconVertex.position, 0.0, 1.0);
    out.color = iconVertex.color;
    return out;
}

fragment float4 f_viewport_icon(ViewportIconOut in [[stage_in]]) {
    return in.color;
}

vertex float4 v_selection_outline_mask(VSIn in [[stage_in]],
                                       constant FrameUniforms& F [[buffer(1)]],
                                       constant DrawUniforms& D [[buffer(2)]]) {
    float4 worldPos = D.model * float4(in.position, 1.0);
    return F.viewProj * worldPos;
}

fragment float4 f_selection_outline_mask() {
    return float4(1.0);
}

struct SelectionOutlineOut {
    float4 position [[position]];
    float2 uv;
};

struct SelectionOutlineUniforms {
    float4 color;
    float4 options; // x=texel width, y=texel height, z=thickness pixels
};

vertex SelectionOutlineOut v_selection_outline_fullscreen(uint vertexID [[vertex_id]]) {
    float2 positions[3] = {
        float2(-1.0, -1.0),
        float2( 3.0, -1.0),
        float2(-1.0,  3.0)
    };
    float2 uvs[3] = {
        float2(0.0, 1.0),
        float2(2.0, 1.0),
        float2(0.0, -1.0)
    };

    SelectionOutlineOut out;
    out.position = float4(positions[vertexID], 0.0, 1.0);
    out.uv = uvs[vertexID];
    return out;
}

fragment float4 f_selection_outline_fullscreen(
    SelectionOutlineOut in [[stage_in]],
    texture2d<float> maskTexture [[texture(0)]],
    constant SelectionOutlineUniforms& uniforms [[buffer(0)]]
) {
    constexpr sampler maskSampler(coord::normalized, address::clamp_to_edge, filter::nearest);
    float center = maskTexture.sample(maskSampler, in.uv).r;
    int radius = clamp((int)ceil(uniforms.options.z), 1, 8);

    float neighbor = 0.0;
    for (int y = -8; y <= 8; ++y) {
        for (int x = -8; x <= 8; ++x) {
            if (abs(x) > radius || abs(y) > radius) {
                continue;
            }
            float2 offset = float2((float)x * uniforms.options.x, (float)y * uniforms.options.y);
            neighbor = max(neighbor, maskTexture.sample(maskSampler, in.uv + offset).r);
        }
    }

    float edge = (center < 0.5 && neighbor > 0.5) ? 1.0 : 0.0;
    return float4(uniforms.color.rgb, uniforms.color.a * edge);
}

struct DownsampleUniforms {
    float2 sourceTexelSize; // 1 / source dimensions
    uint factor;            // supersample factor (NxN box)
    uint _pad;
};

// Box-downsamples a supersampled color texture into the target size. Sampling an
// sRGB source decodes to linear, so the average is computed in linear space and
// re-encoded on write to the sRGB target — the gamma-correct way to downsample.
fragment float4 f_downsample(SelectionOutlineOut in [[stage_in]],
                             texture2d<float> source [[texture(0)]],
                             constant DownsampleUniforms& uniforms [[buffer(0)]]) {
    constexpr sampler boxSampler(coord::normalized, address::clamp_to_edge, filter::linear);
    int factor = max((int)uniforms.factor, 1);

    // Centers of the factor×factor source texels covered by this target texel.
    float2 base = in.uv - 0.5 * float(factor) * uniforms.sourceTexelSize + 0.5 * uniforms.sourceTexelSize;
    float3 sum = float3(0.0);
    for (int y = 0; y < factor; ++y) {
        for (int x = 0; x < factor; ++x) {
            float2 coord = base + float2((float)x, (float)y) * uniforms.sourceTexelSize;
            sum += source.sample(boxSampler, coord).rgb;
        }
    }
    return float4(sum / float(factor * factor), 1.0);
}

struct SelectionWireVertex {
    float3 position;
};

struct SelectionWireOut {
    float4 position [[position]];
};

struct SelectionWireUniforms {
    float4 color;
};

vertex SelectionWireOut v_selection_wire(uint vertexID [[vertex_id]],
                                         const device SelectionWireVertex* vertices [[buffer(0)]],
                                         constant FrameUniforms& F [[buffer(1)]],
                                         constant DrawUniforms& D [[buffer(2)]]) {
    SelectionWireVertex wireVertex = vertices[vertexID];
    float4 worldPos = D.model * float4(wireVertex.position, 1.0);
    SelectionWireOut out;
    out.position = F.viewProj * worldPos;
    out.position.z -= out.position.w * 0.00015;
    return out;
}

fragment float4 f_selection_wire(SelectionWireOut in [[stage_in]],
                                 constant SelectionWireUniforms& uniforms [[buffer(0)]]) {
    return uniforms.color;
}

struct MaterialUniforms {
    float4 color;
    float4 flags; // x=hasDiffuse, y=hasSpecular, z=hasNormal, w=lightingEnabled
    float4 extra; // x=isEmissive, y=usesVertexColor, z=hasRoughness, w=hasMetallic
    float4 surface; // x=roughness, y=metallic, z=specularStrength, w=shininess
    float4 textureOptions; // x=hasAmbientOcclusion, y=hasORM, zw=reserved
    float4 uvTransform; // xy=offset, zw=scale
    float4 textureFactors; // x=roughness, y=metallic, z=aoStrength, w=reserved
};

struct SceneLight {
    float4 positionAndType;     // xyz=world position, w=0 point / 1 directional
    float4 directionAndRange;   // xyz=world direction light travels, w=range
    float4 colorAndIntensity;   // rgb=color, w=intensity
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
constant float pi = 3.14159265359;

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

float distribution_ggx(float NdotH, float roughness) {
    float alpha = max(roughness, 0.04);
    float alpha2 = alpha * alpha;
    float denom = (NdotH * NdotH) * (alpha2 - 1.0) + 1.0;
    return alpha2 / max(pi * denom * denom, 0.0001);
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

// 16-sample Poisson disk for soft-shadow PCF: smooth penumbra at a fixed tap count.
constant float2 shadowPoissonDisk[16] = {
    float2(-0.942016, -0.399062), float2( 0.945586, -0.768907),
    float2(-0.094184, -0.929389), float2( 0.344959,  0.293878),
    float2(-0.915886,  0.457714), float2(-0.815442, -0.879125),
    float2(-0.382775,  0.276768), float2( 0.974844,  0.756484),
    float2( 0.443233, -0.975116), float2( 0.537430, -0.473734),
    float2(-0.264969, -0.418930), float2( 0.791975,  0.190902),
    float2(-0.241888,  0.997065), float2(-0.814100,  0.914376),
    float2( 0.199841,  0.786414), float2( 0.143832, -0.141008)
};

// Per-pixel rotation angle (interleaved gradient noise) so the disk dithers instead of bands.
float shadow_rotation_noise(float2 p) {
    return fract(52.9829189 * fract(dot(p, float2(0.06711056, 0.00583715))));
}

// PCF visibility (0 = fully shadowed, 1 = lit) for one cascade. Returns 1.0 outside the cascade.
// Uses the cascade's exact world texel size to (a) offset the lookup along the surface normal
// (resolution-aware normal bias — kills acne without the peter-panning a big depth bias causes) and
// (b) keep the penumbra ~constant in world space across cascades (else texel softness jumps at seams).
float sample_shadow_cascade(int cascade,
                            float3 worldPos,
                            float3 surfaceNormal,
                            depth2d_array<float> shadowTexture,
                            sampler shadowSampler,
                            constant FrameUniforms& frame,
                            float slopeFactor) {
    float worldPerTexel = max(frame.shadowCascadeTexelSizes[cascade], 1e-6);
    float referencePerTexel = max(frame.shadowCascadeTexelSizes[0], 1e-6);

    float3 biasedPos = worldPos + surfaceNormal * (frame.shadowParameters.w * worldPerTexel);
    float4 shadowPosition = frame.shadowCascadeViewProj[cascade] * float4(biasedPos, 1.0);
    float3 projected = shadowPosition.xyz / max(shadowPosition.w, 0.00001);
    if (projected.x < -1.0 || projected.x > 1.0 ||
        projected.y < -1.0 || projected.y > 1.0 ||
        projected.z < 0.0 || projected.z > 1.0) {
        return 1.0;
    }

    float2 uv = projected.xy * 0.5 + 0.5;
    uv.y = 1.0 - uv.y;

    float texelSize = max(frame.shadowOptions.y, 0.000001);
    float depthBias = frame.shadowOptions.z + frame.shadowOptions.w * slopeFactor;
    float compareDepth = projected.z - depthBias;

    // Soft PCF: a Poisson disk whose radius is `softness` texels, rotated per pixel so the penumbra
    // dithers smoothly. Scale by referencePerTexel/worldPerTexel so the soft falloff stays ~constant
    // in world space across cascades; the ~1-texel floor keeps even a hard shadow anti-aliased.
    float softnessTexels = max(frame.shadowParameters.y, 0.0) * (referencePerTexel / worldPerTexel);
    float radius = max(softnessTexels, 1.0) * texelSize;
    float angle = shadow_rotation_noise(uv / texelSize) * 6.2831853;
    float cosA = cos(angle);
    float sinA = sin(angle);
    float2x2 rotation = float2x2(cosA, -sinA, sinA, cosA);

    float visibility = 0.0;
    for (int i = 0; i < 16; ++i) {
        float2 offset = (rotation * shadowPoissonDisk[i]) * radius;
        visibility += shadowTexture.sample_compare(shadowSampler, uv + offset, uint(cascade), compareDepth);
    }
    return visibility / 16.0;
}

float sample_directional_shadow(float3 worldPos,
                                depth2d_array<float> shadowTexture,
                                sampler shadowSampler,
                                constant FrameUniforms& frame,
                                float3 surfaceNormal,
                                float3 lightDir) {
    if (frame.shadowOptions.x <= 0.5) {
        return 1.0;
    }

    float3 N = normalize(surfaceNormal);
    float NdotL = dot(N, normalize(lightDir));
    if (NdotL <= 0.0) {
        return 1.0;
    }
    NdotL = saturate(NdotL);
    float slopeFactor = min(sqrt(max(1.0 - NdotL * NdotL, 0.0)) / max(NdotL, 0.1), 4.0);

    // Pick a cascade by the fragment's view-space depth (distance along the camera forward axis).
    float viewDepth = dot(worldPos - frame.cameraPositionAndTime.xyz, frame.cameraForward.xyz);
    int cascadeCount = max(int(frame.shadowParameters.z), 1);
    int cascade = cascadeCount - 1;
    for (int c = 0; c < cascadeCount; ++c) {
        if (viewDepth <= frame.shadowCascadeSplits[c]) { cascade = c; break; }
    }

    float nearSplit = (cascade == 0) ? 0.0 : frame.shadowCascadeSplits[cascade - 1];
    float farSplit = frame.shadowCascadeSplits[cascade];

    float visibility = sample_shadow_cascade(cascade, worldPos, N, shadowTexture, shadowSampler,
                                             frame, slopeFactor);

    // Cross-fade into the next cascade over the last fraction of this cascade's depth range, so
    // the change in resolution/penumbra is a gradient instead of a hard seam.
    if (cascade + 1 < cascadeCount) {
        float band = 0.2 * max(farSplit - nearSplit, 0.0001);
        float bandStart = farSplit - band;
        if (viewDepth > bandStart) {
            float t = saturate((viewDepth - bandStart) / band);
            float nextVisibility = sample_shadow_cascade(cascade + 1, worldPos, N, shadowTexture,
                                                         shadowSampler, frame, slopeFactor);
            visibility = mix(visibility, nextVisibility, t);
        }
    }

    return mix(1.0 - saturate(frame.shadowParameters.x), 1.0, visibility);
}

// MARK: - Procedural Sky

struct SkyUniforms {
    float4x4 inverseViewProj;
    float4 cameraPosition;   // xyz
    float4 zenithColor;      // linear rgb
    float4 horizonColor;     // linear rgb
    float4 groundColor;      // linear rgb
    float4 sunDirection;     // xyz = normalized direction toward sun, w = glow exponent
    float4 sunColor;         // rgb linear, w = intensity
    float4 environment;      // x = sample equirect texture (0/1), y = intensity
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

fragment float4 f_sky(SkyOut in [[stage_in]],
                      constant FrameUniforms& frame [[buffer(0)]],
                      constant SkyUniforms& sky [[buffer(1)]],
                      texture2d<float> environmentTexture [[texture(0)]]) {
    // Reconstruct the world-space view ray for this pixel from its NDC position.
    float4 farPoint = sky.inverseViewProj * float4(in.ndc, 1.0, 1.0);
    farPoint /= farPoint.w;
    float3 dir = normalize(farPoint.xyz - sky.cameraPosition.xyz);

    // Equirectangular HDR environment, if one is bound.
    if (sky.environment.x > 0.5) {
        constexpr sampler envSampler(coord::normalized, address::repeat, filter::linear);
        float u = atan2(dir.z, dir.x) * (0.5 / pi) + 0.5;
        float v = acos(clamp(dir.y, -1.0, 1.0)) / pi;
        float3 envColor = environmentTexture.sample(envSampler, float2(u, v)).rgb * sky.environment.y;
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

    // Match the scene's exposure + tone mapping so the background and geometry agree.
    return float4(apply_view_transform(color, frame), 1.0);
}

// MARK: - Fragment Shader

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
                       sampler textureSampler [[sampler(0)]],
                       sampler shadowSampler [[sampler(1)]],
                       constant MaterialUniforms& material [[buffer(0)]],
                       constant FrameUniforms& frame [[buffer(1)]],
                       constant SceneLight* lights [[buffer(2)]]) {
    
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
    float roughness = clamp(material.surface.x, 0.04, 1.0);
    float metallic = saturate(material.surface.y);
    float specularStrength = max(material.surface.z, 0.0);
    uint debugViewMode = (uint)round(frame.rendererOptions.x);
    float2 materialUV = in.uv * material.uvTransform.zw + material.uvTransform.xy;
    float roughnessTextureFactor = max(material.textureFactors.x, 0.0);
    float metallicTextureFactor = max(material.textureFactors.y, 0.0);
    float ambientOcclusionStrength = saturate(material.textureFactors.z);
    
    float4 baseColor = material.color;
    if (usesVertexColor) {
        baseColor *= float4(srgb_to_linear(in.color), 1.0);
    }
    
    // Diffuse Map
    if (hasDiffuse) {
        float4 textureColor = diffuseTexture.sample(textureSampler, materialUV);
        baseColor *= textureColor;
    }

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

    // Normal Mapping
    float3 N = normalize(in.normal);
    if (!frontFacing) {
        N = -N;
    }
    if (hasNormal) {
        float3 mapNormal = normalTexture.sample(textureSampler, materialUV).rgb;
        mapNormal = mapNormal * 2.0 - 1.0; // Unpack [0,1] to [-1,1]

        // Calculate TBN matrix on the fly
        float3x3 TBN = cotangent_frame(N, -in.worldPos, materialUV);
        N = normalize(TBN * mapNormal);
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

    uint lightCount = min((uint)frame.ambientColorAndLightCount.w, 8u);
    uint shadowedLightIndex = (uint)round(frame.rendererOptions.w);

    if (debugViewMode == debugViewShadows) {
        float3 shadowLightDir = float3(0.0, 1.0, 0.0);
        if (shadowedLightIndex < lightCount && lights[shadowedLightIndex].positionAndType.w > 0.5) {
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
        return float4(apply_view_transform(baseColor.rgb, frame), baseColor.a);
    }
    
    float3 cameraPosition = frame.cameraPositionAndTime.xyz;
    float3 viewDir = normalize(cameraPosition - in.worldPos);
    float NdotV = max(dot(N, viewDir), 0.0001);

    // ---- Indirect lighting: constant ambient + scalar probe, or HDR image-based lighting. ----
    constexpr sampler iblSampler(coord::normalized, filter::linear, mip_filter::linear);
    float3 fresnelIBL = fresnel_schlick_roughness(NdotV, F0, roughness);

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
        float3 prefiltered = prefilteredTexture.sample(iblSampler, reflection, level(roughness * frame.iblParameters.z)).rgb * frame.iblParameters.w;
        float2 brdf = brdfLUT.sample(iblSampler, float2(NdotV, roughness)).rg;
        indirectSpecular = prefiltered * (fresnelIBL * brdf.x + brdf.y);
        specularReflectance = fresnelIBL;
    } else {
        indirectSpecular = F0 * max(frame.environmentSpecularLighting.rgb, float3(0.0)) * (1.0 - roughness * 0.75);
        specularReflectance = float3(0.0); // legacy path preserves the previous diffuse look
    }

    // Diffuse outgoing radiance: energy-conserving (1 - specular) * non-metal albedo * irradiance.
    float3 iblDiffuseFactor = (1.0 - specularReflectance) * (1.0 - metallic);
    float3 indirectDiffuse = iblDiffuseFactor * baseColor.rgb * diffuseIrradiance * ambientOcclusion;
    indirectSpecular *= ambientOcclusion;

    float3 litColor = indirectDiffuse + indirectSpecular;
    float3 lightingOnlyColor = diffuseIrradiance * ambientOcclusion + indirectSpecular;

    for (uint i = 0; i < lightCount; ++i) {
        SceneLight light = lights[i];
        bool isDirectional = light.positionAndType.w > 0.5;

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
        }

        float NdotL = max(dot(N, lightDir), 0.0);
        float3 radiance = light.colorAndIntensity.rgb * light.colorAndIntensity.w * attenuation;
        float shadowVisibility = (i == shadowedLightIndex && isDirectional)
            ? sample_directional_shadow(in.worldPos, shadowTexture, shadowSampler, frame, N, lightDir)
            : 1.0;
        radiance *= shadowVisibility;

        if (NdotL > 0.0) {
            float3 halfVector = normalize(lightDir + viewDir);
            float NdotH = max(dot(N, halfVector), 0.0);
            float HdotV = max(dot(halfVector, viewDir), 0.0);

            float D = distribution_ggx(NdotH, roughness);
            float G = geometry_smith(NdotV, NdotL, roughness);
            float3 F = fresnel_schlick(HdotV, F0);

            float3 specularBRDF = (D * G * F) / max(4.0 * NdotV * NdotL, 0.0001);
            float3 kD = (1.0 - F) * (1.0 - metallic);
            float3 diffuseBRDF = kD * baseColor.rgb / pi;
            float3 contribution = (diffuseBRDF + specularBRDF) * radiance * NdotL;

            litColor += contribution;
            lightingOnlyColor += contribution;
        }
    }
    if (debugViewMode == debugViewLightingOnly) {
        return float4(max(lightingOnlyColor, float3(0.0)), baseColor.a);
    }
    return float4(apply_view_transform(litColor, frame), baseColor.a);
}
