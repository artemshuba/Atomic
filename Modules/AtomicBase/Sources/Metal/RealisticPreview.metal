#include "ShaderCommon.h"
using namespace raytracing;

// Portable GPU realistic-preview path. It traces a CPU-built linear BVH in Metal compute,
// accumulates jittered samples in an HDR ping-pong buffer, and resolves through a small
// normal/depth-aware denoise filter. The goal is progressive still-preview quality on every
// Apple GPU, not hardware-RT-specific performance.

constant uint previewToneMappingReinhard = 1;
constant uint previewToneMappingACESApproximation = 2;

// Packed triangle record uploaded from `SceneRenderSnapshot`. Fields are float4-aligned to keep
// Swift/Metal layout predictable and to make future Metal RT / compute backends share one source
// snapshot format.
struct RealisticPreviewTriangle {
    float4 v0;
    float4 v1;
    float4 v2;
    float4 normalAndLighting;
    float4 baseColorAndRoughness;
    float4 material;
    float4 emissionColorAndStrength;
    float4 clearcoat;
    float4 sheen;
    float4 anisotropy;
    float4 uv0uv1;
    float4 uv2AndTexture;
    float4 textureSlots;
    float4 textureSlots2;
    float4 textureSlots3;
    float4 textureFactors;
    // x = transmission, y = ior, z = thickness, w = attenuation distance.
    float4 transmission;
    // rgb = linear attenuation color, w = subsurface amount.
    float4 attenuationAndSubsurface;
    // rgb = linear subsurface color, w = subsurface radius.
    float4 subsurfaceColorAndRadius;
};

struct RealisticPreviewBVHNode {
    float4 boundsMin;
    float4 boundsMax;
    uint4 data;
};

struct RealisticPreviewLight {
    float4 positionAndType;
    float4 directionAndRange;
    float4 colorAndIntensity;
    float4 shadowData;
    float4 volumetricData;
};

struct RealisticPreviewTextureRegion {
    float4 originAndScale;
    float4 texelSizeAndFlags;
};

struct RealisticPreviewUniforms {
    float4 cameraPosition;
    float4 cameraForward;
    float4 cameraRight;
    float4 cameraUp;
    float4 viewport;
    float4 principalPointAndCounts;
    float4 ambient;
    float4 backgroundZenith;
    float4 backgroundHorizon;
    float4 backgroundGround;
    float4 viewOptions;
    uint4 acceleration;
    uint4 accumulation;
    float4x4 viewProjection;
    float4 volumetricParams;
    float4 volumetricAmbient;
    float4 volumetricOptions;
};

struct PreviewHit {
    float distance;
    float3 position;
    float3 normal;
    float2 uv;
    RealisticPreviewTriangle triangle;
    bool didHit;
};

static float3 preview_aces(float3 color) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return saturate((color * (a * color + b)) / (color * (c * color + d) + e));
}

static float3 preview_apply_view_transform(float3 linearColor, constant RealisticPreviewUniforms& uniforms) {
    uint toneMappingMode = (uint)round(uniforms.viewOptions.y);
    float exposureMultiplier = exp2(clamp(uniforms.viewOptions.x, -10.0, 10.0));
    float3 exposedColor = max(linearColor, float3(0.0)) * exposureMultiplier;
    if (toneMappingMode == previewToneMappingReinhard) {
        return exposedColor / (exposedColor + float3(1.0));
    }
    if (toneMappingMode == previewToneMappingACESApproximation) {
        return preview_aces(exposedColor);
    }
    return exposedColor;
}

static float3 preview_background(float3 direction, constant RealisticPreviewUniforms& uniforms) {
    if (uniforms.backgroundZenith.w < 0.5) {
        return uniforms.backgroundZenith.rgb;
    }
    if (direction.y >= 0.0) {
        float t = sqrt(saturate(direction.y));
        return mix(uniforms.backgroundHorizon.rgb, uniforms.backgroundZenith.rgb, t);
    }
    float t = saturate(-direction.y * 2.0);
    return mix(uniforms.backgroundHorizon.rgb, uniforms.backgroundGround.rgb, t);
}

static float preview_volumetric_density_at(float3 worldPos, constant RealisticPreviewUniforms& uniforms) {
    float heightFalloff = max(uniforms.volumetricOptions.z, 0.0);
    if (heightFalloff <= 0.0) {
        return 1.0;
    }
    float altitude = max(worldPos.y - uniforms.volumetricOptions.w, 0.0);
    return exp(-altitude * heightFalloff);
}

static float preview_volumetric_hg_phase(float cosTheta, float anisotropy) {
    float g = clamp(anisotropy, -0.95, 0.95);
    float g2 = g * g;
    float denominator = max(1.0 + g2 - 2.0 * g * clamp(cosTheta, -1.0, 1.0), 0.001);
    return (1.0 - g2) / max(4.0 * pi * pow(denominator, 1.5), 0.0001);
}

static float3 preview_volumetric_light_radiance(float3 samplePosition,
                                                float3 viewRayDirection,
                                                RealisticPreviewLight light,
                                                constant RealisticPreviewUniforms& uniforms) {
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

    float phase = preview_volumetric_hg_phase(dot(lightDirection, -viewRayDirection), uniforms.volumetricParams.w);
    return max(light.colorAndIntensity.rgb, float3(0.0))
        * max(light.colorAndIntensity.w, 0.0)
        * attenuation
        * phase;
}

static float3 preview_apply_volumetric_medium(float3 linearColor,
                                              float3 origin,
                                              float3 direction,
                                              float hitDistance,
                                              constant RealisticPreviewLight* lights,
                                              constant RealisticPreviewUniforms& uniforms) {
    if (uniforms.volumetricParams.x < 0.5) {
        return linearColor;
    }

    float3 rayDirection = normalize(direction);
    float maxDistance = max(uniforms.volumetricOptions.x, 0.001);
    float marchDistance = hitDistance > 0.0 ? min(hitDistance, maxDistance) : maxDistance;
    int sampleCount = clamp((int)round(uniforms.volumetricOptions.y), 1, 32);
    float stepLength = marchDistance / max((float)sampleCount, 1.0);
    float scattering = max(uniforms.volumetricParams.y, 0.0);
    float absorption = max(uniforms.volumetricParams.z, 0.0);
    float extinction = scattering + absorption;
    if (extinction <= 0.0 || stepLength <= 0.0) {
        return linearColor;
    }

    float opticalDepth = 0.0;
    float3 inScatter = float3(0.0);
    float3 ambientScatter = max(uniforms.volumetricAmbient.rgb, float3(0.0)) * max(uniforms.volumetricAmbient.w, 0.0);
    uint lightCount = min((uint)round(uniforms.principalPointAndCounts.w), 8u);

    for (int i = 0; i < sampleCount; ++i) {
        float travel = (float(i) + 0.5) * stepLength;
        float3 samplePosition = origin + rayDirection * travel;
        float density = preview_volumetric_density_at(samplePosition, uniforms);
        if (density <= 0.00001) {
            continue;
        }

        float transmittance = exp(-extinction * opticalDepth);
        float3 source = ambientScatter;
        for (uint lightIndex = 0; lightIndex < lightCount; ++lightIndex) {
            source += preview_volumetric_light_radiance(samplePosition, rayDirection, lights[lightIndex], uniforms);
        }
        inScatter += source * scattering * density * transmittance * stepLength;
        opticalDepth += density * stepLength;
    }

    float surfaceTransmittance = exp(-extinction * opticalDepth);
    return linearColor * surfaceTransmittance + inScatter;
}

static float preview_halton(uint index, uint base) {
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

static float2 preview_pixel_jitter(uint sampleIndex) {
    if (sampleIndex == 0u) {
        return float2(0.0);
    }
    return float2(
        preview_halton(sampleIndex, 2u) - 0.5,
        preview_halton(sampleIndex, 3u) - 0.5
    );
}

static float preview_fract(float value) {
    return value - floor(value);
}

static float preview_hash_unit(uint value) {
    uint state = value;
    state = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    state = (state >> 22u) ^ state;
    return float(state) / float(0xffffffffu);
}

static float2 preview_hash2(uint value) {
    return float2(
        preview_hash_unit(value * 747796405u + 2891336453u),
        preview_hash_unit(value * 277803737u + 1013904223u)
    );
}

static float3 preview_perpendicular(float3 direction) {
    float3 reference = abs(direction.y) < 0.9 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    return normalize(cross(reference, direction));
}

static float3 preview_cosine_weighted_hemisphere_direction(float3 normal,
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

static float3 preview_sampled_directional_light_direction(float3 baseDirection,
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

static float3 preview_sampled_local_light_position(float3 lightPosition,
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

static bool preview_intersect_triangle(float3 origin,
                                       float3 direction,
                                       RealisticPreviewTriangle triangle,
                                       thread float& distance,
                                       thread float2& barycentricUV) {
    float3 v0 = triangle.v0.xyz;
    float3 v1 = triangle.v1.xyz;
    float3 v2 = triangle.v2.xyz;
    float3 edge1 = v1 - v0;
    float3 edge2 = v2 - v0;
    float3 p = cross(direction, edge2);
    float determinant = dot(edge1, p);
    if (fabs(determinant) <= 0.000001) {
        return false;
    }

    float inverseDeterminant = 1.0 / determinant;
    float3 t = origin - v0;
    float u = dot(t, p) * inverseDeterminant;
    if (u < 0.0 || u > 1.0) {
        return false;
    }

    float3 q = cross(t, edge1);
    float v = dot(direction, q) * inverseDeterminant;
    if (v < 0.0 || u + v > 1.0) {
        return false;
    }

    float resolvedDistance = dot(edge2, q) * inverseDeterminant;
    if (resolvedDistance < 0.0001 || resolvedDistance >= distance) {
        return false;
    }

    distance = resolvedDistance;
    barycentricUV = float2(u, v);
    return true;
}

static bool preview_intersect_aabb_axis(float origin,
                                        float direction,
                                        float minimum,
                                        float maximum,
                                        thread float& tMin,
                                        thread float& tMax) {
    if (fabs(direction) < 0.000001) {
        return origin >= minimum && origin <= maximum;
    }

    float inverseDirection = 1.0 / direction;
    float nearDistance = (minimum - origin) * inverseDirection;
    float farDistance = (maximum - origin) * inverseDirection;
    if (nearDistance > farDistance) {
        float swapValue = nearDistance;
        nearDistance = farDistance;
        farDistance = swapValue;
    }

    tMin = max(tMin, nearDistance);
    tMax = min(tMax, farDistance);
    return tMin <= tMax;
}

static bool preview_intersect_aabb(float3 origin,
                                   float3 direction,
                                   RealisticPreviewBVHNode node,
                                   float closestDistance) {
    float tMin = 0.0;
    float tMax = closestDistance;
    if (!preview_intersect_aabb_axis(origin.x, direction.x, node.boundsMin.x, node.boundsMax.x, tMin, tMax)) {
        return false;
    }
    if (!preview_intersect_aabb_axis(origin.y, direction.y, node.boundsMin.y, node.boundsMax.y, tMin, tMax)) {
        return false;
    }
    if (!preview_intersect_aabb_axis(origin.z, direction.z, node.boundsMin.z, node.boundsMax.z, tMin, tMax)) {
        return false;
    }
    return tMax >= max(tMin, 0.0);
}

static void preview_accept_triangle_hit(thread PreviewHit& hit,
                                        float3 origin,
                                        float3 direction,
                                        float distance,
                                        float2 barycentricUV,
                                        RealisticPreviewTriangle triangle) {
    float3 normal = normalize(triangle.normalAndLighting.xyz);
    if (dot(normal, direction) > 0.0) {
        normal = -normal;
    }
    hit.distance = distance;
    hit.position = origin + direction * distance;
    hit.normal = normal;
    float w = 1.0 - barycentricUV.x - barycentricUV.y;
    float2 uv0 = triangle.uv0uv1.xy;
    float2 uv1 = triangle.uv0uv1.zw;
    float2 uv2 = triangle.uv2AndTexture.xy;
    hit.uv = uv0 * w + uv1 * barycentricUV.x + uv2 * barycentricUV.y;
    hit.triangle = triangle;
    hit.didHit = true;
}

static PreviewHit preview_intersect_scene_bruteforce(float3 origin,
                                                     float3 direction,
                                                     constant RealisticPreviewTriangle* triangles,
                                                     uint triangleCount,
                                                     float maxDistance) {
    PreviewHit hit;
    hit.distance = maxDistance;
    hit.position = float3(0.0);
    hit.normal = float3(0.0, 1.0, 0.0);
    hit.uv = float2(0.0);
    hit.triangle = triangles[0];
    hit.didHit = false;

    for (uint i = 0; i < triangleCount; ++i) {
        float candidateDistance = hit.distance;
        float2 barycentricUV = float2(0.0);
        RealisticPreviewTriangle triangle = triangles[i];
        if (preview_intersect_triangle(origin, direction, triangle, candidateDistance, barycentricUV)) {
            preview_accept_triangle_hit(hit, origin, direction, candidateDistance, barycentricUV, triangle);
        }
    }

    return hit;
}

static PreviewHit preview_intersect_scene(float3 origin,
                                          float3 direction,
                                          constant RealisticPreviewTriangle* triangles,
                                          uint triangleCount,
                                          constant RealisticPreviewBVHNode* nodes,
                                          uint nodeCount,
                                          uint rootNodeIndex,
                                          float maxDistance) {
    if (nodeCount == 0 || rootNodeIndex >= nodeCount) {
        return preview_intersect_scene_bruteforce(origin, direction, triangles, triangleCount, maxDistance);
    }

    PreviewHit hit;
    hit.distance = maxDistance;
    hit.position = float3(0.0);
    hit.normal = float3(0.0, 1.0, 0.0);
    hit.uv = float2(0.0);
    hit.triangle = triangles[0];
    hit.didHit = false;

    uint stack[64];
    uint stackCount = 0;
    stack[stackCount++] = rootNodeIndex;

    while (stackCount > 0) {
        uint nodeIndex = stack[--stackCount];
        if (nodeIndex >= nodeCount) {
            continue;
        }

        RealisticPreviewBVHNode node = nodes[nodeIndex];
        if (!preview_intersect_aabb(origin, direction, node, hit.distance)) {
            continue;
        }

        uint triangleStart = node.data.z;
        uint triangleCountInNode = node.data.w;
        if (triangleCountInNode > 0) {
            uint triangleEnd = min(triangleStart + triangleCountInNode, triangleCount);
            for (uint triangleIndex = triangleStart; triangleIndex < triangleEnd; ++triangleIndex) {
                float candidateDistance = hit.distance;
                float2 barycentricUV = float2(0.0);
                RealisticPreviewTriangle triangle = triangles[triangleIndex];
                if (preview_intersect_triangle(origin, direction, triangle, candidateDistance, barycentricUV)) {
                    preview_accept_triangle_hit(hit, origin, direction, candidateDistance, barycentricUV, triangle);
                }
            }
            continue;
        }

        uint leftChild = node.data.x;
        uint rightChild = node.data.y;
        if (rightChild < nodeCount && stackCount < 64) {
            stack[stackCount++] = rightChild;
        }
        if (leftChild < nodeCount && stackCount < 64) {
            stack[stackCount++] = leftChild;
        }
    }

    return hit;
}

static PreviewHit preview_intersect_scene_metal_rt(float3 origin,
                                                   float3 direction,
                                                   constant RealisticPreviewTriangle* triangles,
                                                   uint triangleCount,
                                                   constant uint* instancePrimitiveOffsets,
                                                   constant uint* primitiveTriangleIndices,
                                                   instance_acceleration_structure accelerationStructure,
                                                   float maxDistance) {
    PreviewHit hit;
    hit.distance = maxDistance;
    hit.position = float3(0.0);
    hit.normal = float3(0.0, 1.0, 0.0);
    hit.uv = float2(0.0);
    hit.triangle = triangles[0];
    hit.didHit = false;

    ray rtRay;
    rtRay.origin = origin;
    rtRay.direction = direction;
    rtRay.min_distance = 0.0001;
    rtRay.max_distance = maxDistance;

    intersector<triangle_data, instancing> intersector;
    intersector.assume_geometry_type(geometry_type::triangle);
    auto result = intersector.intersect(rtRay, accelerationStructure);
    if (result.type != intersection_type::triangle) {
        return hit;
    }

    uint primitiveMapIndex = instancePrimitiveOffsets[result.instance_id] + result.primitive_id;
    uint triangleIndex = primitiveTriangleIndices[primitiveMapIndex];
    if (triangleIndex >= triangleCount) {
        return hit;
    }

    preview_accept_triangle_hit(
        hit,
        origin,
        direction,
        result.distance,
        result.triangle_barycentric_coord,
        triangles[triangleIndex]
    );
    return hit;
}

struct PreviewMaterialSample {
    float3 baseColor;
    float roughness;
    float metallic;
    float specularStrength;
    float clearcoat;
    float clearcoatRoughness;
    float sheen;
    float3 sheenTint;
    float sheenRoughness;
    float anisotropy;
    float anisotropyRotation;
    float ambientOcclusion;
    float3 emission;
    float3 normal;
};

static bool preview_valid_texture_slot(float slot, uint textureRegionCount) {
    int index = int(round(slot));
    return index >= 0 && index < int(textureRegionCount);
}

static float3 preview_sample_texture(texture2d<float> materialTextureAtlas,
                                     constant RealisticPreviewTextureRegion* materialTextureRegions,
                                     uint materialTextureRegionCount,
                                     sampler materialSampler,
                                     float slot,
                                     float2 uv,
                                     float3 fallback) {
    int textureIndex = int(round(slot));
    if (textureIndex < 0 || textureIndex >= int(materialTextureRegionCount)) {
        return fallback;
    }

    RealisticPreviewTextureRegion region = materialTextureRegions[textureIndex];
    if (region.originAndScale.z <= 0.0 || region.originAndScale.w <= 0.0) {
        return fallback;
    }

    float2 atlasUV = region.originAndScale.xy + fract(uv) * region.originAndScale.zw;
    return materialTextureAtlas.sample(materialSampler, atlasUV).rgb;
}

struct PreviewTangentFrame {
    float3 tangent;
    float3 bitangent;
    bool valid;
};

static float3 preview_base_color(PreviewHit hit,
                                 texture2d<float> materialTextureAtlas,
                                 constant RealisticPreviewTextureRegion* materialTextureRegions,
                                 uint materialTextureRegionCount,
                                 sampler materialSampler) {
    float3 baseColor = max(hit.triangle.baseColorAndRoughness.rgb, float3(0.0));
    baseColor *= max(preview_sample_texture(
        materialTextureAtlas,
        materialTextureRegions,
        materialTextureRegionCount,
        materialSampler,
        hit.triangle.textureSlots.x,
        hit.uv,
        float3(1.0)
    ), float3(0.0));
    return baseColor;
}

static float3 preview_explicit_emission(RealisticPreviewTriangle triangle) {
    return max(triangle.emissionColorAndStrength.rgb, float3(0.0)) * max(triangle.emissionColorAndStrength.w, 0.0);
}

static float3 preview_emission(PreviewHit hit,
                               texture2d<float> materialTextureAtlas,
                               constant RealisticPreviewTextureRegion* materialTextureRegions,
                               uint materialTextureRegionCount,
                               sampler materialSampler) {
    float3 emission = preview_explicit_emission(hit.triangle);
    if (preview_valid_texture_slot(hit.triangle.textureSlots3.x, materialTextureRegionCount)) {
        emission *= max(preview_sample_texture(
            materialTextureAtlas,
            materialTextureRegions,
            materialTextureRegionCount,
            materialSampler,
            hit.triangle.textureSlots3.x,
            hit.uv,
            float3(1.0)
        ), float3(0.0));
    }
    return emission;
}

static float3 preview_unlit_surface_radiance(PreviewHit hit,
                                             texture2d<float> materialTextureAtlas,
                                             constant RealisticPreviewTextureRegion* materialTextureRegions,
                                             uint materialTextureRegionCount,
                                             sampler materialSampler) {
    return preview_base_color(hit, materialTextureAtlas, materialTextureRegions, materialTextureRegionCount, materialSampler)
        + preview_emission(hit, materialTextureAtlas, materialTextureRegions, materialTextureRegionCount, materialSampler);
}

static PreviewTangentFrame preview_tangent_frame(PreviewHit hit, float3 surfaceNormal) {
    PreviewTangentFrame frame;
    frame.tangent = float3(1.0, 0.0, 0.0);
    frame.bitangent = float3(0.0, 1.0, 0.0);
    frame.valid = false;

    float3 edge1 = hit.triangle.v1.xyz - hit.triangle.v0.xyz;
    float3 edge2 = hit.triangle.v2.xyz - hit.triangle.v0.xyz;
    float2 uv0 = hit.triangle.uv0uv1.xy;
    float2 uv1 = hit.triangle.uv0uv1.zw;
    float2 uv2 = hit.triangle.uv2AndTexture.xy;
    float2 deltaUV1 = uv1 - uv0;
    float2 deltaUV2 = uv2 - uv0;
    float determinant = deltaUV1.x * deltaUV2.y - deltaUV1.y * deltaUV2.x;
    if (fabs(determinant) <= 0.000001) {
        return frame;
    }

    float inverseDeterminant = 1.0 / determinant;
    float3 tangentCandidate = (edge1 * deltaUV2.y - edge2 * deltaUV1.y) * inverseDeterminant;
    float3 bitangentCandidate = (edge2 * deltaUV1.x - edge1 * deltaUV2.x) * inverseDeterminant;
    float3 tangent = tangentCandidate - surfaceNormal * dot(surfaceNormal, tangentCandidate);
    if (length(tangent) <= 0.000001 || length(bitangentCandidate) <= 0.000001) {
        return frame;
    }

    tangent = normalize(tangent);
    float handedness = dot(cross(surfaceNormal, tangent), bitangentCandidate) < 0.0 ? -1.0 : 1.0;
    float3 bitangent = normalize(cross(surfaceNormal, tangent)) * handedness;
    float3 geometricNormal = normalize(hit.triangle.normalAndLighting.xyz);
    if (dot(geometricNormal, surfaceNormal) < 0.0) {
        bitangent = -bitangent;
    }

    frame.tangent = tangent;
    frame.bitangent = bitangent;
    frame.valid = true;
    return frame;
}

static float3 preview_mapped_tangent_normal(float3 tangentNormal,
                                            float3 surfaceNormal,
                                            PreviewTangentFrame frame) {
    if (!frame.valid || length(tangentNormal) <= 0.000001) {
        return surfaceNormal;
    }

    tangentNormal = normalize(tangentNormal);
    float3 mappedNormal = frame.tangent * tangentNormal.x
        + frame.bitangent * tangentNormal.y
        + surfaceNormal * tangentNormal.z;
    return length(mappedNormal) > 0.000001 ? normalize(mappedNormal) : surfaceNormal;
}

static float preview_distribution_ggx_anisotropic(float3 N,
                                                  float3 H,
                                                  float3 T,
                                                  float3 B,
                                                  float roughness,
                                                  float anisotropy) {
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

static void preview_rotated_anisotropy_frame(PreviewHit hit,
                                             float3 normal,
                                             float rotation,
                                             thread float3& tangent,
                                             thread float3& bitangent) {
    PreviewTangentFrame frame = preview_tangent_frame(hit, normal);
    float3 T = frame.valid ? frame.tangent : preview_perpendicular(normal);
    float3 B = frame.valid ? frame.bitangent : normalize(cross(normal, T));
    float s = sin(rotation);
    float c = cos(rotation);
    tangent = normalize(T * c + B * s);
    bitangent = normalize(-T * s + B * c);
}

static float3 preview_sheen_brdf(float sheenAmount,
                                 float3 sheenTint,
                                 float sheenRoughness,
                                 float HdotV,
                                 float metallic) {
    float exponent = mix(5.0, 2.0, saturate(sheenRoughness));
    float glancing = pow(saturate(1.0 - HdotV), exponent);
    return max(sheenTint, float3(0.0)) * saturate(sheenAmount) * glancing * (1.0 - metallic);
}

static float preview_sample_height(texture2d<float> materialTextureAtlas,
                                   constant RealisticPreviewTextureRegion* materialTextureRegions,
                                   uint materialTextureRegionCount,
                                   sampler materialSampler,
                                   float slot,
                                   float2 uv) {
    return saturate(preview_sample_texture(
        materialTextureAtlas,
        materialTextureRegions,
        materialTextureRegionCount,
        materialSampler,
        slot,
        uv,
        float3(0.5)
    ).r);
}

static float3 preview_shading_normal(PreviewHit hit,
                                     texture2d<float> materialTextureAtlas,
                                     constant RealisticPreviewTextureRegion* materialTextureRegions,
                                     uint materialTextureRegionCount,
                                     sampler materialSampler) {
    float3 surfaceNormal = normalize(hit.normal);
    PreviewTangentFrame frame = preview_tangent_frame(hit, surfaceNormal);

    if (preview_valid_texture_slot(hit.triangle.textureSlots2.z, materialTextureRegionCount)) {
        float3 tangentNormal = preview_sample_texture(
            materialTextureAtlas,
            materialTextureRegions,
            materialTextureRegionCount,
            materialSampler,
            hit.triangle.textureSlots2.z,
            hit.uv,
            float3(0.5, 0.5, 1.0)
        ) * 2.0 - 1.0;
        return preview_mapped_tangent_normal(tangentNormal, surfaceNormal, frame);
    }

    float displacementScale = clamp(hit.triangle.textureFactors.w, 0.0, 0.25);
    if (!preview_valid_texture_slot(hit.triangle.textureSlots2.w, materialTextureRegionCount) || displacementScale <= 0.0) {
        return surfaceNormal;
    }

    int textureIndex = int(round(hit.triangle.textureSlots2.w));
    RealisticPreviewTextureRegion displacementRegion = materialTextureRegions[textureIndex];
    float2 texel = displacementRegion.texelSizeAndFlags.xy;
    if (texel.x <= 0.0 || texel.y <= 0.0) {
        return surfaceNormal;
    }

    float hL = preview_sample_height(materialTextureAtlas, materialTextureRegions, materialTextureRegionCount, materialSampler, hit.triangle.textureSlots2.w, hit.uv - float2(texel.x, 0.0));
    float hR = preview_sample_height(materialTextureAtlas, materialTextureRegions, materialTextureRegionCount, materialSampler, hit.triangle.textureSlots2.w, hit.uv + float2(texel.x, 0.0));
    float hD = preview_sample_height(materialTextureAtlas, materialTextureRegions, materialTextureRegionCount, materialSampler, hit.triangle.textureSlots2.w, hit.uv - float2(0.0, texel.y));
    float hU = preview_sample_height(materialTextureAtlas, materialTextureRegions, materialTextureRegionCount, materialSampler, hit.triangle.textureSlots2.w, hit.uv + float2(0.0, texel.y));
    float bumpStrength = min(displacementScale * 25.0, 2.5);
    float3 tangentNormal = float3((hL - hR) * bumpStrength,
                                  (hD - hU) * bumpStrength,
                                  1.0);
    return preview_mapped_tangent_normal(tangentNormal, surfaceNormal, frame);
}

static PreviewMaterialSample preview_material_sample(PreviewHit hit,
                                                     texture2d<float> materialTextureAtlas,
                                                     constant RealisticPreviewTextureRegion* materialTextureRegions,
                                                     uint materialTextureRegionCount,
                                                     sampler materialSampler) {
    PreviewMaterialSample material;
    material.baseColor = preview_base_color(
        hit,
        materialTextureAtlas,
        materialTextureRegions,
        materialTextureRegionCount,
        materialSampler
    );
    material.roughness = clamp(hit.triangle.baseColorAndRoughness.w, 0.04, 1.0);
    material.metallic = saturate(hit.triangle.material.x);
    material.specularStrength = max(hit.triangle.material.y, 0.0);
    material.clearcoat = saturate(hit.triangle.clearcoat.x);
    material.clearcoatRoughness = clamp(hit.triangle.clearcoat.y, 0.04, 1.0);
    material.sheen = saturate(hit.triangle.sheen.w);
    material.sheenTint = max(hit.triangle.sheen.rgb, float3(0.0));
    material.sheenRoughness = clamp(hit.triangle.anisotropy.z, 0.04, 1.0);
    material.anisotropy = saturate(hit.triangle.anisotropy.x);
    material.anisotropyRotation = hit.triangle.anisotropy.y;
    material.ambientOcclusion = 1.0;
    material.emission = preview_emission(
        hit,
        materialTextureAtlas,
        materialTextureRegions,
        materialTextureRegionCount,
        materialSampler
    );
    material.normal = preview_shading_normal(
        hit,
        materialTextureAtlas,
        materialTextureRegions,
        materialTextureRegionCount,
        materialSampler
    );

    float roughnessFactor = max(hit.triangle.textureFactors.x, 0.0);
    float metallicFactor = max(hit.triangle.textureFactors.y, 0.0);
    float aoStrength = saturate(hit.triangle.textureFactors.z);

    if (preview_valid_texture_slot(hit.triangle.textureSlots2.x, materialTextureRegionCount)) {
        float3 orm = saturate(preview_sample_texture(
            materialTextureAtlas,
            materialTextureRegions,
            materialTextureRegionCount,
            materialSampler,
            hit.triangle.textureSlots2.x,
            hit.uv,
            float3(1.0, material.roughness, material.metallic)
        ));
        material.ambientOcclusion = mix(1.0, orm.r, aoStrength);
        material.roughness = clamp(orm.g * roughnessFactor, 0.04, 1.0);
        material.metallic = saturate(orm.b * metallicFactor);
    }
    if (preview_valid_texture_slot(hit.triangle.textureSlots.y, materialTextureRegionCount)) {
        float roughness = preview_sample_texture(
            materialTextureAtlas,
            materialTextureRegions,
            materialTextureRegionCount,
            materialSampler,
            hit.triangle.textureSlots.y,
            hit.uv,
            float3(material.roughness)
        ).r;
        material.roughness = clamp(roughness * roughnessFactor, 0.04, 1.0);
    }
    if (preview_valid_texture_slot(hit.triangle.textureSlots.z, materialTextureRegionCount)) {
        float metallic = preview_sample_texture(
            materialTextureAtlas,
            materialTextureRegions,
            materialTextureRegionCount,
            materialSampler,
            hit.triangle.textureSlots.z,
            hit.uv,
            float3(material.metallic)
        ).r;
        material.metallic = saturate(metallic * metallicFactor);
    }
    if (preview_valid_texture_slot(hit.triangle.textureSlots.w, materialTextureRegionCount)) {
        float ao = saturate(preview_sample_texture(
            materialTextureAtlas,
            materialTextureRegions,
            materialTextureRegionCount,
            materialSampler,
            hit.triangle.textureSlots.w,
            hit.uv,
            float3(1.0)
        ).r);
        material.ambientOcclusion = mix(1.0, ao, aoStrength);
    }
    if (preview_valid_texture_slot(hit.triangle.textureSlots2.y, materialTextureRegionCount)) {
        float specular = max(preview_sample_texture(
            materialTextureAtlas,
            materialTextureRegions,
            materialTextureRegionCount,
            materialSampler,
            hit.triangle.textureSlots2.y,
            hit.uv,
            float3(1.0)
        ).r, 0.0);
        material.specularStrength *= specular;
    }
    return material;
}

static float preview_shadow_visibility(float3 position,
                                       float3 normal,
                                       float3 lightDirection,
                                       float maxDistance,
                                       constant RealisticPreviewTriangle* triangles,
                                       uint triangleCount,
                                       constant RealisticPreviewBVHNode* nodes,
                                       uint nodeCount,
                                       uint rootNodeIndex) {
    float3 origin = position + lightDirection * 0.001;
    PreviewHit blocker = preview_intersect_scene(
        origin,
        lightDirection,
        triangles,
        triangleCount,
        nodes,
        nodeCount,
        rootNodeIndex,
        max(maxDistance, 0.001)
    );
    return blocker.didHit ? 0.0 : 1.0;
}

static float preview_shadow_visibility_metal_rt(float3 position,
                                                float3 normal,
                                                float3 lightDirection,
                                                float maxDistance,
                                                constant RealisticPreviewTriangle* triangles,
                                                uint triangleCount,
                                                constant uint* instancePrimitiveOffsets,
                                                constant uint* primitiveTriangleIndices,
                                                instance_acceleration_structure accelerationStructure) {
    float3 origin = position + lightDirection * 0.001;
    PreviewHit blocker = preview_intersect_scene_metal_rt(
        origin,
        lightDirection,
        triangles,
        triangleCount,
        instancePrimitiveOffsets,
        primitiveTriangleIndices,
        accelerationStructure,
        max(maxDistance, 0.001)
    );
    return blocker.didHit ? 0.0 : 1.0;
}

static float3 preview_direct_lighting(PreviewHit hit,
                                      float3 baseColor,
                                      float roughness,
                                      float metallic,
                                      float specularStrength,
                                      float clearcoat,
                                      float clearcoatRoughness,
                                      float sheen,
                                      float3 sheenTint,
                                      float sheenRoughness,
                                      float anisotropy,
                                      float anisotropyRotation,
                                      float3 surfaceNormal,
                                      float3 viewDirection,
                                      bool includeSpecular,
                                      constant RealisticPreviewTriangle* triangles,
                                      constant RealisticPreviewBVHNode* nodes,
                                      constant RealisticPreviewLight* lights,
                                      constant RealisticPreviewUniforms& uniforms,
                                      texture2d<float> materialTextureAtlas,
                                      constant RealisticPreviewTextureRegion* materialTextureRegions,
                                      uint materialTextureRegionCount,
                                      sampler materialSampler,
                                      uint sampleIndex,
                                      uint pixelSeed) {
    float3 normal = normalize(surfaceNormal);
    float3 V = normalize(viewDirection);
    float NdotV = max(dot(normal, V), 0.0001);
    float3 F0 = mix(float3(0.08 * specularStrength), baseColor, metallic);
    float clearcoatAmount = saturate(clearcoat);
    float resolvedClearcoatRoughness = clamp(clearcoatRoughness, 0.04, 1.0);
    float anisotropyAmount = saturate(anisotropy);
    float3 anisotropicTangent = float3(1.0, 0.0, 0.0);
    float3 anisotropicBitangent = float3(0.0, 1.0, 0.0);
    if (anisotropyAmount > 0.0) {
        preview_rotated_anisotropy_frame(hit, normal, anisotropyRotation, anisotropicTangent, anisotropicBitangent);
    }
    float3 color = float3(0.0);
    uint lightCount = min((uint)round(uniforms.principalPointAndCounts.w), 8u);
    uint triangleCount = (uint)round(uniforms.principalPointAndCounts.z);
    uint nodeCount = uniforms.acceleration.x;
    uint rootNodeIndex = uniforms.acceleration.y;

    for (uint i = 0; i < lightCount; ++i) {
        RealisticPreviewLight light = lights[i];
        float lightType = light.positionAndType.w;
        bool isDirectional = lightType > 0.5 && lightType < 1.5;
        bool isSpot = lightType > 1.5 && lightType < 2.5;
        if (lightType > 2.5) {
            continue;
        }

        float3 L;
        float attenuation = 1.0;
        float shadowMaxDistance = 1.0e6;
        if (isDirectional) {
            L = preview_sampled_directional_light_direction(-light.directionAndRange.xyz, sampleIndex, pixelSeed + i * 131u);
        } else {
            float3 centerToLight = light.positionAndType.xyz - hit.position;
            float centerDistance = length(centerToLight);
            float3 centerDirection = centerDistance > 0.0001 ? centerToLight / centerDistance : float3(0.0, 1.0, 0.0);
            float3 sampledPosition = preview_sampled_local_light_position(
                light.positionAndType.xyz,
                centerDirection,
                max(light.shadowData.y, 0.0),
                sampleIndex,
                pixelSeed + i * 193u
            );
            float3 toLight = sampledPosition - hit.position;
            float distanceToLight = length(toLight);
            L = distanceToLight > 0.0001 ? toLight / distanceToLight : centerDirection;
            shadowMaxDistance = max(distanceToLight - 0.002, 0.001);
            float range = max(light.directionAndRange.w, 0.0001);
            float normalizedDistance = saturate(distanceToLight / range);
            attenuation = (1.0 - normalizedDistance) * (1.0 - normalizedDistance);
            if (isSpot) {
                float3 spotAxis = normalize(light.directionAndRange.xyz);
                float cosAngle = dot(spotAxis, -L);
                attenuation *= smoothstep(light.shadowData.w, light.shadowData.z, cosAngle);
            }
        }

        // Approximate subsurface translucency, evaluated before the front-facing early-out so a
        // back light still bleeds through. Uses unshadowed radiance so thin objects transmit light.
        float sssAmount = saturate(hit.triangle.attenuationAndSubsurface.w);
        if (includeSpecular && sssAmount > 0.0) {
            float signedNdotL = dot(normal, L);
            float wrappedFront = max((signedNdotL + 0.5) / 1.5, 0.0);
            float backFacing = max(-signedNdotL, 0.0);
            float scatter = (wrappedFront * 0.25 + backFacing * 0.5) * sssAmount * (1.0 - metallic);
            float3 sssColor = max(hit.triangle.subsurfaceColorAndRadius.rgb, float3(0.0));
            float3 unshadowedRadiance = light.colorAndIntensity.rgb * light.colorAndIntensity.w * attenuation;
            color += sssColor * unshadowedRadiance * scatter;
        }

        float NdotL = max(dot(normal, L), 0.0);
        if (NdotL <= 0.0 || attenuation <= 0.0) {
            continue;
        }

        float visibility = light.shadowData.x > 0.5
            ? preview_shadow_visibility(
                hit.position,
                normal,
                L,
                shadowMaxDistance,
                triangles,
                triangleCount,
                nodes,
                nodeCount,
                rootNodeIndex
            )
            : 1.0;
        float3 radiance = light.colorAndIntensity.rgb * light.colorAndIntensity.w * attenuation * visibility;
        float3 H = normalize(L + V);
        float HdotV = max(dot(H, V), 0.0);
        float3 F = includeSpecular
            ? fresnel_schlick(HdotV, F0)
            : float3(0.0);
        float3 kD = includeSpecular
            ? (1.0 - F) * (1.0 - metallic)
            : float3(1.0 - metallic);
        float3 diffuseBRDF = kD * baseColor / pi;
        color += diffuseBRDF * radiance * NdotL;

        if (includeSpecular && (specularStrength > 0.0 || metallic > 0.0)) {
            float NdotH = max(dot(normal, H), 0.0);
            float D = anisotropyAmount > 0.0
                ? preview_distribution_ggx_anisotropic(
                    normal,
                    H,
                    anisotropicTangent,
                    anisotropicBitangent,
                    roughness,
                    anisotropyAmount
                )
                : distribution_ggx(NdotH, roughness);
            float G = geometry_smith(NdotV, NdotL, roughness);
            float3 specularBRDF = (D * G * F) / max(4.0 * NdotV * NdotL, 0.0001);
            color += specularBRDF * radiance * NdotL;
        }

        if (includeSpecular && clearcoatAmount > 0.0) {
            float NdotH = max(dot(normal, H), 0.0);
            float Dcc = distribution_ggx(NdotH, resolvedClearcoatRoughness);
            float Gcc = geometry_smith(NdotV, NdotL, resolvedClearcoatRoughness);
            float3 Fcc = fresnel_schlick(HdotV, float3(0.04));
            float3 clearcoatBRDF = (Dcc * Gcc * Fcc) / max(4.0 * NdotV * NdotL, 0.0001);
            color += clearcoatBRDF * radiance * NdotL * clearcoatAmount;
        }

        if (includeSpecular && sheen > 0.0) {
            color += preview_sheen_brdf(sheen, sheenTint, sheenRoughness, HdotV, metallic) * radiance * NdotL;
        }
    }

    return color;
}

static float3 preview_direct_lighting_metal_rt(PreviewHit hit,
                                               float3 baseColor,
                                               float roughness,
                                               float metallic,
                                               float specularStrength,
                                               float clearcoat,
                                               float clearcoatRoughness,
                                               float sheen,
                                               float3 sheenTint,
                                               float sheenRoughness,
                                               float anisotropy,
                                               float anisotropyRotation,
                                               float3 surfaceNormal,
                                               float3 viewDirection,
                                               bool includeSpecular,
                                               constant RealisticPreviewTriangle* triangles,
                                               constant uint* instancePrimitiveOffsets,
                                               constant uint* primitiveTriangleIndices,
                                               instance_acceleration_structure accelerationStructure,
                                               constant RealisticPreviewLight* lights,
                                               constant RealisticPreviewUniforms& uniforms,
                                               texture2d<float> materialTextureAtlas,
                                               constant RealisticPreviewTextureRegion* materialTextureRegions,
                                               uint materialTextureRegionCount,
                                               sampler materialSampler,
                                               uint sampleIndex,
                                               uint pixelSeed) {
    float3 normal = normalize(surfaceNormal);
    float3 V = normalize(viewDirection);
    float NdotV = max(dot(normal, V), 0.0001);
    float3 F0 = mix(float3(0.08 * specularStrength), baseColor, metallic);
    float clearcoatAmount = saturate(clearcoat);
    float resolvedClearcoatRoughness = clamp(clearcoatRoughness, 0.04, 1.0);
    float anisotropyAmount = saturate(anisotropy);
    float3 anisotropicTangent = float3(1.0, 0.0, 0.0);
    float3 anisotropicBitangent = float3(0.0, 1.0, 0.0);
    if (anisotropyAmount > 0.0) {
        preview_rotated_anisotropy_frame(hit, normal, anisotropyRotation, anisotropicTangent, anisotropicBitangent);
    }
    float3 color = float3(0.0);
    uint lightCount = min((uint)round(uniforms.principalPointAndCounts.w), 8u);
    uint triangleCount = (uint)round(uniforms.principalPointAndCounts.z);

    for (uint i = 0; i < lightCount; ++i) {
        RealisticPreviewLight light = lights[i];
        float lightType = light.positionAndType.w;
        bool isDirectional = lightType > 0.5 && lightType < 1.5;
        bool isSpot = lightType > 1.5 && lightType < 2.5;
        if (lightType > 2.5) {
            continue;
        }

        float3 L;
        float attenuation = 1.0;
        float shadowMaxDistance = 1.0e6;
        if (isDirectional) {
            L = preview_sampled_directional_light_direction(-light.directionAndRange.xyz, sampleIndex, pixelSeed + i * 131u);
        } else {
            float3 centerToLight = light.positionAndType.xyz - hit.position;
            float centerDistance = length(centerToLight);
            float3 centerDirection = centerDistance > 0.0001 ? centerToLight / centerDistance : float3(0.0, 1.0, 0.0);
            float3 sampledPosition = preview_sampled_local_light_position(
                light.positionAndType.xyz,
                centerDirection,
                max(light.shadowData.y, 0.0),
                sampleIndex,
                pixelSeed + i * 193u
            );
            float3 toLight = sampledPosition - hit.position;
            float distanceToLight = length(toLight);
            L = distanceToLight > 0.0001 ? toLight / distanceToLight : centerDirection;
            shadowMaxDistance = max(distanceToLight - 0.002, 0.001);
            float range = max(light.directionAndRange.w, 0.0001);
            float normalizedDistance = saturate(distanceToLight / range);
            attenuation = (1.0 - normalizedDistance) * (1.0 - normalizedDistance);
            if (isSpot) {
                float3 spotAxis = normalize(light.directionAndRange.xyz);
                float cosAngle = dot(spotAxis, -L);
                attenuation *= smoothstep(light.shadowData.w, light.shadowData.z, cosAngle);
            }
        }

        // Approximate subsurface translucency, evaluated before the front-facing early-out so a
        // back light still bleeds through. Uses unshadowed radiance so thin objects transmit light.
        float sssAmount = saturate(hit.triangle.attenuationAndSubsurface.w);
        if (includeSpecular && sssAmount > 0.0) {
            float signedNdotL = dot(normal, L);
            float wrappedFront = max((signedNdotL + 0.5) / 1.5, 0.0);
            float backFacing = max(-signedNdotL, 0.0);
            float scatter = (wrappedFront * 0.25 + backFacing * 0.5) * sssAmount * (1.0 - metallic);
            float3 sssColor = max(hit.triangle.subsurfaceColorAndRadius.rgb, float3(0.0));
            float3 unshadowedRadiance = light.colorAndIntensity.rgb * light.colorAndIntensity.w * attenuation;
            color += sssColor * unshadowedRadiance * scatter;
        }

        float NdotL = max(dot(normal, L), 0.0);
        if (NdotL <= 0.0 || attenuation <= 0.0) {
            continue;
        }

        float visibility = light.shadowData.x > 0.5
            ? preview_shadow_visibility_metal_rt(
                hit.position,
                normal,
                L,
                shadowMaxDistance,
                triangles,
                triangleCount,
                instancePrimitiveOffsets,
                primitiveTriangleIndices,
                accelerationStructure
            )
            : 1.0;
        float3 radiance = light.colorAndIntensity.rgb * light.colorAndIntensity.w * attenuation * visibility;
        float3 H = normalize(L + V);
        float HdotV = max(dot(H, V), 0.0);
        float3 F = includeSpecular
            ? fresnel_schlick(HdotV, F0)
            : float3(0.0);
        float3 kD = includeSpecular
            ? (1.0 - F) * (1.0 - metallic)
            : float3(1.0 - metallic);
        float3 diffuseBRDF = kD * baseColor / pi;
        color += diffuseBRDF * radiance * NdotL;

        if (includeSpecular && (specularStrength > 0.0 || metallic > 0.0)) {
            float NdotH = max(dot(normal, H), 0.0);
            float D = anisotropyAmount > 0.0
                ? preview_distribution_ggx_anisotropic(
                    normal,
                    H,
                    anisotropicTangent,
                    anisotropicBitangent,
                    roughness,
                    anisotropyAmount
                )
                : distribution_ggx(NdotH, roughness);
            float G = geometry_smith(NdotV, NdotL, roughness);
            float3 specularBRDF = (D * G * F) / max(4.0 * NdotV * NdotL, 0.0001);
            color += specularBRDF * radiance * NdotL;
        }

        if (includeSpecular && clearcoatAmount > 0.0) {
            float NdotH = max(dot(normal, H), 0.0);
            float Dcc = distribution_ggx(NdotH, resolvedClearcoatRoughness);
            float Gcc = geometry_smith(NdotV, NdotL, resolvedClearcoatRoughness);
            float3 Fcc = fresnel_schlick(HdotV, float3(0.04));
            float3 clearcoatBRDF = (Dcc * Gcc * Fcc) / max(4.0 * NdotV * NdotL, 0.0001);
            color += clearcoatBRDF * radiance * NdotL * clearcoatAmount;
        }

        if (includeSpecular && sheen > 0.0) {
            color += preview_sheen_brdf(sheen, sheenTint, sheenRoughness, HdotV, metallic) * radiance * NdotL;
        }
    }

    return color;
}

static float3 preview_secondary_surface_radiance(PreviewHit hit,
                                                 float3 viewDirection,
                                                 constant RealisticPreviewTriangle* triangles,
                                                 constant RealisticPreviewBVHNode* nodes,
                                                 constant RealisticPreviewLight* lights,
                                                 constant RealisticPreviewUniforms& uniforms,
                                                 texture2d<float> materialTextureAtlas,
                                                 constant RealisticPreviewTextureRegion* materialTextureRegions,
                                                 uint materialTextureRegionCount,
                                                 sampler materialSampler,
                                                 uint sampleIndex,
                                                 uint pixelSeed) {
    bool isEmissive = hit.triangle.material.z > 0.5;
    bool lightingEnabled = hit.triangle.normalAndLighting.w > 0.5;
    if (isEmissive || !lightingEnabled) {
        return preview_unlit_surface_radiance(hit, materialTextureAtlas, materialTextureRegions, materialTextureRegionCount, materialSampler);
    }

    PreviewMaterialSample material = preview_material_sample(hit, materialTextureAtlas, materialTextureRegions, materialTextureRegionCount, materialSampler);
    float3 color = material.baseColor * max(uniforms.ambient.rgb, float3(0.0)) * material.ambientOcclusion;
    color += preview_direct_lighting(
        hit,
        material.baseColor,
        material.roughness,
        material.metallic,
        material.specularStrength,
        material.clearcoat,
        material.clearcoatRoughness,
        material.sheen,
        material.sheenTint,
        material.sheenRoughness,
        material.anisotropy,
        material.anisotropyRotation,
        material.normal,
        viewDirection,
        false,
        triangles,
        nodes,
        lights,
        uniforms,
        materialTextureAtlas,
        materialTextureRegions,
        materialTextureRegionCount,
        materialSampler,
        sampleIndex,
        pixelSeed
    );
    return color + material.emission;
}

static float3 preview_secondary_surface_radiance_metal_rt(PreviewHit hit,
                                                          float3 viewDirection,
                                                          constant RealisticPreviewTriangle* triangles,
                                                          constant uint* instancePrimitiveOffsets,
                                                          constant uint* primitiveTriangleIndices,
                                                          instance_acceleration_structure accelerationStructure,
                                                          constant RealisticPreviewLight* lights,
                                                          constant RealisticPreviewUniforms& uniforms,
                                                          texture2d<float> materialTextureAtlas,
                                                          constant RealisticPreviewTextureRegion* materialTextureRegions,
                                                          uint materialTextureRegionCount,
                                                          sampler materialSampler,
                                                          uint sampleIndex,
                                                          uint pixelSeed) {
    bool isEmissive = hit.triangle.material.z > 0.5;
    bool lightingEnabled = hit.triangle.normalAndLighting.w > 0.5;
    if (isEmissive || !lightingEnabled) {
        return preview_unlit_surface_radiance(hit, materialTextureAtlas, materialTextureRegions, materialTextureRegionCount, materialSampler);
    }

    PreviewMaterialSample material = preview_material_sample(hit, materialTextureAtlas, materialTextureRegions, materialTextureRegionCount, materialSampler);
    float3 color = material.baseColor * max(uniforms.ambient.rgb, float3(0.0)) * material.ambientOcclusion;
    color += preview_direct_lighting_metal_rt(
        hit,
        material.baseColor,
        material.roughness,
        material.metallic,
        material.specularStrength,
        material.clearcoat,
        material.clearcoatRoughness,
        material.sheen,
        material.sheenTint,
        material.sheenRoughness,
        material.anisotropy,
        material.anisotropyRotation,
        material.normal,
        viewDirection,
        false,
        triangles,
        instancePrimitiveOffsets,
        primitiveTriangleIndices,
        accelerationStructure,
        lights,
        uniforms,
        materialTextureAtlas,
        materialTextureRegions,
        materialTextureRegionCount,
        materialSampler,
        sampleIndex,
        pixelSeed
    );
    return color + material.emission;
}

// Preview-only glossy reflection approximation. Sample zero remains sharp for immediate feedback;
// later samples jitter one bounded ray around the mirror direction. This is intentionally cheaper
// than full GGX VNDF/PDF path sampling, which is tracked separately in the roadmap.
static float3 preview_sampled_reflection_direction(float3 mirrorDirection,
                                                float3 normal,
                                                float roughness,
                                                uint sampleIndex,
                                                uint pixelSeed) {
    float3 mirror = normalize(mirrorDirection);
    float resolvedRoughness = clamp(roughness, 0.04, 1.0);
    if (sampleIndex == 0u || resolvedRoughness <= 0.0401) {
        return mirror;
    }

    float3 tangent = preview_perpendicular(mirror);
    float3 bitangent = normalize(cross(mirror, tangent));
    float2 rotation = preview_hash2(pixelSeed * 3742761u + sampleIndex * 668265263u);
    float u = preview_fract(preview_halton(sampleIndex + 1u, 11u) + rotation.x);
    float v = preview_fract(preview_halton(sampleIndex + 1u, 13u) + rotation.y);
    float radius = sqrt(u) * resolvedRoughness * resolvedRoughness;
    float angle = 2.0 * pi * v;
    float3 candidate = normalize(mirror + tangent * (cos(angle) * radius) + bitangent * (sin(angle) * radius));
    return dot(candidate, normalize(normal)) > 0.0001 ? candidate : mirror;
}

static float3 preview_reflected_specular(PreviewHit hit,
                                         float3 baseColor,
                                         float roughness,
                                         float metallic,
                                         float specularStrength,
                                         float clearcoat,
                                         float clearcoatRoughness,
                                         float ambientOcclusion,
                                         float3 surfaceNormal,
                                         float3 viewDirection,
                                         constant RealisticPreviewTriangle* triangles,
                                         constant RealisticPreviewBVHNode* nodes,
                                         constant RealisticPreviewLight* lights,
                                         constant RealisticPreviewUniforms& uniforms,
                                         texture2d<float> materialTextureAtlas,
                                         constant RealisticPreviewTextureRegion* materialTextureRegions,
                                         uint materialTextureRegionCount,
                                         sampler materialSampler,
                                         uint sampleIndex,
                                         uint pixelSeed) {
    float clearcoatAmount = saturate(clearcoat);
    float resolvedClearcoatRoughness = clamp(clearcoatRoughness, 0.04, 1.0);
    bool hasBaseReflection = roughness < 0.98 && (specularStrength > 0.0 || metallic > 0.0);
    bool hasClearcoatReflection = clearcoatAmount > 0.0 && resolvedClearcoatRoughness < 0.98;
    if (!hasBaseReflection && !hasClearcoatReflection) {
        return float3(0.0);
    }

    float3 normal = normalize(surfaceNormal);
    float3 V = normalize(viewDirection);
    float NdotV = max(dot(normal, V), 0.0);
    if (NdotV <= 0.0) {
        return float3(0.0);
    }

    float resolvedRoughness = hasBaseReflection
        ? clamp(roughness, 0.04, 1.0)
        : resolvedClearcoatRoughness;
    if (hasBaseReflection && hasClearcoatReflection) {
        resolvedRoughness = min(resolvedRoughness, resolvedClearcoatRoughness);
    }
    float3 mirrorDirection = normalize(reflect(-V, normal));
    float3 reflectionDirection = preview_sampled_reflection_direction(
        mirrorDirection,
        normal,
        resolvedRoughness,
        sampleIndex,
        pixelSeed
    );
    if (dot(reflectionDirection, normal) <= 0.0001) {
        return float3(0.0);
    }

    float smoothness = max(1.0 - resolvedRoughness, 0.0);
    float3 F0 = mix(float3(0.08 * specularStrength), baseColor, metallic);
    float3 baseFresnel = hasBaseReflection ? fresnel_schlick(NdotV, F0) : float3(0.0);
    float baseWeight = hasBaseReflection ? smoothness * smoothness : 0.0;
    float clearcoatSmoothness = max(1.0 - resolvedClearcoatRoughness, 0.0);
    float3 clearcoatFresnel = hasClearcoatReflection ? fresnel_schlick(NdotV, float3(0.04)) : float3(0.0);
    float clearcoatWeight = hasClearcoatReflection ? clearcoatSmoothness * clearcoatSmoothness * clearcoatAmount : 0.0;
    float3 reflectionFactor = (baseFresnel * baseWeight + clearcoatFresnel * clearcoatWeight) * ambientOcclusion;
    if (max(max(reflectionFactor.x, reflectionFactor.y), reflectionFactor.z) <= 0.0001) {
        return float3(0.0);
    }

    uint triangleCount = (uint)round(uniforms.principalPointAndCounts.z);
    uint nodeCount = uniforms.acceleration.x;
    uint rootNodeIndex = uniforms.acceleration.y;
    PreviewHit reflectionHit = preview_intersect_scene(
        hit.position + reflectionDirection * 0.001,
        reflectionDirection,
        triangles,
        triangleCount,
        nodes,
        nodeCount,
        rootNodeIndex,
        INFINITY
    );
    float3 reflectedRadiance = reflectionHit.didHit
        ? preview_secondary_surface_radiance(
            reflectionHit,
            -reflectionDirection,
            triangles,
            nodes,
            lights,
            uniforms,
            materialTextureAtlas,
            materialTextureRegions,
            materialTextureRegionCount,
            materialSampler,
            sampleIndex,
            pixelSeed * 73u + 29u
        )
        : preview_background(reflectionDirection, uniforms);
    return reflectedRadiance * reflectionFactor;
}

static float3 preview_reflected_specular_metal_rt(PreviewHit hit,
                                                  float3 baseColor,
                                                  float roughness,
                                                  float metallic,
                                                  float specularStrength,
                                                  float clearcoat,
                                                  float clearcoatRoughness,
                                                  float ambientOcclusion,
                                                  float3 surfaceNormal,
                                                  float3 viewDirection,
                                                  constant RealisticPreviewTriangle* triangles,
                                                  constant uint* instancePrimitiveOffsets,
                                                  constant uint* primitiveTriangleIndices,
                                                  instance_acceleration_structure accelerationStructure,
                                                  constant RealisticPreviewLight* lights,
                                                  constant RealisticPreviewUniforms& uniforms,
                                                  texture2d<float> materialTextureAtlas,
                                                  constant RealisticPreviewTextureRegion* materialTextureRegions,
                                                  uint materialTextureRegionCount,
                                                  sampler materialSampler,
                                                  uint sampleIndex,
                                                  uint pixelSeed) {
    float clearcoatAmount = saturate(clearcoat);
    float resolvedClearcoatRoughness = clamp(clearcoatRoughness, 0.04, 1.0);
    bool hasBaseReflection = roughness < 0.98 && (specularStrength > 0.0 || metallic > 0.0);
    bool hasClearcoatReflection = clearcoatAmount > 0.0 && resolvedClearcoatRoughness < 0.98;
    if (!hasBaseReflection && !hasClearcoatReflection) {
        return float3(0.0);
    }

    float3 normal = normalize(surfaceNormal);
    float3 V = normalize(viewDirection);
    float NdotV = max(dot(normal, V), 0.0);
    if (NdotV <= 0.0) {
        return float3(0.0);
    }

    float resolvedRoughness = hasBaseReflection
        ? clamp(roughness, 0.04, 1.0)
        : resolvedClearcoatRoughness;
    if (hasBaseReflection && hasClearcoatReflection) {
        resolvedRoughness = min(resolvedRoughness, resolvedClearcoatRoughness);
    }
    float3 mirrorDirection = normalize(reflect(-V, normal));
    float3 reflectionDirection = preview_sampled_reflection_direction(
        mirrorDirection,
        normal,
        resolvedRoughness,
        sampleIndex,
        pixelSeed
    );
    if (dot(reflectionDirection, normal) <= 0.0001) {
        return float3(0.0);
    }

    float smoothness = max(1.0 - resolvedRoughness, 0.0);
    float3 F0 = mix(float3(0.08 * specularStrength), baseColor, metallic);
    float3 baseFresnel = hasBaseReflection ? fresnel_schlick(NdotV, F0) : float3(0.0);
    float baseWeight = hasBaseReflection ? smoothness * smoothness : 0.0;
    float clearcoatSmoothness = max(1.0 - resolvedClearcoatRoughness, 0.0);
    float3 clearcoatFresnel = hasClearcoatReflection ? fresnel_schlick(NdotV, float3(0.04)) : float3(0.0);
    float clearcoatWeight = hasClearcoatReflection ? clearcoatSmoothness * clearcoatSmoothness * clearcoatAmount : 0.0;
    float3 reflectionFactor = (baseFresnel * baseWeight + clearcoatFresnel * clearcoatWeight) * ambientOcclusion;
    if (max(max(reflectionFactor.x, reflectionFactor.y), reflectionFactor.z) <= 0.0001) {
        return float3(0.0);
    }

    uint triangleCount = (uint)round(uniforms.principalPointAndCounts.z);
    PreviewHit reflectionHit = preview_intersect_scene_metal_rt(
        hit.position + reflectionDirection * 0.001,
        reflectionDirection,
        triangles,
        triangleCount,
        instancePrimitiveOffsets,
        primitiveTriangleIndices,
        accelerationStructure,
        INFINITY
    );
    float3 reflectedRadiance = reflectionHit.didHit
        ? preview_secondary_surface_radiance_metal_rt(
            reflectionHit,
            -reflectionDirection,
            triangles,
            instancePrimitiveOffsets,
            primitiveTriangleIndices,
            accelerationStructure,
            lights,
            uniforms,
            materialTextureAtlas,
            materialTextureRegions,
            materialTextureRegionCount,
            materialSampler,
            sampleIndex,
            pixelSeed * 73u + 29u
        )
        : preview_background(reflectionDirection, uniforms);
    return reflectedRadiance * reflectionFactor;
}

static float3 preview_indirect_diffuse(PreviewHit hit,
                                       float3 baseColor,
                                       float metallic,
                                       float ambientOcclusion,
                                       float3 surfaceNormal,
                                       constant RealisticPreviewTriangle* triangles,
                                       constant RealisticPreviewBVHNode* nodes,
                                       constant RealisticPreviewLight* lights,
                                       constant RealisticPreviewUniforms& uniforms,
                                       texture2d<float> materialTextureAtlas,
                                       constant RealisticPreviewTextureRegion* materialTextureRegions,
                                       uint materialTextureRegionCount,
                                       sampler materialSampler,
                                       uint sampleIndex,
                                       uint pixelSeed) {
    constexpr float indirectDiffuseBounceIntensity = 0.35;
    float3 normal = normalize(surfaceNormal);
    float3 bounceDirection = preview_cosine_weighted_hemisphere_direction(normal, sampleIndex, pixelSeed);
    float3 bounceOrigin = hit.position + normal * 0.001;
    uint triangleCount = (uint)round(uniforms.principalPointAndCounts.z);
    uint nodeCount = uniforms.acceleration.x;
    uint rootNodeIndex = uniforms.acceleration.y;
    PreviewHit bounceHit = preview_intersect_scene(
        bounceOrigin,
        bounceDirection,
        triangles,
        triangleCount,
        nodes,
        nodeCount,
        rootNodeIndex,
        INFINITY
    );
    if (!bounceHit.didHit) {
        return float3(0.0);
    }

    PreviewMaterialSample bounceMaterial = preview_material_sample(bounceHit, materialTextureAtlas, materialTextureRegions, materialTextureRegionCount, materialSampler);
    bool bounceIsEmissive = bounceHit.triangle.material.z > 0.5;
    bool bounceLightingEnabled = bounceHit.triangle.normalAndLighting.w > 0.5;
    float3 bounceDirect = bounceIsEmissive || !bounceLightingEnabled
        ? bounceMaterial.baseColor
        : preview_direct_lighting(
            bounceHit,
            bounceMaterial.baseColor,
            bounceMaterial.roughness,
            bounceMaterial.metallic,
            bounceMaterial.specularStrength,
            bounceMaterial.clearcoat,
            bounceMaterial.clearcoatRoughness,
            bounceMaterial.sheen,
            bounceMaterial.sheenTint,
            bounceMaterial.sheenRoughness,
            bounceMaterial.anisotropy,
            bounceMaterial.anisotropyRotation,
            bounceMaterial.normal,
            -bounceDirection,
            false,
            triangles,
            nodes,
            lights,
            uniforms,
            materialTextureAtlas,
            materialTextureRegions,
            materialTextureRegionCount,
            materialSampler,
            sampleIndex,
            pixelSeed * 31u + 17u
        );
    float3 diffuseBaseColor = baseColor * (1.0 - metallic);
    return diffuseBaseColor * bounceDirect * indirectDiffuseBounceIntensity * ambientOcclusion;
}

static float3 preview_indirect_diffuse_metal_rt(PreviewHit hit,
                                                float3 baseColor,
                                                float metallic,
                                                float ambientOcclusion,
                                                float3 surfaceNormal,
                                                constant RealisticPreviewTriangle* triangles,
                                                constant uint* instancePrimitiveOffsets,
                                                constant uint* primitiveTriangleIndices,
                                                instance_acceleration_structure accelerationStructure,
                                                constant RealisticPreviewLight* lights,
                                                constant RealisticPreviewUniforms& uniforms,
                                                texture2d<float> materialTextureAtlas,
                                                constant RealisticPreviewTextureRegion* materialTextureRegions,
                                                uint materialTextureRegionCount,
                                                sampler materialSampler,
                                                uint sampleIndex,
                                                uint pixelSeed) {
    constexpr float indirectDiffuseBounceIntensity = 0.35;
    float3 normal = normalize(surfaceNormal);
    float3 bounceDirection = preview_cosine_weighted_hemisphere_direction(normal, sampleIndex, pixelSeed);
    float3 bounceOrigin = hit.position + normal * 0.001;
    uint triangleCount = (uint)round(uniforms.principalPointAndCounts.z);
    PreviewHit bounceHit = preview_intersect_scene_metal_rt(
        bounceOrigin,
        bounceDirection,
        triangles,
        triangleCount,
        instancePrimitiveOffsets,
        primitiveTriangleIndices,
        accelerationStructure,
        INFINITY
    );
    if (!bounceHit.didHit) {
        return float3(0.0);
    }

    PreviewMaterialSample bounceMaterial = preview_material_sample(bounceHit, materialTextureAtlas, materialTextureRegions, materialTextureRegionCount, materialSampler);
    bool bounceIsEmissive = bounceHit.triangle.material.z > 0.5;
    bool bounceLightingEnabled = bounceHit.triangle.normalAndLighting.w > 0.5;
    float3 bounceDirect = bounceIsEmissive || !bounceLightingEnabled
        ? bounceMaterial.baseColor
        : preview_direct_lighting_metal_rt(
            bounceHit,
            bounceMaterial.baseColor,
            bounceMaterial.roughness,
            bounceMaterial.metallic,
            bounceMaterial.specularStrength,
            bounceMaterial.clearcoat,
            bounceMaterial.clearcoatRoughness,
            bounceMaterial.sheen,
            bounceMaterial.sheenTint,
            bounceMaterial.sheenRoughness,
            bounceMaterial.anisotropy,
            bounceMaterial.anisotropyRotation,
            bounceMaterial.normal,
            -bounceDirection,
            false,
            triangles,
            instancePrimitiveOffsets,
            primitiveTriangleIndices,
            accelerationStructure,
            lights,
            uniforms,
            materialTextureAtlas,
            materialTextureRegions,
            materialTextureRegionCount,
            materialSampler,
            sampleIndex,
            pixelSeed * 31u + 17u
        );
    float3 diffuseBaseColor = baseColor * (1.0 - metallic);
    return diffuseBaseColor * bounceDirect * indirectDiffuseBounceIntensity * ambientOcclusion;
}

// Per-channel Beer-Lambert transmittance: at traveled == distance the result equals `color`.
// A non-finite or non-positive distance means no volume absorption.
static float3 preview_beer_lambert(float3 color, float distance, float traveled) {
    if (!isfinite(distance) || distance <= 0.0 || traveled <= 0.0) {
        return float3(1.0);
    }
    float exponent = traveled / distance;
    return pow(max(color, float3(1e-5)), float3(exponent));
}

// One refracted secondary ray for transparent (glass) materials: Snell refraction through the
// front interface, Beer-Lambert attenuation over the traversed segment, and Fresnel transmittance
// weighting. The Fresnel-reflected lobe is added by preview_reflected_specular.
static float3 preview_transmitted_refraction(PreviewHit hit,
                                             float3 surfaceNormal,
                                             float3 viewDirection,
                                             constant RealisticPreviewTriangle* triangles,
                                             constant RealisticPreviewBVHNode* nodes,
                                             constant RealisticPreviewLight* lights,
                                             constant RealisticPreviewUniforms& uniforms,
                                             texture2d<float> materialTextureAtlas,
                                             constant RealisticPreviewTextureRegion* materialTextureRegions,
                                             uint materialTextureRegionCount,
                                             sampler materialSampler,
                                             uint sampleIndex,
                                             uint pixelSeed) {
    float3 normal = normalize(surfaceNormal);
    float3 V = normalize(viewDirection);
    float NdotV = max(dot(normal, V), 0.0);
    float ior = max(hit.triangle.transmission.y, 1.0001);
    float r0 = (ior - 1.0) / (ior + 1.0);
    r0 = r0 * r0;
    float3 transmitWeight = max(float3(1.0) - fresnel_schlick(NdotV, float3(r0)), float3(0.0));

    float3 refractDir = refract(-V, normal, 1.0 / ior);
    if (dot(refractDir, refractDir) < 1e-6) {
        refractDir = -V; // TIR at entry is impossible for eta < 1; degrade to straight-through.
    }
    refractDir = normalize(refractDir);

    uint triangleCount = (uint)round(uniforms.principalPointAndCounts.z);
    uint nodeCount = uniforms.acceleration.x;
    uint rootNodeIndex = uniforms.acceleration.y;
    PreviewHit refractionHit = preview_intersect_scene(
        hit.position - normal * 0.001,
        refractDir,
        triangles,
        triangleCount,
        nodes,
        nodeCount,
        rootNodeIndex,
        INFINITY
    );
    float3 transmitted;
    float traveled;
    if (refractionHit.didHit) {
        transmitted = preview_secondary_surface_radiance(
            refractionHit,
            -refractDir,
            triangles,
            nodes,
            lights,
            uniforms,
            materialTextureAtlas,
            materialTextureRegions,
            materialTextureRegionCount,
            materialSampler,
            sampleIndex,
            pixelSeed * 97u + 41u
        );
        traveled = refractionHit.distance;
    } else {
        transmitted = preview_background(refractDir, uniforms);
        traveled = max(hit.triangle.transmission.z, 0.0);
    }
    float3 attenuation = preview_beer_lambert(
        max(hit.triangle.attenuationAndSubsurface.rgb, float3(0.0)),
        hit.triangle.transmission.w,
        traveled
    );
    return transmitted * attenuation * transmitWeight;
}

static float3 preview_transmitted_refraction_metal_rt(PreviewHit hit,
                                                      float3 surfaceNormal,
                                                      float3 viewDirection,
                                                      constant RealisticPreviewTriangle* triangles,
                                                      constant uint* instancePrimitiveOffsets,
                                                      constant uint* primitiveTriangleIndices,
                                                      instance_acceleration_structure accelerationStructure,
                                                      constant RealisticPreviewLight* lights,
                                                      constant RealisticPreviewUniforms& uniforms,
                                                      texture2d<float> materialTextureAtlas,
                                                      constant RealisticPreviewTextureRegion* materialTextureRegions,
                                                      uint materialTextureRegionCount,
                                                      sampler materialSampler,
                                                      uint sampleIndex,
                                                      uint pixelSeed) {
    float3 normal = normalize(surfaceNormal);
    float3 V = normalize(viewDirection);
    float NdotV = max(dot(normal, V), 0.0);
    float ior = max(hit.triangle.transmission.y, 1.0001);
    float r0 = (ior - 1.0) / (ior + 1.0);
    r0 = r0 * r0;
    float3 transmitWeight = max(float3(1.0) - fresnel_schlick(NdotV, float3(r0)), float3(0.0));

    float3 refractDir = refract(-V, normal, 1.0 / ior);
    if (dot(refractDir, refractDir) < 1e-6) {
        refractDir = -V;
    }
    refractDir = normalize(refractDir);

    uint triangleCount = (uint)round(uniforms.principalPointAndCounts.z);
    PreviewHit refractionHit = preview_intersect_scene_metal_rt(
        hit.position - normal * 0.001,
        refractDir,
        triangles,
        triangleCount,
        instancePrimitiveOffsets,
        primitiveTriangleIndices,
        accelerationStructure,
        INFINITY
    );
    float3 transmitted;
    float traveled;
    if (refractionHit.didHit) {
        transmitted = preview_secondary_surface_radiance_metal_rt(
            refractionHit,
            -refractDir,
            triangles,
            instancePrimitiveOffsets,
            primitiveTriangleIndices,
            accelerationStructure,
            lights,
            uniforms,
            materialTextureAtlas,
            materialTextureRegions,
            materialTextureRegionCount,
            materialSampler,
            sampleIndex,
            pixelSeed * 97u + 41u
        );
        traveled = refractionHit.distance;
    } else {
        transmitted = preview_background(refractDir, uniforms);
        traveled = max(hit.triangle.transmission.z, 0.0);
    }
    float3 attenuation = preview_beer_lambert(
        max(hit.triangle.attenuationAndSubsurface.rgb, float3(0.0)),
        hit.triangle.transmission.w,
        traveled
    );
    return transmitted * attenuation * transmitWeight;
}

static float3 preview_shade(PreviewHit hit,
                            PreviewMaterialSample material,
                            float3 viewDirection,
                            constant RealisticPreviewTriangle* triangles,
                            constant RealisticPreviewBVHNode* nodes,
                            constant RealisticPreviewLight* lights,
                            constant RealisticPreviewUniforms& uniforms,
                            texture2d<float> materialTextureAtlas,
                            constant RealisticPreviewTextureRegion* materialTextureRegions,
                            uint materialTextureRegionCount,
                            sampler materialSampler,
                            uint sampleIndex,
                            uint pixelSeed) {
    float3 baseColor = material.baseColor;
    float roughness = material.roughness;
    float metallic = material.metallic;
    float specularStrength = material.specularStrength;
    bool isEmissive = hit.triangle.material.z > 0.5;
    bool lightingEnabled = hit.triangle.normalAndLighting.w > 0.5;
    if (isEmissive || !lightingEnabled) {
        return baseColor + material.emission;
    }

    float3 opaque = baseColor * max(uniforms.ambient.rgb, float3(0.0)) * material.ambientOcclusion;
    opaque += preview_direct_lighting(
        hit,
        baseColor,
        roughness,
        metallic,
        specularStrength,
        material.clearcoat,
        material.clearcoatRoughness,
        material.sheen,
        material.sheenTint,
        material.sheenRoughness,
        material.anisotropy,
        material.anisotropyRotation,
        material.normal,
        viewDirection,
        true,
        triangles,
        nodes,
        lights,
        uniforms,
        materialTextureAtlas,
        materialTextureRegions,
        materialTextureRegionCount,
        materialSampler,
        sampleIndex,
        pixelSeed
    );
    opaque += preview_indirect_diffuse(
        hit,
        baseColor,
        metallic,
        material.ambientOcclusion,
        material.normal,
        triangles,
        nodes,
        lights,
        uniforms,
        materialTextureAtlas,
        materialTextureRegions,
        materialTextureRegionCount,
        materialSampler,
        sampleIndex,
        pixelSeed
    );

    float transmission = saturate(hit.triangle.transmission.x);
    float3 color = opaque;
    if (transmission > 0.0) {
        float3 transmitted = preview_transmitted_refraction(
            hit,
            material.normal,
            viewDirection,
            triangles,
            nodes,
            lights,
            uniforms,
            materialTextureAtlas,
            materialTextureRegions,
            materialTextureRegionCount,
            materialSampler,
            sampleIndex,
            pixelSeed
        );
        color = mix(opaque, transmitted, transmission);
    }
    color += preview_reflected_specular(
        hit,
        baseColor,
        roughness,
        metallic,
        specularStrength,
        material.clearcoat,
        material.clearcoatRoughness,
        material.ambientOcclusion,
        material.normal,
        viewDirection,
        triangles,
        nodes,
        lights,
        uniforms,
        materialTextureAtlas,
        materialTextureRegions,
        materialTextureRegionCount,
        materialSampler,
        sampleIndex,
        pixelSeed
    );
    return color + material.emission;
}

static float3 preview_shade_metal_rt(PreviewHit hit,
                                     PreviewMaterialSample material,
                                     float3 viewDirection,
                                     constant RealisticPreviewTriangle* triangles,
                                     constant RealisticPreviewBVHNode* nodes,
                                     constant uint* instancePrimitiveOffsets,
                                     constant uint* primitiveTriangleIndices,
                                     instance_acceleration_structure accelerationStructure,
                                     constant RealisticPreviewLight* lights,
                                     constant RealisticPreviewUniforms& uniforms,
                                     texture2d<float> materialTextureAtlas,
                                     constant RealisticPreviewTextureRegion* materialTextureRegions,
                                     uint materialTextureRegionCount,
                                     sampler materialSampler,
                                     uint sampleIndex,
                                     uint pixelSeed) {
    float3 baseColor = material.baseColor;
    float roughness = material.roughness;
    float metallic = material.metallic;
    float specularStrength = material.specularStrength;
    bool isEmissive = hit.triangle.material.z > 0.5;
    bool lightingEnabled = hit.triangle.normalAndLighting.w > 0.5;
    if (isEmissive || !lightingEnabled) {
        return baseColor + material.emission;
    }

    float3 opaque = baseColor * max(uniforms.ambient.rgb, float3(0.0)) * material.ambientOcclusion;
    opaque += preview_direct_lighting_metal_rt(
        hit,
        baseColor,
        roughness,
        metallic,
        specularStrength,
        material.clearcoat,
        material.clearcoatRoughness,
        material.sheen,
        material.sheenTint,
        material.sheenRoughness,
        material.anisotropy,
        material.anisotropyRotation,
        material.normal,
        viewDirection,
        true,
        triangles,
        instancePrimitiveOffsets,
        primitiveTriangleIndices,
        accelerationStructure,
        lights,
        uniforms,
        materialTextureAtlas,
        materialTextureRegions,
        materialTextureRegionCount,
        materialSampler,
        sampleIndex,
        pixelSeed
    );
    opaque += preview_indirect_diffuse_metal_rt(
        hit,
        baseColor,
        metallic,
        material.ambientOcclusion,
        material.normal,
        triangles,
        instancePrimitiveOffsets,
        primitiveTriangleIndices,
        accelerationStructure,
        lights,
        uniforms,
        materialTextureAtlas,
        materialTextureRegions,
        materialTextureRegionCount,
        materialSampler,
        sampleIndex,
        pixelSeed
    );

    float transmission = saturate(hit.triangle.transmission.x);
    float3 color = opaque;
    if (transmission > 0.0) {
        float3 transmitted = preview_transmitted_refraction_metal_rt(
            hit,
            material.normal,
            viewDirection,
            triangles,
            instancePrimitiveOffsets,
            primitiveTriangleIndices,
            accelerationStructure,
            lights,
            uniforms,
            materialTextureAtlas,
            materialTextureRegions,
            materialTextureRegionCount,
            materialSampler,
            sampleIndex,
            pixelSeed
        );
        color = mix(opaque, transmitted, transmission);
    }
    color += preview_reflected_specular_metal_rt(
        hit,
        baseColor,
        roughness,
        metallic,
        specularStrength,
        material.clearcoat,
        material.clearcoatRoughness,
        material.ambientOcclusion,
        material.normal,
        viewDirection,
        triangles,
        instancePrimitiveOffsets,
        primitiveTriangleIndices,
        accelerationStructure,
        lights,
        uniforms,
        materialTextureAtlas,
        materialTextureRegions,
        materialTextureRegionCount,
        materialSampler,
        sampleIndex,
        pixelSeed
    );
    return color + material.emission;
}

static float preview_luminance(float3 color) {
    return dot(color, float3(0.2126, 0.7152, 0.0722));
}

static float3 preview_firefly_clamp(float3 color) {
    float3 safeColor = max(color, float3(0.0));
    float luminance = preview_luminance(safeColor);
    float maximumLuminance = 24.0;
    if (luminance <= maximumLuminance) {
        return safeColor;
    }
    return safeColor * (maximumLuminance / max(luminance, 0.0001));
}

static float3 preview_bloom_extract(float3 color) {
    float3 safeColor = max(color, float3(0.0));
    float luminance = preview_luminance(safeColor);
    float weight = smoothstep(1.2, 8.0, luminance) * 0.06;
    return safeColor * weight;
}

static uint2 preview_clamped_coord(uint2 coord, int2 offset, uint width, uint height) {
    int2 maximum = int2(int(width) - 1, int(height) - 1);
    int2 resolved = clamp(int2(coord) + offset, int2(0), maximum);
    return uint2(resolved);
}

// Resolve one accumulated HDR sample buffer into display output. The filter keeps edges stable by
// rejecting neighbours whose packed normal/depth attributes do not match the center pixel closely.
kernel void realistic_preview_resolve(texture2d<float, access::write> output [[texture(0)]],
                                      texture2d<float, access::read> accumulation [[texture(1)]],
                                      texture2d<float, access::read> attributes [[texture(2)]],
                                      constant RealisticPreviewUniforms& uniforms [[buffer(0)]],
                                      uint2 tid [[thread_position_in_grid]]) {
    uint width = output.get_width();
    uint height = output.get_height();
    if (tid.x >= width || tid.y >= height) {
        return;
    }

    float3 centerColor = max(accumulation.read(tid).rgb, float3(0.0));
    float4 centerAttributes = attributes.read(tid);
    float3 centerNormal = centerAttributes.xyz;
    float centerDepth = centerAttributes.w;
    float3 resolvedColor = centerColor;
    uint sampleIndex = uniforms.accumulation.x;
    float denoiseStrength = saturate(uniforms.viewOptions.z);
    if (sampleIndex > 0u && sampleIndex < 96u && centerDepth >= 0.0 && denoiseStrength > 0.0) {
        float centerLuminance = preview_luminance(centerColor);
        float colorSigma = mix(0.22, 0.08, saturate(float(sampleIndex) / 64.0));
        float depthSigma = max(centerDepth * 0.015, 0.02);
        float3 weightedColor = centerColor;
        float weightSum = 1.0;

        for (int y = -1; y <= 1; ++y) {
            for (int x = -1; x <= 1; ++x) {
                if (x == 0 && y == 0) {
                    continue;
                }

                int2 offset = int2(x, y);
                uint2 sampleCoord = preview_clamped_coord(tid, offset, width, height);
                float3 sampleColor = max(accumulation.read(sampleCoord).rgb, float3(0.0));
                float4 sampleAttributes = attributes.read(sampleCoord);
                float sampleDepth = sampleAttributes.w;
                if (sampleDepth < 0.0) {
                    continue;
                }

                float luminanceDelta = abs(preview_luminance(sampleColor) - centerLuminance);
                float normalAgreement = saturate(dot(centerNormal, sampleAttributes.xyz));
                float depthDelta = abs(sampleDepth - centerDepth);
                float spatialWeight = (x == 0 || y == 0) ? 0.70 : 0.45;
                float colorWeight = 1.0 / (1.0 + luminanceDelta / max(colorSigma, 0.001));
                float normalWeight = normalAgreement * normalAgreement;
                float depthWeight = 1.0 / (1.0 + depthDelta / depthSigma);
                float weight = spatialWeight * colorWeight * normalWeight * depthWeight;
                weightedColor += sampleColor * weight;
                weightSum += weight;
            }
        }

        float3 filteredColor = weightedColor / max(weightSum, 0.0001);
        resolvedColor = mix(centerColor, filteredColor, denoiseStrength);
    }

    float3 bloomColor = preview_bloom_extract(centerColor) * 0.35;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            if (x == 0 && y == 0) {
                continue;
            }

            uint2 sampleCoord = preview_clamped_coord(tid, int2(x, y), width, height);
            float3 sampleColor = max(accumulation.read(sampleCoord).rgb, float3(0.0));
            float spatialWeight = (x == 0 || y == 0) ? 0.08 : 0.05;
            bloomColor += preview_bloom_extract(sampleColor) * spatialWeight;
        }
    }
    resolvedColor += bloomColor;

    output.write(float4(preview_apply_view_transform(resolvedColor, uniforms), 1.0), tid);
}

struct RealisticPreviewDepthOut {
    float4 position [[position]];
    float2 uv;
};

struct RealisticPreviewDepthFragmentOut {
    float depth [[depth(any)]];
};

vertex RealisticPreviewDepthOut v_realistic_preview_depth_fullscreen(uint vertexID [[vertex_id]]) {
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

    RealisticPreviewDepthOut out;
    out.position = float4(positions[vertexID], 0.0, 1.0);
    out.uv = uvs[vertexID];
    return out;
}

fragment RealisticPreviewDepthFragmentOut f_realistic_preview_depth(
    RealisticPreviewDepthOut in [[stage_in]],
    texture2d<float, access::read> attributes [[texture(0)]],
    constant RealisticPreviewUniforms& uniforms [[buffer(0)]]
) {
    RealisticPreviewDepthFragmentOut out;
    float2 sourceSize = max(uniforms.viewport.xy, float2(1.0));
    float2 uv = clamp(in.uv, float2(0.0), float2(1.0));
    float2 sourcePixel = min(floor(uv * sourceSize), sourceSize - 1.0);
    uint2 sourceCoord = uint2(sourcePixel);
    float hitDistance = attributes.read(sourceCoord).w;
    if (hitDistance < 0.0) {
        out.depth = 1.0;
        return out;
    }

    uint sampleIndex = uniforms.accumulation.x;
    float2 pixel = sourcePixel + 0.5 + preview_pixel_jitter(sampleIndex);
    float2 ndc = float2(pixel.x / uniforms.viewport.x, pixel.y / uniforms.viewport.y) * 2.0 - 1.0;
    ndc.y = -ndc.y;
    float viewX = (ndc.x + uniforms.principalPointAndCounts.x) * uniforms.viewport.z * uniforms.viewport.w;
    float viewY = (ndc.y + uniforms.principalPointAndCounts.y) * uniforms.viewport.z;
    float3 direction = normalize(
        uniforms.cameraForward.xyz
            + uniforms.cameraRight.xyz * viewX
            + uniforms.cameraUp.xyz * viewY
    );
    float3 worldPosition = uniforms.cameraPosition.xyz + direction * hitDistance;
    float4 clipPosition = uniforms.viewProjection * float4(worldPosition, 1.0);
    if (clipPosition.w <= 0.0) {
        out.depth = 1.0;
        return out;
    }
    out.depth = saturate(clipPosition.z / clipPosition.w);
    return out;
}

// One progressive sample pass. Each dispatch computes primary visibility, direct lighting, hard or
// jittered shadow rays, one diffuse bounce, and writes the next accumulation texture; the render
// thread later resolves the fully-written texture to avoid presenting partial sample data.
kernel void realistic_preview_first_hit(texture2d<float, access::read> previousAccumulation [[texture(0)]],
                                        texture2d<float, access::write> nextAccumulation [[texture(1)]],
                                        texture2d<float, access::write> attributes [[texture(2)]],
                                        constant RealisticPreviewTriangle* triangles [[buffer(0)]],
                                        constant RealisticPreviewLight* lights [[buffer(1)]],
                                        constant RealisticPreviewUniforms& uniforms [[buffer(2)]],
                                        constant RealisticPreviewBVHNode* nodes [[buffer(3)]],
                                        texture2d<float> materialTextureAtlas [[texture(3)]],
                                        constant RealisticPreviewTextureRegion* materialTextureRegions [[buffer(7)]],
                                        sampler materialSampler [[sampler(0)]],
                                        uint2 tid [[thread_position_in_grid]]) {
    uint width = nextAccumulation.get_width();
    uint height = nextAccumulation.get_height();
    if (tid.x >= width || tid.y >= height) {
        return;
    }

    uint sampleIndex = uniforms.accumulation.x;
    float2 pixel = float2(tid) + 0.5 + preview_pixel_jitter(sampleIndex);
    float2 ndc = float2(pixel.x / uniforms.viewport.x, pixel.y / uniforms.viewport.y) * 2.0 - 1.0;
    ndc.y = -ndc.y;
    float viewX = (ndc.x + uniforms.principalPointAndCounts.x) * uniforms.viewport.z * uniforms.viewport.w;
    float viewY = (ndc.y + uniforms.principalPointAndCounts.y) * uniforms.viewport.z;
    float3 origin = uniforms.cameraPosition.xyz;
    float3 direction = normalize(uniforms.cameraForward.xyz + uniforms.cameraRight.xyz * viewX + uniforms.cameraUp.xyz * viewY);
    uint triangleCount = (uint)round(uniforms.principalPointAndCounts.z);
    uint nodeCount = uniforms.acceleration.x;
    uint rootNodeIndex = uniforms.acceleration.y;
    uint materialTextureRegionCount = uniforms.accumulation.y;

    float3 color;
    float3 hitNormal = float3(0.0);
    float hitDistance = -1.0;
    if (triangleCount == 0) {
        color = preview_background(direction, uniforms);
    } else {
        PreviewHit hit = preview_intersect_scene(
            origin,
            direction,
            triangles,
            triangleCount,
            nodes,
            nodeCount,
            rootNodeIndex,
            INFINITY
        );
        if (hit.didHit) {
            bool isEmissive = hit.triangle.material.z > 0.5;
            bool lightingEnabled = hit.triangle.normalAndLighting.w > 0.5;
            if (isEmissive || !lightingEnabled) {
                color = preview_unlit_surface_radiance(hit, materialTextureAtlas, materialTextureRegions, materialTextureRegionCount, materialSampler);
                hitNormal = normalize(hit.normal);
            } else {
                PreviewMaterialSample material = preview_material_sample(hit, materialTextureAtlas, materialTextureRegions, materialTextureRegionCount, materialSampler);
                color = preview_shade(
                    hit,
                    material,
                    -direction,
                    triangles,
                    nodes,
                    lights,
                    uniforms,
                    materialTextureAtlas,
                    materialTextureRegions,
                    materialTextureRegionCount,
                    materialSampler,
                    sampleIndex,
                    tid.x + tid.y * width
                );
                hitNormal = normalize(material.normal);
            }
            hitDistance = hit.distance;
        } else {
            color = preview_background(direction, uniforms);
        }
    }

    color = preview_apply_volumetric_medium(color, origin, direction, hitDistance, lights, uniforms);
    color = preview_firefly_clamp(color);

    float3 accumulatedColor = color;
    if (sampleIndex > 0u) {
        float previousWeight = float(sampleIndex);
        float3 previousColor = max(previousAccumulation.read(tid).rgb, float3(0.0));
        accumulatedColor = (previousColor * previousWeight + color) / (previousWeight + 1.0);
    }

    nextAccumulation.write(float4(accumulatedColor, 1.0), tid);
    attributes.write(float4(hitNormal, hitDistance), tid);
}

// Metal RT traversal path. It resolves camera hits, direct-light visibility, reflected specular
// rays, and the one diffuse bounce through the TLAS.
kernel void realistic_preview_metal_rt_first_hit(texture2d<float, access::read> previousAccumulation [[texture(0)]],
                                                 texture2d<float, access::write> nextAccumulation [[texture(1)]],
                                                 texture2d<float, access::write> attributes [[texture(2)]],
                                                 constant RealisticPreviewTriangle* triangles [[buffer(0)]],
                                                 constant RealisticPreviewLight* lights [[buffer(1)]],
                                                 constant RealisticPreviewUniforms& uniforms [[buffer(2)]],
                                                 constant RealisticPreviewBVHNode* nodes [[buffer(3)]],
                                                 constant uint* instancePrimitiveOffsets [[buffer(4)]],
                                                 constant uint* primitiveTriangleIndices [[buffer(5)]],
                                                 instance_acceleration_structure accelerationStructure [[buffer(6)]],
                                                 texture2d<float> materialTextureAtlas [[texture(3)]],
                                                 constant RealisticPreviewTextureRegion* materialTextureRegions [[buffer(7)]],
                                                 sampler materialSampler [[sampler(0)]],
                                                 uint2 tid [[thread_position_in_grid]]) {
    uint width = nextAccumulation.get_width();
    uint height = nextAccumulation.get_height();
    if (tid.x >= width || tid.y >= height) {
        return;
    }

    uint sampleIndex = uniforms.accumulation.x;
    float2 pixel = float2(tid) + 0.5 + preview_pixel_jitter(sampleIndex);
    float2 ndc = float2(pixel.x / uniforms.viewport.x, pixel.y / uniforms.viewport.y) * 2.0 - 1.0;
    ndc.y = -ndc.y;
    float viewX = (ndc.x + uniforms.principalPointAndCounts.x) * uniforms.viewport.z * uniforms.viewport.w;
    float viewY = (ndc.y + uniforms.principalPointAndCounts.y) * uniforms.viewport.z;
    float3 origin = uniforms.cameraPosition.xyz;
    float3 direction = normalize(uniforms.cameraForward.xyz + uniforms.cameraRight.xyz * viewX + uniforms.cameraUp.xyz * viewY);
    uint triangleCount = (uint)round(uniforms.principalPointAndCounts.z);
    uint materialTextureRegionCount = uniforms.accumulation.y;

    float3 color;
    float3 hitNormal = float3(0.0);
    float hitDistance = -1.0;
    if (triangleCount == 0) {
        color = preview_background(direction, uniforms);
    } else {
        PreviewHit hit = preview_intersect_scene_metal_rt(
            origin,
            direction,
            triangles,
            triangleCount,
            instancePrimitiveOffsets,
            primitiveTriangleIndices,
            accelerationStructure,
            INFINITY
        );
        if (hit.didHit) {
            bool isEmissive = hit.triangle.material.z > 0.5;
            bool lightingEnabled = hit.triangle.normalAndLighting.w > 0.5;
            if (isEmissive || !lightingEnabled) {
                color = preview_unlit_surface_radiance(hit, materialTextureAtlas, materialTextureRegions, materialTextureRegionCount, materialSampler);
                hitNormal = normalize(hit.normal);
            } else {
                PreviewMaterialSample material = preview_material_sample(hit, materialTextureAtlas, materialTextureRegions, materialTextureRegionCount, materialSampler);
                color = preview_shade_metal_rt(
                    hit,
                    material,
                    -direction,
                    triangles,
                    nodes,
                    instancePrimitiveOffsets,
                    primitiveTriangleIndices,
                    accelerationStructure,
                    lights,
                    uniforms,
                    materialTextureAtlas,
                    materialTextureRegions,
                    materialTextureRegionCount,
                    materialSampler,
                    sampleIndex,
                    tid.x + tid.y * width
                );
                hitNormal = normalize(material.normal);
            }
            hitDistance = hit.distance;
        } else {
            color = preview_background(direction, uniforms);
        }
    }

    color = preview_apply_volumetric_medium(color, origin, direction, hitDistance, lights, uniforms);
    color = preview_firefly_clamp(color);

    float3 accumulatedColor = color;
    if (sampleIndex > 0u) {
        float previousWeight = float(sampleIndex);
        float3 previousColor = max(previousAccumulation.read(tid).rgb, float3(0.0));
        accumulatedColor = (previousColor * previousWeight + color) / (previousWeight + 1.0);
    }

    nextAccumulation.write(float4(accumulatedColor, 1.0), tid);
    attributes.write(float4(hitNormal, hitDistance), tid);
}
