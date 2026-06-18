#include "ShaderCommon.h"

constant uint previewToneMappingReinhard = 1;
constant uint previewToneMappingACESApproximation = 2;

struct RealisticPreviewTriangle {
    float4 v0;
    float4 v1;
    float4 v2;
    float4 normalAndLighting;
    float4 baseColorAndRoughness;
    float4 material;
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
};

struct PreviewHit {
    float distance;
    float3 position;
    float3 normal;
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

static bool preview_intersect_triangle(float3 origin,
                                       float3 direction,
                                       RealisticPreviewTriangle triangle,
                                       thread float& distance) {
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
                                        RealisticPreviewTriangle triangle) {
    float3 normal = normalize(triangle.normalAndLighting.xyz);
    if (dot(normal, direction) > 0.0) {
        normal = -normal;
    }
    hit.distance = distance;
    hit.position = origin + direction * distance;
    hit.normal = normal;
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
    hit.triangle = triangles[0];
    hit.didHit = false;

    for (uint i = 0; i < triangleCount; ++i) {
        float candidateDistance = hit.distance;
        RealisticPreviewTriangle triangle = triangles[i];
        if (preview_intersect_triangle(origin, direction, triangle, candidateDistance)) {
            preview_accept_triangle_hit(hit, origin, direction, candidateDistance, triangle);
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
                RealisticPreviewTriangle triangle = triangles[triangleIndex];
                if (preview_intersect_triangle(origin, direction, triangle, candidateDistance)) {
                    preview_accept_triangle_hit(hit, origin, direction, candidateDistance, triangle);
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

static float preview_shadow_visibility(float3 position,
                                       float3 normal,
                                       float3 lightDirection,
                                       float maxDistance,
                                       constant RealisticPreviewTriangle* triangles,
                                       uint triangleCount,
                                       constant RealisticPreviewBVHNode* nodes,
                                       uint nodeCount,
                                       uint rootNodeIndex) {
    float3 origin = position + normal * 0.001;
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

static float3 preview_shade(PreviewHit hit,
                            float3 viewDirection,
                            constant RealisticPreviewTriangle* triangles,
                            constant RealisticPreviewBVHNode* nodes,
                            constant RealisticPreviewLight* lights,
                            constant RealisticPreviewUniforms& uniforms) {
    float3 baseColor = max(hit.triangle.baseColorAndRoughness.rgb, float3(0.0));
    float roughness = clamp(hit.triangle.baseColorAndRoughness.w, 0.04, 1.0);
    float metallic = saturate(hit.triangle.material.x);
    float specularStrength = max(hit.triangle.material.y, 0.0);
    bool isEmissive = hit.triangle.material.z > 0.5;
    bool lightingEnabled = hit.triangle.normalAndLighting.w > 0.5;
    if (isEmissive || !lightingEnabled) {
        return baseColor;
    }

    float3 normal = normalize(hit.normal);
    float3 V = normalize(viewDirection);
    float NdotV = max(dot(normal, V), 0.0001);
    float3 F0 = mix(float3(0.08 * specularStrength), baseColor, metallic);
    float3 color = baseColor * max(uniforms.ambient.rgb, float3(0.0));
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
            L = normalize(-light.directionAndRange.xyz);
        } else {
            float3 toLight = light.positionAndType.xyz - hit.position;
            float distanceToLight = length(toLight);
            L = distanceToLight > 0.0001 ? toLight / distanceToLight : float3(0.0, 1.0, 0.0);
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
        float NdotH = max(dot(normal, H), 0.0);
        float HdotV = max(dot(H, V), 0.0);
        float D = distribution_ggx(NdotH, roughness);
        float G = geometry_smith(NdotV, NdotL, roughness);
        float3 F = fresnel_schlick(HdotV, F0);
        float3 specularBRDF = (D * G * F) / max(4.0 * NdotV * NdotL, 0.0001);
        float3 kD = (1.0 - F) * (1.0 - metallic);
        float3 diffuseBRDF = kD * baseColor / pi;
        color += (diffuseBRDF + specularBRDF) * radiance * NdotL;
    }

    return color;
}

kernel void realistic_preview_first_hit(texture2d<float, access::write> output [[texture(0)]],
                                        texture2d<float, access::read> previousAccumulation [[texture(1)]],
                                        texture2d<float, access::write> nextAccumulation [[texture(2)]],
                                        constant RealisticPreviewTriangle* triangles [[buffer(0)]],
                                        constant RealisticPreviewLight* lights [[buffer(1)]],
                                        constant RealisticPreviewUniforms& uniforms [[buffer(2)]],
                                        constant RealisticPreviewBVHNode* nodes [[buffer(3)]],
                                        uint2 tid [[thread_position_in_grid]]) {
    uint width = output.get_width();
    uint height = output.get_height();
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

    float3 color;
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
            color = preview_shade(hit, -direction, triangles, nodes, lights, uniforms);
        } else {
            color = preview_background(direction, uniforms);
        }
    }

    float3 accumulatedColor = color;
    if (sampleIndex > 0u) {
        float previousWeight = float(sampleIndex);
        float3 previousColor = max(previousAccumulation.read(tid).rgb, float3(0.0));
        accumulatedColor = (previousColor * previousWeight + color) / (previousWeight + 1.0);
    }

    nextAccumulation.write(float4(accumulatedColor, 1.0), tid);
    output.write(float4(preview_apply_view_transform(accumulatedColor, uniforms), 1.0), tid);
}
