#pragma once
#include "PathTracerTypes.h"
#include "PathTracerSampling.h"
using namespace raytracing;

/// Möller–Trumbore, with an explicit near cutoff. `minDistance` is what lets the alpha-cutout
/// re-trace resume *past* a rejected hit without moving the ray origin — moving it loses precision at
/// large scene coordinates and the ray then re-hits the surface it just skipped.
static inline bool preview_intersect_triangle(float3 origin,
                                       float3 direction,
                                       PathTracerTriangle triangle,
                                       thread float& distance,
                                       thread float2& barycentricUV,
                                       float minDistance = 0.0001) {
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
    if (resolvedDistance < minDistance || resolvedDistance >= distance) {
        return false;
    }

    distance = resolvedDistance;
    barycentricUV = float2(u, v);
    return true;
}

static inline bool preview_intersect_aabb_axis(float origin,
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

static inline bool preview_intersect_aabb(float3 origin,
                                   float3 direction,
                                   PathTracerBVHNode node,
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

// One `VertexTangent`: three 10-bit and one 2-bit signed normalized values, x in the low bits.
static inline float4 pt_unpack_vertex_tangent(uint packed) {
    int3 components = int3(int(packed << 22) >> 22, int(packed << 12) >> 22, int(packed << 2) >> 22);
    return float4(max(float3(components) / 511.0, float3(-1.0)), max(float(int(packed) >> 30), -1.0));
}

// Where the smooth surface the vertex normals describe passes at `position` on `triangle`, never below the
// facet: the Phong-tessellation estimate, which projects the point onto each vertex's tangent plane and blends
// by the barycentrics. A vertex whose plane lies below the point — a concave surface — contributes nothing
// (Hanika, "Hacking the Shadow Terminator", Ray Tracing Gems II): the smooth surface is under the facet
// there, and a ray that left from it would meet the facet from inside. A vertex packed with the face normal
// contributes no displacement, so flat-shaded and fine meshes are untouched. The displacement is clamped
// to a fraction of the triangle's size so a bad normal cannot throw the origin away.
// `geometricNormal` faces the side the ray arrives from.
static inline float3 pt_smooth_surface_position(float3 position,
                                                float2 barycentricUV,
                                                PathTracerTriangle triangle,
                                                float3 geometricNormal) {
    float3 v0 = triangle.v0.xyz, v1 = triangle.v1.xyz, v2 = triangle.v2.xyz;
    float3 n0 = triangle.vertexNormal0.xyz, n1 = triangle.vertexNormal1.xyz, n2 = triangle.vertexNormal2.xyz;
    if (dot(n0, n0) <= 0.5 || dot(n1, n1) <= 0.5 || dot(n2, n2) <= 0.5) {
        return position;
    }

    float w = 1.0 - barycentricUV.x - barycentricUV.y;
    float3 displacement = -(w * min(dot(position - v0, n0), 0.0) * n0
                            + barycentricUV.x * min(dot(position - v1, n1), 0.0) * n1
                            + barycentricUV.y * min(dot(position - v2, n2), 0.0) * n2);
    // A vertex normal that leans past the face plane still points below the facet.
    displacement -= min(dot(displacement, geometricNormal), 0.0) * geometricNormal;

    float extent = max(length(v1 - v0), max(length(v2 - v1), length(v0 - v2)));
    float magnitude = length(displacement);
    float limit = 0.25 * extent;
    if (magnitude > limit) {
        displacement *= limit / magnitude;
    }

    return position + displacement;
}

/// A uniform number in 0...1 for a hit point: one for each sample, since each meets the surface elsewhere.
static inline float pt_position_random(float3 position) {
    uint3 v = as_type<uint3>(position) * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v ^= v >> 16u;
    v.x += v.y * v.z;
    return float(v.x) * (1.0 / 4294967295.0);
}

/// Where a part with seed `seed` (the fraction of its `uv1.x`) starts on tiling maps, 0...1 each way: the
/// raster `part_texture_offset` (Shaders.metal).
static inline float2 pt_part_texture_offset(float packedSeed) {
    float seed = fract(packedSeed);
    return fract(float2(sin(seed * 127.1 + 0.3) * 43758.5453, sin(seed * 311.7 + 1.7) * 24634.6345));
}

/// Parts store their depth in `uv1.y` offset by this (`BoxMeshBuilder.partDepthOffset`); below half of it, a
/// mesh has no part frame.
constant float ptPartDepthOffset = 8.0;

/// Lays the maps on a hit as the raster does (`MaterialTextureMapping`), where not through plain UVs: in
/// world space on the three axis planes, or through a furniture part's own frame.
///
/// The raster blends the three planes by the normal to the fourth power. Here each sample takes one, as
/// likely as its weight, and the samples blend them: the same mean for a third of the lookups.
static inline void pt_map_hit(thread PreviewHit& hit) {
    int mapping = int(round(hit.triangle.v0.w));
    if (mapping == ptMappingWorld) {
        float3 weights = pow(abs(hit.normal), float3(4.0));
        float pick = pt_position_random(hit.position) * (weights.x + weights.y + weights.z);
        float2 plane;
        float3 alongU, alongV;
        if (pick < weights.x) {
            plane = hit.position.zy;
            alongU = float3(0.0, 0.0, 1.0);
            alongV = float3(0.0, 1.0, 0.0);
        } else if (pick < weights.x + weights.y) {
            // Turned about the vertical: u runs along (cos, sin) in world (x, z), as the raster's
            // `triplanar_into_turned_plane`.
            float turn = hit.triangle.v2.w;
            float2 along = float2(cos(turn), sin(turn));
            plane = float2(dot(hit.position.xz, along), dot(hit.position.xz, float2(-along.y, along.x)));
            alongU = float3(along.x, 0.0, along.y);
            alongV = float3(-along.y, 0.0, along.x);
        } else {
            plane = hit.position.xy;
            alongU = float3(1.0, 0.0, 0.0);
            alongV = float3(0.0, 1.0, 0.0);
        }
        hit.uv = plane * hit.triangle.uv0uv1.zw + hit.triangle.uv0uv1.xy;
        float handedness = dot(cross(hit.normal, alongU), alongV) < 0.0 ? -1.0 : 1.0;
        hit.tangent = float4(alongU, handedness);
    } else if (mapping == ptMappingPart) {
        if (hit.lightmapUV.y >= ptPartDepthOffset * 0.5) {
            float3 grain = hit.tangent.xyz;
            float endGrain = smoothstep(0.6, 0.9, abs(dot(hit.normal, grain)) / max(length(grain), 1e-5));
            hit.uv.y += (hit.lightmapUV.y - ptPartDepthOffset) * (1.0 - endGrain) * hit.triangle.v1.w;
        }
        // The seed is the part's, the same at every corner.
        hit.uv += pt_part_texture_offset(hit.triangle.lightmapUV01.x);
    }
}

static inline void preview_accept_triangle_hit(thread PreviewHit& hit,
                                        float3 origin,
                                        float3 direction,
                                        float distance,
                                        float2 barycentricUV,
                                        PathTracerTriangle triangle) {
    float w = 1.0 - barycentricUV.x - barycentricUV.y;
    float3 geometricNormal = normalize(triangle.normalAndLighting.xyz);
    // Smooth shading normal from the vertex normals (raster parity). A triangle packed without them
    // (zero lanes) falls back to its face normal.
    float3 shadingNormal = triangle.vertexNormal0.xyz * w
        + triangle.vertexNormal1.xyz * barycentricUV.x
        + triangle.vertexNormal2.xyz * barycentricUV.y;
    float shadingLength = length(shadingNormal);
    shadingNormal = shadingLength > 1e-6 ? shadingNormal / shadingLength : geometricNormal;
    // Two-sided: both normals face the side the ray arrives from, decided by the face the ray hits.
    hit.frontFacing = dot(geometricNormal, direction) <= 0.0;
    if (!hit.frontFacing) {
        geometricNormal = -geometricNormal;
        shadingNormal = -shadingNormal;
    }
    // Keep the shading normal in the geometric hemisphere: near a silhouette an interpolated normal
    // can lean past the face plane, and a shading normal facing away from the viewer reads as a black
    // rim (and would flip the BSDF's notion of inside/outside).
    if (dot(shadingNormal, geometricNormal) < 0.0) {
        shadingNormal = normalize(shadingNormal - 2.0 * dot(shadingNormal, geometricNormal) * geometricNormal);
    }
    hit.distance = distance;
    hit.position = origin + direction * distance;
    hit.normal = shadingNormal;
    hit.geometricNormal = geometricNormal;
    hit.shadingPosition = pt_smooth_surface_position(hit.position, barycentricUV, triangle, geometricNormal);
    float2 uv0 = triangle.uv0uv1.xy;
    float2 uv1 = triangle.uv0uv1.zw;
    float2 uv2 = triangle.uv2AndTexture.xy;
    hit.uv = uv0 * w + uv1 * barycentricUV.x + uv2 * barycentricUV.y;
    // Authored tangents only where all three corners have one; a partly tangent triangle derives.
    if (triangle.vertexTangents.x != 0u && triangle.vertexTangents.y != 0u && triangle.vertexTangents.z != 0u) {
        float4 t0 = pt_unpack_vertex_tangent(triangle.vertexTangents.x);
        float4 t1 = pt_unpack_vertex_tangent(triangle.vertexTangents.y);
        float4 t2 = pt_unpack_vertex_tangent(triangle.vertexTangents.z);
        hit.tangent = float4(t0.xyz * w + t1.xyz * barycentricUV.x + t2.xyz * barycentricUV.y,
                             t0.w * w + t1.w * barycentricUV.x + t2.w * barycentricUV.y);
    } else {
        hit.tangent = float4(0.0);
    }
    hit.lightmapUV = triangle.lightmapUV01.xy * w
        + triangle.lightmapUV01.zw * barycentricUV.x
        + triangle.lightmapUV2AndCount.xy * barycentricUV.y;
    hit.barycentric = barycentricUV;
    hit.triangle = triangle;
    hit.didHit = true;
    pt_map_hit(hit);
}

static inline PreviewHit preview_intersect_scene_bruteforce(float3 origin,
                                                     float3 direction,
                                                     constant PathTracerTriangle* triangles,
                                                     uint triangleCount,
                                                     float maxDistance,
                                                     float minDistance,
                                                     bool skipsHidden) {
    PreviewHit hit;
    hit.distance = maxDistance;
    hit.position = float3(0.0);
    hit.shadingPosition = float3(0.0);
    hit.normal = float3(0.0, 1.0, 0.0);
    hit.geometricNormal = float3(0.0, 1.0, 0.0);
    hit.frontFacing = true;
    hit.uv = float2(0.0);
    hit.lightmapUV = float2(0.0);
    hit.tangent = float4(0.0);
    hit.triangle = triangles[0];
    hit.didHit = false;

    for (uint i = 0; i < triangleCount; ++i) {
        float candidateDistance = hit.distance;
        float2 barycentricUV = float2(0.0);
        PathTracerTriangle triangle = triangles[i];
        if (skipsHidden && (triangle.vertexTangents.w & ptCameraHidden) != 0u) {
            continue;
        }
        if (preview_intersect_triangle(origin, direction, triangle, candidateDistance, barycentricUV, minDistance)) {
            preview_accept_triangle_hit(hit, origin, direction, candidateDistance, barycentricUV, triangle);
        }
    }

    return hit;
}

static inline PreviewHit preview_intersect_scene(float3 origin,
                                          float3 direction,
                                          constant PathTracerTriangle* triangles,
                                          uint triangleCount,
                                          constant PathTracerBVHNode* nodes,
                                          uint nodeCount,
                                          uint rootNodeIndex,
                                          float maxDistance,
                                          float minDistance,
                                          bool skipsHidden) {
    if (nodeCount == 0 || rootNodeIndex >= nodeCount) {
        return preview_intersect_scene_bruteforce(
            origin, direction, triangles, triangleCount, maxDistance, minDistance, skipsHidden);
    }

    PreviewHit hit;
    hit.distance = maxDistance;
    hit.position = float3(0.0);
    hit.shadingPosition = float3(0.0);
    hit.normal = float3(0.0, 1.0, 0.0);
    hit.geometricNormal = float3(0.0, 1.0, 0.0);
    hit.frontFacing = true;
    hit.uv = float2(0.0);
    hit.lightmapUV = float2(0.0);
    hit.tangent = float4(0.0);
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

        PathTracerBVHNode node = nodes[nodeIndex];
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
                PathTracerTriangle triangle = triangles[triangleIndex];
                if (skipsHidden && (triangle.vertexTangents.w & ptCameraHidden) != 0u) {
                    continue;
                }
                if (preview_intersect_triangle(
                        origin, direction, triangle, candidateDistance, barycentricUV, minDistance)) {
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

static inline PreviewHit preview_intersect_scene_metal_rt(float3 origin,
                                                   float3 direction,
                                                   constant PathTracerTriangle* triangles,
                                                   uint triangleCount,
                                                   constant uint* instancePrimitiveOffsets,
                                                   constant uint* primitiveTriangleIndices,
                                                   instance_acceleration_structure accelerationStructure,
                                                   float maxDistance,
                                                   float minDistance,
                                                   uint instanceMask) {
    PreviewHit hit;
    hit.distance = maxDistance;
    hit.position = float3(0.0);
    hit.shadingPosition = float3(0.0);
    hit.normal = float3(0.0, 1.0, 0.0);
    hit.geometricNormal = float3(0.0, 1.0, 0.0);
    hit.frontFacing = true;
    hit.uv = float2(0.0);
    hit.lightmapUV = float2(0.0);
    hit.tangent = float4(0.0);
    hit.triangle = triangles[0];
    hit.didHit = false;

    ray rtRay;
    rtRay.origin = origin;
    rtRay.direction = direction;
    rtRay.min_distance = minDistance;
    rtRay.max_distance = maxDistance;

    intersector<triangle_data, instancing> intersector;
    intersector.assume_geometry_type(geometry_type::triangle);
    auto result = intersector.intersect(rtRay, accelerationStructure, instanceMask);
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

// --- Scene query abstraction -------------------------------------------------------------------
// One query type per backend, exposing the same two operations so the shading functions can be
// authored once and parameterized by the query. `closestHit` is the ray/geometry intersection;
// `visibility` is the derived shadow/occlusion test. `BVHSceneQuery` walks the uploaded software
// BVH; `RTSceneQuery` uses the hardware instance acceleration structure. The intersector is still
// constructed locally inside the intersect helpers — only the acceleration-structure handle and
// the geometry buffers are stored here.

// Whether a camera ray passes through `hit`: its material culls the face the ray met. The raster camera
// does not draw it, so the camera sees the same scene in both renderers; shadow, bounce and environment
// rays never pass, so the light still meets it. A camera ray does not meet a hidden item at all: skipped
// after the hit, it would take along whatever visible surface lies at the same distance.
static inline bool pt_camera_ray_skips(thread const PreviewHit& hit) {
    uint visibility = hit.triangle.vertexTangents.w;
    uint culledFace = hit.frontFacing ? ptCameraCullsFrontFaces : ptCameraCullsBackFaces;
    return (visibility & culledFace) != 0u;
}

// Whether the face `hit` met sends out the surface's emission. A face its material culls sends nothing, as the
// raster draws nothing there and the lightmap and probe bakes treat a back face as the inside: a panel lamp
// drawn one-sided lights only the side it faces, as in one-sided references, and not the ceiling it hangs
// under. A material that draws both faces emits from both.
static inline bool pt_face_emits(thread const PreviewHit& hit) {
    uint visibility = hit.triangle.vertexTangents.w;
    uint culledFace = hit.frontFacing ? ptCameraCullsFrontFaces : ptCameraCullsBackFaces;
    return (visibility & culledFace) == 0u;
}

// Whether a ray passes through `hit` because it met the back of a thin translucent sheet drawn one-sided
// (diffuse transmission, back faces culled): such a sheet modelled with a thickness, a lampshade's drum with
// an outer and an inner wall, is one sheet of fabric, and its back faces are that sheet's other side, not a
// second layer. Every ray passes them, so light crosses the fabric once, where it meets a front face.
static inline bool pt_thin_sheet_skips(thread const PreviewHit& hit) {
    return !hit.frontFacing && pt_diffuse_transmission(hit.triangle) > 0.0
        && (hit.triangle.vertexTangents.w & ptCameraCullsBackFaces) != 0u;
}

// Alpha-cutout re-trace, shared by both backends.
//
// A closest hit whose texel is masked out is not a hit at all: the ray must continue as if the
// surface were not there. Rather than an any-hit intersection function (which the hardware path
// would need an intersection-function table for, and the software path could not share), both
// queries re-trace the SAME ray with the near cutoff pushed just past the rejected hit. That keeps
// the two backends identical by construction, needs no change to the acceleration structure, and —
// crucially — does not consume a bounce or touch throughput the way the transmission lobe does.
//
// Advancing `minDistance` rather than the ray origin is not a stylistic choice. Re-originating at the
// rejected hit throws away the precision the hit distance was computed with: at interior-scene
// coordinates in the hundreds of units, float32 error at the new origin is already the size of the
// old 1e-4 near cutoff, so the re-trace re-hits the surface it just skipped, burns every retry, and
// reports a miss — which reads as the background showing through solid geometry. Keeping the origin
// fixed and moving only the cutoff leaves `distance` and `position` correct with no bookkeeping.
//
// A ray that exhausts `ptMaxCutoutSkips` reports a miss, i.e. it is treated as unblocked; that errs
// toward light leaking through very deep foliage rather than a black hole in the image.
#define PT_DEFINE_CUTOUT_CLOSEST_HIT(TRAVERSAL_EXPR)                                              \
    PreviewHit closestHit(float3 origin, float3 direction, float maxDistance,                     \
                          float minDistance = 0.0001, bool cameraRay = false) const {                \
        PreviewHit hit;                                                                            \
        for (uint skip = 0; skip < ptMaxCutoutSkips; ++skip) {                                     \
            hit = TRAVERSAL_EXPR;                                                                  \
            if (!hit.didHit) {                                                                     \
                return hit;                                                                        \
            }                                                                                      \
            bool skipped = (cameraRay && pt_camera_ray_skips(hit)) || pt_thin_sheet_skips(hit);    \
            if (!skipped && !pt_cutout_rejects(hit.triangle, hit.uv, cutout)) {                    \
                return hit;                                                                        \
            }                                                                                      \
            /* Keep the same ray and exclude only this representable distance. A relative nudge    \
               can skip a distinct opaque layer immediately behind the masked surface. */         \
            minDistance = nextafter(hit.distance, INFINITY);                                          \
            if (minDistance >= maxDistance) {                                                      \
                hit.didHit = false;                                                                \
                return hit;                                                                        \
            }                                                                                      \
        }                                                                                          \
        hit.didHit = false;                                                                        \
        return hit;                                                                                \
    }

// Shadow-ray visibility through transmissive geometry. An opaque blocker returns 0. A transmissive
// blocker (glass) lets the shadow ray continue and scales the visibility by what it transmits —
// `transmission × (1 − F)² × tint`, the two-interface pass at the shadow ray's own incidence — up to
// `ptMaxTransmissiveShadowHits` surfaces, after which it is treated as opaque. Shadow rays are not
// refracted, so this is the usual production compromise: glass casts a light, tinted shadow instead of
// a black one, and there are no caustics. Each blocker is skipped by advancing the near cutoff past
// it, exactly like the alpha-cutout re-trace, for the same precision reason.
#define ptMaxTransmissiveShadowHits 4u

// Defined as a member of each query (like the cutout closest-hit above): `this` inside a Metal member
// function carries no address space, so a free template over the query type does not deduce.
// What a shadow ray's first any-hit query tells: the light is seen (the ray met nothing), it is blocked by an
// opaque surface, or the ray met glass, a cutout or a thin sheet, which the closest-hit walk must sort out.
constant int ptQuickVisible = 0;
constant int ptQuickBlocked = 1;
constant int ptQuickUnsure = 2;

#define PT_DEFINE_TRANSMISSIVE_VISIBILITY()                                                        \
    float visibility(float3 position, float3 normal, float3 lightDirection, float maxDistance) const { \
        float3 origin = position + lightDirection * 0.001;                                         \
        float limit = max(maxDistance, 0.001);                                                     \
        float minDistance = 0.0001;                                                               \
        float previousDistance = 0.0;                                                 \
        /* A first any-hit query settles most rays: nothing in the way, or an opaque surface. */  \
        int quick = quickVisibility(origin, lightDirection, limit, minDistance);                   \
        if (quick == ptQuickVisible) {                                                             \
            return 1.0;                                                                            \
        }                                                                                          \
        if (quick == ptQuickBlocked) {                                                             \
            return 0.0;                                                                            \
        }                                                                                          \
        float visibility = 1.0;                                                                    \
        for (uint pass = 0; pass < ptMaxTransmissiveShadowHits; ++pass) {                          \
            PreviewHit blocker = closestHit(origin, lightDirection, limit, minDistance);                    \
            if (!blocker.didHit) {                                                                 \
                return visibility;                                                                 \
            }                                                                                      \
            float transmission = saturate(blocker.triangle.transmission.x);                       \
            if (transmission <= 0.001) {                                                           \
                return 0.0;                                                                        \
            }                                                                                      \
            float ior = max(blocker.triangle.transmission.y, 1.0001);                              \
            float cosI = abs(dot(lightDirection, blocker.geometricNormal));                        \
            float reflectance = pt_dielectric_fresnel(cosI, 1.0, ior);                             \
            float passThrough = transmission * (1.0 - reflectance) * (1.0 - reflectance);          \
            if (blocker.frontFacing) {                                                             \
                /* Tint once per volume (entering), as the continuation path does. */              \
                float3 tint = max(blocker.triangle.baseColorAndRoughness.xyz, float3(0.02));       \
                passThrough *= dot(tint, float3(0.2126, 0.7152, 0.0722));                          \
            } else {                                                                               \
                /* Leaving: Beer-Lambert over the segment inside, as the continuation path does. */ \
                float attenuationDistance = blocker.triangle.transmission.w;                       \
                if (attenuationDistance > 0.0 && isfinite(attenuationDistance)) {                  \
                    float3 attenuationColor = clamp(blocker.triangle.attenuationAndSubsurface.rgb, \
                                                    float3(0.0), float3(1.0));                     \
                    float3 transmittance = pow(attenuationColor,                                   \
                                               float3((blocker.distance - previousDistance) / attenuationDistance));    \
                    passThrough *= dot(transmittance, float3(0.2126, 0.7152, 0.0722));             \
                }                                                                                  \
            }                                                                                      \
            visibility *= passThrough;                                                             \
            if (visibility < 0.01) {                                                               \
                return 0.0;                                                                        \
            }                                                                                      \
            minDistance = nextafter(blocker.distance, INFINITY);                                    \
            if (minDistance >= limit) {                                                            \
                return visibility;                                                                 \
            }                                                                                      \
            previousDistance = blocker.distance;                                                                  \
        }                                                                                          \
        return 0.0;                                                                                \
    }

struct BVHSceneQuery {
    constant PathTracerTriangle* triangles;
    uint triangleCount;
    constant PathTracerBVHNode* nodes;
    uint nodeCount;
    uint rootNodeIndex;
    PathTracerCutoutContext cutout;

    PT_DEFINE_CUTOUT_CLOSEST_HIT(preview_intersect_scene(
        origin, direction, triangles, triangleCount, nodes, nodeCount, rootNodeIndex,
        maxDistance, minDistance, cameraRay))

    // The software BVH has no any-hit traversal: every shadow ray takes the closest-hit walk.
    int quickVisibility(float3 origin, float3 direction, float maxDistance, float minDistance) const {
        return ptQuickUnsure;
    }

    PT_DEFINE_TRANSMISSIVE_VISIBILITY()
};

struct RTSceneQuery {
    constant PathTracerTriangle* triangles;
    uint triangleCount;
    constant uint* instancePrimitiveOffsets;
    constant uint* primitiveTriangleIndices;
    instance_acceleration_structure accelerationStructure;
    PathTracerCutoutContext cutout;

    PT_DEFINE_CUTOUT_CLOSEST_HIT(preview_intersect_scene_metal_rt(
        origin, direction, triangles, triangleCount,
        instancePrimitiveOffsets, primitiveTriangleIndices, accelerationStructure,
        maxDistance, minDistance, cameraRay ? ptSeenInstanceMask : ptAllInstancesMask))

    // One any-hit traversal, which stops at the first triangle it meets instead of searching for the nearest.
    // Nothing met: the light is seen. An opaque surface (no transmission, no cutout hole at the hit, not the back
    // of a thin sheet) blocks it whatever lies nearer. Anything else is left to the closest-hit walk.
    int quickVisibility(float3 origin, float3 direction, float maxDistance, float minDistance) const {
        ray shadowRay;
        shadowRay.origin = origin;
        shadowRay.direction = direction;
        shadowRay.min_distance = minDistance;
        shadowRay.max_distance = maxDistance;
        intersector<triangle_data, instancing> anyHit;
        anyHit.assume_geometry_type(geometry_type::triangle);
        anyHit.accept_any_intersection(true);
        auto result = anyHit.intersect(shadowRay, accelerationStructure, ptAllInstancesMask);
        if (result.type != intersection_type::triangle) {
            return ptQuickVisible;
        }

        uint triangleIndex = primitiveTriangleIndices[instancePrimitiveOffsets[result.instance_id] + result.primitive_id];
        if (triangleIndex >= triangleCount) {
            return ptQuickUnsure;
        }

        PreviewHit hit;
        hit.didHit = false;
        preview_accept_triangle_hit(hit, origin, direction, result.distance, result.triangle_barycentric_coord,
                                    triangles[triangleIndex]);
        bool opaque = saturate(hit.triangle.transmission.x) <= 0.001 && !pt_thin_sheet_skips(hit)
            && !pt_cutout_rejects(hit.triangle, hit.uv, cutout);
        return opaque ? ptQuickBlocked : ptQuickUnsure;
    }

    PT_DEFINE_TRANSMISSIVE_VISIBILITY()
};
