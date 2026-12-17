#include "ShaderCommon.h"
using namespace raytracing;

// Ray-traced shadow mask (first slice).
//
// A deferred compute pass: reconstruct each pixel's world position from a depth prepass, then for
// each ray-traced light trace `samplesPerLight` any-hit occlusion rays through the shared hardware
// TLAS. Soft penumbrae come from cone/area jitter (directional: sun-disk angular radius; point/spot:
// source radius). The output is a shadow-mask texture array — one layer per ray-traced light,
// r8Unorm visibility in [0,1] (1 = lit, 0 = fully occluded). The forward shader samples this mask
// for a light whose GPULight.rtShadowData.x is a valid layer index, instead of its shadow map.
//
// A separate edge-aware spatial blur denoises the mask before forward shading reads it (temporal
// accumulation is the documented upgrade path once a history/TAA path exists).

// One entry per ray-traced light. Packed on the CPU by MetalRTShadowPass.
struct RTShadowLight {
    // xyz = world position (point/spot/area rect center) or normalized direction toward the light
    // (directional), w = type (0 point / 1 directional / 2 spot / 3 area rect).
    float4 positionOrDirectionAndType;
    // x = source radius (point/spot, world units) or angular radius (directional, radians),
    // y = range (point/spot; unused for directional), z = mask layer index, w = reserved.
    float4 params;
    // Area rect (type 3): xyz = unit tangent (width axis), w = half-width. Zero otherwise.
    float4 areaTangentAndHalfWidth;
    // Area rect (type 3): xyz = unit bitangent (height axis), w = half-height. Zero otherwise.
    float4 areaBitangentAndHalfHeight;
};

struct RTShadowUniforms {
    float4x4 invViewProj;   // clip -> world, to reconstruct world position from device depth
    float4 cameraAndCounts; // xyz = camera world position, w = ray-traced light count
    float4 traceOptions;    // x = samples per light, y = mask width, z = mask height, w = frame seed
};

// Per-triangle vertex data attached to every bottom-level structure as primitive data (see
// `MetalRTPrimitiveVertexData`): object-space positions and normals, 72 bytes, index order.
struct RTPrimitiveVertexData {
    packed_float3 p0;
    packed_float3 p1;
    packed_float3 p2;
    packed_float3 n0;
    packed_float3 n1;
    packed_float3 n2;
};

// Where the shadow rays for this pixel start. The depth prepass gives the *facet* the pixel lies on;
// on a coarse smooth-shaded mesh the shading normal can face a light whose direction lies below that
// facet's plane, and a shadow ray from the facet then starts inside the mesh's own polyhedron and
// reports the neighbouring facet as an occluder — the shadow terminator, a hard dark wedge next to
// lit neighbours. Re-tracing the camera ray recovers the triangle and its vertex normals, and the
// Phong-tessellation estimate of the smooth surface (the hit projected onto each vertex's tangent
// plane, blended by the barycentrics) is where the shadow rays leave from — exactly what the path
// tracer does (`pt_smooth_surface_position`). Where that surface is concave it lies under the facet,
// and a ray from there would meet the facet from inside, so the origin never goes below the facet.
// Flat-shaded and finely tessellated meshes get no displacement; a back-facing hit (a two-sided
// interior) and a miss keep the depth-reconstructed position.
// `receiverNormal` gets the facet's geometric normal, turned toward the camera, whenever the re-traced hit
// is the surface the depth describes; it stays zero otherwise.
static float3 rt_shadow_ray_origin(float3 cameraPos,
                                   float3 worldPos,
                                   instance_acceleration_structure accelerationStructure,
                                   thread float3& receiverNormal) {
    float3 toSurface = worldPos - cameraPos;
    float surfaceDistance = length(toSurface);
    if (surfaceDistance <= 1.0e-5) {
        return worldPos;
    }
    ray cameraRay;
    cameraRay.origin = cameraPos;
    cameraRay.direction = toSurface / surfaceDistance;
    cameraRay.min_distance = 0.0;
    // A little past the depth-reconstructed point, so depth quantisation cannot stop the ray short
    // of the surface it came from.
    cameraRay.max_distance = surfaceDistance * 1.002 + 0.01;

    intersector<triangle_data, instancing, world_space_data> cameraIntersector;
    cameraIntersector.assume_geometry_type(geometry_type::triangle);
    cameraIntersector.accept_any_intersection(false);
    auto hit = cameraIntersector.intersect(cameraRay, accelerationStructure);
    if (hit.type != intersection_type::triangle || hit.primitive_data == nullptr) {
        return worldPos;
    }
    // The re-traced hit must be the surface the depth describes, not something the prepass did not
    // draw in front of it (a cutout that the shadow structure does not cut, say).
    if (abs(hit.distance - surfaceDistance) > max(0.02, surfaceDistance * 0.01)) {
        return worldPos;
    }

    const device RTPrimitiveVertexData* prim = (const device RTPrimitiveVertexData*)hit.primitive_data;
    float4x3 objectToWorld = hit.object_to_world_transform;
    float4x3 worldToObject = hit.world_to_object_transform;
    float3 v0 = objectToWorld * float4(float3(prim->p0), 1.0);
    float3 v1 = objectToWorld * float4(float3(prim->p1), 1.0);
    float3 v2 = objectToWorld * float4(float3(prim->p2), 1.0);
    float3 facetCross = cross(v1 - v0, v2 - v0);
    if (dot(facetCross, facetCross) > 1.0e-20) {
        float3 facet = normalize(facetCross);
        receiverNormal = dot(facet, cameraRay.direction) <= 0.0 ? facet : -facet;
    }
    // Normals transform by the inverse transpose: the 3x3 of world→object, transposed.
    float3x3 normalMatrix = transpose(float3x3(worldToObject[0], worldToObject[1], worldToObject[2]));
    float3 n0 = normalize(normalMatrix * float3(prim->n0));
    float3 n1 = normalize(normalMatrix * float3(prim->n1));
    float3 n2 = normalize(normalMatrix * float3(prim->n2));
    if (!all(isfinite(n0)) || !all(isfinite(n1)) || !all(isfinite(n2))) {
        return worldPos;
    }

    float3 faceNormal = cross(v1 - v0, v2 - v0);
    // Only a front-facing hit: the smooth surface bulges outward, and a shadow ray from an interior
    // (two-sided back face) must not start outside the wall.
    if (dot(faceNormal, cameraRay.direction) >= 0.0) {
        return worldPos;
    }

    float3 P = cameraRay.origin + cameraRay.direction * hit.distance;
    float2 bc = hit.triangle_barycentric_coord;
    float w = 1.0 - bc.x - bc.y;
    // A vertex whose tangent plane lies below the point — a concave surface — contributes nothing.
    float3 displacement = -(w * min(dot(P - v0, n0), 0.0) * n0
                            + bc.x * min(dot(P - v1, n1), 0.0) * n1
                            + bc.y * min(dot(P - v2, n2), 0.0) * n2);
    // A vertex normal that leans past the face plane still points below the facet.
    float3 geometricNormal = normalize(faceNormal);
    displacement -= min(dot(displacement, geometricNormal), 0.0) * geometricNormal;
    float extent = max(length(v1 - v0), max(length(v2 - v1), length(v0 - v2)));
    float magnitude = length(displacement);
    float limit = 0.25 * extent;
    if (magnitude > limit) {
        displacement *= limit / magnitude;
    }
    return P + displacement;
}

// --- RNG (matches the path tracer's low-discrepancy jitter style, self-contained here) ----------
static inline uint rt_shadow_hash(uint x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return x;
}

static inline float rt_shadow_rand(thread uint& state) {
    state = state * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    word = (word >> 22u) ^ word;
    return float(word) * (1.0 / 4294967296.0);
}

// Orthonormal basis around a unit vector (Duff et al. 2017), for cone/disk sampling.
static inline void rt_shadow_basis(float3 n, thread float3& t, thread float3& b) {
    float sign = n.z >= 0.0 ? 1.0 : -1.0;
    float a = -1.0 / (sign + n.z);
    float d = n.x * n.y * a;
    t = float3(1.0 + sign * n.x * n.x * a, sign * d, -sign * n.x);
    b = float3(d, sign + n.y * n.y * a, -n.y);
}

// Sample a direction inside a cone of half-angle `coneAngle` around `axis` (uniform on the cap).
static inline float3 rt_shadow_cone_sample(float3 axis, float coneAngle, float u1, float u2) {
    if (coneAngle <= 0.0) {
        return axis;
    }
    float cosAngle = cos(coneAngle);
    float cosTheta = mix(1.0, cosAngle, u1);
    float sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
    float phi = 2.0 * pi * u2;
    float3 t;
    float3 b;
    rt_shadow_basis(axis, t, b);
    return normalize(t * (cos(phi) * sinTheta) + b * (sin(phi) * sinTheta) + axis * cosTheta);
}

// Any-hit occlusion test against the TLAS: returns true if anything blocks the segment.
static bool rt_shadow_occluded(float3 origin,
                               float3 direction,
                               float maxDistance,
                               instance_acceleration_structure accelerationStructure) {
    ray shadowRay;
    shadowRay.origin = origin;
    shadowRay.direction = direction;
    shadowRay.min_distance = 0.0005;
    shadowRay.max_distance = maxDistance;

    intersector<triangle_data, instancing> shadowIntersector;
    shadowIntersector.assume_geometry_type(geometry_type::triangle);
    // Any hit is enough for a shadow ray; stop at the first intersection.
    shadowIntersector.accept_any_intersection(true);
    // MetalRTAccelerationStructureBuilder.rasterShadowMask. The receiver query above
    // remains unfiltered: a non-casting surface can still receive a shadow.
    constexpr uint rasterShadowMask = 4u;
    auto result = shadowIntersector.intersect(shadowRay, accelerationStructure, rasterShadowMask);
    return result.type != intersection_type::none;
}

/// Draws of a rect-light point per shadow sample before giving up on finding one in front of the receiver.
constant uint rtShadowHorizonDraws = 8u;

// The `index`th of `samples` points in the unit square, jittered within its cell of a square grid, so a light's
// samples cover it evenly instead of clumping. Points past the largest square grid are uniform.
static inline float2 rt_shadow_stratified(uint index, uint samples, thread uint& state) {
    uint side = max(uint(sqrt(float(samples))), 1u);
    float2 jitter = float2(rt_shadow_rand(state), rt_shadow_rand(state));
    if (index >= side * side) return jitter;
    return (float2(float(index % side), float(index / side)) + jitter) / float(side);
}

// The point `u` (in the unit square) on the rect light centred at `center` with half-extent vectors `du` and `dv`.
static inline float3 rt_shadow_rect_point(float3 center, float3 du, float3 dv, float2 u) {
    return center + du * (u.x * 2.0 - 1.0) + dv * (u.y * 2.0 - 1.0);
}

// 1 if nothing blocks the way from `worldPos` along `dir` to the rect-light point `dist` away, else 0.
static inline float rt_shadow_rect_ray_visible(float3 worldPos, float3 dir, float dist,
                                               instance_acceleration_structure accelerationStructure) {
    float3 origin = worldPos + dir * 0.01;
    return rt_shadow_occluded(origin, dir, dist - 0.02, accelerationStructure) ? 0.0 : 1.0;
}

// The forward falloff of a point or spot is exactly zero outside its radius.
static bool rt_shadow_in_range(RTShadowLight light, float3 position) {
    float type = light.positionOrDirectionAndType.w;
    if (type != 0.0 && type != 2.0) return true;
    float3 delta = light.positionOrDirectionAndType.xyz - position;
    return dot(delta, delta) < light.params.y * light.params.y;
}

// `receiverNormal` is the receiving surface's normal, or zero when it is not known.
static float rt_shadow_sample(RTShadowLight light, float3 worldPos, float3 receiverNormal, uint samples,
                              uint baseSeed, instance_acceleration_structure accelerationStructure) {
    float lightType = light.positionOrDirectionAndType.w;
    bool isDirectional = lightType > 0.5 && lightType < 1.5;
    bool isArea = lightType > 2.5 && lightType < 3.5;

    if (isArea) {
        // Rect area light: aim each shadow ray at a uniformly sampled point ON the rect, so
        // the penumbra footprint matches the LTC shading's anisotropic softbox (a wide rect
        // gives a wide penumbra along its width). Falls out of the same any-hit occlusion
        // trace the cone-sampled lights use.
        float3 center = light.positionOrDirectionAndType.xyz;
        float3 du = light.areaTangentAndHalfWidth.xyz * light.areaTangentAndHalfWidth.w;
        float3 dv = light.areaBitangentAndHalfHeight.xyz * light.areaBitangentAndHalfHeight.w;
        // The shading multiplies this visibility into the LTC integral, which already leaves out the part of
        // the rect behind the receiver's plane. A ray to a point there only meets the receiver itself, so it
        // is not a sample of the shadow: counting it as one darkened every surface lit at a grazing angle (a
        // box face under a ceiling lamp kept 72-92% of its light). Points behind are drawn again, up to
        // `rtShadowHorizonDraws` per sample, so the samples stay uniform over the part in front.
        bool knowsHorizon = dot(receiverNormal, receiverNormal) > 0.5;
        uint draws = knowsHorizon ? samples * rtShadowHorizonDraws : samples;
        uint state = baseSeed + uint(light.params.z) * 0x9e3779b9u;
        float visible = 0.0;
        uint counted = 0;
        for (uint draw = 0; draw < draws && counted < samples; ++draw) {
            float2 u = rt_shadow_stratified(draw % samples, samples, state);
            float3 target = rt_shadow_rect_point(center, du, dv, u);
            float3 toTarget = target - worldPos;
            float dist = length(toTarget);
            if (dist <= 1.0e-4) {
                visible += 1.0;
                ++counted;
                continue;
            }
            float3 dir = toTarget / dist;
            if (knowsHorizon && dot(dir, receiverNormal) <= 0.0) {
                continue;
            }
            ++counted;
            visible += rt_shadow_rect_ray_visible(worldPos, dir, dist, accelerationStructure);
        }
        if (counted > 0) {
            return visible / float(counted);
        }

        // Nothing in front of the facet: only a smooth surface's interpolated normal sees the lamp, at its
        // terminator, and the rays decide as they did before the horizon test.
        for (uint s = 0; s < samples; ++s) {
            float3 target = rt_shadow_rect_point(center, du, dv, rt_shadow_stratified(s, samples, state));
            float3 toTarget = target - worldPos;
            float dist = length(toTarget);
            visible += dist <= 1.0e-4 ? 1.0
                : rt_shadow_rect_ray_visible(worldPos, toTarget / dist, dist, accelerationStructure);
        }
        return visible / float(samples);
    }

    float3 toLightDir;
    float maxDistance;
    float coneAngle;
    if (isDirectional) {
        toLightDir = normalize(light.positionOrDirectionAndType.xyz);
        maxDistance = 1.0e5;
        coneAngle = max(0.0, light.params.x); // angular radius (radians)
    } else {
        float3 toLight = light.positionOrDirectionAndType.xyz - worldPos;
        float dist = length(toLight);
        if (dist <= 1.0e-4) {
            return 1.0;
        }
        toLightDir = toLight / dist;
        maxDistance = dist;
        // Approximate the source-radius penumbra by an angular half-angle at the shading point.
        float sourceRadius = max(0.0, light.params.x);
        coneAngle = atan(sourceRadius / max(dist, 1.0e-3));
    }

    float3 originOffset = worldPos + toLightDir * 0.01;
    uint state = baseSeed + uint(light.params.z) * 0x9e3779b9u;
    float visible = 0.0;
    for (uint s = 0; s < samples; ++s) {
        float2 u = rt_shadow_stratified(s, samples, state);
        float3 dir = rt_shadow_cone_sample(toLightDir, coneAngle, u.x, u.y);
        bool occluded = rt_shadow_occluded(originOffset, dir, maxDistance, accelerationStructure);
        visible += occluded ? 0.0 : 1.0;
    }
    return visible / float(samples);
}

// How many times the bake's samples a texel traces again where they disagree: in a penumbra.
constant uint rtShadowPenumbraFactor = 4u;
// Turns a texel's seed for its penumbra's second set of samples, so they do not repeat the first.
constant uint rtShadowPenumbraSeed = 0x68bc21ebu;

// Points on the rim of a light a texel checks when its samples agree (`rt_shadow_rim_disagrees`).
constant uint rtShadowRimPoints = 8u;

// Whether a ray to any of `rtShadowRimPoints` points on the edge of `light` disagrees with `visible`: the texel
// lies where the light's edge comes into view, at an umbra's rim or a penumbra's outer edge, though its stratified
// samples all fell on one side. For a disc (sun, lamp) the points ring its rim; for a rect its corners and the
// middles of its sides, those in front of the receiver.
static bool rt_shadow_rim_disagrees(RTShadowLight light, float3 worldPos, float3 receiverNormal, bool visible,
                                    instance_acceleration_structure accelerationStructure) {
    float lightType = light.positionOrDirectionAndType.w;
    bool isDirectional = lightType > 0.5 && lightType < 1.5;
    bool isArea = lightType > 2.5 && lightType < 3.5;
    for (uint i = 0; i < rtShadowRimPoints; ++i) {
        float3 direction;
        float distance;
        float3 origin;
        if (isArea) {
            // Corners at even indices, the middles of the sides between them at odd ones.
            float angle = float(i) * 2.0 * M_PI_F / float(rtShadowRimPoints) + 0.25 * M_PI_F;
            float2 u = clamp(float2(cos(angle), sin(angle)) * M_SQRT2_F, -1.0, 1.0);
            float3 target = light.positionOrDirectionAndType.xyz
                + light.areaTangentAndHalfWidth.xyz * (light.areaTangentAndHalfWidth.w * u.x)
                + light.areaBitangentAndHalfHeight.xyz * (light.areaBitangentAndHalfHeight.w * u.y);
            float3 toTarget = target - worldPos;
            distance = length(toTarget);
            if (distance <= 1.0e-4) continue;
            direction = toTarget / distance;
            if (dot(receiverNormal, receiverNormal) > 0.5 && dot(direction, receiverNormal) <= 0.0) continue;
            origin = worldPos + direction * 0.01;
            distance -= 0.02;
        } else {
            float3 axis;
            float coneAngle;
            if (isDirectional) {
                axis = normalize(light.positionOrDirectionAndType.xyz);
                distance = 1.0e5;
                coneAngle = max(0.0, light.params.x);
            } else {
                float3 toLight = light.positionOrDirectionAndType.xyz - worldPos;
                distance = length(toLight);
                if (distance <= 1.0e-4) return false;
                axis = toLight / distance;
                coneAngle = atan(max(0.0, light.params.x) / max(distance, 1.0e-3));
            }
            if (coneAngle <= 0.0) return false;
            // The cap's rim: the cone sample at its edge (u1 = 1), around it.
            direction = rt_shadow_cone_sample(axis, coneAngle, 1.0, float(i) / float(rtShadowRimPoints));
            origin = worldPos + axis * 0.01;
        }
        if (rt_shadow_occluded(origin, direction, distance, accelerationStructure) == visible) return true;
    }
    return false;
}

// A texel's visibility of `light` for the atlas, which keeps it until something moves: `samples` stratified rays,
// and where they disagree, or where the light's rim disagrees with them (`rt_shadow_rim_disagrees`),
// `rtShadowPenumbraFactor` times as many more. The screen path's TAA and denoiser average its few rays over frames
// and pixels; the atlas has no such filter, and a penumbra traced once with 16 random rays came out grainy, an
// umbra's rim dotted. Texels wholly lit or wholly in shadow, most of them, keep the first set.
static float rt_shadow_bake_visibility(RTShadowLight light, float3 position, float3 normal, uint samples,
                                       uint seed, instance_acceleration_structure accelerationStructure) {
    if (!rt_shadow_in_range(light, position)) return 1.0;
    float visibility = rt_shadow_sample(light, position, normal, samples, seed, accelerationStructure);
    bool agrees = visibility <= 0.0 || visibility >= 1.0;
    if (agrees && !rt_shadow_rim_disagrees(light, position, normal, visibility >= 1.0, accelerationStructure)) {
        return visibility;
    }
    float more = rt_shadow_sample(light, position, normal, samples * rtShadowPenumbraFactor,
                                  seed ^ rtShadowPenumbraSeed, accelerationStructure);
    return (visibility + more * float(rtShadowPenumbraFactor)) / float(1u + rtShadowPenumbraFactor);
}

// How far a texel is moved out of the body it lies in, in metres: more than a thick wall, crossed aslant.
constant float rtSurfaceBodyReach = 0.6;
// How far past that body's face the texel is moved, in metres.
constant float rtSurfaceBodyClearance = 0.02;
// How far off the surface the body is looked for, in metres: where the rays to the light start.
constant float rtSurfaceBodyHeight = 0.01;
// How far past a face the next one is looked for, in metres: over the touching ends of two walls.
constant float rtSurfaceBodyStep = 0.002;
// How far the directions out of a body are turned off the surface's axes, radians: walls meet along the diagonals, and
// a ray in the plane they meet in is in neither.
constant float rtSurfaceBodyTurn = 0.1;
// Bodies a texel is taken through along one direction: walls that touch or overlap at a corner.
constant uint rtSurfaceBodyCount = 4u;

// The distance from `origin` along unit `direction` to the first face seen from inside, where a body ends; negative
// where another body begins before it, and with nothing ahead. The faces of two touching bodies lie in one plane, and
// a ray that met either would take one at random: the ends are looked for alone, then the beginnings short of them and
// clear of the plane the ray may start in.
static float rt_surface_body_end(float3 origin, float3 direction,
                                 instance_acceleration_structure accelerationStructure) {
    constexpr uint rasterShadowMask = 4u;
    intersector<triangle_data, instancing> endIntersector;
    endIntersector.assume_geometry_type(geometry_type::triangle);
    // The engine's counter-clockwise fronts, as a ray meets them.
    endIntersector.set_triangle_front_facing_winding(winding::clockwise);
    endIntersector.set_triangle_cull_mode(triangle_cull_mode::front);
    endIntersector.accept_any_intersection(false);
    auto end = endIntersector.intersect(ray(origin, direction, 0.0, 1.0e3), accelerationStructure, rasterShadowMask);
    if (end.type == intersection_type::none) return -1.0;
    if (end.distance <= 2.0 * rtSurfaceBodyStep) return end.distance;

    intersector<triangle_data, instancing> startIntersector;
    startIntersector.assume_geometry_type(geometry_type::triangle);
    startIntersector.set_triangle_front_facing_winding(winding::clockwise);
    startIntersector.set_triangle_cull_mode(triangle_cull_mode::back);
    startIntersector.accept_any_intersection(true);
    ray before(origin, direction, rtSurfaceBodyStep, end.distance - rtSurfaceBodyStep);
    bool startsBefore = startIntersector.intersect(before, accelerationStructure, rasterShadowMask).type
        != intersection_type::none;
    return startsBefore ? -1.0 : end.distance;
}

// How far along unit `direction` the bodies around `origin` end, one after another; negative when not within reach.
static float rt_surface_bodies_exit(float3 origin, float3 direction,
                                    instance_acceleration_structure accelerationStructure) {
    float travelled = 0.0;
    for (uint i = 0; i < rtSurfaceBodyCount; ++i) {
        float end = rt_surface_body_end(origin + direction * travelled, direction, accelerationStructure);
        if (end < 0.0) return travelled > 0.0 ? travelled : -1.0;
        travelled += end + rtSurfaceBodyStep;
        if (travelled > rtSurfaceBodyReach) return -1.0;
    }
    return -1.0;
}

// Whether the surface facing `normal` goes on at `position`.
static bool rt_surface_continues(float3 position, float3 normal,
                                 instance_acceleration_structure accelerationStructure) {
    intersector<triangle_data, instancing> surfaceIntersector;
    surfaceIntersector.assume_geometry_type(geometry_type::triangle);
    surfaceIntersector.accept_any_intersection(true);
    ray down(position + normal * rtSurfaceBodyHeight, -normal, 0.0, 2.0 * rtSurfaceBodyHeight);
    return surfaceIntersector.intersect(down, accelerationStructure).type != intersection_type::none;
}

// Where the light of a texel is traced from. A floor runs on under its walls, and a wall behind those that meet it:
// there the texel lies in another body and no light reaches it, a dark strip wherever that body is not drawn. Such a
// texel takes the light of the nearest point beside the body that is still on the surface. It is in a body when rays
// both ways along one of the surface's axes end at faces seen from inside; most texels are clear after one or two. The
// rays are not cut at the reach: a wall runs on past it along itself, and that texel is in it all the same. They add
// about a fifth to the atlas's tracing.
static float3 rt_surface_texel_origin(float3 position, float3 normal,
                                      instance_acceleration_structure accelerationStructure) {
    if (dot(normal, normal) < 0.25) return position;
    float3 origin = position + normal * rtSurfaceBodyHeight;
    float3 across = abs(normal.y) > 0.9 ? float3(1.0, 0.0, 0.0) : normalize(cross(float3(0.0, 1.0, 0.0), normal));
    float3 along = cross(normal, across);
    bool isBuried = (rt_surface_body_end(origin, across, accelerationStructure) >= 0.0
                     && rt_surface_body_end(origin, -across, accelerationStructure) >= 0.0)
        || (rt_surface_body_end(origin, along, accelerationStructure) >= 0.0
            && rt_surface_body_end(origin, -along, accelerationStructure) >= 0.0);
    if (!isBuried) return position;

    // The diagonals too: where two walls meet, neither axis leads out of both.
    float nearest = INFINITY;
    float3 beside = position;
    for (uint i = 0; i < 8u; ++i) {
        float angle = float(i) * M_PI_F / 4.0 + rtSurfaceBodyTurn;
        float3 direction = across * cos(angle) + along * sin(angle);
        float exit = rt_surface_bodies_exit(origin, direction, accelerationStructure);
        if (exit < 0.0 || exit >= nearest) continue;
        float3 point = position + direction * (exit + rtSurfaceBodyClearance);
        if (!rt_surface_continues(point, normal, accelerationStructure)) continue;
        nearest = exit;
        beside = point;
    }
    return beside;
}

// LightmapAtlasLayout.Texel.position, including the packed atlas coordinate.
kernel void rt_shadow_bake(texture2d_array<float, access::write> mask [[texture(0)]],
                           device const float4* texels [[buffer(0)]], // position, normal per texel
                           constant RTShadowLight* lights [[buffer(1)]],
                           instance_acceleration_structure accelerationStructure [[buffer(2)]],
                           constant uint& samples [[buffer(3)]],
                           uint2 gid [[thread_position_in_grid]]) {
    float4 position = texels[2 * gid.x];
    float3 normal = texels[2 * gid.x + 1].xyz;
    uint packed = as_type<uint>(position.w);
    uint2 coord = uint2(packed & 65535u, packed >> 16u);
    RTShadowLight light = lights[gid.y];
    float3 origin = rt_surface_texel_origin(position.xyz, normal, accelerationStructure);
    float visibility = rt_shadow_bake_visibility(light, origin, normal, samples, rt_shadow_hash(packed),
                                                 accelerationStructure);
    mask.write(float4(visibility), coord, uint(light.params.z));
}

// rt_shadow_bake over a list of texels: `indices` picks them from `texels`, so a moved caster re-traces only
// the surfaces whose light it can change (SurfaceShadowTexelSelection).
kernel void rt_shadow_bake_listed(texture2d_array<float, access::write> mask [[texture(0)]],
                                  device const float4* texels [[buffer(0)]], // position, normal per texel
                                  constant RTShadowLight* lights [[buffer(1)]],
                                  instance_acceleration_structure accelerationStructure [[buffer(2)]],
                                  constant uint& samples [[buffer(3)]],
                                  device const uint* indices [[buffer(4)]],
                                  uint gid [[thread_position_in_grid]]) {
    float4 position = texels[2 * indices[gid]];
    float3 normal = texels[2 * indices[gid] + 1].xyz;
    uint packed = as_type<uint>(position.w);
    uint2 coord = uint2(packed & 65535u, packed >> 16u);
    RTShadowLight light = lights[0];
    float3 origin = rt_surface_texel_origin(position.xyz, normal, accelerationStructure);
    float visibility = rt_shadow_bake_visibility(light, origin, normal, samples, rt_shadow_hash(packed),
                                                 accelerationStructure);
    mask.write(float4(visibility), coord, uint(light.params.z));
}

// ---- Sky visibility on the surface atlas (`RendererInteriorDaylightSettings.tracesSkyOnSurfaces`) ----

// The rooms a sky ray may end in (`RendererRoomLightGrid`): a ray that ends in one stays in the house, a ray that
// ends anywhere else (the ground, the garden, above the storey) or nowhere sees the sky.
struct RTSkyRooms {
    float4 grid;    // xy = world (x, z) of the grid's origin, z = columns, w = rows
    float4 params;  // x = cell size (m), y = world Y of the storey's floor, z = of its ceiling, w = grid bound (0/1)
    float4 portals; // x = portal count, y = samples along each side of a portal, z = room lookup offset (m)
};

// An opening the sky shines in through (`RendererSkyPortal`), for the rays from inside the rooms.
struct RTSkyPortal {
    float4 centerAndHalfWidth;   // xyz = centre, w = half its width (m)
    float4 normalAndHalfHeight;  // xyz = unit plane normal, w = half its height (m)
    float4 widthAxis;            // xyz = unit axis its width runs along
};

// How far before a ray's hit the room is looked up, so a hit on a wall reads the side the ray came from.
constant float rtSkyRoomLookBack = 0.05;
// How far off the surface a sky ray starts, along the surface's normal.
constant float rtSkyRayOffset = 0.01;
// How far toward its middle an opening's rim is checked, as a share of its half-extent.
constant float rtSkyPortalRimInset = 0.98;
// Sets the cells of an outer wall past its room apart from the open; mirrors `RendererRoomLightGrid.Cell.wallMark`.
constant float rtSkyRoomEdge = 2.0;
// The golden angle, radians: successive samples turn by it, so any run of them spreads over the hemisphere.
constant float rtSkyGoldenAngle = 2.39996323;

// The grid cell over `position`; outside the grid, outside `grid.grid.zw`.
static float2 rt_sky_room_cell(float3 position, constant RTSkyRooms& grid) {
    return floor((position.xz - grid.grid.xy) / max(grid.params.x, 1.0e-3));
}

// The sky share of the cell `position` is in (`RendererRoomLightGrid.Cell.packed`): negative outside every room, and at
// most -`rtSkyRoomEdge` there within an outer wall. Without a grid everything is in the house: only rays that leave the
// scene see the sky.
static float rt_sky_room_share(float3 position, texture2d<float> rooms, constant RTSkyRooms& grid) {
    if (grid.params.w < 0.5) return 0.0;
    if (position.y < grid.params.y || position.y > grid.params.z) return -1.0;
    float2 cell = rt_sky_room_cell(position, grid);
    if (any(cell < 0.0) || any(cell >= grid.grid.zw)) return -1.0;
    return rooms.read(uint2(cell)).a;
}

// The share of the cosine-weighted hemisphere of `normal` at `origin` that the rectangle `corners` covers: its form
// factor, exact (Lambert's formula for a polygon), after clipping it to the half-space in front of the point.
static float rt_sky_rect_form_factor(float3 origin, float3 normal, thread const float3* corners) {
    // A quad clipped by a plane keeps at most five corners.
    float3 clipped[5];
    uint count = 0;
    for (uint i = 0; i < 4; ++i) {
        float3 a = corners[i] - origin;
        float3 b = corners[(i + 1) % 4] - origin;
        float heightA = dot(normal, a);
        float heightB = dot(normal, b);
        if (heightA > 0.0) {
            clipped[count++] = a;
        }
        if ((heightA > 0.0) != (heightB > 0.0)) {
            clipped[count++] = a + (b - a) * (heightA / (heightA - heightB));
        }
    }
    if (count < 3) return 0.0;

    float sum = 0.0;
    for (uint i = 0; i < count; ++i) {
        float3 from = normalize(clipped[i]);
        float3 to = normalize(clipped[(i + 1) % count]);
        float3 across = cross(from, to);
        float length = metal::length(across);
        if (length < 1.0e-6) continue;
        sum += acos(clamp(dot(from, to), -1.0, 1.0)) * dot(normal, across / length);
    }
    return saturate(abs(sum) / (2.0 * M_PI_F));
}

// Whether a ray from `origin` to any corner or side's middle of an opening disagrees with `clear`: the point lies
// where something starts to hide the opening, though its grid of rays all fell on one side
// (`rt_shadow_rim_disagrees` for a light).
static bool rt_sky_portal_rim_disagrees(float3 origin, float3 normal, float3 center, float3 halfWidth,
                                        float3 halfHeight, bool clear,
                                        instance_acceleration_structure accelerationStructure) {
    for (uint i = 0; i < rtShadowRimPoints; ++i) {
        float angle = float(i) * 2.0 * M_PI_F / float(rtShadowRimPoints) + 0.25 * M_PI_F;
        float2 u = clamp(float2(cos(angle), sin(angle)) * M_SQRT2_F, -1.0, 1.0);
        // Just inside the edge, so a ray does not graze the frame the opening is cut in.
        float3 target = center + halfWidth * (u.x * rtSkyPortalRimInset) + halfHeight * (u.y * rtSkyPortalRimInset);
        float3 toTarget = target - origin;
        float distance = length(toTarget);
        float3 direction = toTarget / max(distance, 1.0e-4);
        if (dot(normal, direction) <= 0.0) continue;
        bool open = !rt_shadow_occluded(origin, direction, max(distance - rtSkyRayOffset, 0.0),
                                        accelerationStructure);
        if (open != clear) return true;
    }
    return false;
}

// An opening as a point sees it, for points spread evenly over the solid angle it covers there (Ureña, Fajardo and
// King 2013, "An Area-Preserving Parametrization for Spherical Rectangles").
struct RTSkyPortalView {
    float3 origin;
    float3 x;
    float3 y;
    float3 z;
    // The opening's plane and edges in (x, y, z) from `origin`.
    float z0, x0, x1, y0, y1;
    // The parametrization's own terms.
    float b0, b1, k;
    // The solid angle, steradians.
    float solidAngle;
};

// The least solid angle the parametrization holds at in single precision, steradians: below it the opening's points
// lie much alike, and an even spread over its area does as well.
constant float rtSkyLeastSolidAngle = 1.0e-3;

// The `index`th of the points in the unit square an opening is seen through: Roberts' R2 sequence. Whatever edge hides
// part of the opening passes the points one at a time, so what a surface sees of it changes in small even steps. Every
// texel takes the same points: points of its own would leave the texels' errors as blotches.
static float2 rt_sky_portal_sample(uint index) {
    return fract(0.5 + float(index + 1u) * float2(0.7548776662, 0.5698402910));
}

static RTSkyPortalView rt_sky_portal_view(float3 origin, float3 corner, float3 x, float3 y, float width,
                                          float height) {
    RTSkyPortalView view;
    float3 toCorner = corner - origin;
    float3 z = cross(x, y);
    float z0 = dot(toCorner, z);
    // The plane lies on the far side of z.
    if (z0 > 0.0) {
        z = -z;
        z0 = -z0;
    }
    view.origin = origin;
    view.x = x;
    view.y = y;
    view.z = z;
    view.z0 = z0;
    view.x0 = dot(toCorner, x);
    view.y0 = dot(toCorner, y);
    view.x1 = view.x0 + width;
    view.y1 = view.y0 + height;

    // The normals of the planes through the point and each edge, and the angles between them.
    float3 v00 = float3(view.x0, view.y0, z0);
    float3 v01 = float3(view.x0, view.y1, z0);
    float3 v10 = float3(view.x1, view.y0, z0);
    float3 v11 = float3(view.x1, view.y1, z0);
    float3 n0 = normalize(cross(v00, v10));
    float3 n1 = normalize(cross(v10, v11));
    float3 n2 = normalize(cross(v11, v01));
    float3 n3 = normalize(cross(v01, v00));
    float g0 = acos(clamp(-dot(n0, n1), -1.0, 1.0));
    float g1 = acos(clamp(-dot(n1, n2), -1.0, 1.0));
    float g2 = acos(clamp(-dot(n2, n3), -1.0, 1.0));
    float g3 = acos(clamp(-dot(n3, n0), -1.0, 1.0));
    view.b0 = n0.z;
    view.b1 = n2.z;
    view.k = 2.0 * M_PI_F - g2 - g3;
    view.solidAngle = g0 + g1 - view.k;
    return view;
}

// The point of the opening at `u` in the unit square.
static float3 rt_sky_portal_point(RTSkyPortalView view, float2 u) {
    if (view.solidAngle < rtSkyLeastSolidAngle) {
        return view.origin + view.x * mix(view.x0, view.x1, u.x) + view.y * mix(view.y0, view.y1, u.y)
            + view.z * view.z0;
    }
    float angle = u.x * view.solidAngle + view.k;
    float f = (cos(angle) * view.b0 - view.b1) / sin(angle);
    float cosine = clamp((f > 0.0 ? 1.0 : -1.0) / sqrt(f * f + view.b0 * view.b0), -1.0, 1.0);
    float x = clamp(-(cosine * view.z0) / max(sqrt(1.0 - cosine * cosine), 1.0e-7), view.x0, view.x1);
    float d = sqrt(x * x + view.z0 * view.z0);
    float h0 = view.y0 / sqrt(d * d + view.y0 * view.y0);
    float h1 = view.y1 / sqrt(d * d + view.y1 * view.y1);
    float h = mix(h0, h1, u.y);
    float y = h * h < 1.0 - 1.0e-6 ? clamp(h * d / sqrt(1.0 - h * h), view.y0, view.y1)
        : (h > 0.0 ? view.y1 : view.y0);
    return view.origin + view.x * x + view.y * y + view.z * view.z0;
}

// The share of the sky a point in a room sees through the openings its room sees: `range` (first, count) of
// `portalIndices`. Each opening's share of the cosine-weighted hemisphere is exact (`rt_sky_rect_form_factor`); rays to
// points on it only say how much of it is clear, weighted by what each point adds. This ratio estimator (Heitz et al.
// 2018, "Combining analytic direct illumination and stochastic shadows") stays between 0 and 1. The points are spread
// over the solid angle, not over the opening's area: from beside a window, centimetres off it, a few points near by
// would stand for nearly all of its light, and the wall there came out speckled. What lies past an opening counts as sky, the ground as well, as for the hemisphere's
// rays.
static float rt_sky_through_portals(float3 origin, float3 normal, uint2 range,
                                    constant RTSkyPortal* portals, constant uint* portalIndices,
                                    constant RTSkyRooms& grid,
                                    instance_acceleration_structure accelerationStructure) {
    uint side = max(uint(grid.portals.y), 1u);
    float seen = 0.0;
    for (uint p = range.x; p < range.x + range.y; ++p) {
        RTSkyPortal portal = portals[portalIndices[p]];
        float3 center = portal.centerAndHalfWidth.xyz;
        float3 planeNormal = portal.normalAndHalfHeight.xyz;
        float3 halfWidth = portal.widthAxis.xyz * portal.centerAndHalfWidth.w;
        float3 halfHeight = cross(planeNormal, portal.widthAxis.xyz) * portal.normalAndHalfHeight.w;
        // A point in the opening's plane sees none of it.
        if (abs(dot(origin - center, planeNormal)) < 1.0e-3) continue;
        float3 corners[4] = {
            center - halfWidth - halfHeight, center + halfWidth - halfHeight,
            center + halfWidth + halfHeight, center - halfWidth + halfHeight
        };
        float share = rt_sky_rect_form_factor(origin, normal, corners);
        if (share <= 0.0) continue;

        RTSkyPortalView view = rt_sky_portal_view(origin, corners[0], portal.widthAxis.xyz,
                                                  cross(planeNormal, portal.widthAxis.xyz),
                                                  2.0 * portal.centerAndHalfWidth.w,
                                                  2.0 * portal.normalAndHalfHeight.w);
        bool isEven = view.solidAngle >= rtSkyLeastSolidAngle;

        // Where the first rays disagree, something stands in the way of part of the opening: four times as many more
        // look at it again, as `rt_shadow_bake_visibility` does at a penumbra.
        float clear = 0.0;
        float total = 0.0;
        uint drawn = 0;
        for (uint pass = 0; pass < 2; ++pass) {
            if (pass == 1 && (clear <= 0.0 || clear >= total)
                && !rt_sky_portal_rim_disagrees(origin, normal, center, halfWidth, halfHeight, clear > 0.0,
                                                accelerationStructure)) {
                break;
            }
            uint passSide = side << pass;
            for (uint i = 0; i < passSide * passSide; ++i) {
                float3 target = rt_sky_portal_point(view, rt_sky_portal_sample(drawn++));
                float3 toTarget = target - origin;
                float distance = length(toTarget);
                float3 direction = toTarget / max(distance, 1.0e-4);
                float cosReceiver = dot(normal, direction);
                if (cosReceiver <= 0.0) continue;
                float weight = isEven ? cosReceiver
                    : cosReceiver * abs(dot(planeNormal, direction)) / max(distance * distance, 1.0e-4);
                total += weight;
                if (!rt_shadow_occluded(origin, direction, max(distance - rtSkyRayOffset, 0.0),
                                        accelerationStructure)) {
                    clear += weight;
                }
            }
        }
        seen += total > 0.0 ? share * clear / total : 0.0;
    }
    return saturate(seen);
}

// The share of the sky `position` sees over the hemisphere of `normal`, cosine-weighted. In a room with openings
// it aims at them (`rt_sky_through_portals`); elsewhere `samples` rays on a golden-angle spiral, turned by `seed`
// per texel, so neighbouring texels do not share one pattern.
static float rt_sky_visibility(float3 position, float3 normal, uint samples, uint seed,
                               instance_acceleration_structure accelerationStructure,
                               texture2d<float> rooms, texture2d<uint> portalRanges, constant RTSkyRooms& grid,
                               constant RTSkyPortal* portals, constant uint* portalIndices) {
    if (dot(normal, normal) < 0.25) return 1.0;
    float3 lookup = position + normal * grid.portals.z;
    if (grid.portals.x > 0.5 && grid.params.w > 0.5 && rt_sky_room_share(lookup, rooms, grid) >= 0.0) {
        uint2 range = portalRanges.read(uint2(rt_sky_room_cell(lookup, grid))).xy;
        return rt_sky_through_portals(position + normal * rtSkyRayOffset, normal, range, portals, portalIndices,
                                      grid, accelerationStructure);
    }
    float3 tangent;
    float3 bitangent;
    rt_shadow_basis(normal, tangent, bitangent);
    float turn = float(seed & 65535u) / 65536.0 * 2.0 * M_PI_F;
    float3 origin = position + normal * rtSkyRayOffset;

    intersector<triangle_data, instancing> skyIntersector;
    skyIntersector.assume_geometry_type(geometry_type::triangle);
    // The nearest hit: the room it ends in decides.
    skyIntersector.accept_any_intersection(false);
    constexpr uint rasterShadowMask = 4u;
    // Rooms end within their outer walls. From a doorway's floor past that edge a ray meets the closed door or the
    // frame without leaving the house: there what ends at the edge is no sky either.
    bool startsAtEdge = rt_sky_room_share(origin, rooms, grid) <= -rtSkyRoomEdge;
    float seen = 0.0;
    for (uint s = 0; s < samples; ++s) {
        float u = (float(s) + 0.5) / float(samples);
        float radius = sqrt(u);
        float angle = float(s) * rtSkyGoldenAngle + turn;
        float3 direction = normalize(tangent * (radius * cos(angle)) + bitangent * (radius * sin(angle))
                                     + normal * sqrt(max(1.0 - u, 0.0)));
        ray skyRay;
        skyRay.origin = origin;
        skyRay.direction = direction;
        skyRay.min_distance = 0.0005;
        skyRay.max_distance = 1.0e5;
        auto hit = skyIntersector.intersect(skyRay, accelerationStructure, rasterShadowMask);
        if (hit.type == intersection_type::none) {
            seen += 1.0;
            continue;
        }
        float3 end = origin + direction * max(hit.distance - rtSkyRoomLookBack, 0.0);
        float share = rt_sky_room_share(end, rooms, grid);
        bool endsInHouse = share >= 0.0 || (startsAtEdge && share <= -rtSkyRoomEdge);
        seen += endsInHouse ? 0.0 : 1.0;
    }
    return seen / float(max(samples, 1u));
}

// Sky visibility of a run of texels into the atlas layer `sky.params.z`, like `rt_shadow_bake`.
kernel void rt_sky_bake(texture2d_array<float, access::write> mask [[texture(0)]],
                        texture2d<float> rooms [[texture(1)]],
                        texture2d<uint> portalRanges [[texture(2)]], // first, count in portalIndices per cell
                        device const float4* texels [[buffer(0)]], // position, normal per texel
                        constant RTShadowLight& sky [[buffer(1)]],
                        instance_acceleration_structure accelerationStructure [[buffer(2)]],
                        constant uint& samples [[buffer(3)]],
                        constant RTSkyRooms& grid [[buffer(5)]],
                        constant RTSkyPortal* portals [[buffer(6)]],
                        constant uint* portalIndices [[buffer(7)]],
                        uint gid [[thread_position_in_grid]]) {
    float4 position = texels[2 * gid];
    float3 normal = texels[2 * gid + 1].xyz;
    uint packed = as_type<uint>(position.w);
    uint2 coord = uint2(packed & 65535u, packed >> 16u);
    float3 origin = rt_surface_texel_origin(position.xyz, normal, accelerationStructure);
    float visibility = rt_sky_visibility(origin, normal, samples, rt_shadow_hash(packed),
                                         accelerationStructure, rooms, portalRanges, grid, portals,
                                         portalIndices);
    mask.write(float4(visibility), coord, uint(sky.params.z));
}

// rt_sky_bake over a list of texels, like `rt_shadow_bake_listed`.
kernel void rt_sky_bake_listed(texture2d_array<float, access::write> mask [[texture(0)]],
                               texture2d<float> rooms [[texture(1)]],
                               texture2d<uint> portalRanges [[texture(2)]],
                               device const float4* texels [[buffer(0)]], // position, normal per texel
                               constant RTShadowLight& sky [[buffer(1)]],
                               instance_acceleration_structure accelerationStructure [[buffer(2)]],
                               constant uint& samples [[buffer(3)]],
                               device const uint* indices [[buffer(4)]],
                               constant RTSkyRooms& grid [[buffer(5)]],
                               constant RTSkyPortal* portals [[buffer(6)]],
                               constant uint* portalIndices [[buffer(7)]],
                               uint gid [[thread_position_in_grid]]) {
    float4 position = texels[2 * indices[gid]];
    float3 normal = texels[2 * indices[gid] + 1].xyz;
    uint packed = as_type<uint>(position.w);
    uint2 coord = uint2(packed & 65535u, packed >> 16u);
    float3 origin = rt_surface_texel_origin(position.xyz, normal, accelerationStructure);
    float visibility = rt_sky_visibility(origin, normal, samples, rt_shadow_hash(packed),
                                         accelerationStructure, rooms, portalRanges, grid, portals,
                                         portalIndices);
    mask.write(float4(visibility), coord, uint(sky.params.z));
}

// Trace the shadow mask. One thread per pixel; loops over ray-traced lights and writes one visibility
// value per light into the corresponding mask-array layer.
kernel void rt_shadow_trace(texture2d<float, access::read> sceneDepth [[texture(0)]],
                            texture2d_array<float, access::write> shadowMask [[texture(1)]],
                            constant RTShadowLight* lights [[buffer(0)]],
                            constant RTShadowUniforms& uniforms [[buffer(1)]],
                            instance_acceleration_structure accelerationStructure [[buffer(2)]],
                            uint2 gid [[thread_position_in_grid]]) {
    uint width = uint(uniforms.traceOptions.y);
    uint height = uint(uniforms.traceOptions.z);
    if (gid.x >= width || gid.y >= height) {
        return;
    }

    float depth = sceneDepth.read(gid).r;
    uint lightCount = uint(uniforms.cameraAndCounts.w);

    // Background pixel (nothing drawn): fully lit for every light, no rays.
    if (depth >= 1.0) {
        for (uint i = 0; i < lightCount; ++i) {
            uint layer = uint(lights[i].params.z);
            shadowMask.write(float4(1.0), gid, layer);
        }
        return;
    }

    // Reconstruct world position from device depth (Metal clip space z in [0,1]).
    float2 uv = (float2(gid) + 0.5) / float2(width, height);
    float4 clip = float4(uv.x * 2.0 - 1.0, (1.0 - uv.y) * 2.0 - 1.0, depth, 1.0);
    float4 worldH = uniforms.invViewProj * clip;
    float3 worldPos = worldH.xyz / worldH.w;
    // Test the actual receiver before paying for smooth-surface correction.
    bool corrected = false;
    float3 origin = worldPos;
    float3 receiverNormal = float3(0.0);

    uint samples = max(1u, uint(uniforms.traceOptions.x));
    uint baseSeed = rt_shadow_hash(gid.x * 1973u + gid.y * 9277u + uint(uniforms.traceOptions.w) * 26699u);

    for (uint i = 0; i < lightCount; ++i) {
        RTShadowLight light = lights[i];
        uint layer = uint(light.params.z);
        float visibility = 1.0;
        if (rt_shadow_in_range(light, worldPos)) {
            if (!corrected) {
                origin = rt_shadow_ray_origin(uniforms.cameraAndCounts.xyz, worldPos, accelerationStructure,
                                              receiverNormal);
                corrected = true;
            }
            visibility = rt_shadow_sample(light, origin, receiverNormal, samples, baseSeed, accelerationStructure);
        }
        shadowMask.write(float4(visibility), gid, layer);
    }
}

// Edge-aware 5x5 box blur on the shadow mask.
//
// One thread per *pixel*, not per pixel-and-layer: the depth neighbourhood that gates the blur is the
// same for every mask layer, so reading it once and filtering all layers inside that loop turns 25
// depth reads per layer into 25 for the whole pixel. The per-layer sums live in a fixed-size array
// with a compile-time bound, which the compiler unrolls into registers — unlike a per-thread *tap
// list*, which is what spills to scratch memory and measured worse.
//
// Must equal `RasterRTShadowPlan.maxMaskLayers` (Swift): the plan never assigns a layer at or above
// it, and a layer the denoise did not write would be read as undefined (once, black) by the forward
// pass. `RayTracedShadowTests` renders exactly this many layers with the denoise on.
#define RT_SHADOW_MAX_MASK_LAYERS 5

kernel void rt_shadow_denoise(texture2d<float, access::read> sceneDepth [[texture(0)]],
                              texture2d_array<float, access::read> maskIn [[texture(1)]],
                              texture2d_array<float, access::write> maskOut [[texture(2)]],
                              constant RTShadowUniforms& uniforms [[buffer(0)]],
                              uint2 gid [[thread_position_in_grid]]) {
    uint width = uint(uniforms.traceOptions.y);
    uint height = uint(uniforms.traceOptions.z);
    if (gid.x >= width || gid.y >= height) {
        return;
    }
    uint layerCount = min(uint(uniforms.cameraAndCounts.w), (uint)RT_SHADOW_MAX_MASK_LAYERS);
    float centerDepth = sceneDepth.read(gid).r;
    if (centerDepth >= 1.0) {
        for (uint l = 0; l < layerCount; ++l) {
            maskOut.write(maskIn.read(gid, l), gid, l);
        }
        return;
    }

    const int radius = 2;
    float sums[RT_SHADOW_MAX_MASK_LAYERS];
    for (uint l = 0; l < (uint)RT_SHADOW_MAX_MASK_LAYERS; ++l) {
        sums[l] = 0.0;
    }
    float weight = 0.0;
    for (int dy = -radius; dy <= radius; ++dy) {
        for (int dx = -radius; dx <= radius; ++dx) {
            int2 p = int2(gid) + int2(dx, dy);
            if (p.x < 0 || p.y < 0 || p.x >= int(width) || p.y >= int(height)) {
                continue;
            }
            uint2 sp = uint2(p);
            float sampleDepth = sceneDepth.read(sp).r;
            // Reject samples across a depth discontinuity to keep penumbrae attached to their caster.
            // The test depends only on depth, so it is shared by every layer.
            float depthDelta = abs(sampleDepth - centerDepth);
            if (sampleDepth >= 1.0 || depthDelta > 0.002) {
                continue;
            }
            for (uint l = 0; l < (uint)RT_SHADOW_MAX_MASK_LAYERS; ++l) {
                if (l < layerCount) {
                    sums[l] += maskIn.read(sp, l).r;
                }
            }
            weight += 1.0;
        }
    }

    for (uint l = 0; l < (uint)RT_SHADOW_MAX_MASK_LAYERS; ++l) {
        if (l < layerCount) {
            float result = weight > 0.0 ? sums[l] / weight : maskIn.read(gid, l).r;
            maskOut.write(float4(result), gid, l);
        }
    }
}
