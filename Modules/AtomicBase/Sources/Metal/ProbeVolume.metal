// Probe volume update (`RendererProbeVolumeSettings`). One cycle is three dispatches:
// `probe_volume_trace` shoots every probe's rays through the shared acceleration structure and shades
// what they hit; `probe_volume_blend_irradiance` and `probe_volume_blend_depth` fold the rays into each
// probe's octahedral irradiance and distance tiles. Sampling lives in `AtomicLightingABI.h`
// (`atomic_probe_volume_irradiance`), shared with the forward shader.

#include "ShaderCommon.h"
#include "PathTracer/PathTracerTypes.h"
#include <metal_raytracing>
using namespace raytracing;

struct ProbeVolumeUpdateUniforms {
    float4 origin;          // as FrameUniforms.probeVolumeOrigin
    float4 spacing;         // as FrameUniforms.probeVolumeSpacing
    float4 counts;          // as FrameUniforms.probeVolumeCounts
    float4 params;          // as FrameUniforms.probeVolumeParams
    float4x4 rotation;      // this cycle's rotation of the ray pattern
    float4 skyRadiance;     // rgb = radiance of the sky a missed ray sees (ambient + scalar environment), w = environment cube intensity (0 = no cube)
    float4 sunDirection;    // xyz = direction the sun's light travels, w = 1 when there is a sun
    float4 sunRadiance;     // rgb = the sun's colour × intensity
    float4 options;         // x = rays per probe, y = weight of this cycle in the blend, z = probe count, w = 1 when the atlases hold a previous cycle
};

/// Rays longer than this count as misses (metres).
constant float probeRayMaxDistance = 200.0;
/// Transmissive surfaces (glass) a ray passes through before it gives up.
constant uint probeRayMaxPassThrough = 4;
/// Share of a probe's rays that may hit back faces before it counts as inside geometry.
constant float probeBackfaceLimit = 0.25;
/// The cone of rays that tells whether something stands over a probe, as the cosine of its half angle, and the share
/// of them that must meet it.
constant float probeShelterCone = 0.70710678;
constant float probeShelterShare = 0.6;
/// Sharpness of the cosine lobe that folds rays into the distance tiles.
constant float probeDepthSharpness = 50.0;
/// Largest ray count a blend dispatch keeps in threadgroup memory.
constant uint probeMaxRays = 512;

static float3 probe_ray_direction(uint ray, uint count, float4x4 rotation) {
    // Spherical Fibonacci: evenly spread directions, rotated anew every cycle.
    const float goldenAngle = 2.39996322972865332;
    float y = 1.0 - (2.0 * float(ray) + 1.0) / float(count);
    float radius = sqrt(max(0.0, 1.0 - y * y));
    float phi = float(ray) * goldenAngle;
    float3 direction = float3(cos(phi) * radius, y, sin(phi) * radius);
    return normalize((rotation * float4(direction, 0.0)).xyz);
}

static float3 probe_position(uint index, AtomicProbeVolumeGrid grid) {
    uint perLayer = uint(grid.counts.x * grid.counts.z);
    uint y = index / perLayer;
    uint rest = index - y * perLayer;
    uint z = rest / uint(grid.counts.x);
    uint x = rest - z * uint(grid.counts.x);
    return grid.origin + float3(float(x), float(y), float(z)) * grid.spacing;
}

/// Whether a surface lets probe rays through: transmissive glass and portal backdrops.
static bool probe_passes_through(PathTracerTriangle tri) {
    return tri.transmission.x > 0.5 || tri.normalAndLighting.w < -0.5;
}

/// Closest opaque hit along a ray, passing through glass. `hit` is false on a miss.
static PathTracerTriangle probe_closest_hit(float3 origin,
                                            float3 direction,
                                            float maxDistance,
                                            device const PathTracerTriangle* triangles,
                                            device const uint* instanceOffsets,
                                            instance_acceleration_structure accelerationStructure,
                                            thread bool& hit,
                                            thread float& distance) {
    intersector<triangle_data, instancing> query;
    query.assume_geometry_type(geometry_type::triangle);
    float travelled = 0.0;
    PathTracerTriangle tri;
    hit = false;
    for (uint pass = 0; pass <= probeRayMaxPassThrough; ++pass) {
        ray r;
        r.origin = origin + direction * travelled;
        r.direction = direction;
        r.min_distance = 1.0e-4;
        r.max_distance = maxDistance - travelled;
        if (r.max_distance <= 0.0) {
            break;
        }
        auto result = query.intersect(r, accelerationStructure);
        if (result.type != intersection_type::triangle) {
            break;
        }
        tri = triangles[instanceOffsets[result.instance_id] + result.primitive_id];
        travelled += result.distance;
        if (!probe_passes_through(tri)) {
            hit = true;
            distance = travelled;
            return tri;
        }
        travelled += 1.0e-3;
    }
    distance = maxDistance;
    return tri;
}

kernel void probe_volume_trace(constant ProbeVolumeUpdateUniforms& U [[buffer(0)]],
                               device const PathTracerTriangle* triangles [[buffer(1)]],
                               device const uint* instanceOffsets [[buffer(2)]],
                               instance_acceleration_structure accelerationStructure [[buffer(3)]],
                               device float4* rays [[buffer(4)]],
                               texture2d<float> irradianceAtlas [[texture(0)]],
                               texture2d<float> depthAtlas [[texture(1)]],
                               texturecube<float> environmentIrradiance [[texture(2)]],
                               uint2 gid [[thread_position_in_grid]]) {
    uint rayCount = uint(U.options.x);
    uint probeCount = uint(U.options.z);
    if (gid.x >= rayCount || gid.y >= probeCount) {
        return;
    }
    AtomicProbeVolumeGrid grid = atomic_probe_volume_grid(U.origin, U.spacing, U.counts, U.params);
    float3 origin = probe_position(gid.y, grid);
    float3 direction = probe_ray_direction(gid.x, rayCount, U.rotation);
    uint slot = gid.y * rayCount + gid.x;

    bool hit;
    float distance;
    PathTracerTriangle tri = probe_closest_hit(origin, direction, probeRayMaxDistance, triangles, instanceOffsets,
                                               accelerationStructure, hit, distance);
    if (!hit) {
        // The sky: the uniform ambient plus, with an environment, its irradiance along the ray.
        float3 sky = U.skyRadiance.rgb;
        if (U.skyRadiance.w > 0.0) {
            constexpr sampler cubeSampler(coord::normalized, address::clamp_to_edge, filter::linear);
            sky += max(environmentIrradiance.sample(cubeSampler, direction).rgb, float3(0.0)) * U.skyRadiance.w;
        }
        rays[slot] = float4(sky, probeRayMaxDistance);
        return;
    }

    float3 normal = normalize(tri.normalAndLighting.xyz);
    if (dot(normal, direction) > 0.0) {
        // A back face: the probe sits inside geometry this way. Short negative distance marks it.
        rays[slot] = float4(0.0, 0.0, 0.0, -0.2 * distance);
        return;
    }

    float3 baseColor = max(tri.baseColorAndRoughness.rgb, float3(0.0));
    float3 radiance = max(tri.emissionColorAndStrength.rgb, float3(0.0)) * max(tri.emissionColorAndStrength.w, 0.0);
    bool emissiveFlag = tri.material.z > 0.5;
    bool lit = tri.normalAndLighting.w > 0.5;
    if (emissiveFlag || !lit) {
        radiance += baseColor;
        rays[slot] = float4(radiance, distance);
        return;
    }

    float3 position = origin + direction * distance;
    float3 light = float3(0.0);
    if (U.sunDirection.w > 0.5) {
        float3 toSun = -normalize(U.sunDirection.xyz);
        float facing = dot(normal, toSun);
        if (facing > 0.0) {
            bool blocked;
            float blockedDistance;
            probe_closest_hit(position + normal * 0.01, toSun, probeRayMaxDistance, triangles, instanceOffsets,
                              accelerationStructure, blocked, blockedDistance);
            if (!blocked) {
                light += U.sunRadiance.rgb * facing * (1.0 / pi);
            }
        }
    }

    // Light that already bounced: the probes' previous cycle inside the volume, the sky's ambient
    // outside it. Before any cycle the inside contributes nothing rather than an unoccluded sky.
    float coverage = 0.0;
    float3 bounced = float3(0.0);
    if (U.options.w > 0.5) {
        bounced = atomic_probe_volume_irradiance(position, normal, -direction, atomicProbeAnyCover, grid,
                                                 irradianceAtlas, depthAtlas, coverage);
    } else {
        coverage = atomic_probe_volume_coverage(position, grid);
    }
    light += bounced * coverage + U.skyRadiance.rgb * (1.0 - coverage);

    radiance += baseColor * light;
    rays[slot] = float4(radiance, distance);
}

/// Maps a tile texel to the interior texel whose value it holds: interior texels map to themselves,
/// border texels to the texel across the octahedron's seam they continue.
static uint2 probe_border_source(uint2 texel, uint tile) {
    uint inner = tile - 2;
    uint last = tile - 1;
    uint2 source = texel;
    bool left = texel.x == 0, right = texel.x == last, top = texel.y == 0, bottom = texel.y == last;
    if ((left || right) && (top || bottom)) {
        source = uint2(left ? inner : 1, top ? inner : 1);
    } else if (top || bottom) {
        source = uint2(last - texel.x, top ? 1 : inner);
    } else if (left || right) {
        source = uint2(left ? 1 : inner, last - texel.y);
    }
    return source;
}

static float3 probe_texel_direction(uint2 interiorTexel, uint tile) {
    float inner = float(tile - 2);
    float2 octahedral = ((float2(interiorTexel) - 1.0 + 0.5) / inner) * 2.0 - 1.0;
    return atomic_probe_oct_decode(octahedral);
}

kernel void probe_volume_blend_irradiance(constant ProbeVolumeUpdateUniforms& U [[buffer(0)]],
                                          device const float4* rays [[buffer(4)]],
                                          texture2d<float, access::read_write> atlas [[texture(0)]],
                                          uint3 localPosition [[thread_position_in_threadgroup]],
                                          uint3 group [[threadgroup_position_in_grid]]) {
    uint2 local = localPosition.xy;
    threadgroup float4 sharedRays[probeMaxRays];
    threadgroup float3 sharedDirections[probeMaxRays];
    uint rayCount = min(uint(U.options.x), probeMaxRays);
    uint probe = group.x;
    uint lane = local.y * atomicProbeIrradianceTile + local.x;
    uint threads = atomicProbeIrradianceTile * atomicProbeIrradianceTile;
    for (uint ray = lane; ray < rayCount; ray += threads) {
        sharedRays[ray] = rays[probe * rayCount + ray];
        sharedDirections[ray] = probe_ray_direction(ray, rayCount, U.rotation);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float3 direction = probe_texel_direction(probe_border_source(local, atomicProbeIrradianceTile),
                                             atomicProbeIrradianceTile);
    float3 sum = float3(0.0);
    float weightSum = 0.0;
    uint backfaces = 0;
    uint upward = 0;
    uint upwardHits = 0;
    for (uint ray = 0; ray < rayCount; ++ray) {
        float4 traced = sharedRays[ray];
        if (sharedDirections[ray].y > probeShelterCone) {
            upward += 1;
            upwardHits += traced.w < probeRayMaxDistance ? 1 : 0;
        }
        if (traced.w < 0.0) {
            backfaces += 1;
            continue;
        }
        float weight = max(dot(direction, sharedDirections[ray]), 0.0);
        sum += traced.rgb * weight;
        weightSum += weight;
    }
    float3 irradiance = weightSum > 1.0e-5 ? sum / weightSum : float3(0.0);
    bool active = float(backfaces) < probeBackfaceLimit * float(rayCount);
    bool sheltered = float(upwardHits) > probeShelterShare * float(upward);
    float state = active ? (sheltered ? atomicProbeSheltered : atomicProbeOpen) : atomicProbeInactive;

    uint2 texel = atomic_probe_tile_origin(probe, uint(U.counts.w), atomicProbeIrradianceTile) + local;
    float3 previous = atlas.read(texel).rgb;
    // The first cycle into a fresh atlas replaces whatever the texture held.
    float3 blended = U.options.y >= 1.0 ? irradiance : mix(previous, irradiance, saturate(U.options.y));
    atlas.write(float4(blended, state), texel);
}

kernel void probe_volume_blend_depth(constant ProbeVolumeUpdateUniforms& U [[buffer(0)]],
                                     device const float4* rays [[buffer(4)]],
                                     texture2d<float, access::read_write> atlas [[texture(0)]],
                                     uint3 localPosition [[thread_position_in_threadgroup]],
                                     uint3 group [[threadgroup_position_in_grid]]) {
    uint2 local = localPosition.xy;
    threadgroup float sharedDistances[probeMaxRays];
    threadgroup float3 sharedDirections[probeMaxRays];
    uint rayCount = min(uint(U.options.x), probeMaxRays);
    uint probe = group.x;
    uint lane = local.y * atomicProbeDepthTile + local.x;
    uint threads = atomicProbeDepthTile * atomicProbeDepthTile;
    for (uint ray = lane; ray < rayCount; ray += threads) {
        sharedDistances[ray] = rays[probe * rayCount + ray].w;
        sharedDirections[ray] = probe_ray_direction(ray, rayCount, U.rotation);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float maxDistance = max(U.spacing.w, 1.0e-3);
    float3 direction = probe_texel_direction(probe_border_source(local, atomicProbeDepthTile), atomicProbeDepthTile);
    float2 sum = float2(0.0);
    float weightSum = 0.0;
    for (uint ray = 0; ray < rayCount; ++ray) {
        float weight = pow(max(dot(direction, sharedDirections[ray]), 0.0), probeDepthSharpness);
        if (weight <= 1.0e-5) {
            continue;
        }
        float distance = min(abs(sharedDistances[ray]), maxDistance);
        sum += float2(distance, distance * distance) * weight;
        weightSum += weight;
    }
    // No ray near this texel's direction: treat it as open up to the cap.
    float2 moments = weightSum > 1.0e-5 ? sum / weightSum : float2(maxDistance, maxDistance * maxDistance);
    uint2 texel = atomic_probe_tile_origin(probe, uint(U.counts.w), atomicProbeDepthTile) + local;
    float2 previous = atlas.read(texel).rg;
    float2 blended = U.options.y >= 1.0 ? moments : mix(previous, moments, saturate(U.options.y));
    atlas.write(float4(blended, 0.0, 0.0), texel);
}
