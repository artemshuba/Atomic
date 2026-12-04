// Scene lightmap bake (`RendererLightmapSettings`, `MetalLightmapPass`). The host lists every atlas texel
// that lies on lightmapped geometry; `lightmap_bake` traces one cosine-weighted path per texel in a slice
// of that list and adds it to the texel's running sum; `lightmap_resolve` turns the sums into irradiance;
// `lightmap_denoise` smooths it along the surfaces and `lightmap_dilate` spreads it into the gaps between
// charts, so bilinear lookups at a chart's edge never read black. Hits reuse the path tracer's material
// and light code: textured albedo, sun, point, spot and area lights with shadow rays through glass.
//
// Stored value: the cosine-weighted mean incoming radiance (E / π), which the forward shader multiplies by
// the albedo exactly as it does its ambient term.
//
// Light is linear, so it is kept in layers, one per source, summed by weight when shown
// (`lightmap_composite`): layer 0 holds the environment (sky through the openings, emissive and unlit
// surfaces), each further layer one light baked at unit white, or the last one a group of lights at their
// own colours. A path carries one radiance per layer, and a lightmapped hit reads each layer's own last
// result, so every layer bounces only its own light. Turning a light down, off or to another colour changes
// its weight, not its layer.

#include "ShaderCommon.h"
#include "PathTracer/PathTracerIntegrator.h"
#include <metal_raytracing>
using namespace raytracing;

/// Most layers a lightmap holds (`RendererLightmapSettings.maxLayers`).
constant uint lightmapMaxLayers = 16;

struct LightmapBakeUniforms {
    float4 skyRadiance;   // rgb = radiance of the sky a ray that leaves sees, w = environment cube intensity (0 = none)
    float4 range;         // x = texel count, y = first texel of this dispatch, z = sample index, w = threads
    float4 counts;        // x = triangle count, y = texture region count, z = bounces off the lightmap, w = layer count
    float4 atlasSize;     // xy = atlas size in texels, zw = denoise step and pass (denoise only)
    uint4 layers;         // x = layers that gather this sweep (bit mask), y = layers whose feedback holds light, z = the layer a resolve or reset works on, w = 1 when a reset also empties the back-face counts
};

/// One texel on lightmapped geometry: where it lies and which way it faces.
struct LightmapTexel {
    float4 position;      // xyz = world position, w = atlas texel, x | y << 16, as bits
    float4 normal;        // xyz = world normal
};

/// Rays longer than this count as leaving the scene (metres).
constant float lightmapRayMaxDistance = 200.0;
/// Push off the surface before a ray leaves it (metres).
constant float lightmapRayOffset = 0.002;
/// Glass a ray passes through before it gives up.
constant uint lightmapMaxPassThrough = 4;
/// Share of a texel's samples that may meet back faces before it counts as inside geometry.
constant float lightmapBackfaceLimit = 0.3;
/// Edge-stopping sharpness of the denoise: normals and distance from the centre texel's plane.
constant float lightmapDenoiseNormalPower = 32.0;
constant float lightmapDenoisePlaneScale = 4.0;

static uint2 lightmap_texel_coord(LightmapTexel texel) {
    uint packed = as_type<uint>(texel.position.w);
    return uint2(packed & 0xFFFFu, packed >> 16);
}

static float3 lightmap_sky(float3 direction, constant LightmapBakeUniforms& U, texturecube<float> environment) {
    float3 sky = U.skyRadiance.rgb;
    if (U.skyRadiance.w > 0.0) {
        constexpr sampler cubeSampler(coord::normalized, address::clamp_to_edge, filter::linear);
        sky += max(environment.sample(cubeSampler, direction).rgb, float3(0.0)) * U.skyRadiance.w;
    }
    return sky;
}

/// The atlas place of a lightmapped triangle: xy = scale, zw = offset of `uv1`; xy = 0 off the lightmap.
/// Carried in `lightLayerWeights`, which a triangle without baked-lighting layers never reads.
static float4 lightmap_chart(PathTracerTriangle triangle) {
    return triangle.lightmapUV2AndCount.z > 0.0 ? float4(0.0) : triangle.lightLayerWeights;
}

/// Closest hit that is not glass, scaling `throughput` by what each pane lets through.
static PreviewHit lightmap_closest_opaque_hit(thread const RTSceneQuery& scene, float3 origin, float3 direction,
                                              thread float3& throughput) {
    float minDistance = 0.0001;
    PreviewHit hit;
    for (uint pass = 0; pass <= lightmapMaxPassThrough; ++pass) {
        hit = scene.closestHit(origin, direction, lightmapRayMaxDistance, minDistance);
        if (!hit.didHit) {
            return hit;
        }
        float transmission = saturate(hit.triangle.transmission.x);
        if (transmission <= 0.5 || preview_is_portal_backdrop(hit.triangle)) {
            return hit;
        }
        float ior = max(hit.triangle.transmission.y, 1.0001);
        float reflectance = pt_dielectric_fresnel(abs(dot(direction, hit.geometricNormal)), 1.0, ior);
        throughput *= transmission * (1.0 - reflectance);
        if (hit.frontFacing) {
            throughput *= max(hit.triangle.baseColorAndRoughness.rgb, float3(0.02));
        }
        minDistance = nextafter(hit.distance, INFINITY);
    }
    hit.didHit = false;
    throughput = float3(0.0);
    return hit;
}

/// `lights` holds every layer's lights in turn; `layerLights[l]` is layer l's first light and count, and
/// `layerLightUniforms[l]` carries that count for the path tracer's direct-light code.
kernel void lightmap_bake(constant LightmapBakeUniforms& U [[buffer(0)]],
                          constant PathTracerTriangle* triangles [[buffer(1)]],
                          constant uint* instancePrimitiveOffsets [[buffer(2)]],
                          constant uint* primitiveTriangleIndices [[buffer(3)]],
                          instance_acceleration_structure accelerationStructure [[buffer(4)]],
                          constant PathTracerLight* lights [[buffer(5)]],
                          constant PathTracerUniforms* layerLightUniforms [[buffer(6)]],
                          constant PathTracerTextureRegion* regions [[buffer(7)]],
                          device const LightmapTexel* texels [[buffer(8)]],
                          device float4* sums [[buffer(9)]],
                          device float2* backfaces [[buffer(10)]],
                          constant uint2* layerLights [[buffer(11)]],
                          texture2d_array<float> feedback [[texture(0)]],
                          texturecube<float> environment [[texture(1)]],
                          texture2d<float> atlasSRGB8 [[texture(3)]],
                          texture2d<float> atlasLinear8 [[texture(9)]],
                          texture2d<float> atlasHDR [[texture(10)]],
                          sampler materialSampler [[sampler(0)]],
                          uint tid [[thread_position_in_grid]]) {
    if (tid >= uint(U.range.w)) {
        return;
    }
    uint texelCount = uint(U.range.x);
    uint index = (uint(U.range.y) + tid) % texelCount;
    uint sampleIndex = uint(U.range.z);
    LightmapTexel texel = texels[index];

    uint regionCount = uint(U.counts.y);
    PathTracerTextureAtlas atlas{atlasSRGB8, atlasLinear8, atlasHDR};
    PathTracerCutoutContext cutout{atlas, regions, regionCount, materialSampler};
    RTSceneQuery scene{triangles, uint(U.counts.x), instancePrimitiveOffsets, primitiveTriangleIndices,
                       accelerationStructure, cutout};
    constexpr sampler feedbackSampler(coord::normalized, address::clamp_to_edge, filter::linear);
    uint bounces = uint(U.counts.z);
    uint layerCount = min(uint(U.counts.w), lightmapMaxLayers);
    uint gathering = U.layers.x;
    uint feedbackLayers = U.layers.y;
    bool gathersEnvironment = (gathering & 1u) != 0u;

    float3 normal = normalize(texel.normal.xyz);
    float3 origin = texel.position.xyz + normal * lightmapRayOffset;
    uint seed = index * 9781u + 1u;
    float3 direction = preview_cosine_weighted_hemisphere_direction(normal, sampleIndex, seed);
    float3 throughput = float3(1.0);
    float3 radiance[lightmapMaxLayers];
    for (uint layer = 0; layer < lightmapMaxLayers; ++layer) {
        radiance[layer] = float3(0.0);
    }

    for (uint depth = 0; ; ++depth) {
        PreviewHit hit = lightmap_closest_opaque_hit(scene, origin, direction, throughput);
        if (!hit.didHit) {
            if (gathersEnvironment) {
                radiance[0] += throughput * lightmap_sky(direction, U, environment);
            }
            break;
        }
        if (!hit.frontFacing && pt_diffuse_transmission(hit.triangle) <= 0.0) {
            if (depth == 0) {
                // The texel lies inside geometry this way (a floor under a wall): no sample.
                backfaces[index] += float2(1.0);
                return;
            }
            break;
        }

        bool emissive = hit.triangle.material.z > 0.5;
        bool lit = hit.triangle.normalAndLighting.w > 0.5;
        if (emissive || !lit) {
            if (gathersEnvironment) {
                radiance[0] += throughput * preview_unlit_surface_radiance(hit, direction, atlas, regions,
                                                                           regionCount, materialSampler,
                                                                           PT_BAKED_LIGHTING_IGNORED);
            }
            break;
        }

        // What the surface sends back: emission, and its albedo under each layer's lights and under the
        // light of that layer that reaches it already bounced.
        float3 baseColor = preview_base_color(hit, atlas, regions, regionCount, materialSampler);
        if (gathersEnvironment) {
            radiance[0] += throughput * preview_emission(hit, atlas, regions, regionCount, materialSampler);
        }
        for (uint layer = 1; layer < layerCount; ++layer) {
            uint2 layerRange = layerLights[layer];
            if ((gathering & (1u << layer)) == 0u || layerRange.y == 0u) {
                continue;
            }
            radiance[layer] += throughput * preview_direct_lighting(
                hit, baseColor, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, float3(0.0), 1.0, 0.0, 0.0, hit.normal, -direction,
                false, scene, lights + layerRange.x, layerLightUniforms[layer], atlas, regions, regionCount,
                materialSampler, sampleIndex, seed + depth * 7919u + layer * 131u);
        }

        float4 chart = lightmap_chart(hit.triangle);
        if (chart.x > 0.0) {
            float2 uv = hit.lightmapUV * chart.xy + chart.zw;
            for (uint layer = 0; layer < layerCount; ++layer) {
                uint bit = 1u << layer;
                if ((gathering & bit) != 0u && (feedbackLayers & bit) != 0u) {
                    float3 bounced = feedback.sample(feedbackSampler, uv, layer, level(0)).rgb;
                    radiance[layer] += throughput * baseColor * max(bounced, float3(0.0));
                }
            }
            break;
        }
        if (depth >= bounces) {
            break;
        }

        // Off the lightmap (furniture): one more bounce gathers what reaches this surface.
        throughput *= baseColor;
        float3 bounceNormal = hit.normal;
        origin = hit.position + hit.geometricNormal * lightmapRayOffset;
        direction = preview_cosine_weighted_hemisphere_direction(bounceNormal, sampleIndex, seed ^ (depth + 1u) * 2654435761u);
        if (dot(direction, hit.geometricNormal) <= 1e-4) {
            break;
        }
    }

    backfaces[index].y += 1.0;
    for (uint layer = 0; layer < layerCount; ++layer) {
        if ((gathering & (1u << layer)) != 0u && all(isfinite(radiance[layer]))) {
            sums[layer * texelCount + index] += float4(radiance[layer], 1.0);
        }
    }
}

/// One layer's sums (`U.layers.z`) to irradiance at each texel's atlas place; a texel whose samples mostly
/// met back faces, over every sweep since the layout, is left empty.
kernel void lightmap_resolve(constant LightmapBakeUniforms& U [[buffer(0)]],
                             device const LightmapTexel* texels [[buffer(8)]],
                             device const float4* sums [[buffer(9)]],
                             device const float2* backfaces [[buffer(10)]],
                             texture2d<float, access::write> resolved [[texture(0)]],
                             uint tid [[thread_position_in_grid]]) {
    uint texelCount = uint(U.range.x);
    if (tid >= texelCount) {
        return;
    }
    float4 sum = sums[U.layers.z * texelCount + tid];
    float2 back = backfaces[tid];
    uint2 coord = lightmap_texel_coord(texels[tid]);
    if (sum.w <= 0.0 || back.x > lightmapBackfaceLimit * back.y) {
        resolved.write(float4(0.0), coord);
        return;
    }
    resolved.write(float4(sum.rgb / sum.w, 1.0), coord);
}

/// Writes each texel's position and normal at its atlas place, for the denoise.
kernel void lightmap_scatter(constant LightmapBakeUniforms& U [[buffer(0)]],
                             device const LightmapTexel* texels [[buffer(8)]],
                             texture2d<float, access::write> positions [[texture(0)]],
                             texture2d<float, access::write> normals [[texture(1)]],
                             uint tid [[thread_position_in_grid]]) {
    if (tid >= uint(U.range.x)) {
        return;
    }
    LightmapTexel texel = texels[tid];
    uint2 coord = lightmap_texel_coord(texel);
    positions.write(float4(texel.position.xyz, 1.0), coord);
    normals.write(float4(normalize(texel.normal.xyz), 1.0), coord);
}

/// Clears every atlas texel (positions, normals and the resolved light) before a new layout.
kernel void lightmap_clear(texture2d<float, access::write> positions [[texture(0)]],
                           texture2d<float, access::write> normals [[texture(1)]],
                           texture2d<float, access::write> resolved [[texture(2)]],
                           uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= positions.get_width() || gid.y >= positions.get_height()) {
        return;
    }
    positions.write(float4(0.0), gid);
    normals.write(float4(0.0), gid);
    resolved.write(float4(0.0), gid);
}

/// Whether the atlas between `from` and `to` holds light all the way: a tap beyond an empty band (the strip
/// of a floor under a wall) lies on the other side of that wall, even on the same plane.
static bool lightmap_connected(texture2d<float, access::read> source, int2 from, int2 to, int step) {
    for (int k = 1; k < step; ++k) {
        int2 between = from + ((to - from) * k) / step;
        if (source.read(uint2(between)).a <= 0.0) {
            return false;
        }
    }
    return true;
}

/// One à-trous pass (5×5 B3 spline at `step` texels), weighted by agreement of normals and by distance from
/// the centre texel's plane, so light does not cross a corner or blur from one chart into another, and never
/// across empty texels, so it does not pass under a wall.
kernel void lightmap_denoise(constant LightmapBakeUniforms& U [[buffer(0)]],
                             texture2d<float, access::read> source [[texture(0)]],
                             texture2d<float, access::read> positions [[texture(1)]],
                             texture2d<float, access::read> normals [[texture(2)]],
                             texture2d<float, access::write> destination [[texture(3)]],
                             uint2 gid [[thread_position_in_grid]]) {
    uint width = source.get_width();
    uint height = source.get_height();
    if (gid.x >= width || gid.y >= height) {
        return;
    }
    float4 centre = source.read(gid);
    if (centre.a <= 0.0) {
        destination.write(centre, gid);
        return;
    }
    float3 position = positions.read(gid).xyz;
    float3 normal = normals.read(gid).xyz;
    int step = int(U.atlasSize.z);
    // Plane distances are judged against the footprint of this pass, in metres.
    float footprint = max(U.atlasSize.w, 1e-4) * float(step);
    const float kernelWeights[3] = {3.0 / 8.0, 1.0 / 4.0, 1.0 / 16.0};

    float3 sum = float3(0.0);
    float weightSum = 0.0;
    for (int y = -2; y <= 2; ++y) {
        for (int x = -2; x <= 2; ++x) {
            int2 tap = int2(gid) + int2(x, y) * step;
            if (tap.x < 0 || tap.y < 0 || tap.x >= int(width) || tap.y >= int(height)) {
                continue;
            }
            float4 value = source.read(uint2(tap));
            if (value.a <= 0.0 || !lightmap_connected(source, int2(gid), tap, step)) {
                continue;
            }
            float3 tapNormal = normals.read(uint2(tap)).xyz;
            float3 tapPosition = positions.read(uint2(tap)).xyz;
            float normalWeight = pow(saturate(dot(normal, tapNormal)), lightmapDenoiseNormalPower);
            float planeDistance = abs(dot(normal, tapPosition - position));
            float spread = length(tapPosition - position);
            float planeWeight = exp(-lightmapDenoisePlaneScale * planeDistance / footprint);
            // A tap much further away in the world than in the atlas lies on another chart.
            float reachWeight = spread > footprint * 3.5 ? 0.0 : 1.0;
            float weight = kernelWeights[abs(x)] * kernelWeights[abs(y)] * normalWeight * planeWeight * reachWeight;
            sum += value.rgb * weight;
            weightSum += weight;
        }
    }
    destination.write(float4(weightSum > 0.0 ? sum / weightSum : centre.rgb, 1.0), gid);
}

/// Fills an empty texel with the mean of its lit neighbours, so the gaps around charts carry their edge.
kernel void lightmap_dilate(texture2d<float, access::read> source [[texture(0)]],
                            texture2d<float, access::write> destination [[texture(1)]],
                            uint2 gid [[thread_position_in_grid]]) {
    uint width = source.get_width();
    uint height = source.get_height();
    if (gid.x >= width || gid.y >= height) {
        return;
    }
    float4 centre = source.read(gid);
    if (centre.a > 0.0) {
        destination.write(centre, gid);
        return;
    }
    float3 sum = float3(0.0);
    float count = 0.0;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            int2 tap = int2(gid) + int2(x, y);
            if (tap.x < 0 || tap.y < 0 || tap.x >= int(width) || tap.y >= int(height)) {
                continue;
            }
            float4 value = source.read(uint2(tap));
            if (value.a > 0.0) {
                sum += value.rgb;
                count += 1.0;
            }
        }
    }
    destination.write(count > 0.0 ? float4(sum / count, 1.0) : float4(0.0), gid);
}

/// Empties one layer's running sums (`U.layers.z`) before a new accumulation, and after a new layout the
/// back-face counts too (`U.layers.w`).
kernel void lightmap_reset(constant LightmapBakeUniforms& U [[buffer(0)]],
                           device float4* sums [[buffer(9)]],
                           device float2* backfaces [[buffer(10)]],
                           uint tid [[thread_position_in_grid]]) {
    uint texelCount = uint(U.range.x);
    if (tid >= texelCount) {
        return;
    }
    sums[U.layers.z * texelCount + tid] = float4(0.0);
    if (U.layers.w != 0u) {
        backfaces[tid] = float2(0.0);
    }
}

/// The shown lightmap: every layer that holds light, times its weight (rgb; a = 1 when the layer is shown),
/// the daylight's layers into `destination` and the lamps' (`lampLayers`, a bit mask) into `lampDestination`,
/// so the forward shader can scale them apart under a roof. Reads and writes whole atlas texels, so a ray hit
/// can look its texel up in the result as well.
kernel void lightmap_composite(constant LightmapBakeUniforms& U [[buffer(0)]],
                               constant float4* weights [[buffer(12)]],
                               constant uint& lampLayers [[buffer(13)]],
                               texture2d_array<float, access::read> layers [[texture(0)]],
                               texture2d<float, access::write> destination [[texture(1)]],
                               texture2d<float, access::write> lampDestination [[texture(2)]],
                               uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= destination.get_width() || gid.y >= destination.get_height()) {
        return;
    }
    uint layerCount = min(uint(U.counts.w), lightmapMaxLayers);
    float3 daylight = float3(0.0);
    float3 lamps = float3(0.0);
    float coverage = 0.0;
    for (uint layer = 0; layer < layerCount; ++layer) {
        float4 weight = weights[layer];
        if (weight.a <= 0.0) {
            continue;
        }
        float4 value = layers.read(gid, layer);
        if ((lampLayers & (1u << layer)) != 0u) {
            lamps += value.rgb * weight.rgb;
        } else {
            daylight += value.rgb * weight.rgb;
        }
        coverage = max(coverage, value.a);
    }
    destination.write(float4(daylight, coverage), gid);
    lampDestination.write(float4(lamps, coverage), gid);
}
