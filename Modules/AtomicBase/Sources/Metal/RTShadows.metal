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
    auto result = shadowIntersector.intersect(shadowRay, accelerationStructure);
    return result.type != intersection_type::none;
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

    uint samples = max(1u, uint(uniforms.traceOptions.x));
    uint baseSeed = rt_shadow_hash(gid.x * 1973u + gid.y * 9277u + uint(uniforms.traceOptions.w) * 26699u);

    for (uint i = 0; i < lightCount; ++i) {
        RTShadowLight light = lights[i];
        uint layer = uint(light.params.z);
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
            uint state = baseSeed + i * 0x9e3779b9u;
            float visible = 0.0;
            for (uint s = 0; s < samples; ++s) {
                float u1 = rt_shadow_rand(state) * 2.0 - 1.0;
                float u2 = rt_shadow_rand(state) * 2.0 - 1.0;
                float3 target = center + du * u1 + dv * u2;
                float3 toTarget = target - worldPos;
                float dist = length(toTarget);
                if (dist <= 1.0e-4) {
                    visible += 1.0;
                    continue;
                }
                float3 dir = toTarget / dist;
                float3 origin = worldPos + dir * 0.01;
                bool occluded = rt_shadow_occluded(origin, dir, dist - 0.02, accelerationStructure);
                visible += occluded ? 0.0 : 1.0;
            }
            shadowMask.write(float4(visible / float(samples)), gid, layer);
            continue;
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
                shadowMask.write(float4(1.0), gid, layer);
                continue;
            }
            toLightDir = toLight / dist;
            maxDistance = dist;
            // Approximate the source-radius penumbra by an angular half-angle at the shading point.
            float sourceRadius = max(0.0, light.params.x);
            coneAngle = atan(sourceRadius / max(dist, 1.0e-3));
        }

        float3 originOffset = worldPos + toLightDir * 0.01;
        uint state = baseSeed + i * 0x9e3779b9u;
        float visible = 0.0;
        for (uint s = 0; s < samples; ++s) {
            float u1 = rt_shadow_rand(state);
            float u2 = rt_shadow_rand(state);
            float3 dir = rt_shadow_cone_sample(toLightDir, coneAngle, u1, u2);
            bool occluded = rt_shadow_occluded(originOffset, dir, maxDistance, accelerationStructure);
            visible += occluded ? 0.0 : 1.0;
        }
        shadowMask.write(float4(visible / float(samples)), gid, layer);
    }
}

// Edge-aware 5x5 box blur on the shadow mask.
//
// One thread per *pixel*, not per pixel-and-layer: the depth neighbourhood that gates the blur is the
// same for every mask layer, so reading it once and filtering all layers inside that loop turns 25
// depth reads per layer into 25 for the whole pixel. The per-layer sums live in a fixed-size array
// with a compile-time bound, which the compiler unrolls into registers — unlike a per-thread *tap
// list*, which is what spills to scratch memory and measured worse.
#define RT_SHADOW_MAX_MASK_LAYERS 4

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
    float sums[RT_SHADOW_MAX_MASK_LAYERS] = { 0.0, 0.0, 0.0, 0.0 };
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
