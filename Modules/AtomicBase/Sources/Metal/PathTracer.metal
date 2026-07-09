#include "ShaderCommon.h"
using namespace raytracing;

// Portable GPU path-tracer path. It traces a CPU-built linear BVH in Metal compute,
// accumulates jittered samples in an HDR ping-pong buffer, and resolves through a small
// normal/depth-aware denoise filter. The goal is progressive still-preview quality on every
// Apple GPU, with Metal RT available as a backend-specific acceleration path.

constant uint previewToneMappingReinhard = 1;
constant uint previewToneMappingACESApproximation = 2;

// Packed triangle record uploaded from `SceneRenderSnapshot`. Fields are float4-aligned to keep
// Swift/Metal layout predictable and to make future Metal RT / compute backends share one source
// snapshot format.
struct PathTracerTriangle {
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
    // Per-object motion delta = prevWorld * inverse(curWorld), the affine transform that maps this
    // frame's world-space hit point to where that same surface point sat LAST frame in world space.
    // Three rows of a 4x4; the affine bottom row is implicit [0,0,0,1]. Identity for a
    // static object (and for deformers, which fall back to camera-only motion), so a moving-camera-only
    // frame reprojects exactly as before → the motion-vector AOV stays bit-identical on static scenes.
    float4 motionRow0;
    float4 motionRow1;
    float4 motionRow2;
};

// Maps a current-frame world-space point to its previous-frame world position via the per-triangle
// motion delta (identity → returns `point` unchanged, the static / camera-only path).
static float3 pt_previous_world_position(thread const PathTracerTriangle& triangle, float3 point) {
    float4 p = float4(point, 1.0);
    return float3(dot(triangle.motionRow0, p),
                  dot(triangle.motionRow1, p),
                  dot(triangle.motionRow2, p));
}

struct PathTracerBVHNode {
    float4 boundsMin;
    float4 boundsMax;
    uint4 data;
};

struct PathTracerLight {
    float4 positionAndType;
    float4 directionAndRange;
    float4 colorAndIntensity;
    float4 shadowData;
    float4 volumetricData;
    float4 rtShadowData; // appended to match GPULight (raster RT-shadow layer); unused by the path tracer
    float4 areaTangentAndHalfWidth; // appended to match GPULight: area rect world tangent + half-width
    float4 areaData;                // appended to match GPULight: x=half-height, y=two-sided (0/1)
};

// One emissive triangle for next-event estimation (P2). World-space and self-contained so it is
// independent of acceleration-structure triangle ordering (shared by both PT backends).
struct PathTracerEmissiveLight {
    float4 v0;              // xyz: world-space triangle vertex 0; w: power CDF upper bound (fallback scan)
    float4 v1;              // xyz: world-space triangle vertex 1; w: selection pdf (power / totalPower)
    float4 v2;              // xyz: world-space triangle vertex 2; w: total emissive power (all emitters)
    float4 emissionAndArea; // rgb: emitted radiance (colour * strength), w: triangle area
    float4 aliasData;       // x: alias emitter index; y: accept threshold q in [0,1]; zw: reserved (Walker)
};

// Walker alias-table sample: O(1) power-proportional emitter selection. Draw a bucket uniformly, then a
// second uniform decides whether to keep the bucket's emitter or jump to its alias. `count` must be > 0.
static uint pt_sample_emitter_alias(constant PathTracerEmissiveLight* emissiveLights,
                                    uint count, float u0, float u1) {
    uint bucket = min((uint)(u0 * (float)count), count - 1u);
    float threshold = emissiveLights[bucket].aliasData.y;
    if (u1 < threshold) {
        return bucket;
    }
    return min((uint)(emissiveLights[bucket].aliasData.x), count - 1u);
}

// Per-pixel ReSTIR DI reservoir (temporal + spatial reuse). Mirrors `GPUReservoir` (MetalShaderTypes.swift).
struct PathTracerReservoir {
    float4 sample;   // x: emitter index (float), yz: barycentric (su, b1) sample params, w: M (sample count)
    float4 weight;   // x: W (contribution weight), y: target pdf at store time, z: valid (0/1), w: reserved
    float4 geometry; // xyz: store-time world shading normal, w: primary-hit distance (spatial-reuse guard)
};

struct PathTracerTextureRegion {
    float4 originAndScale;
    float4 texelSizeAndFlags;
};

struct PathTracerUniforms {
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
    float4x4 previousViewProjection;
    // Sampling-quality knobs (appended, GPU-struct append-only). x: MIS mode for the single-sample-NEE
    // vs BSDF-hit emitter pair (0 = binary lobe-split, 1 = balance heuristic). y: total emissive power
    // (sum of luminance(radiance)*area over all emitters) — lets a BSDF continuation that hits an emitter
    // reconstruct that emitter's NEE selection pdf without the emitter-buffer index. z: environment
    // importance sampling (0/1). w: diagnostic — force UNIFORM emitter selection instead of the
    // power-weighted alias table (0 = alias/importance, 1 = uniform); test-only A/B baseline.
    float4 samplingParams;
    // ReSTIR reuse knobs (appended, GPU-struct append-only). x: spatial reuse enabled (0/1). y: spatial tap
    // count. z: spatial radius (pixels). w: reserved.
    float4 restirReuse;
    // Thin-lens depth-of-field knobs (appended, GPU-struct append-only). x: lens aperture radius (world
    // units; 0 = pinhole, byte-identical to the classic primary ray). y: focus-plane distance (world units,
    // along the forward axis). z: keep resolve denoise active past the live-preview early-sample window
    // (used by still renders). w: reserved.
    float4 cameraLens;
};

// Normalized pinhole view-ray direction for a pixel's view-plane coordinates (`viewX`/`viewY` already
// carry the principal-point offset and aspect scale). Shared by the depth reconstruction and the
// primary-ray generator so both stay in lockstep; the thin-lens path builds on this exact base ray.
static float3 pt_pinhole_ray_direction(constant PathTracerUniforms& uniforms, float viewX, float viewY) {
    return normalize(
        uniforms.cameraForward.xyz +
        uniforms.cameraRight.xyz * viewX +
        uniforms.cameraUp.xyz * viewY
    );
}

struct PathTracerDepthIn {
    float4 position [[position]];
    float2 uv;
};

struct PathTracerDepthOut {
    float depth [[depth(any)]];
};

fragment PathTracerDepthOut f_path_tracer_depth(
    PathTracerDepthIn in [[stage_in]],
    texture2d<float> attributes [[texture(0)]],
    constant PathTracerUniforms& uniforms [[buffer(0)]]
) {
    PathTracerDepthOut out;
    out.depth = 1.0;

    uint width = attributes.get_width();
    uint height = attributes.get_height();
    if (width == 0 || height == 0 ||
        uniforms.viewport.x <= 0.0 || uniforms.viewport.y <= 0.0) {
        return out;
    }

    float2 uv = clamp(in.uv, float2(0.0), float2(1.0));
    uint2 coord = uint2(
        min((uint)(uv.x * (float)width), width - 1),
        min((uint)((1.0 - uv.y) * (float)height), height - 1)
    );
    float hitDistance = attributes.read(coord).w;
    if (hitDistance < 0.0) {
        return out;
    }

    float2 pixel = float2(coord) + 0.5;
    float2 ndc = float2(pixel.x / uniforms.viewport.x, pixel.y / uniforms.viewport.y) * 2.0 - 1.0;
    ndc.y = -ndc.y;
    float viewX = (ndc.x + uniforms.principalPointAndCounts.x) * uniforms.viewport.z * uniforms.viewport.w;
    float viewY = (ndc.y + uniforms.principalPointAndCounts.y) * uniforms.viewport.z;
    // Reconstructs the hit position along the PINHOLE ray. With depth of field the stored distance is along
    // a lens-jittered ray, so this is a sub-`aperture`-radius approximation for the depth AOV — the lens
    // sample for this pixel/frame is not persisted and cannot be recovered here. Identical to the pinhole
    // reconstruction when `cameraLens.x == 0`.
    float3 direction = pt_pinhole_ray_direction(uniforms, viewX, viewY);
    float3 worldPosition = uniforms.cameraPosition.xyz + direction * hitDistance;
    float4 clip = uniforms.viewProjection * float4(worldPosition, 1.0);
    if (fabs(clip.w) < 1e-6) {
        return out;
    }

    out.depth = clamp(clip.z / clip.w, 0.0, 1.0);
    return out;
}

struct PreviewHit {
    float distance;
    float3 position;
    float3 normal;
    float2 uv;
    PathTracerTriangle triangle;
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

static float3 preview_apply_view_transform(float3 linearColor, constant PathTracerUniforms& uniforms) {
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

static float3 preview_background(float3 direction, constant PathTracerUniforms& uniforms) {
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

static float preview_volumetric_density_at(float3 worldPos, constant PathTracerUniforms& uniforms) {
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
                                                PathTracerLight light,
                                                constant PathTracerUniforms& uniforms) {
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
                                              constant PathTracerLight* lights,
                                              constant PathTracerUniforms& uniforms) {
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

// Screen-space motion vector + device depth for the temporal AOVs. `curPoint` is the CURRENT-frame
// world-space surface hit (`w = 1`) or a ray direction for the background (`w = 0`, a point at infinity →
// translation-invariant, rotation still moves it). `prevPoint` is where that same surface point sat LAST
// frame in world space: for a static object it equals `curPoint` (pure camera reprojection); for a mover
// it is the current point pushed through the per-object motion delta (see `pt_previous_world_position`),
// so the AOV captures BOTH camera and object motion. The current point is projected through the current
// view-projection and the previous point through the previous view-projection; motion follows the MetalFX
// convention (points to the pixel's location in the PREVIOUS frame, i.e. prevPixel - curPixel). Depth is
// clip.z/clip.w in [0,1], matching `f_path_tracer_depth`.
static void preview_motion_and_depth(float3 curPoint, float3 prevPoint, float w,
                                     constant PathTracerUniforms& uniforms,
                                     thread float2& outMotion, thread float& outDepth) {
    outMotion = float2(0.0);
    outDepth = 1.0;
    float4 curClip = uniforms.viewProjection * float4(curPoint, w);
    if (fabs(curClip.w) < 1e-6) { return; }
    float2 curNdc = curClip.xy / curClip.w;
    float2 curPixel = float2((curNdc.x * 0.5 + 0.5) * uniforms.viewport.x,
                             (0.5 - curNdc.y * 0.5) * uniforms.viewport.y);
    outDepth = clamp(curClip.z / curClip.w, 0.0, 1.0);

    float4 prevClip = uniforms.previousViewProjection * float4(prevPoint, w);
    if (fabs(prevClip.w) < 1e-6) { return; }
    float2 prevNdc = prevClip.xy / prevClip.w;
    float2 prevPixel = float2((prevNdc.x * 0.5 + 0.5) * uniforms.viewport.x,
                              (0.5 - prevNdc.y * 0.5) * uniforms.viewport.y);
    outMotion = prevPixel - curPixel;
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
                                       PathTracerTriangle triangle,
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

static void preview_accept_triangle_hit(thread PreviewHit& hit,
                                        float3 origin,
                                        float3 direction,
                                        float distance,
                                        float2 barycentricUV,
                                        PathTracerTriangle triangle) {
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
                                                     constant PathTracerTriangle* triangles,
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
        PathTracerTriangle triangle = triangles[i];
        if (preview_intersect_triangle(origin, direction, triangle, candidateDistance, barycentricUV)) {
            preview_accept_triangle_hit(hit, origin, direction, candidateDistance, barycentricUV, triangle);
        }
    }

    return hit;
}

static PreviewHit preview_intersect_scene(float3 origin,
                                          float3 direction,
                                          constant PathTracerTriangle* triangles,
                                          uint triangleCount,
                                          constant PathTracerBVHNode* nodes,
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
                                                   constant PathTracerTriangle* triangles,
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

// --- Scene query abstraction -------------------------------------------------------------------
// One query type per backend, exposing the same two operations so the shading functions can be
// authored once and parameterized by the query. `closestHit` is the ray/geometry intersection;
// `visibility` is the derived shadow/occlusion test. `BVHSceneQuery` walks the uploaded software
// BVH; `RTSceneQuery` uses the hardware instance acceleration structure. The intersector is still
// constructed locally inside the intersect helpers — only the acceleration-structure handle and
// the geometry buffers are stored here.

struct BVHSceneQuery {
    constant PathTracerTriangle* triangles;
    uint triangleCount;
    constant PathTracerBVHNode* nodes;
    uint nodeCount;
    uint rootNodeIndex;

    PreviewHit closestHit(float3 origin, float3 direction, float maxDistance) const {
        return preview_intersect_scene(
            origin, direction, triangles, triangleCount, nodes, nodeCount, rootNodeIndex, maxDistance);
    }

    float visibility(float3 position, float3 normal, float3 lightDirection, float maxDistance) const {
        float3 origin = position + lightDirection * 0.001;
        PreviewHit blocker = closestHit(origin, lightDirection, max(maxDistance, 0.001));
        return blocker.didHit ? 0.0 : 1.0;
    }
};

struct RTSceneQuery {
    constant PathTracerTriangle* triangles;
    uint triangleCount;
    constant uint* instancePrimitiveOffsets;
    constant uint* primitiveTriangleIndices;
    instance_acceleration_structure accelerationStructure;

    PreviewHit closestHit(float3 origin, float3 direction, float maxDistance) const {
        return preview_intersect_scene_metal_rt(
            origin, direction, triangles, triangleCount,
            instancePrimitiveOffsets, primitiveTriangleIndices, accelerationStructure, maxDistance);
    }

    float visibility(float3 position, float3 normal, float3 lightDirection, float maxDistance) const {
        float3 origin = position + lightDirection * 0.001;
        PreviewHit blocker = closestHit(origin, lightDirection, max(maxDistance, 0.001));
        return blocker.didHit ? 0.0 : 1.0;
    }
};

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
                                     constant PathTracerTextureRegion* materialTextureRegions,
                                     uint materialTextureRegionCount,
                                     sampler materialSampler,
                                     float slot,
                                     float2 uv,
                                     float3 fallback) {
    int textureIndex = int(round(slot));
    if (textureIndex < 0 || textureIndex >= int(materialTextureRegionCount)) {
        return fallback;
    }

    PathTracerTextureRegion region = materialTextureRegions[textureIndex];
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
                                 constant PathTracerTextureRegion* materialTextureRegions,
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

static float3 preview_explicit_emission(PathTracerTriangle triangle) {
    return max(triangle.emissionColorAndStrength.rgb, float3(0.0)) * max(triangle.emissionColorAndStrength.w, 0.0);
}

static float3 preview_emission(PreviewHit hit,
                               texture2d<float> materialTextureAtlas,
                               constant PathTracerTextureRegion* materialTextureRegions,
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
                                             constant PathTracerTextureRegion* materialTextureRegions,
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
                                   constant PathTracerTextureRegion* materialTextureRegions,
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
                                     constant PathTracerTextureRegion* materialTextureRegions,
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
    PathTracerTextureRegion displacementRegion = materialTextureRegions[textureIndex];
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
                                                     constant PathTracerTextureRegion* materialTextureRegions,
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

template<typename Scene>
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
                                      thread const Scene& scene,
                                      constant PathTracerLight* lights,
                                      constant PathTracerUniforms& uniforms,
                                      texture2d<float> materialTextureAtlas,
                                      constant PathTracerTextureRegion* materialTextureRegions,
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

    for (uint i = 0; i < lightCount; ++i) {
        PathTracerLight light = lights[i];
        float lightType = light.positionAndType.w;
        bool isDirectional = lightType > 0.5 && lightType < 1.5;
        bool isSpot = lightType > 1.5 && lightType < 2.5;
        // PT type encoding: 3 = ambient (never submitted; skipped), 4 = analytic rect area light.
        bool isAreaRect = lightType > 3.5;
        if (lightType > 2.5 && !isAreaRect) {
            continue;
        }

        float3 L;
        float attenuation = 1.0;
        float shadowMaxDistance = 1.0e6;
        if (isAreaRect) {
            // Analytic rect emitter, next-event estimation: sample a target uniformly on the rect
            // (pdf 1/area) and weight by the standard area-to-solid-angle factor
            // cos(light) * area / d^2 — the same estimator emissive-quad geometry would give this
            // direct term. Shadow rays toward the sampled point make the penumbra match the rect,
            // and the raster path's smooth range window is applied for cross-renderer consistency.
            float3 center = light.positionAndType.xyz;
            float3 rectNormal = normalize(light.directionAndRange.xyz);
            float3 tangent = light.areaTangentAndHalfWidth.xyz;
            float halfWidth = max(light.areaTangentAndHalfWidth.w, 1.0e-4);
            float halfHeight = max(light.areaData.x, 1.0e-4);
            bool twoSided = light.areaData.y > 0.5;

            float2 rotation = preview_hash2(pixelSeed + i * 197u);
            float u = preview_fract(preview_halton(sampleIndex, 5u) + rotation.x) * 2.0 - 1.0;
            float v = preview_fract(preview_halton(sampleIndex, 7u) + rotation.y) * 2.0 - 1.0;
            float3 bitangent = cross(tangent, rectNormal);
            float3 sampledPosition = center + tangent * (u * halfWidth) + bitangent * (v * halfHeight);

            float3 toLight = sampledPosition - hit.position;
            float distanceToLight = max(length(toLight), 1.0e-4);
            L = toLight / distanceToLight;
            float cosLight = dot(rectNormal, -L);
            if (!twoSided && cosLight <= 0.0) {
                continue;
            }
            cosLight = abs(cosLight);

            float range = max(light.directionAndRange.w, 0.0001);
            float normalizedDistance = saturate(length(center - hit.position) / range);
            float window = 1.0 - normalizedDistance * normalizedDistance;
            window *= window;

            float rectArea = 4.0 * halfWidth * halfHeight;
            attenuation = cosLight * rectArea / (distanceToLight * distanceToLight) * window;
            shadowMaxDistance = max(distanceToLight - 0.002, 0.001);
        } else if (isDirectional) {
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
            ? scene.visibility(hit.position, normal, L, shadowMaxDistance)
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
// --- SVGF-class temporal + à-trous denoise fallback -----------------------------------------
//
// The fallback denoise path used when the MetalFX temporal upscaler/denoiser is off or unavailable
// (`RendererPathTracerDenoiser.svgfFallback`). It is a SCOPED SVGF: temporal accumulation with per-object
// motion reprojection + history clamping (the anti-ghosting mechanism), a luminance-variance estimate
// carried in the moments buffer, and 3 variance-guided edge-aware à-trous wavelet iterations. It is NOT the
// full SVGF variance estimator (no spatial 7x7 variance fallback for short histories, no separate
// disocclusion pass).
//
// Denoise runs on demodulated *irradiance* is the textbook SVGF choice; here we denoise the composited HDR
// radiance directly (the demodulation albedo AOV exists but the megakernel accumulates modulated colour),
// which is the documented simplification. Determinism: every stage is a pure function of the AOVs + history
// (no RNG), so a fixed seed still yields a byte-identical image.

// Temporal accumulation for the fallback denoiser. Reprojects the previous denoised colour + luminance
// moments via the motion AOV, clamps the reprojected colour to the current pixel's 3x3 neighbourhood
// (mean +/- k*stddev — the SVGF/TAA anti-ghosting clamp), then blends. Also integrates the luminance first
// and second moments so the à-trous pass can steer by variance. `accumulation` is the raw HDR frame;
// `historyColor`/`historyMoments` are the previous denoised outputs (reprojected). Writes the accumulated
// colour + updated moments + history length (packed in moments.w).
kernel void path_tracer_denoise_temporal(
    texture2d<float, access::read> accumulation [[texture(0)]],
    texture2d<float, access::read> attributes [[texture(1)]],
    texture2d<float, access::read> motion [[texture(2)]],
    texture2d<float, access::read> historyColor [[texture(3)]],
    texture2d<float, access::read> historyMoments [[texture(4)]],
    texture2d<float, access::write> outColor [[texture(5)]],
    texture2d<float, access::write> outMoments [[texture(6)]],
    constant PathTracerUniforms& uniforms [[buffer(0)]],
    uint2 tid [[thread_position_in_grid]]) {
    uint width = accumulation.get_width();
    uint height = accumulation.get_height();
    if (tid.x >= width || tid.y >= height) { return; }

    float3 current = max(accumulation.read(tid).rgb, float3(0.0));
    float curLuma = preview_luminance(current);
    float4 centerAttr = attributes.read(tid);
    float centerDepth = centerAttr.w;

    // Current-frame 3x3 colour moments for the neighbourhood clamp.
    float3 m1 = float3(0.0);
    float3 m2 = float3(0.0);
    float count = 0.0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            uint2 c = preview_clamped_coord(tid, int2(dx, dy), width, height);
            float3 s = max(accumulation.read(c).rgb, float3(0.0));
            m1 += s; m2 += s * s; count += 1.0;
        }
    }
    float3 mean = m1 / count;
    float3 var3 = max(m2 / count - mean * mean, float3(0.0));
    float3 sigma = sqrt(var3);

    // Reproject the previous denoised colour: motion.xy = prevPixel - curPixel (top-left pixels).
    float2 mv = motion.read(tid).xy;
    float2 prevPixelF = float2(tid) + mv;
    int px = int(floor(prevPixelF.x + 0.5));
    int py = int(floor(prevPixelF.y + 0.5));

    // `denoiseFallbackReset` (restirReuse.w on this pass) drops history on a content discontinuity.
    bool reset = uniforms.restirReuse.w > 0.5;
    bool historyValid = !reset && centerDepth >= 0.0
        && px >= 0 && px < int(width) && py >= 0 && py < int(height);

    float3 blended = current;
    float2 outLumaMoments = float2(curLuma, curLuma * curLuma);
    float historyLength = 1.0;
    if (historyValid) {
        uint2 pc = uint2(uint(px), uint(py));
        float3 histColor = max(historyColor.read(pc).rgb, float3(0.0));
        float4 histM = historyMoments.read(pc);
        // History clamp — the anti-ghosting mechanism. A reprojected colour outside the current
        // neighbourhood's mean +/- k*stddev is a disocclusion/edge; clamp it so it cannot ghost.
        float kClamp = 1.5;
        float3 lo = mean - kClamp * sigma;
        float3 hi = mean + kClamp * sigma;
        float3 clampedHist = clamp(histColor, lo, hi);
        float clampDelta = length(histColor - clampedHist);
        // Reset history weight when the clamp had to move the colour a lot (disocclusion), so a freshly
        // revealed surface converges from the current frame instead of dragging stale colour.
        historyLength = min(histM.w, 32.0) + 1.0;
        float disoccl = saturate(clampDelta / (length(sigma) + 1e-3));
        float effHist = mix(historyLength, 1.0, disoccl);
        float alpha = 1.0 / max(effHist, 1.0); // running mean over the (clamped) history
        blended = mix(clampedHist, current, alpha);
        float histLuma = mix(preview_luminance(clampedHist), curLuma, alpha);
        float histLuma2 = mix(histM.y, curLuma * curLuma, alpha);
        outLumaMoments = float2(histLuma, histLuma2);
        historyLength = effHist;
    }

    outColor.write(float4(blended, 1.0), tid);
    outMoments.write(float4(outLumaMoments.x, outLumaMoments.y, 0.0, historyLength), tid);
}

// One edge-aware à-trous wavelet iteration for the fallback denoiser. Uses a 5-tap (per axis) B3-spline
// kernel at stride `2^iteration`, with SVGF edge-stopping weights on depth, world normal, and luminance
// (the luminance weight is scaled by the estimated variance from the moments buffer — high-variance pixels
// trust neighbours more). `stepSize` is 1/2/4 over the three iterations.
kernel void path_tracer_denoise_atrous(
    texture2d<float, access::read> inColor [[texture(0)]],
    texture2d<float, access::read> attributes [[texture(1)]],
    texture2d<float, access::read> moments [[texture(2)]],
    texture2d<float, access::write> outColor [[texture(3)]],
    constant PathTracerUniforms& uniforms [[buffer(0)]],
    constant uint& stepSize [[buffer(1)]],
    uint2 tid [[thread_position_in_grid]]) {
    uint width = inColor.get_width();
    uint height = inColor.get_height();
    if (tid.x >= width || tid.y >= height) { return; }

    float3 centerColor = max(inColor.read(tid).rgb, float3(0.0));
    float4 centerAttr = attributes.read(tid);
    float3 centerNormal = centerAttr.xyz;
    float centerDepth = centerAttr.w;
    float centerLuma = preview_luminance(centerColor);
    if (centerDepth < 0.0) {
        // Background: pass through unfiltered (no geometry to steer by).
        outColor.write(float4(centerColor, 1.0), tid);
        return;
    }

    // Variance from the temporal moments (E[L^2] - E[L]^2), the luminance edge-stopping denominator.
    float4 mo = moments.read(tid);
    float lumaVariance = max(mo.y - mo.x * mo.x, 0.0);
    float sigmaL = sqrt(lumaVariance) + 1e-2;

    // B3-spline row weights {1/16, 1/4, 3/8, 1/4, 1/16} (2D = outer product).
    const float kernelWeights[3] = { 3.0 / 8.0, 1.0 / 4.0, 1.0 / 16.0 };
    const float sigmaDepth = 1.0;
    const float sigmaNormal = 128.0;

    float3 sum = float3(0.0);
    float weightSum = 0.0;
    for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
            int2 offset = int2(dx, dy) * int(stepSize);
            uint2 c = preview_clamped_coord(tid, offset, width, height);
            float4 sAttr = attributes.read(c);
            if (sAttr.w < 0.0) { continue; } // skip background neighbours
            float3 sColor = max(inColor.read(c).rgb, float3(0.0));

            float kernelW = kernelWeights[abs(dx)] * kernelWeights[abs(dy)];
            // Depth edge stopping (relative).
            float depthDelta = abs(sAttr.w - centerDepth) / (sigmaDepth * max(centerDepth, 1e-3) + 1e-4);
            float wDepth = exp(-depthDelta);
            // Normal edge stopping.
            float nDot = max(dot(centerNormal, sAttr.xyz), 0.0);
            float wNormal = pow(nDot, sigmaNormal);
            // Luminance edge stopping, scaled by the variance estimate.
            float lumaDelta = abs(preview_luminance(sColor) - centerLuma) / (4.0 * sigmaL);
            float wLuma = exp(-lumaDelta);

            float w = kernelW * wDepth * wNormal * wLuma;
            sum += sColor * w;
            weightSum += w;
        }
    }

    float3 filtered = weightSum > 1e-5 ? sum / weightSum : centerColor;
    outColor.write(float4(filtered, 1.0), tid);
}

kernel void path_tracer_resolve(texture2d<float, access::write> output [[texture(0)]],
                                      texture2d<float, access::read> accumulation [[texture(1)]],
                                      texture2d<float, access::read> attributes [[texture(2)]],
                                      constant PathTracerUniforms& uniforms [[buffer(0)]],
                                      // 1 when the SVGF-class fallback denoiser already filtered the input
                                      // colour (à-trous output bound to texture(1)); the resolve then skips
                                      // its own spatial filter and does tone-map + bloom only. 0 = legacy.
                                      constant uint& denoiseAlreadyApplied [[buffer(1)]],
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
    bool keepResolveDenoise = uniforms.cameraLens.z > 0.5;
    if (denoiseAlreadyApplied == 0u
        && sampleIndex > 0u
        && (sampleIndex < 96u || keepResolveDenoise)
        && centerDepth >= 0.0
        && denoiseStrength > 0.0) {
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

// --- P1: GGX microfacet specular via VNDF importance sampling (Heitz 2018) ---------------------
// `roughness` is the GGX alpha directly (matching distribution_ggx). The exact Smith masking-
// shadowing is used here — not the raster Schlick-GGX approximation — so the sampling weight is
// energy-conserving: for VNDF the BRDF*cos/pdf reduces to F * G2(V,L) / G1(V).

static float pt_ggx_lambda(float NdotX, float alpha) {
    float cosTheta = clamp(abs(NdotX), 1e-4, 1.0);
    float cos2 = cosTheta * cosTheta;
    float tan2 = max(1.0 - cos2, 0.0) / cos2;
    return 0.5 * (-1.0 + sqrt(1.0 + alpha * alpha * tan2));
}

static float pt_ggx_g1(float NdotX, float alpha) {
    return 1.0 / (1.0 + pt_ggx_lambda(NdotX, alpha));
}

// Height-correlated Smith G2.
static float pt_ggx_g2(float NdotV, float NdotL, float alpha) {
    return 1.0 / (1.0 + pt_ggx_lambda(NdotV, alpha) + pt_ggx_lambda(NdotL, alpha));
}

// Sample a visible microfacet normal in the tangent frame (+Z = surface normal).
static float3 pt_sample_ggx_vndf(float3 Ve, float alpha, float u1, float u2) {
    float3 Vh = normalize(float3(alpha * Ve.x, alpha * Ve.y, Ve.z));
    float lensq = Vh.x * Vh.x + Vh.y * Vh.y;
    float3 T1 = lensq > 0.0 ? float3(-Vh.y, Vh.x, 0.0) * rsqrt(lensq) : float3(1.0, 0.0, 0.0);
    float3 T2 = cross(Vh, T1);
    float r = sqrt(u1);
    float phi = 2.0 * pi * u2;
    float t1 = r * cos(phi);
    float t2 = r * sin(phi);
    float s = 0.5 * (1.0 + Vh.z);
    t2 = (1.0 - s) * sqrt(max(0.0, 1.0 - t1 * t1)) + s * t2;
    float3 Nh = t1 * T1 + t2 * T2 + sqrt(max(0.0, 1.0 - t1 * t1 - t2 * t2)) * Vh;
    return normalize(float3(alpha * Nh.x, alpha * Nh.y, max(1e-6, Nh.z)));
}

// Unpolarized dielectric Fresnel reflectance (exact), with `etaI`/`etaT` the IORs the ray travels
// from/into. Returns 1 at total internal reflection.
static float pt_dielectric_fresnel(float cosThetaI, float etaI, float etaT) {
    cosThetaI = clamp(cosThetaI, 0.0, 1.0);
    float sinThetaT = (etaI / etaT) * sqrt(max(0.0, 1.0 - cosThetaI * cosThetaI));
    if (sinThetaT >= 1.0) {
        return 1.0;
    }
    float cosThetaT = sqrt(max(0.0, 1.0 - sinThetaT * sinThetaT));
    float Rs = (etaT * cosThetaI - etaI * cosThetaT) / (etaT * cosThetaI + etaI * cosThetaT);
    float Rp = (etaI * cosThetaI - etaT * cosThetaT) / (etaI * cosThetaI + etaT * cosThetaT);
    return 0.5 * (Rs * Rs + Rp * Rp);
}

// Balance-heuristic MIS weight for a BSDF-sampled ray that lands on an emitter triangle. Both the
// forward light path (BSDF sampling) and the explicit next-event estimate sample this same emitter, so
// their contributions are combined by the balance heuristic: w_bsdf = p_bsdf / (p_bsdf + p_light), with
// both pdfs in the solid-angle measure at the PREVIOUS shading point.
//   p_bsdf  — the diffuse continuation pdf carried forward (already scaled by the diffuse lobe-selection
//             probability): pDiffuse * cos(theta_out) / pi. Passed in `prevDiffuseBsdfPdf`.
//   p_light — the NEE pdf for THIS emitter triangle as it would have been sampled from the previous
//             point: selectionPdf * dist^2 / (cosLight * area), where selectionPdf = power / totalPower
//             is reconstructed from the hit triangle's luminance*area (matching the CPU-built CDF).
// Folding the lobe-selection probability into p_bsdf is exactly what an earlier attempt omitted, which
// under-counted emissive energy. `prevShadingPoint` is the previous vertex's position (the ray origin).
static float pt_emitter_bsdf_mis_weight(float3 emitterRadiance,
                                        float3 triV0, float3 triV1, float3 triV2,
                                        float3 hitPosition,
                                        float3 prevShadingPoint,
                                        float prevDiffuseBsdfPdf,
                                        float totalEmissivePower) {
    float3 lightCross = cross(triV1 - triV0, triV2 - triV0);
    float area = max(0.5 * length(lightCross), 1e-8);
    float totalPower = max(totalEmissivePower, 1e-8);
    float selectionPdf = clamp(preview_luminance(emitterRadiance) * area / totalPower, 0.0, 1.0);
    float3 toLight = hitPosition - prevShadingPoint;
    float dist2 = max(dot(toLight, toLight), 1e-8);
    float3 wi = toLight * rsqrt(dist2);
    float3 lightNormal = normalize(lightCross);
    float cosLight = abs(dot(lightNormal, wi));
    float pLight = (cosLight > 1e-4) ? selectionPdf * dist2 / (cosLight * area) : 0.0;
    float denom = prevDiffuseBsdfPdf + pLight;
    return denom > 1e-8 ? (prevDiffuseBsdfPdf / denom) : 1.0;
}

// Environment (analytic-gradient background) importance sampling for a diffuse surface. The PT background
// is the zenith/horizon/ground gradient (`preview_background`), not an HDR texture, so a diffuse surface's
// best importance strategy for it is cosine-weighted hemisphere sampling: the sampling pdf `cos/pi` already
// matches the diffuse BRDF*cos integrand, so a full luminance alias table over such a smooth analytic
// gradient adds no meaningful variance reduction for diffuse shading (an HDR environment map — not yet
// bound to the PT kernel — is where an alias table pays off; see the GI design doc's env-IS note).
// Returns the sampled direction and its solid-angle pdf; the caller evaluates `preview_background(wi)`,
// shadow-checks, and MIS-combines with the background-miss BSDF partner.
static float3 pt_sample_environment_direction(float3 normal, uint sampleIndex, uint seed, thread float& pdf) {
    float3 wi = preview_cosine_weighted_hemisphere_direction(normal, sampleIndex, seed);
    pdf = max(dot(normal, wi), 0.0) * (1.0 / 3.14159265);
    return wi;
}

// Re-evaluation of a neighbour/history reservoir's stored light sample at the CURRENT shading point — the
// shared core of ReSTIR temporal and spatial reuse. The stored sample (emitter + barycentric) is fixed;
// its target pdf p̂ and geometric terms are recomputed here so combining stays correct at the reusing pixel
// (a sample that is backfacing or edge-on at this point yields `valid == false` and contributes nothing).
struct PathTracerReuseSample {
    bool valid;
    float3 integrand; // f(x) = diffuseBRDF * cos * Le, unshadowed
    float target;     // p̂(x) = luminance(f(x)) at the current shading point
    float3 wi;
    float dist;
    uint light;
    float su, b1;
};

static PathTracerReuseSample pt_evaluate_reuse_sample(
    PathTracerReservoir res,
    constant PathTracerEmissiveLight* emissiveLights,
    uint emissiveCount,
    float3 shadingPoint,
    float3 normal,
    float3 diffuseBRDF) {
    PathTracerReuseSample out;
    out.valid = false;
    out.integrand = float3(0.0);
    out.target = 0.0;
    out.wi = float3(0.0);
    out.dist = 0.0;
    out.light = 0u;
    out.su = 0.0;
    out.b1 = 0.0;
    if (res.weight.z <= 0.5 || emissiveCount == 0u) { return out; }
    uint li = min(uint(round(res.sample.x)), emissiveCount - 1u);
    float su = res.sample.y, b1 = res.sample.z;
    PathTracerEmissiveLight light = emissiveLights[li];
    float3 lp = light.v0.xyz * (1.0 - su) + light.v1.xyz * b1 + light.v2.xyz * (su - b1);
    float3 toL = lp - shadingPoint;
    float dist = sqrt(max(dot(toL, toL), 1e-8));
    float3 wi = toL / dist;
    float cosS = dot(normal, wi);
    float3 ln = normalize(cross(light.v1.xyz - light.v0.xyz, light.v2.xyz - light.v0.xyz));
    float cosL = abs(dot(ln, wi));
    float3 integrand = diffuseBRDF * max(cosS, 0.0) * light.emissionAndArea.rgb;
    float target = preview_luminance(integrand);
    if (cosS <= 1e-4 || cosL <= 1e-4 || target <= 0.0) { return out; }
    out.valid = true;
    out.integrand = integrand;
    out.target = target;
    out.wi = wi;
    out.dist = dist;
    out.light = li;
    out.su = su;
    out.b1 = b1;
    return out;
}

// P0 path-state foundation: trace one full light path for a pixel sample. A bounded loop with
// throughput tracking and Russian roulette replaces the former fixed 1-bounce gather, so diffuse
// interreflection becomes real multi-bounce transport instead of an artistic constant. Per vertex it
// adds NEE-free direct lighting (the explicit point/spot/directional light loop with shadow rays)
// plus surface emission, then continues along ONE importance-selected lobe (diffuse / specular /
// transmission). Emissive geometry and the environment are gathered by the continuation rays, so
// they are not double counted with the analytic lights. Proper BSDF importance sampling + PDFs (P1)
// and next-event estimation / MIS (P2) refine the per-lobe weights and direct-light sampling later;
// here the lobe weights are approximate. `maxBounces` comes from uniforms.accumulation.z (0 -> a
// small default). Reports the primary hit's shading normal + distance for the resolve/denoise pass.
template<typename Scene>
static float3 pt_trace_path(float3 origin,
                            float3 direction,
                            thread const Scene& scene,
                            constant PathTracerLight* lights,
                            constant PathTracerEmissiveLight* emissiveLights,
                            constant PathTracerUniforms& uniforms,
                            texture2d<float> materialTextureAtlas,
                            constant PathTracerTextureRegion* materialTextureRegions,
                            uint materialTextureRegionCount,
                            sampler materialSampler,
                            uint sampleIndex,
                            uint pixelSeed,
                            thread float3& outPrimaryNormal,
                            thread float& outPrimaryDistance,
                            thread float3& outPrimaryPrevPosition,
                            thread float3& outPrimaryDiffuseAlbedo,
                            thread float3& outPrimarySpecularAlbedo,
                            thread float& outPrimaryRoughness,
                            const device PathTracerReservoir* prevReservoir,
                            device PathTracerReservoir* currentReservoir,
                            uint2 pixelCoord,
                            uint frameWidth,
                            uint frameHeight) {
    float3 throughput = float3(1.0);
    float3 radiance = float3(0.0);
    bool prevBounceWasDiffuse = false; // lobe-split MIS: was the previous continuation the diffuse lobe?
    // Balance-heuristic MIS: the solid-angle pdf (at the previous shading point, INCLUDING the diffuse
    // lobe-selection probability pDiffuse) of having sampled the continuation direction that reached the
    // current hit. Cosine-weighted diffuse gives p_bsdf(wi) = pDiffuse * cos(theta_out) / pi. Only the
    // diffuse lobe is next-event-sampled, so only its pdf enters the MIS weight; other lobes carry 0.
    float prevDiffuseBsdfPdf = 0.0;
    // The raw cosine pdf cos(theta_out)/pi of the diffuse continuation (WITHOUT the lobe-selection factor).
    // This equals the environment-sampling pdf for the same direction, so a diffuse continuation that
    // misses into the background is MIS-combined with the environment NEE using this as p_env.
    float prevDiffuseCosinePdf = 0.0;
    float3 rayOrigin = origin;
    float3 rayDir = normalize(direction);
    outPrimaryNormal = float3(0.0);
    outPrimaryDistance = -1.0;
    outPrimaryPrevPosition = float3(0.0);
    // Demodulation albedo for the MetalFX denoiser. Neutral (diffuse 1, specular 0) for background / no
    // hit so the sky colour passes through unchanged.
    outPrimaryDiffuseAlbedo = float3(1.0);
    outPrimarySpecularAlbedo = float3(0.0);
    outPrimaryRoughness = 1.0;

    uint maxBounces = uniforms.accumulation.z;
    if (maxBounces == 0u) {
        maxBounces = 4u;
    }
    // Russian-roulette start bounce, configured via RendererPathTracerSettings and packed into
    // viewOptions.w by the host (0 falls back to the historical default of 2).
    uint russianRouletteStart = (uint)round(uniforms.viewOptions.w);
    if (russianRouletteStart == 0u) {
        russianRouletteStart = 2u;
    }

    bool envImportanceSampling = uniforms.samplingParams.z > 0.5;
    for (uint bounce = 0u; bounce < maxBounces; ++bounce) {
        PreviewHit hit = scene.closestHit(rayOrigin, rayDir, INFINITY);
        if (!hit.didHit) {
            // Background (analytic environment). A diffuse continuation that misses is the BSDF-sampling
            // partner of the environment NEE below; balance-MIS combine them. The camera ray (bounce 0) and
            // specular continuations have no env-NEE partner and keep full weight.
            float envMisWeight = 1.0;
            if (envImportanceSampling && prevBounceWasDiffuse && prevDiffuseCosinePdf > 0.0) {
                if (uniforms.samplingParams.x > 0.5) {
                    // Balance heuristic: w_bsdf = p_bsdf / (p_bsdf + p_env), both solid-angle.
                    float denom = prevDiffuseBsdfPdf + prevDiffuseCosinePdf;
                    envMisWeight = denom > 1e-8 ? (prevDiffuseBsdfPdf / denom) : 1.0;
                } else {
                    // Binary lobe-split: environment NEE owns the diffuse env term; suppress the BSDF miss.
                    envMisWeight = 0.0;
                }
            }
            radiance += throughput * envMisWeight * preview_background(rayDir, uniforms);
            break;
        }

        bool isEmissive = hit.triangle.material.z > 0.5;
        bool lightingEnabled = hit.triangle.normalAndLighting.w > 0.5;
        PreviewMaterialSample material = preview_material_sample(
            hit, materialTextureAtlas, materialTextureRegions, materialTextureRegionCount, materialSampler);

        if (bounce == 0u) {
            outPrimaryDistance = hit.distance;
            // Per-object motion: map the primary hit's current world position back to where that same
            // surface point sat last frame (identity delta → equals the hit position → camera-only motion).
            outPrimaryPrevPosition = pt_previous_world_position(hit.triangle, hit.position);
            if (isEmissive || !lightingEnabled) {
                outPrimaryNormal = normalize(hit.normal);
                // Emissive/unlit surfaces carry their colour directly — neutral albedo so the denoiser's
                // demodulation passes it through unchanged.
                outPrimaryDiffuseAlbedo = float3(1.0);
                outPrimarySpecularAlbedo = float3(0.0);
                outPrimaryRoughness = 1.0;
            } else {
                outPrimaryNormal = normalize(material.normal);
                // Standard split: diffuse reflectance, and Fresnel F0 (0.04 dielectric, base colour metal).
                outPrimaryDiffuseAlbedo = material.baseColor * (1.0 - material.metallic);
                outPrimarySpecularAlbedo = mix(float3(0.04), material.baseColor, material.metallic);
                outPrimaryRoughness = material.roughness;
            }
        }

        // Emissive or unlit surfaces act as light sources / backdrops; terminate the path here. Emissive
        // surfaces are also sampled by NEE (P2), so a hit reached via a diffuse continuation is suppressed
        // to avoid double counting (matches the additive-emission path below). Non-emissive unlit backdrops
        // are not in the NEE list, so they are never suppressed; the camera ray (bounce 0) always counts.
        if (isEmissive || !lightingEnabled) {
            // A diffuse continuation that hits an emitter is the BSDF-sampling partner of the explicit
            // next-event estimate on that emitter; the two must be combined by MIS to avoid double counting.
            // The camera ray (bounce 0), specular continuations, non-emissive unlit backdrops, the
            // no-NEE-emitter-list case, and the `.bsdfOnly` diagnostic (NEE disabled) always keep full
            // emission (no NEE partner exists for them).
            uint emissiveCountForMis = uniforms.accumulation.w;
            uint risCandidatesForMis = uniforms.acceleration.w;
            // MIS applies only to the single-sample-NEE path (risCandidates == 0). ReSTIR (RIS, > 0) keeps
            // the binary lobe-split: its reservoir derivation assumes NEE takes the whole diffuse direct
            // term, so it fully suppresses this partner (see the RIS block below). BSDF-only (0xFFFFFFFF)
            // has no NEE and keeps full emission.
            bool singleSampleNee = emissiveCountForMis > 0u && risCandidatesForMis == 0u;
            bool restirNee = emissiveCountForMis > 0u && risCandidatesForMis > 0u &&
                             risCandidatesForMis != 0xFFFFFFFFu;

            float emissiveMisWeight = 1.0;
            if (isEmissive && prevBounceWasDiffuse) {
                if (restirNee) {
                    // Binary lobe-split for ReSTIR: NEE owns the diffuse direct-emissive term.
                    emissiveMisWeight = 0.0;
                } else if (singleSampleNee) {
                    bool balanceMis = uniforms.samplingParams.x > 0.5;
                    if (!balanceMis) {
                        // Binary lobe-split (legacy / probe A/B baseline): suppress the BSDF partner.
                        emissiveMisWeight = 0.0;
                    } else {
                        // Balance-heuristic MIS: the diffuse continuation is the light path's BSDF-sampling
                        // partner of the explicit NEE on this emitter — combine them (see the helper).
                        float3 emitterRadiance = preview_unlit_surface_radiance(
                            hit, materialTextureAtlas, materialTextureRegions,
                            materialTextureRegionCount, materialSampler);
                        emissiveMisWeight = pt_emitter_bsdf_mis_weight(
                            emitterRadiance, hit.triangle.v0.xyz, hit.triangle.v1.xyz, hit.triangle.v2.xyz,
                            hit.position, rayOrigin, prevDiffuseBsdfPdf, uniforms.samplingParams.y);
                    }
                }
            }
            radiance += throughput * emissiveMisWeight * preview_unlit_surface_radiance(
                hit, materialTextureAtlas, materialTextureRegions, materialTextureRegionCount, materialSampler);
            break;
        }

        float3 normal = normalize(material.normal);
        float3 viewDir = -rayDir;
        float transmission = saturate(hit.triangle.transmission.x);
        // Seed must vary per sample, otherwise the lobe choice and Russian roulette below are frozen
        // per pixel across samples and that Monte Carlo dimension never converges.
        uint vertexSeed = pixelSeed * 9781u + sampleIndex * 26699u + bounce * 6151u + 17u;

        // NEE mode for this vertex (also reused by the explicit light sampling below). A reflective
        // surface that carries emission is *also* in the NEE emitter list (packEmissiveLights includes any
        // radiant surface, not just those flagged `isEmissive`), so its self-emission reached via a diffuse
        // continuation is the BSDF-sampling partner of that NEE sample and must be MIS-combined too.
        uint neeEmissiveCount = uniforms.accumulation.w;
        uint neeRisCandidates = uniforms.acceleration.w;
        bool singleSampleNeeVertex = neeEmissiveCount > 0u && neeRisCandidates == 0u;
        bool restirNeeVertex = neeEmissiveCount > 0u && neeRisCandidates > 0u &&
                               neeRisCandidates != 0xFFFFFFFFu;

        // Surface self-emission, then analytic direct lighting (with shadow rays). The transmissive
        // fraction passes through instead of reflecting, so scale reflected direct light by
        // (1 - transmission); the transmitted radiance arrives via the continuation ray below.
        // Emission reached via a diffuse continuation is combined with its NEE partner (balance heuristic)
        // or suppressed (binary lobe-split / ReSTIR). The camera ray (bounce 0) and specular continuations
        // keep full emission (no NEE partner exists for them).
        float selfEmissionMisWeight = 1.0;
        if (prevBounceWasDiffuse) {
            if (restirNeeVertex) {
                selfEmissionMisWeight = 0.0; // binary lobe-split (ReSTIR owns the diffuse direct term)
            } else if (singleSampleNeeVertex) {
                selfEmissionMisWeight = (uniforms.samplingParams.x > 0.5)
                    ? pt_emitter_bsdf_mis_weight(
                        material.emission, hit.triangle.v0.xyz, hit.triangle.v1.xyz, hit.triangle.v2.xyz,
                        hit.position, rayOrigin, prevDiffuseBsdfPdf, uniforms.samplingParams.y)
                    : 0.0; // binary lobe-split
            }
        }
        radiance += throughput * material.emission * selfEmissionMisWeight;
        radiance += throughput * (1.0 - transmission) * preview_direct_lighting(
            hit,
            material.baseColor, material.roughness, material.metallic, material.specularStrength,
            material.clearcoat, material.clearcoatRoughness,
            material.sheen, material.sheenTint, material.sheenRoughness,
            material.anisotropy, material.anisotropyRotation,
            material.normal, viewDir, true,
            scene, lights, uniforms,
            materialTextureAtlas, materialTextureRegions, materialTextureRegionCount, materialSampler,
            sampleIndex, vertexSeed);

        // Ambient light: a uniform fill (aggregated ambient-light nodes + environment ambient, packed
        // into uniforms.ambient by the host). Raster and the CPU path tracer both apply it as a flat
        // diffuse term; the GPU path tracer previously dropped it, so ambient lights had no effect in RT.
        // Diffuse albedo only — metals reflect ambient specularly, not diffusely.
        radiance += throughput * material.baseColor * (1.0 - material.metallic)
            * uniforms.ambient.rgb * material.ambientOcclusion;

        // Next-event estimation (P2): explicitly sample the emissive geometry for the diffuse lobe, so
        // diffuse surfaces lit by small emitters converge without waiting for a continuation ray to hit
        // them. Specular emissive reflections stay with the continuation ray; the diffuse continuation's
        // emission is suppressed above to avoid double counting (lobe-split MIS).
        uint emissiveCount = neeEmissiveCount;
        uint risCandidates = neeRisCandidates; // 0 -> single-sample NEE; 0xFFFFFFFF -> BSDF-only (no NEE)
        bool bsdfOnly = risCandidates == 0xFFFFFFFFu;
        float3 diffuseBRDF = material.baseColor * (1.0 - material.metallic) * (1.0 / 3.14159265);

        // Diffuse lobe-selection probability, computed here (before NEE) so both the balance-heuristic NEE
        // weight and the continuation-lobe pick below share ONE value. It must match the lobe weighting
        // used for continuation selection further down (kept in sync by construction). Balance MIS folds
        // this factor into the BSDF-sampling pdf p_bsdf = pDiffuseSelect * cosSurface / pi.
        bool balanceMisEnabled = uniforms.samplingParams.x > 0.5;
        float pDiffuseSelect;
        {
            float3 nDiff = normalize(material.normal);
            float NdotVsel = max(dot(nDiff, viewDir), 1e-4);
            float3 F0sel = mix(float3(0.08 * material.specularStrength), material.baseColor, material.metallic);
            float3 fresnelSel = fresnel_schlick(NdotVsel, F0sel);
            float ccAmountSel = material.clearcoat;
            float ccReflectSel = ccAmountSel > 0.0
                ? fresnel_schlick(NdotVsel, float3(0.04)).x * ccAmountSel : 0.0;
            float3 diffuseAlbedoSel = material.baseColor * (1.0 - material.metallic);
            float wDiffuseSel = preview_luminance(diffuseAlbedoSel) * (1.0 - transmission);
            float wSpecularSel = preview_luminance(fresnelSel) * (1.0 - transmission);
            float wTotalSel = wDiffuseSel + wSpecularSel + transmission + ccReflectSel;
            pDiffuseSelect = wTotalSel > 1e-4 ? (wDiffuseSel / wTotalSel) : 0.0;
        }
        if (emissiveCount > 0u && risCandidates > 0u && !bsdfOnly) {
            // ReSTIR DI (RIS): stream `risCandidates` emissive samples and resample one with probability
            // proportional to its unshadowed contribution (weighted reservoir sampling), then shade the
            // winner with a single shadow ray. Unbiased — only the variance drops. The diffuse
            // BSDF->emissive-hit partner is fully suppressed under RIS (NEE takes the whole diffuse term).
            float wSum = 0.0;
            float3 selectedIntegrand = float3(0.0); // f(X) = diffuseBRDF * cosSurface * Le (unshadowed)
            float selectedTarget = 0.0;             // p̂(X) = luminance(f(X))
            float3 selectedWi = float3(0.0);
            float selectedDist = 0.0;
            uint selectedLight = 0u;                // selected emitter + barycentric params (for the reservoir)
            float selectedSu = 0.0, selectedB1 = 0.0;
            for (uint c = 0u; c < risCandidates; ++c) {
                uint cseed = vertexSeed * 9176u + c * 2654435761u + 13u;
                // O(1) power-proportional selection via the Walker alias table (variance-identical to the
                // O(n) CDF scan; scales to many-emitter scenes).
                float2 aliasXi = preview_hash2(cseed * 2246822539u + 31u);
                uint li = pt_sample_emitter_alias(emissiveLights, emissiveCount, aliasXi.x, aliasXi.y);
                PathTracerEmissiveLight light = emissiveLights[li];
                float selectionPdf = max(light.v1.w, 1e-8);
                float2 bu = preview_hash2(cseed * 2654435789u + 37u);
                float su = sqrt(bu.x);
                float b1 = bu.y * su;
                float3 lightPoint = light.v0.xyz * (1.0 - su) + light.v1.xyz * b1 + light.v2.xyz * (su - b1);
                float3 toLight = lightPoint - hit.position;
                float dist2 = max(dot(toLight, toLight), 1e-8);
                float dist = sqrt(dist2);
                float3 wi = toLight / dist;
                float cosSurface = dot(normal, wi);
                if (cosSurface <= 1e-4) { continue; }
                float3 lightNormal = normalize(cross(light.v1.xyz - light.v0.xyz, light.v2.xyz - light.v0.xyz));
                float cosLight = abs(dot(lightNormal, wi));
                if (cosLight <= 1e-4) { continue; }
                float area = max(light.emissionAndArea.w, 1e-8);
                float sourcePdf = selectionPdf * dist2 / (cosLight * area); // q(x), solid angle
                float3 integrand = diffuseBRDF * cosSurface * light.emissionAndArea.rgb; // f(x)
                float target = preview_luminance(integrand); // p̂(x)
                if (target <= 0.0) { continue; }
                float w = target / max(sourcePdf, 1e-8);
                wSum += w;
                if (preview_hash_unit(cseed * 2654435761u + 7u) * wSum < w) { // replace with prob w/wSum
                    selectedIntegrand = integrand;
                    selectedTarget = target;
                    selectedWi = wi;
                    selectedDist = dist;
                    selectedLight = li;
                    selectedSu = su;
                    selectedB1 = b1;
                }
            }
            // The current RIS reservoir's resampling-weight contribution to a combine is exactly its wSum;
            // M = candidate count. Temporal reuse folds in the previous frame's reservoir below.
            float reservoirM = float(risCandidates);
            float reservoirState = uniforms.ambient.w; // 0 inactive, 1 write-only (first frame), 2 read+write

            // Temporal reuse — primary hit only (the reservoir is screen-space, indexed by pixel). Reproject
            // this hit into the previous frame, read that reservoir, re-evaluate its sample's target pdf at
            // THIS shading point (so reuse stays correct), and WRS-combine. M is capped to bound history.
            // `centerPixel` (the reprojected previous-frame pixel of this hit) also anchors spatial reuse.
            int centerPixel = -1;
            if (bounce == 0u && reservoirState > 1.5 && selectedTarget > 0.0) {
                float4 prevClip = uniforms.previousViewProjection * float4(hit.position, 1.0);
                if (prevClip.w > 1e-6) {
                    float2 pndc = prevClip.xy / prevClip.w;
                    // Map the reprojected position to a pixel with floor(), NOT round(): the camera ray is
                    // jittered (sample = tid + 0.5 + jitter), so the back-projected position is
                    // (prevPixel + 0.5 + jitter) and floor() recovers prevPixel for jitter in [-0.5, 0.5);
                    // round() would land on prevPixel+1 whenever jitter >= 0, reading a neighbour's reservoir
                    // (~half the frames) and biasing the temporal estimate.
                    int px = int(floor((pndc.x * 0.5 + 0.5) * float(frameWidth)));
                    int py = int(floor((0.5 - pndc.y * 0.5) * float(frameHeight)));
                    if (px >= 0 && px < int(frameWidth) && py >= 0 && py < int(frameHeight)) {
                        centerPixel = py * int(frameWidth) + px;
                        PathTracerReservoir prev = prevReservoir[uint(centerPixel)];
                        float prevM = min(prev.sample.w, 20.0); // M cap bounds temporal history length
                        PathTracerReuseSample ev = pt_evaluate_reuse_sample(
                            prev, emissiveLights, emissiveCount, hit.position, normal, diffuseBRDF);
                        if (ev.valid && prevM > 0.0) {
                            float prevContribution = ev.target * prev.weight.x * prevM;
                            wSum += prevContribution;
                            reservoirM += prevM;
                            if (preview_hash_unit(vertexSeed * 40543u + 101u) * wSum < prevContribution) {
                                selectedIntegrand = ev.integrand; selectedTarget = ev.target;
                                selectedWi = ev.wi; selectedDist = ev.dist;
                                selectedLight = ev.light; selectedSu = ev.su; selectedB1 = ev.b1;
                            }
                        }
                    }
                }
            }

            // Spatial reuse (Increment 3) — primary hit only. Merge a small deterministic neighbour set from
            // the PREVIOUS frame's reservoir buffer (fully written last frame → no in-kernel race, and it
            // keeps the single-megakernel invariant: no separate wavefront pass). Each neighbour is gated by a
            // depth/normal validity check against its store-time geometry (rejecting taps across geometry
            // edges), then re-evaluated + WRS-combined at THIS shading point. Combination is the
            // biased-but-clamped variant (M-normalised, no per-sample MIS `Z`): a small, bounded residual bias
            // in exchange for a stable, cheap combine on the existing reservoir layout — see the GI doc's
            // Increment-3 note for the tradeoff. Anchored at `centerPixel` (this hit's previous-frame pixel).
            bool spatialReuse = uniforms.restirReuse.x > 0.5;
            if (bounce == 0u && reservoirState > 1.5 && spatialReuse && centerPixel >= 0 && selectedTarget > 0.0) {
                uint tapCount = uint(max(uniforms.restirReuse.y, 0.0));
                float radius = max(uniforms.restirReuse.z, 1.0);
                int cx = centerPixel % int(frameWidth);
                int cy = centerPixel / int(frameWidth);
                float centerDepth = hit.distance; // primary-hit distance (view-depth proxy)
                for (uint t = 0u; t < tapCount; ++t) {
                    // Deterministic per-pixel disk offset (fixed seed → identical image). Concentric-ish:
                    // sqrt(u) radius keeps taps from clustering at the centre.
                    uint tseed = vertexSeed * 2246822519u + t * 3266489917u + 71u;
                    float2 xi = preview_hash2(tseed);
                    float r = sqrt(xi.x) * radius;
                    float ang = xi.y * 6.28318530718;
                    int nx = cx + int(round(cos(ang) * r));
                    int ny = cy + int(round(sin(ang) * r));
                    if (nx == cx && ny == cy) { continue; }
                    if (nx < 0 || nx >= int(frameWidth) || ny < 0 || ny >= int(frameHeight)) { continue; }
                    PathTracerReservoir nb = prevReservoir[uint(ny) * frameWidth + uint(nx)];
                    if (nb.weight.z <= 0.5) { continue; }
                    // Geometry validity: reject across a normal or depth discontinuity (standard practice —
                    // avoids combining reservoirs from different surfaces, the main source of spatial bias).
                    float3 nbNormal = nb.geometry.xyz;
                    float nbDepth = nb.geometry.w;
                    if (dot(nbNormal, normal) < 0.906) { continue; }              // ~< 25° normal agreement
                    if (abs(nbDepth - centerDepth) > 0.1 * max(centerDepth, 1e-3)) { continue; } // 10% depth
                    float nbM = min(nb.sample.w, 20.0);
                    PathTracerReuseSample ev = pt_evaluate_reuse_sample(
                        nb, emissiveLights, emissiveCount, hit.position, normal, diffuseBRDF);
                    if (!ev.valid || nbM <= 0.0) { continue; }
                    float contribution = ev.target * nb.weight.x * nbM;
                    wSum += contribution;
                    reservoirM += nbM;
                    if (preview_hash_unit(tseed * 2654435761u + 97u) * wSum < contribution) {
                        selectedIntegrand = ev.integrand; selectedTarget = ev.target;
                        selectedWi = ev.wi; selectedDist = ev.dist;
                        selectedLight = ev.light; selectedSu = ev.su; selectedB1 = ev.b1;
                    }
                }
            }

            // Unbiased contribution weight W = (wSum / M) / p̂(selected); shade with one shadow ray.
            float reservoirW = 0.0;
            if (wSum > 0.0 && selectedTarget > 0.0) {
                reservoirW = (wSum / reservoirM) / selectedTarget;
                if (scene.visibility(hit.position, normal, selectedWi, selectedDist - 0.002) > 0.5) {
                    radiance += throughput * selectedIntegrand * reservoirW;
                }
            }

            // Persist this pixel's reservoir for next frame (primary hit only).
            if (bounce == 0u && reservoirState > 0.5) {
                PathTracerReservoir outReservoir;
                outReservoir.sample = float4(float(selectedLight), selectedSu, selectedB1, reservoirM);
                outReservoir.weight = float4(reservoirW, selectedTarget, selectedTarget > 0.0 ? 1.0 : 0.0, 0.0);
                // Store-time geometry for next frame's spatial-reuse validity guard (normal + primary depth).
                outReservoir.geometry = float4(normal, hit.distance);
                currentReservoir[pixelCoord.y * frameWidth + pixelCoord.x] = outReservoir;
            }
        } else if (emissiveCount > 0u && risCandidates == 0u) {
            // Emitter selection. Default: O(1) power-weighted Walker alias table (variance-identical to the
            // O(n) CDF scan in v0.w, retained as a documented fallback), so brighter/larger emitters are
            // chosen more often and selection scales to many-emitter scenes. The `samplingParams.w`
            // diagnostic forces UNIFORM selection (test-only A/B baseline for the importance-sampling win).
            bool uniformSelection = uniforms.samplingParams.w > 0.5;
            float2 aliasXi = preview_hash2(vertexSeed * 2246822539u + 31u);
            uint li;
            float selectionPdfChosen;
            if (uniformSelection) {
                li = min((uint)(aliasXi.x * (float)emissiveCount), emissiveCount - 1u);
                selectionPdfChosen = 1.0 / (float)emissiveCount;
            } else {
                li = pt_sample_emitter_alias(emissiveLights, emissiveCount, aliasXi.x, aliasXi.y);
                selectionPdfChosen = max(emissiveLights[li].v1.w, 1e-8);
            }
            PathTracerEmissiveLight light = emissiveLights[li];
            float2 bu = preview_hash2(vertexSeed * 2654435789u + 37u);
            float su = sqrt(bu.x);
            float b1 = bu.y * su;
            float3 lightPoint = light.v0.xyz * (1.0 - su) + light.v1.xyz * b1 + light.v2.xyz * (su - b1);
            float3 toLight = lightPoint - hit.position;
            float dist2 = max(dot(toLight, toLight), 1e-8);
            float dist = sqrt(dist2);
            float3 wi = toLight / dist;
            float cosSurface = dot(normal, wi);
            float3 lightNormal = normalize(cross(light.v1.xyz - light.v0.xyz, light.v2.xyz - light.v0.xyz));
            float cosLight = abs(dot(lightNormal, wi)); // two-sided emission
            float area = max(light.emissionAndArea.w, 1e-8);
            if (cosSurface > 1e-4 && cosLight > 1e-4 &&
                scene.visibility(hit.position, normal, wi, dist - 0.002) > 0.5) {
                // Area sampling -> solid-angle pdf: selectionPdf * dist^2 / (cosLight * area).
                float pdfLight = selectionPdfChosen * dist2 / (cosLight * area);
                // MIS weight for this NEE sample. Balance heuristic: w_nee = p_light / (p_light + p_bsdf),
                // where p_bsdf is the diffuse BSDF-sampling pdf for the same direction (cosine lobe scaled
                // by the diffuse lobe-selection probability), both in the solid-angle measure. Binary
                // lobe-split (legacy): NEE takes the whole term (w_nee = 1) and the BSDF partner is
                // suppressed at the emissive hit — provably unbiased, matches RIS.
                float neeMisWeight = 1.0;
                if (balanceMisEnabled) {
                    float pBsdf = pDiffuseSelect * cosSurface * (1.0 / 3.14159265);
                    float denom = pdfLight + pBsdf;
                    neeMisWeight = denom > 1e-8 ? (pdfLight / denom) : 1.0;
                }
                radiance += throughput * neeMisWeight * diffuseBRDF * cosSurface * light.emissionAndArea.rgb
                    / max(pdfLight, 1e-6);
            }
        }

        // Environment next-event estimation: explicitly sample the analytic background for the diffuse lobe
        // (cosine-importance-sampled — the right strategy for the smooth gradient environment; see
        // pt_sample_environment_direction). MIS-combined with the background-miss BSDF partner above so the
        // two are not double counted. Skipped for the BSDF-only diagnostic (no NEE).
        if (envImportanceSampling && !bsdfOnly) {
            float pdfEnv = 0.0;
            float3 wiEnv = pt_sample_environment_direction(normal, sampleIndex, vertexSeed * 6151u + 71u, pdfEnv);
            float cosEnv = dot(normal, wiEnv);
            if (cosEnv > 1e-4 && pdfEnv > 1e-6 &&
                scene.visibility(hit.position, normal, wiEnv, 1e16) > 0.5) {
                float3 envRadiance = preview_background(wiEnv, uniforms);
                // Balance MIS: w_env = p_env / (p_env + p_bsdf), p_bsdf = pDiffuseSelect * p_env for the
                // sampled direction (both solid-angle). Binary lobe-split takes the full env term (w = 1)
                // and the background-miss partner is suppressed (envImportanceSampling gates that path too).
                float envNeeMisWeight = 1.0;
                if (balanceMisEnabled) {
                    float pBsdfEnv = pDiffuseSelect * pdfEnv;
                    float denom = pdfEnv + pBsdfEnv;
                    envNeeMisWeight = denom > 1e-8 ? (pdfEnv / denom) : 1.0;
                }
                radiance += throughput * envNeeMisWeight * diffuseBRDF * cosEnv * envRadiance / pdfEnv;
            }
        }

        // Russian roulette: unbiased termination of low-throughput paths.
        if (bounce >= russianRouletteStart) {
            float survive = clamp(max(throughput.x, max(throughput.y, throughput.z)), 0.05, 0.95);
            if (preview_hash_unit(vertexSeed * 2654435761u + 1u) > survive) {
                break;
            }
            throughput /= survive;
        }

        // Pick ONE continuation lobe (diffuse / specular / transmission) by approximate per-lobe
        // importance — the selection probability only affects variance, not bias. Specular is now
        // GGX VNDF importance-sampled (P1); diffuse is cosine-sampled; transmission stays approximate.
        float3 diffuseAlbedo = material.baseColor * (1.0 - material.metallic);
        float NdotV = max(dot(normal, viewDir), 1e-4);
        float3 F0 = mix(float3(0.08 * material.specularStrength), material.baseColor, material.metallic);
        float3 fresnel = fresnel_schlick(NdotV, F0);

        // Clearcoat: a thin clear-dielectric (F0=0.04) layer on top. It reflects `ccReflect` of the
        // incoming energy through its own GGX lobe; the remainder (`baseAtten`) reaches the base lobes.
        float ccAmount = material.clearcoat;
        float ccReflect = ccAmount > 0.0 ? fresnel_schlick(NdotV, float3(0.04)).x * ccAmount : 0.0;
        float baseAtten = 1.0 - ccReflect;

        float wDiffuse = preview_luminance(diffuseAlbedo) * (1.0 - transmission);
        // Transmissive surfaces reflect through the dielectric lobe below, so keep the opaque GGX
        // specular lobe weighted only by the non-transmissive fraction (avoids double reflection).
        float wSpecular = preview_luminance(fresnel) * (1.0 - transmission);
        float wTransmit = transmission;
        float wClearcoat = ccReflect;
        float wTotal = wDiffuse + wSpecular + wTransmit + wClearcoat;
        if (wTotal < 1e-4) {
            break; // fully absorbed
        }
        float pDiffuse = wDiffuse / wTotal;
        float pSpecular = wSpecular / wTotal;
        float pClearcoat = wClearcoat / wTotal;

        float lobeXi = preview_hash_unit(vertexSeed * 40503u + 7u);
        float3 nextDir;
        float3 nextOrigin;
        float surfaceBias = 0.001;
        prevBounceWasDiffuse = (lobeXi < pDiffuse); // lobe-split MIS bookkeeping for the next vertex's emission

        // Balance-heuristic MIS bookkeeping: only the diffuse lobe is next-event-sampled (emitters + env),
        // so only a diffuse continuation has a light-sampling partner. Reset the carried pdfs; the diffuse
        // branch sets them to the chosen direction's solid-angle pdf.
        prevDiffuseBsdfPdf = 0.0;
        prevDiffuseCosinePdf = 0.0;

        if (lobeXi < pDiffuse) {
            // Cosine-weighted diffuse: BRDF*cos/pdf cancels to the albedo. Energy split — light reflected
            // by the specular Fresnel and by the clearcoat doesn't reach the diffuse substrate.
            nextDir = preview_cosine_weighted_hemisphere_direction(normal, sampleIndex, vertexSeed);
            nextOrigin = hit.position + normal * surfaceBias;
            throughput *= diffuseAlbedo * (float3(1.0) - fresnel) * baseAtten / max(pDiffuse, 1e-4);
            // p_bsdf(nextDir) = pDiffuse * cos(theta_next) / pi; p_env(nextDir) = cos(theta_next) / pi (the
            // env NEE cosine-samples the same distribution). Both in the solid-angle measure — the partner
            // pdfs the next vertex's emissive hit / background miss use for their balance weights.
            float cosNext = max(dot(normal, nextDir), 0.0);
            prevDiffuseCosinePdf = cosNext * (1.0 / 3.14159265);
            prevDiffuseBsdfPdf = pDiffuse * prevDiffuseCosinePdf;
        } else if (lobeXi < pDiffuse + pSpecular) {
            // GGX microfacet reflection via VNDF importance sampling: sample a visible half-vector,
            // reflect the ray about it; the BRDF*cos/pdf weight reduces to F * G2(V,L) / G1(V).
            float alpha = max(material.roughness, 0.04);
            float3 specTangent = preview_perpendicular(normal);
            float3 specBitangent = normalize(cross(normal, specTangent));
            float3 Vt = float3(dot(viewDir, specTangent), dot(viewDir, specBitangent), dot(viewDir, normal));
            float2 microXi = preview_hash2(vertexSeed * 2246822519u + 13u);
            float3 Ht = pt_sample_ggx_vndf(Vt, alpha, microXi.x, microXi.y);
            float3 H = normalize(Ht.x * specTangent + Ht.y * specBitangent + Ht.z * normal);
            nextDir = reflect(rayDir, H);
            float NdotL = dot(normal, nextDir);
            if (NdotL <= 1e-4) {
                break; // reflected below the surface: this path sample contributes nothing further
            }
            float3 microFresnel = fresnel_schlick(max(dot(H, viewDir), 1e-4), F0);
            float specWeight = pt_ggx_g2(NdotV, NdotL, alpha) / max(pt_ggx_g1(NdotV, alpha), 1e-4);
            nextOrigin = hit.position + normal * surfaceBias;
            throughput *= microFresnel * specWeight * baseAtten / max(pSpecular, 1e-4);
        } else if (lobeXi < pDiffuse + pSpecular + pClearcoat) {
            // Clearcoat GGX lobe: the same VNDF reflection as specular, but a clear-dielectric F0=0.04 and
            // the clearcoat roughness. It sits on top of the base, so it is not attenuated by baseAtten.
            float ccAlpha = max(material.clearcoatRoughness, 0.04);
            float3 ccTangent = preview_perpendicular(normal);
            float3 ccBitangent = normalize(cross(normal, ccTangent));
            float3 ccVt = float3(dot(viewDir, ccTangent), dot(viewDir, ccBitangent), dot(viewDir, normal));
            float2 ccXi = preview_hash2(vertexSeed * 3266489917u + 23u);
            float3 ccHt = pt_sample_ggx_vndf(ccVt, ccAlpha, ccXi.x, ccXi.y);
            float3 ccH = normalize(ccHt.x * ccTangent + ccHt.y * ccBitangent + ccHt.z * normal);
            nextDir = reflect(rayDir, ccH);
            float ccNdotL = dot(normal, nextDir);
            if (ccNdotL <= 1e-4) {
                break; // reflected below the surface
            }
            float ccFresnelMicro = fresnel_schlick(max(dot(ccH, viewDir), 1e-4), float3(0.04)).x * ccAmount;
            float ccWeight = pt_ggx_g2(NdotV, ccNdotL, ccAlpha) / max(pt_ggx_g1(NdotV, ccAlpha), 1e-4);
            nextOrigin = hit.position + normal * surfaceBias;
            throughput *= ccFresnelMicro * ccWeight / max(pClearcoat, 1e-4);
        } else {
            // Smooth dielectric (glass): exact Fresnel picks reflection vs refraction, with the correct
            // eta/normal for entering vs exiting the medium and total internal reflection. The smooth
            // interaction is lossless — reflect/refract radiance cancels with the sampling probability —
            // so only the lobe-selection prob and an approximate glass tint remain.
            float ior = max(hit.triangle.transmission.y, 1.0001);
            float cosI = dot(rayDir, normal);
            bool entering = cosI < 0.0;
            float3 n = entering ? normal : -normal;
            float etaI = entering ? 1.0 : ior;
            float etaT = entering ? ior : 1.0;
            float reflectance = pt_dielectric_fresnel(min(abs(cosI), 1.0), etaI, etaT);
            float3 refracted = refract(rayDir, n, etaI / etaT);
            bool tir = dot(refracted, refracted) < 1e-6;
            float dieXi = preview_hash_unit(vertexSeed * 2654435789u + 19u);
            if (tir || dieXi < reflectance) {
                nextDir = reflect(rayDir, n);
                nextOrigin = hit.position + n * surfaceBias;
            } else {
                nextDir = normalize(refracted);
                nextOrigin = hit.position - n * surfaceBias;
                if (entering) {
                    throughput *= max(material.baseColor, float3(0.02)); // approximate single-pass glass tint
                }
            }
            float pTransmit = max(1.0 - pDiffuse - pSpecular - pClearcoat, 1e-4);
            throughput *= baseAtten / pTransmit;
        }

        if (dot(nextDir, nextDir) < 1e-6 ||
            max(throughput.x, max(throughput.y, throughput.z)) < 1e-4) {
            break;
        }
        rayOrigin = nextOrigin;
        rayDir = normalize(nextDir);
    }

    return radiance;
}

// Maps a unit-square sample to a point on the unit disk via Shirley's concentric mapping. Lower area
// distortion than the naive `(sqrt(u), 2*pi*v)` polar map, so lens bokeh stays even across the disk.
static float2 pt_concentric_sample_disk(float2 u) {
    float2 offset = 2.0 * u - 1.0;
    if (offset.x == 0.0 && offset.y == 0.0) {
        return float2(0.0);
    }
    float theta;
    float radius;
    if (fabs(offset.x) > fabs(offset.y)) {
        radius = offset.x;
        theta = (pi / 4.0) * (offset.y / offset.x);
    } else {
        radius = offset.y;
        theta = (pi / 2.0) - (pi / 4.0) * (offset.x / offset.y);
    }
    return radius * float2(cos(theta), sin(theta));
}

// Primary camera ray with optional thin-lens depth of field. `viewX`/`viewY` are the pixel's view-plane
// coordinates (already principal-point/aspect corrected); `sampleSeed` advances the lens sample across
// progressive samples (reusing the jitter seed so bokeh converges and stays deterministic under a fixed
// seed) and `pixelSeed` decorrelates the lens sample per pixel (Cranley-Patterson rotation).
//
// When `uniforms.cameraLens.x` (lens radius, world units) is 0 the result is EXACTLY the pinhole ray —
// origin = camera position, direction = the normalized view direction — with no depth-of-field arithmetic
// executed, so the default path is byte-identical. When it is > 0 the origin is jittered over the lens
// disk in the camera right/up basis and re-aimed through the point where the pinhole ray crosses the
// focus plane at `cameraLens.y` (focus distance) along the forward axis. Standard thin-lens: geometry on
// the focus plane stays sharp; nearer/farther geometry blurs, converging with samples.
static void pt_generate_primary_ray(constant PathTracerUniforms& uniforms,
                                    float viewX, float viewY,
                                    uint sampleSeed, uint pixelSeed,
                                    thread float3& outOrigin, thread float3& outDirection) {
    outOrigin = uniforms.cameraPosition.xyz;
    outDirection = pt_pinhole_ray_direction(uniforms, viewX, viewY);

    float lensRadius = uniforms.cameraLens.x;
    if (lensRadius > 0.0) {
        float focusDistance = uniforms.cameraLens.y;
        float2 rotation = preview_hash2(pixelSeed * 9781u + 6151u);
        float2 lensSample = float2(
            preview_fract(preview_halton(sampleSeed, 11u) + rotation.x),
            preview_fract(preview_halton(sampleSeed, 13u) + rotation.y)
        );
        float2 lensDisk = pt_concentric_sample_disk(lensSample) * lensRadius;
        float3 lensOffset = uniforms.cameraRight.xyz * lensDisk.x + uniforms.cameraUp.xyz * lensDisk.y;
        // Divide by the forward-axis cosine so a flat focal PLANE (not a focal sphere) stays sharp.
        float forwardCosine = dot(outDirection, uniforms.cameraForward.xyz);
        float focusT = focusDistance / max(forwardCosine, 1e-4);
        float3 focusPoint = outOrigin + outDirection * focusT;
        outOrigin += lensOffset;
        outDirection = normalize(focusPoint - outOrigin);
    }
}

// One progressive sample pass, shared by both backends: trace one path per pixel sample via
// `pt_trace_path` and blend it into the running accumulation. The only per-backend difference is the
// `Scene` query the kernel hands in.
template<typename Scene>
static void preview_accumulate_pixel(thread const Scene& scene,
                                     constant PathTracerLight* lights,
                                     constant PathTracerEmissiveLight* emissiveLights,
                                     constant PathTracerUniforms& uniforms,
                                     texture2d<float> materialTextureAtlas,
                                     constant PathTracerTextureRegion* materialTextureRegions,
                                     sampler materialSampler,
                                     texture2d<float, access::read> previousAccumulation,
                                     texture2d<float, access::write> nextAccumulation,
                                     texture2d<float, access::write> attributes,
                                     texture2d<float, access::write> motion,
                                     texture2d<float, access::write> depth,
                                     texture2d<float, access::write> diffuseAlbedo,
                                     texture2d<float, access::write> specularAlbedo,
                                     texture2d<float, access::write> roughness,
                                     const device PathTracerReservoir* prevReservoir,
                                     device PathTracerReservoir* currentReservoir,
                                     uint2 tid,
                                     uint width,
                                     uint height) {
    uint sampleIndex = uniforms.accumulation.x;       // accumulation blend weight (resets on camera move)
    uint frameIndex = uniforms.acceleration.z;          // free-running jitter + RNG seed (varies every frame)
    float2 pixel = float2(tid) + 0.5 + preview_pixel_jitter(frameIndex);
    float2 ndc = float2(pixel.x / uniforms.viewport.x, pixel.y / uniforms.viewport.y) * 2.0 - 1.0;
    ndc.y = -ndc.y;
    float viewX = (ndc.x + uniforms.principalPointAndCounts.x) * uniforms.viewport.z * uniforms.viewport.w;
    float viewY = (ndc.y + uniforms.principalPointAndCounts.y) * uniforms.viewport.z;
    // Pinhole ray when `cameraLens.x == 0` (byte-identical to the classic primary ray); thin-lens depth of
    // field otherwise. The lens sample reuses the jitter seed (`frameIndex`) so it converges deterministically
    // and is decorrelated per pixel by `pixelSeed`.
    float3 origin;
    float3 direction;
    pt_generate_primary_ray(uniforms, viewX, viewY, frameIndex, tid.x + tid.y * width, origin, direction);
    uint triangleCount = (uint)round(uniforms.principalPointAndCounts.z);
    uint materialTextureRegionCount = uniforms.accumulation.y;

    float3 hitNormal = float3(0.0);
    float hitDistance = -1.0;
    float3 hitPrevPosition = float3(0.0);
    float3 primaryDiffuseAlbedo = float3(1.0);
    float3 primarySpecularAlbedo = float3(0.0);
    float primaryRoughness = 1.0;
    float3 color;
    if (triangleCount == 0) {
        color = preview_background(direction, uniforms);
    } else {
        color = pt_trace_path(
            origin, direction, scene, lights, emissiveLights, uniforms,
            materialTextureAtlas, materialTextureRegions, materialTextureRegionCount, materialSampler,
            frameIndex, tid.x + tid.y * width,
            hitNormal, hitDistance, hitPrevPosition, primaryDiffuseAlbedo, primarySpecularAlbedo, primaryRoughness,
            prevReservoir, currentReservoir, tid, width, height);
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

    // Motion-vector + depth AOVs for temporal reprojection / the MetalFX temporal denoised upscaler.
    // A surface hit reprojects its current world position through the current view-projection and its
    // PREVIOUS world position (per-object motion delta) through the previous view-projection, so the AOV
    // captures both camera AND object motion. The background reprojects the ray direction (sky
    // moves under camera rotation only), with no object motion.
    float2 motionVector;
    float deviceDepth;
    if (hitDistance >= 0.0) {
        float3 curPoint = origin + direction * hitDistance;
        preview_motion_and_depth(curPoint, hitPrevPosition, 1.0, uniforms, motionVector, deviceDepth);
    } else {
        preview_motion_and_depth(direction, direction, 0.0, uniforms, motionVector, deviceDepth);
    }
    motion.write(float4(motionVector, 0.0, 0.0), tid);
    depth.write(float4(deviceDepth, 0.0, 0.0, 0.0), tid);

    // Albedo AOVs for the MetalFX denoiser's demodulation (diffuse reflectance + Fresnel F0).
    diffuseAlbedo.write(float4(primaryDiffuseAlbedo, 1.0), tid);
    specularAlbedo.write(float4(primarySpecularAlbedo, 1.0), tid);
    roughness.write(float4(primaryRoughness, 0.0, 0.0, 0.0), tid);
}

// Software-BVH progressive sample pass: builds a BVHSceneQuery and accumulates one jittered sample.
kernel void path_tracer_first_hit(texture2d<float, access::read> previousAccumulation [[texture(0)]],
                                        texture2d<float, access::write> nextAccumulation [[texture(1)]],
                                        texture2d<float, access::write> attributes [[texture(2)]],
                                        texture2d<float, access::write> motion [[texture(4)]],
                                        texture2d<float, access::write> depth [[texture(5)]],
                                        texture2d<float, access::write> diffuseAlbedo [[texture(6)]],
                                        texture2d<float, access::write> specularAlbedo [[texture(7)]],
                                        texture2d<float, access::write> roughness [[texture(8)]],
                                        constant PathTracerTriangle* triangles [[buffer(0)]],
                                        constant PathTracerLight* lights [[buffer(1)]],
                                        constant PathTracerUniforms& uniforms [[buffer(2)]],
                                        constant PathTracerBVHNode* nodes [[buffer(3)]],
                                        texture2d<float> materialTextureAtlas [[texture(3)]],
                                        constant PathTracerTextureRegion* materialTextureRegions [[buffer(7)]],
                                        constant PathTracerEmissiveLight* emissiveLights [[buffer(8)]],
                                        const device PathTracerReservoir* prevReservoir [[buffer(9)]],
                                        device PathTracerReservoir* currentReservoir [[buffer(10)]],
                                        sampler materialSampler [[sampler(0)]],
                                        uint2 tid [[thread_position_in_grid]]) {
    uint width = nextAccumulation.get_width();
    uint height = nextAccumulation.get_height();
    if (tid.x >= width || tid.y >= height) {
        return;
    }

    uint triangleCount = (uint)round(uniforms.principalPointAndCounts.z);
    uint nodeCount = uniforms.acceleration.x;
    uint rootNodeIndex = uniforms.acceleration.y;
    BVHSceneQuery scene{triangles, triangleCount, nodes, nodeCount, rootNodeIndex};
    preview_accumulate_pixel(scene, lights, emissiveLights, uniforms, materialTextureAtlas, materialTextureRegions,
                             materialSampler, previousAccumulation, nextAccumulation, attributes, motion, depth,
                             diffuseAlbedo, specularAlbedo, roughness,
                             prevReservoir, currentReservoir,
                             tid, width, height);
}

// Metal RT traversal path. It resolves camera hits, direct-light visibility, reflected specular
// rays, and the one diffuse bounce through the TLAS.
kernel void path_tracer_metal_rt_first_hit(texture2d<float, access::read> previousAccumulation [[texture(0)]],
                                                 texture2d<float, access::write> nextAccumulation [[texture(1)]],
                                                 texture2d<float, access::write> attributes [[texture(2)]],
                                                 texture2d<float, access::write> motion [[texture(4)]],
                                                 texture2d<float, access::write> depth [[texture(5)]],
                                                 texture2d<float, access::write> diffuseAlbedo [[texture(6)]],
                                                 texture2d<float, access::write> specularAlbedo [[texture(7)]],
                                                 texture2d<float, access::write> roughness [[texture(8)]],
                                                 constant PathTracerTriangle* triangles [[buffer(0)]],
                                                 constant PathTracerLight* lights [[buffer(1)]],
                                                 constant PathTracerUniforms& uniforms [[buffer(2)]],
                                                 constant PathTracerBVHNode* nodes [[buffer(3)]],
                                                 constant uint* instancePrimitiveOffsets [[buffer(4)]],
                                                 constant uint* primitiveTriangleIndices [[buffer(5)]],
                                                 instance_acceleration_structure accelerationStructure [[buffer(6)]],
                                                 texture2d<float> materialTextureAtlas [[texture(3)]],
                                                 constant PathTracerTextureRegion* materialTextureRegions [[buffer(7)]],
                                                 constant PathTracerEmissiveLight* emissiveLights [[buffer(8)]],
                                                 const device PathTracerReservoir* prevReservoir [[buffer(9)]],
                                                 device PathTracerReservoir* currentReservoir [[buffer(10)]],
                                                 sampler materialSampler [[sampler(0)]],
                                                 uint2 tid [[thread_position_in_grid]]) {
    uint width = nextAccumulation.get_width();
    uint height = nextAccumulation.get_height();
    if (tid.x >= width || tid.y >= height) {
        return;
    }

    uint triangleCount = (uint)round(uniforms.principalPointAndCounts.z);
    RTSceneQuery scene{triangles, triangleCount, instancePrimitiveOffsets, primitiveTriangleIndices, accelerationStructure};
    preview_accumulate_pixel(scene, lights, emissiveLights, uniforms, materialTextureAtlas, materialTextureRegions,
                             materialSampler, previousAccumulation, nextAccumulation, attributes, motion, depth,
                             diffuseAlbedo, specularAlbedo, roughness,
                             prevReservoir, currentReservoir,
                             tid, width, height);
}
