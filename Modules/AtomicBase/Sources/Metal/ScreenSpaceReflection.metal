#include "ShaderCommon.h"
#include "PathTracer/PathTracerTypes.h"
using namespace raytracing;

// Whether this pipeline variant traces hardware reflection rays for marches that miss.
// False compiles the fallback (and its bindings) out entirely, so the march-only
// variant stays byte-identical to the shader without the fallback.
constant bool kSSRRayTracedFallback [[function_constant(0)]];

// Screen-space reflections.
//
// SSR needs per-pixel surface data the forward color target does not carry, so a lightweight G-buffer
// prepass re-draws opaque geometry with `f_gbuffer`, writing the world-space normal (octahedral-packed)
// plus roughness and metallic. A later ray-march pass reflects the view ray about that normal, marches
// the scene depth, and samples the captured scene color. Reflections are computed in world space, so the
// G-buffer stores world normals and no view matrix is needed here.

// Octahedral unit-vector encoding: a unit float3 <-> two [0,1] channels, so the normal fits two
// G-buffer channels and leaves roughness/metallic in the other two.
static float2 ssr_octa_encode(float3 n) {
    n /= (abs(n.x) + abs(n.y) + abs(n.z));
    float2 e = n.z >= 0.0 ? n.xy : (1.0 - abs(n.yx)) * select(float2(-1.0), float2(1.0), n.xy >= 0.0);
    return e * 0.5 + 0.5;
}

static float3 ssr_octa_decode(float2 e) {
    e = e * 2.0 - 1.0;
    float3 n = float3(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    float t = saturate(-n.z);
    n.xy += select(float2(t), float2(-t), n.xy >= 0.0);
    return normalize(n);
}

// G-buffer prepass: pack the world normal + roughness + metallic. Uses the standard forward vertex
// `v_main`, so it reuses the forward geometry bindings; only material [[buffer(0)]] is read here.
fragment float4 f_gbuffer(VSOut in [[stage_in]],
                          constant MaterialUniforms& material [[buffer(0)]]) {
    float3 worldNormal = normalize(in.normal);
    float roughness = clamp(material.surface.x, 0.0, 1.0);
    float metallic = clamp(material.surface.y, 0.0, 1.0);
    return float4(ssr_octa_encode(worldNormal), roughness, metallic);
}

/// Least clear coat that makes the coat, not the surface under it, what the reflection follows
/// (`reflectionMinCoat` in AtomicForwardShading.h).
constant float ssrMinCoat = 0.05;

// The same prepass for injected reflections: the roughness is that of the smoothest lobe, so a lacquered
// surface reflects as its lacquer does whatever lies under it. A surface that takes its roughness from a
// map reads as 1 here (the maps are not bound) and keeps the environment, unless it has a coat.
fragment float4 f_gbuffer_smoothest(VSOut in [[stage_in]],
                                    constant MaterialUniforms& material [[buffer(0)]]) {
    float3 worldNormal = normalize(in.normal);
    float roughness = clamp(material.surface.x, 0.0, 1.0);
    if (material.clearcoat.x > ssrMinCoat) {
        roughness = min(roughness, clamp(material.clearcoat.y, 0.0, 1.0));
    }
    return float4(ssr_octa_encode(worldNormal), roughness, clamp(material.surface.y, 0.0, 1.0));
}

// --- Ray-march reflection pass ---

struct SSRUniforms {
    float4x4 viewProj;
    float4x4 invViewProj;
    float4 cameraPos;   // xyz = world camera position
    float4 params0;     // x = intensity, y = maxRayDistance, z = thickness, w = maxRoughness
    float4 params1;     // x = edgeFade, y = stepCount, z = cone-blur strength (0 = legacy sharp), w = reserved
    float4 rtOptions;   // x = rt fallback enabled, y = jitter frame (-1 = sharp), z = has diffuse IBL, w = reserved
    float4 rtSunDirection; // xyz = brightest directional light direction (from the light), w = present
    float4 rtSunColor;     // rgb = sun color * intensity, w = reserved
    float4 rtAmbient;      // rgb = constant ambient at RT hit points, w = reserved
};

struct SSROut {
    float4 position [[position]];
    float2 uv;
};

vertex SSROut v_ssr(uint vertexID [[vertex_id]]) {
    float2 positions[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };
    SSROut out;
    out.position = float4(positions[vertexID], 0.0, 1.0);
    // Clip xy -> uv (top-left origin), matching the texture sampling convention below.
    out.uv = float2(positions[vertexID].x * 0.5 + 0.5, 1.0 - (positions[vertexID].y * 0.5 + 0.5));
    return out;
}

// Reconstruct a world-space position from a UV + device depth using the inverse view-projection.
static float3 ssr_world_position(float2 uv, float deviceDepth, float4x4 invViewProj) {
    float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    float4 clip = float4(ndc, deviceDepth, 1.0);
    float4 world = invViewProj * clip;
    return world.xyz / world.w;
}

// --- Ray-traced miss fallback ---

// Interleaved gradient noise (the SSGI/GTAO dither), advanced per frame for the cone jitter.
static float ssr_ign(float2 pixel, float frame) {
    pixel += frame * 5.588238;
    return fract(52.9829189 * fract(0.06711056 * pixel.x + 0.00583715 * pixel.y));
}

// Traces one hardware reflection ray for a march miss and shades the hit approximately:
// explicit emission + base color × (constant ambient + diffuse IBL + one occlusion-tested
// directional light). Textures contribute their base-color factor times the map's mean colour (no
// atlas is bound on the raster path — documented residual). The contribution then runs the same reflectivity/roughness/
// distance fade stack as a march hit, minus the screen-edge fade (an RT hit has no screen edge).
static float4 ssr_rt_reflection(float3 worldPos,
                                float3 N,
                                float3 V,
                                float3 R,
                                float roughness,
                                float metallic,
                                float2 pixel,
                                constant SSRUniforms& U,
                                constant PathTracerTriangle* triangles,
                                constant uint* instancePrimitiveOffsets,
                                instance_acceleration_structure accelerationStructure,
                                texturecube<float> irradianceCube) {
    float coneBlur = U.params1.z;
    float jitterFrame = U.rtOptions.y;
    float3 direction = R;
    if (coneBlur > 0.0 && jitterFrame >= 0.0 && roughness > 0.0) {
        // Roughness cone jitter: one stochastic direction per frame inside the same cone the
        // march's prefiltered mip represents (tan ≈ roughness² × strength); the stage-1b temporal
        // history averages successive frames into a blurred lobe. Sharp (-1) outside the temporal
        // chain, where an unaveraged jitter would just shimmer.
        float tanHalfAngle = roughness * roughness * coneBlur;
        float angle = ssr_ign(pixel, jitterFrame) * 2.0 * M_PI_F;
        float radius = sqrt(ssr_ign(pixel + 17.0, jitterFrame)) * tanHalfAngle;
        float3 tangent = normalize(cross(R, abs(R.y) < 0.99 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0)));
        float3 bitangent = cross(R, tangent);
        direction = normalize(R + (tangent * cos(angle) + bitangent * sin(angle)) * radius);
    }

    ray reflectionRay;
    reflectionRay.origin = worldPos + N * 0.02;
    reflectionRay.direction = direction;
    reflectionRay.min_distance = 0.0001;
    reflectionRay.max_distance = U.params0.y;

    intersector<triangle_data, instancing> reflectionIntersector;
    reflectionIntersector.assume_geometry_type(geometry_type::triangle);
    auto result = reflectionIntersector.intersect(reflectionRay, accelerationStructure);
    if (result.type != intersection_type::triangle) {
        return float4(0.0);
    }

    uint triangleIndex = instancePrimitiveOffsets[result.instance_id] + result.primitive_id;
    PathTracerTriangle tri = triangles[triangleIndex];

    // Approximate hit radiance. Explicit emission mirrors the path tracer's convention
    // (emission color × strength); emissive-flag surfaces radiate their base color; unlit
    // surfaces show it flat; lit surfaces get ambient + diffuse IBL + the sun's N·L with one
    // any-hit occlusion ray.
    float3 baseColor = max(tri.baseColorAndRoughness.rgb, float3(0.0));
    float3 radiance = max(tri.emissionColorAndStrength.rgb, float3(0.0))
        * max(tri.emissionColorAndStrength.w, 0.0);
    bool emissiveFlag = tri.material.z > 0.5;
    bool lit = tri.normalAndLighting.w > 0.5;
    if (emissiveFlag || !lit) {
        radiance += baseColor;
    } else {
        float3 hitNormal = normalize(tri.normalAndLighting.xyz);
        if (dot(hitNormal, direction) > 0.0) {
            hitNormal = -hitNormal;
        }
        constexpr sampler cubeSampler(coord::normalized, address::clamp_to_edge, filter::linear);
        float3 indirect = U.rtAmbient.rgb;
        if (U.rtOptions.z > 0.5) {
            indirect += max(irradianceCube.sample(cubeSampler, hitNormal).rgb, float3(0.0));
        }
        float3 diffuse = baseColor * indirect;
        if (U.rtSunDirection.w > 0.5) {
            float3 toLight = -normalize(U.rtSunDirection.xyz);
            float ndotl = max(dot(hitNormal, toLight), 0.0);
            if (ndotl > 0.0) {
                float3 hitPosition = reflectionRay.origin + direction * result.distance;
                ray shadowRay;
                shadowRay.origin = hitPosition + hitNormal * 0.01;
                shadowRay.direction = toLight;
                shadowRay.min_distance = 0.0001;
                shadowRay.max_distance = U.params0.y;
                intersector<triangle_data, instancing> shadowIntersector;
                shadowIntersector.assume_geometry_type(geometry_type::triangle);
                shadowIntersector.accept_any_intersection(true);
                auto blocked = shadowIntersector.intersect(shadowRay, accelerationStructure);
                if (blocked.type == intersection_type::none) {
                    diffuse += baseColor * U.rtSunColor.rgb * ndotl * (1.0 / M_PI_F);
                }
            }
        }
        radiance += diffuse;
    }

    // The march hit's strength stack, minus the screen-edge fade; distance fade uses the real ray
    // length against the shared max distance so RT and march contributions fall off consistently.
    float maxRoughness = U.params0.w;
    float fresnel = pow(saturate(1.0 - max(dot(-V, N), 0.0)), 5.0);
    float reflectivity = mix(fresnel, 1.0, metallic);
    float roughnessFade;
    if (coneBlur > 0.0) {
        roughnessFade = 1.0 - smoothstep(0.8 * maxRoughness, maxRoughness, roughness);
    } else {
        roughnessFade = 1.0 - saturate(roughness / max(maxRoughness, 0.0001));
    }
    float distanceFade = 1.0 - saturate(result.distance / max(U.params0.y, 0.0001));
    float strength = U.params0.x * reflectivity * roughnessFade * distanceFade;
    return float4(radiance * strength, strength);
}

// Screen-space reflections. Marches the reflected view ray through the depth buffer and returns the
// reflected scene color scaled by reflectivity (Fresnel for dielectrics, full for metals) and faded at
// screen edges / on a miss. Output is additively blended onto the scene color.
fragment float4 f_ssr(SSROut in [[stage_in]],
                      texture2d<float> sceneColor [[texture(0)]],
                      texture2d<float> gbuffer [[texture(1)]],
                      depth2d<float> sceneDepth [[texture(2)]],
                      texturecube<float> rtIrradiance [[texture(3), function_constant(kSSRRayTracedFallback)]],
                      constant SSRUniforms& U [[buffer(0)]],
                      constant PathTracerTriangle* rtTriangles [[buffer(1), function_constant(kSSRRayTracedFallback)]],
                      constant uint* rtInstanceOffsets [[buffer(2), function_constant(kSSRRayTracedFallback)]],
                      instance_acceleration_structure rtAccelerationStructure [[buffer(3), function_constant(kSSRRayTracedFallback)]]) {
    constexpr sampler linearSampler(coord::normalized, address::clamp_to_edge, filter::linear);
    constexpr sampler pointSampler(coord::normalized, address::clamp_to_edge, filter::nearest);

    float depth = sceneDepth.sample(pointSampler, in.uv);
    if (depth >= 1.0 || depth <= 0.0) {
        return float4(0.0);
    }

    float4 packed = gbuffer.sample(pointSampler, in.uv);
    float roughness = packed.b;
    float metallic = packed.a;
    float maxRoughness = U.params0.w;
    if (roughness > maxRoughness) {
        return float4(0.0);
    }

    float3 N = ssr_octa_decode(packed.rg);
    float3 worldPos = ssr_world_position(in.uv, depth, U.invViewProj);
    float3 V = normalize(worldPos - U.cameraPos.xyz);
    float3 R = reflect(V, N);

    float intensity = U.params0.x;
    float maxDistance = U.params0.y;
    float thickness = U.params0.z;
    float edgeFade = U.params1.x;
    uint stepCount = uint(max(U.params1.y, 1.0));

    float3 stepVector = R * (maxDistance / float(stepCount));
    float3 marchPos = worldPos + N * 0.02; // bias off the surface to avoid self-hit

    for (uint i = 0; i < stepCount; ++i) {
        marchPos += stepVector;
        float4 clip = U.viewProj * float4(marchPos, 1.0);
        if (clip.w <= 0.0) {
            break;
        }
        float3 ndc = clip.xyz / clip.w;
        float2 sampleUV = float2(ndc.x * 0.5 + 0.5, 1.0 - (ndc.y * 0.5 + 0.5));
        if (sampleUV.x < 0.0 || sampleUV.x > 1.0 || sampleUV.y < 0.0 || sampleUV.y > 1.0) {
            break;
        }

        float sceneSampleDepth = sceneDepth.sample(pointSampler, sampleUV);
        if (sceneSampleDepth >= 1.0) {
            continue;
        }
        float3 sceneWorld = ssr_world_position(sampleUV, sceneSampleDepth, U.invViewProj);
        float rayDistance = length(marchPos - U.cameraPos.xyz);
        float sceneDistance = length(sceneWorld - U.cameraPos.xyz);

        // Hit: the ray has passed behind the scene surface within the thickness tolerance.
        if (rayDistance > sceneDistance && (rayDistance - sceneDistance) < thickness) {
            float coneBlur = U.params1.z;
            float3 reflected;
            if (coneBlur > 0.0) {
                // Roughness cone blur: approximate the GGX lobe as a cone whose
                // half-angle tangent grows with squared roughness; its screen-space footprint at
                // the hit picks the prefiltered scene-color mip (the colorSource copy carries a
                // mip chain regenerated after every blit while the blur is active). The trilinear
                // sampler blends between mips, so LOD varies smoothly with roughness/distance.
                constexpr sampler trilinearSampler(coord::normalized, address::clamp_to_edge,
                                                   filter::linear, mip_filter::linear);
                float2 screenSize = float2(sceneColor.get_width(), sceneColor.get_height());
                float pixelDistance = length((sampleUV - in.uv) * screenSize);
                float tanHalfAngle = roughness * roughness * coneBlur;
                float radiusPixels = tanHalfAngle * pixelDistance;
                float maxLod = float(sceneColor.get_num_mip_levels()) - 1.0;
                float lod = clamp(log2(max(radiusPixels, 1.0)), 0.0, max(maxLod, 0.0));
                reflected = max(sceneColor.sample(trilinearSampler, sampleUV, level(lod)).rgb, float3(0.0));
            } else {
                reflected = max(sceneColor.sample(linearSampler, sampleUV).rgb, float3(0.0));
            }

            // Reflectivity: metals reflect fully, dielectrics by Fresnel (Schlick).
            float fresnel = pow(saturate(1.0 - max(dot(-V, N), 0.0)), 5.0);
            float reflectivity = mix(fresnel, 1.0, metallic);

            // Fades: reflections fade toward screen edges and as the ray nears its maximum length.
            // Roughness: with cone blur the mip chain *represents* rough lobes, so strength holds
            // until near the cutoff and then fades out; the legacy sharp path keeps its linear fade
            // (rougher surfaces reflect less) so cone blur 0 is byte-identical to the old behavior.
            float roughnessFade;
            if (coneBlur > 0.0) {
                roughnessFade = 1.0 - smoothstep(0.8 * maxRoughness, maxRoughness, roughness);
            } else {
                roughnessFade = 1.0 - saturate(roughness / max(maxRoughness, 0.0001));
            }
            float2 edgeDistance = min(sampleUV, 1.0 - sampleUV);
            float edge = saturate(min(edgeDistance.x, edgeDistance.y) / max(edgeFade, 0.0001));
            float distanceFade = 1.0 - saturate(float(i) / float(stepCount));

            float strength = intensity * reflectivity * roughnessFade * edge * distanceFade;
            return float4(reflected * strength, strength);
        }
    }

    // March miss (ray left the screen, went behind the camera, or found no depth hit): trace the
    // hardware fallback where enabled — geometry offscreen or occluded on screen still reflects.
    if (kSSRRayTracedFallback) {
        if (U.rtOptions.x > 0.5) {
            float2 pixel = in.uv * float2(sceneColor.get_width(), sceneColor.get_height());
            return ssr_rt_reflection(
                worldPos, N, V, R, roughness, metallic, pixel, U,
                rtTriangles, rtInstanceOffsets, rtAccelerationStructure, rtIrradiance);
        }
    }
    return float4(0.0);
}

// --- Temporal-stabilization composite ---
//
// On the live TAA path the ray-march above writes its premultiplied contribution into a dedicated
// reflection target instead of blending into the scene color; the shared temporal accumulator
// (`f_ssgi_temporal` — velocity reprojection, 3×3 min-max clamp, Karis feedback) filters it, and
// this pass additively blends the stabilized result into the scene color — the same one/one blend
// the direct path uses, so the two paths agree except for the history filtering.
fragment float4 f_ssr_compose(SSROut in [[stage_in]],
                              texture2d<float> reflection [[texture(0)]]) {
    constexpr sampler pointSampler(coord::normalized, address::clamp_to_edge, filter::nearest);
    return reflection.sample(pointSampler, in.uv);
}

// --- Injected reflections (`RendererScreenSpaceReflectionSettings.replacesEnvironment`) ---
//
// The trace runs before the forward pass and hands it radiance and confidence; the forward shader weighs
// them by the surface's own lobes (texture 37). Prepass, trace and color are half the frame's size: a
// lacquer blurs what it mirrors, and the whole chain costs a quarter of the pixels. The trace marches this
// frame's prepass depth, and reads the color of what it meets from the last frame's resolved picture,
// reprojected.

struct ReflectionTraceUniforms {
    float4x4 viewProj;
    float4x4 invViewProj;
    float4x4 previousViewProj;
    float4 cameraPos;   // xyz = world camera position
    float4 params0;     // x = intensity, y = maxRayDistance, z = thickness, w = maxRoughness
    float4 params1;     // x = edgeFade, y = stepCount, z = cone-blur strength, w = dither frame
};

/// Refinement steps between the last march step in front of a surface and the first behind it.
constant int reflectionRefinements = 6;
/// How far a ray starts off its surface, as a share of the distance to the camera.
constant float reflectionStartOffset = 0.004;
/// Share of the longest ray over which a reflection fades out.
constant float reflectionDistanceFade = 0.25;
/// Tangent of the cone a lobe's reflections blur over, as a share of its roughness. The engine's roughness is
/// the GGX alpha itself, the tangent of the half-angle that holds half of the lobe.
constant float reflectionConeShare = 0.75;
/// Brightest reflected radiance kept, so one hot texel does not sparkle in the lobes it feeds.
constant float reflectionMaxRadiance = 16.0;

static float3 reflection_ndc(float3 world, float4x4 viewProj, thread float& w) {
    float4 clip = viewProj * float4(world, 1.0);
    w = clip.w;
    return clip.xyz / max(clip.w, 1e-5);
}

static float2 reflection_uv(float2 ndc) {
    return float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
}

/// How far in from the edge of the screen `uv` lies, 0...1 over `edgeFade`.
static float reflection_edge(float2 uv, float edgeFade) {
    float2 inside = min(uv, 1.0 - uv);
    return smoothstep(0.0, max(edgeFade, 1e-4), min(inside.x, inside.y));
}

fragment float4 f_reflection_trace(SSROut in [[stage_in]],
                                   texture2d<float> previousColor [[texture(0)]],
                                   texture2d<float> gbuffer [[texture(1)]],
                                   depth2d<float> sceneDepth [[texture(2)]],
                                   constant ReflectionTraceUniforms& U [[buffer(0)]]) {
    constexpr sampler pointSampler(coord::normalized, address::clamp_to_edge, filter::nearest);
    constexpr sampler colorSampler(coord::normalized, address::clamp_to_edge, filter::linear, mip_filter::linear);

    float depth = sceneDepth.sample(pointSampler, in.uv);
    if (depth >= 1.0 || depth <= 0.0) {
        return float4(0.0);
    }
    float4 packed = gbuffer.sample(pointSampler, in.uv);
    float roughness = packed.b;
    float maxRoughness = U.params0.w;
    if (roughness > maxRoughness) {
        return float4(0.0);
    }

    float3 N = ssr_octa_decode(packed.rg);
    float3 origin = ssr_world_position(in.uv, depth, U.invViewProj);
    float3 toPoint = origin - U.cameraPos.xyz;
    float viewDistance = length(toPoint);
    float3 V = toPoint / max(viewDistance, 1e-5);
    if (dot(V, N) > 0.0) {
        N = -N;
    }
    float3 R = reflect(V, N);

    // The ray on screen: device depth runs straight along it, so it is marched in normalized device
    // coordinates between its start and its end, cut where it leaves the space in front of the camera.
    float3 start = origin + N * (reflectionStartOffset * viewDistance);
    float startW, endW;
    float3 startNDC = reflection_ndc(start, U.viewProj, startW);
    float reach = U.params0.y;
    float4 alongClip = U.viewProj * float4(R, 0.0);
    if (alongClip.w < 0.0) {
        reach = min(reach, 0.95 * startW / -alongClip.w);
    }
    float3 endNDC = reflection_ndc(start + R * reach, U.viewProj, endW);
    if (startW <= 0.0 || endW <= 0.0) {
        return float4(0.0);
    }
    float3 delta = endNDC - startNDC;

    // Stop at the screen's edge rather than spend steps past it.
    float span = 1.0;
    for (int axis = 0; axis < 2; axis++) {
        if (abs(delta[axis]) > 1e-6) {
            float edge = delta[axis] > 0.0 ? 1.0 : -1.0;
            span = min(span, max((edge - startNDC[axis]) / delta[axis], 0.0));
        }
    }

    uint steps = uint(max(U.params1.y, 8.0));
    float dither = ssr_ign(in.position.xy, U.params1.w);
    float previousT = 0.0;
    float hitT = -1.0;
    for (uint i = 0; i < steps; ++i) {
        // Denser near the surface, where contacts are.
        float s = (float(i) + dither) / float(steps);
        float t = span * mix(s, s * s, 0.5);
        float3 p = startNDC + delta * t;
        float sceneZ = sceneDepth.sample(pointSampler, reflection_uv(p.xy));
        if (sceneZ < 1.0 && p.z > sceneZ) {
            // Behind a surface: inside it, or merely past it?
            float3 rayWorld = ssr_world_position(reflection_uv(p.xy), p.z, U.invViewProj);
            float3 surfaceWorld = ssr_world_position(reflection_uv(p.xy), sceneZ, U.invViewProj);
            if (length(rayWorld - U.cameraPos.xyz) - length(surfaceWorld - U.cameraPos.xyz) < U.params0.z) {
                hitT = t;
                break;
            }
        }
        previousT = t;
    }
    if (hitT < 0.0) {
        return float4(0.0);
    }

    float inFront = previousT;
    float behind = hitT;
    for (int i = 0; i < reflectionRefinements; i++) {
        float middle = 0.5 * (inFront + behind);
        float3 p = startNDC + delta * middle;
        if (p.z > sceneDepth.sample(pointSampler, reflection_uv(p.xy))) {
            behind = middle;
        } else {
            inFront = middle;
        }
    }
    float2 hitUV = reflection_uv((startNDC + delta * behind).xy);
    float hitZ = sceneDepth.sample(pointSampler, hitUV);
    float3 hitWorld = ssr_world_position(hitUV, hitZ, U.invViewProj);
    float3 hitNormal = ssr_octa_decode(gbuffer.sample(pointSampler, hitUV).rg);
    float hitDistance = length(hitWorld - origin);

    // Its color, from where the last frame showed it, blurred by the lobe's cone.
    float previousW;
    float3 previousNDC = reflection_ndc(hitWorld, U.previousViewProj, previousW);
    float2 previousUV = reflection_uv(previousNDC.xy);
    if (previousW <= 0.0 || any(previousUV < 0.0) || any(previousUV > 1.0)) {
        return float4(0.0);
    }
    float2 screenSize = float2(previousColor.get_width(), previousColor.get_height());
    float radiusPixels = roughness * reflectionConeShare * U.params1.z * length((hitUV - in.uv) * screenSize);
    float lod = clamp(log2(max(radiusPixels, 1.0)), 0.0, float(previousColor.get_num_mip_levels()) - 1.0);
    float3 radiance = previousColor.sample(colorSampler, previousUV, level(lod)).rgb;
    radiance = min(max(radiance, float3(0.0)), float3(reflectionMaxRadiance));

    // Trust it less near the screen's edge, at the ray's end, on a surface seen from behind, on a ray that
    // comes back at the camera and on a surface about too rough for a mirror ray.
    float edge = reflection_edge(hitUV, U.params1.x) * reflection_edge(previousUV, U.params1.x);
    float far = 1.0 - smoothstep(1.0 - reflectionDistanceFade, 1.0, hitDistance / max(U.params0.y, 1e-4));
    float facing = smoothstep(0.0, 0.1, -dot(hitNormal, R));
    float towardsCamera = 1.0 - smoothstep(0.6, 0.9, -dot(R, V));
    float smoothness = 1.0 - smoothstep(0.7 * maxRoughness, maxRoughness, roughness);
    float confidence = U.params0.x * edge * far * facing * towardsCamera * smoothness;
    return float4(radiance * confidence, confidence);
}

/// The resolved picture at the reflections' size, four texels into one, and each mip of it from the
/// level above: one dispatch per level, all in one encoder.
kernel void k_reflection_color(texture2d<float> source [[texture(0)]],
                               texture2d<float, access::write> target [[texture(1)]],
                               uint2 gid [[thread_position_in_grid]]) {
    uint2 size = uint2(target.get_width(), target.get_height());
    if (any(gid >= size)) {
        return;
    }
    constexpr sampler linearSampler(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 uv = (float2(gid) + 0.5) / float2(size);
    target.write(float4(source.sample(linearSampler, uv).rgb, 1.0), gid);
}
