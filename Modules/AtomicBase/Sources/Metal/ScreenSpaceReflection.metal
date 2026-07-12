#include "ShaderCommon.h"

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

// --- Ray-march reflection pass ---

struct SSRUniforms {
    float4x4 viewProj;
    float4x4 invViewProj;
    float4 cameraPos;   // xyz = world camera position
    float4 params0;     // x = intensity, y = maxRayDistance, z = thickness, w = maxRoughness
    float4 params1;     // x = edgeFade, y = stepCount, z = cone-blur strength (0 = legacy sharp), w = reserved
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

// Screen-space reflections. Marches the reflected view ray through the depth buffer and returns the
// reflected scene color scaled by reflectivity (Fresnel for dielectrics, full for metals) and faded at
// screen edges / on a miss. Output is additively blended onto the scene color.
fragment float4 f_ssr(SSROut in [[stage_in]],
                      texture2d<float> sceneColor [[texture(0)]],
                      texture2d<float> gbuffer [[texture(1)]],
                      depth2d<float> sceneDepth [[texture(2)]],
                      constant SSRUniforms& U [[buffer(0)]]) {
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
