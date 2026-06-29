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
