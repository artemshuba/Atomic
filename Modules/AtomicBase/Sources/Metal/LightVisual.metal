#include "ShaderCommon.h"

// Light-source visual: a depth-tested screen-space disc drawn at the primary
// directional light's true angular size, plus an HDR radial glare/halo. Drawn as a fullscreen triangle
// after the opaque + sky rendering, into HDR scene color BEFORE bloom/tone mapping, so:
//   * a read-only depth test (`lessEqual`, no write) at the far plane lets scene geometry occlude the
//     disc (a sphere between camera and light carves a clean eclipse) while the disc still draws over
//     the sky (which also sits at the far plane);
//   * the direction is reconstructed per pixel from the inverse view-projection, so the on-screen size
//     follows the projection (correct at any FOV / aspect) without CPU-side screen math;
//   * the disc edge is antialiased in angular space via `fwidth`, so a ~0.53deg disc reads cleanly at
//     any resolution; the HDR glare energy is left for the existing mip-chain bloom to feather.

struct LightVisualUniforms {
    float4x4 inverseViewProj;             // reconstruct the world ray per pixel (matches the sky pass)
    float4 lightDirectionAndCosRadius;    // xyz = dir toward light (normalized), w = cos(angular radius)
    float4 discColorAndCosInner;          // xyz = linear HDR disc color, w unused (kept for alignment)
    float4 glareColorAndFalloff;          // xyz = linear HDR glare color, w = glare falloff exponent
};

// World-space view ray for a pixel's NDC, reconstructed from the inverse view-projection by
// unprojecting a near (z = 0) and far (z = 1) clip point. Avoids needing the camera position.
static float3 light_visual_view_ray(constant LightVisualUniforms& u, float2 ndc) {
    float4 nearPoint = u.inverseViewProj * float4(ndc, 0.0, 1.0);
    float4 farPoint = u.inverseViewProj * float4(ndc, 1.0, 1.0);
    return normalize(farPoint.xyz / farPoint.w - nearPoint.xyz / nearPoint.w);
}

struct LightVisualOut {
    float4 position [[position]];
    float2 ndc;
};

vertex LightVisualOut v_light_visual(uint vertexID [[vertex_id]]) {
    float2 positions[3] = {
        float2(-1.0, -1.0),
        float2( 3.0, -1.0),
        float2(-1.0,  3.0)
    };
    LightVisualOut out;
    // z = 1 (far plane): the visual sits at infinity. The read-only lessEqual depth test then lets any
    // scene geometry (depth < 1) occlude it, while the sky (also z = 1) is drawn over.
    out.position = float4(positions[vertexID], 1.0, 1.0);
    out.ndc = positions[vertexID];
    return out;
}

fragment float4 f_light_visual(LightVisualOut in [[stage_in]],
                               constant LightVisualUniforms& u [[buffer(0)]]) {
    // Reconstruct the world-space view ray for this pixel (same reconstruction basis as the sky pass).
    float3 dir = light_visual_view_ray(u, in.ndc);

    float3 lightDir = u.lightDirectionAndCosRadius.xyz;
    float cosRadius = u.lightDirectionAndCosRadius.w;

    // Angle between this pixel's view ray and the light direction.
    float cosAngle = clamp(dot(dir, lightDir), -1.0, 1.0);
    float angle = acos(cosAngle);
    float angularRadius = acos(clamp(cosRadius, -1.0, 1.0));

    // Antialias the disc edge over ~1 pixel of angular width. `fwidth(angle)` is the per-pixel angular
    // derivative, so this stays a clean ~1px edge at any FOV / resolution.
    float aa = max(fwidth(angle), 1e-5);
    float disc = 1.0 - smoothstep(angularRadius - aa, angularRadius + aa, angle);

    // Radial glare/halo outside the disc: normalized falloff on the angle past the edge, raised to the
    // falloff exponent. HDR energy (glareColor) is left for bloom to feather; no blur pass here.
    float3 color = u.discColorAndCosInner.xyz * disc;
    float falloff = u.glareColorAndFalloff.w;
    if (dot(u.glareColorAndFalloff.xyz, u.glareColorAndFalloff.xyz) > 0.0) {
        // Glare reference scale: a few disc radii, so a tiny disc still gets a visible halo.
        float glareScale = max(angularRadius * 8.0, 1e-4);
        float t = saturate(1.0 - angle / glareScale);
        float glare = pow(t, falloff);
        // Keep the disc core at full glare so the body and halo join smoothly.
        glare = max(glare, disc);
        color += u.glareColorAndFalloff.xyz * glare;
    }

    // Fully transparent contribution outside disc + glare, so the pass only adds energy where lit.
    float alpha = max(disc, dot(color, float3(1.0)) > 0.0 ? 1.0 : 0.0);
    return float4(color, alpha);
}
