#include "ShaderCommon.h"

// Procedural gradient sky + optional equirectangular HDR background, extracted from
// Shaders.metal. Drawn as a fullscreen triangle before the forward pass. Uses pi,
// FrameUniforms, and apply_view_transform from ShaderCommon.h.

struct SkyUniforms {
    float4x4 inverseViewProj;
    float4 cameraPosition;   // xyz
    float4 zenithColor;      // linear rgb
    float4 horizonColor;     // linear rgb
    float4 groundColor;      // linear rgb
    float4 sunDirection;     // xyz = normalized direction toward sun, w = glow exponent
    float4 sunColor;         // rgb linear, w = intensity
    float4 environment;      // x = sample equirect texture (0/1), y = intensity
};

struct SkyOut {
    float4 position [[position]];
    float2 ndc;
};

vertex SkyOut v_sky(uint vertexID [[vertex_id]]) {
    float2 positions[3] = {
        float2(-1.0, -1.0),
        float2( 3.0, -1.0),
        float2(-1.0,  3.0)
    };
    SkyOut out;
    // z = 1 (far plane): the sky sits behind all geometry. It is drawn first with depth
    // writes off, so scene geometry overwrites it wherever it exists.
    out.position = float4(positions[vertexID], 1.0, 1.0);
    out.ndc = positions[vertexID];
    return out;
}

fragment float4 f_sky(SkyOut in [[stage_in]],
                      constant FrameUniforms& frame [[buffer(0)]],
                      constant SkyUniforms& sky [[buffer(1)]],
                      texture2d<float> environmentTexture [[texture(0)]]) {
    // Reconstruct the world-space view ray for this pixel from its NDC position.
    float4 farPoint = sky.inverseViewProj * float4(in.ndc, 1.0, 1.0);
    farPoint /= farPoint.w;
    float3 dir = normalize(farPoint.xyz - sky.cameraPosition.xyz);

    // Equirectangular HDR environment, if one is bound.
    if (sky.environment.x > 0.5) {
        constexpr sampler envSampler(coord::normalized, address::repeat, filter::linear);
        float u = atan2(dir.z, dir.x) * (0.5 / pi) + 0.5;
        float v = acos(clamp(dir.y, -1.0, 1.0)) / pi;
        float3 envColor = environmentTexture.sample(envSampler, float2(u, v)).rgb * sky.environment.y;
        return float4(apply_view_transform(envColor, frame), 1.0);
    }

    // Vertical gradient: ground below the horizon, horizon->zenith above it.
    float up = dir.y;
    float3 color;
    if (up >= 0.0) {
        color = mix(sky.horizonColor.rgb, sky.zenithColor.rgb, sqrt(saturate(up)));
    } else {
        color = mix(sky.horizonColor.rgb, sky.groundColor.rgb, saturate(-up * 2.0));
    }

    // Soft sun glow toward the sun direction.
    float sunAmount = pow(saturate(dot(dir, normalize(sky.sunDirection.xyz))), max(sky.sunDirection.w, 1.0));
    color += sky.sunColor.rgb * sky.sunColor.w * sunAmount;

    // Match the scene's exposure + tone mapping so the background and geometry agree.
    return float4(apply_view_transform(color, frame), 1.0);
}
