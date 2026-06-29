#include "ShaderCommon.h"

// World-sized, camera-facing particle billboards. The CPU uploads only per-instance values; the GPU
// expands a shared quad around each world anchor using the camera's right/up vectors, so the sprite
// turns to face the camera and shrinks with distance like real geometry. Drawn in the transparent
// stage (depth-tested, no depth write); colors are tone-mapped here so they composite with the
// already-display-referred forward/sky output. `FrameUniforms` and `apply_view_transform` come from
// ShaderCommon.h.

struct ParticleInstance {
    float4 worldPositionAndSize; // xyz = world center, w = edge length in world units
    float4 colorAndAlpha;        // rgb = linear tint, a = alpha
    float4 params;               // x = rotation radians, y = sprite frame index
};

struct ParticleBatchUniforms {
    float4 cameraRight; // xyz = world-space camera right
    float4 cameraUp;    // xyz = world-space camera up
    float4 atlas;       // x = columns, y = rows, z = hasTexture (0/1), w = softCircle (0/1)
};

struct ParticleOut {
    float4 position [[position]];
    float2 uv;
    float2 local;      // [-0.5, 0.5] quad coordinate, for the soft-circle falloff
    float4 color;
    float hasTexture;
    float softCircle;
};

// Two triangles forming a unit quad centered on the origin.
constant float2 kParticleCorners[6] = {
    float2(-0.5, -0.5), float2(0.5, -0.5), float2(0.5, 0.5),
    float2(-0.5, -0.5), float2(0.5,  0.5), float2(-0.5, 0.5)
};

vertex ParticleOut v_particle(uint vertexID [[vertex_id]],
                              uint instanceID [[instance_id]],
                              const device ParticleInstance* instances [[buffer(1)]],
                              constant FrameUniforms& F [[buffer(2)]],
                              constant ParticleBatchUniforms& B [[buffer(3)]]) {
    ParticleInstance inst = instances[instanceID];
    float2 corner = kParticleCorners[vertexID];

    // Rotate the quad corner about the view axis, then place it in world space on the camera plane.
    float rotation = inst.params.x;
    float c = cos(rotation);
    float s = sin(rotation);
    float2 rotated = float2(corner.x * c - corner.y * s, corner.x * s + corner.y * c);
    float size = inst.worldPositionAndSize.w;
    float3 worldPos = inst.worldPositionAndSize.xyz
        + (B.cameraRight.xyz * rotated.x + B.cameraUp.xyz * rotated.y) * size;

    // Map the quad into the instance's sprite-sheet cell (whole texture when columns = rows = 1).
    float cols = max(B.atlas.x, 1.0);
    float rows = max(B.atlas.y, 1.0);
    float cellCount = max(cols * rows, 1.0);
    float frame = fmod(floor(inst.params.y + 0.5), cellCount);
    float column = fmod(frame, cols);
    float row = floor(frame / cols);
    float2 baseUV = float2(corner.x + 0.5, 0.5 - corner.y); // [0, 1] with V flipped for texture space
    float2 uv = (float2(column, row) + baseUV) / float2(cols, rows);

    ParticleOut out;
    out.position = F.viewProj * float4(worldPos, 1.0);
    out.uv = uv;
    out.local = corner;
    out.color = inst.colorAndAlpha;
    out.hasTexture = B.atlas.z;
    out.softCircle = B.atlas.w;
    return out;
}

fragment float4 f_particle(ParticleOut in [[stage_in]],
                           constant FrameUniforms& F [[buffer(0)]],
                           texture2d<float> particleTexture [[texture(0)]]) {
    float4 texel = float4(1.0);
    if (in.hasTexture > 0.5) {
        constexpr sampler smp(coord::normalized, address::clamp_to_edge, filter::linear, mip_filter::linear);
        texel = particleTexture.sample(smp, in.uv);
    }

    float alpha = texel.a * in.color.a;
    if (in.softCircle > 0.5) {
        float distanceFromCenter = length(in.local * 2.0);
        alpha *= 1.0 - smoothstep(0.72, 1.0, distanceFromCenter);
    }
    if (alpha <= 0.0) {
        discard_fragment();
    }

    float3 linearColor = texel.rgb * in.color.rgb;
    return float4(apply_view_transform(linearColor, F), alpha);
}
