//
//  Shaders.metal
//  Hardcore.Engine
//
//  Created by Artem Shuba on 31/08/2025.
//

#include <metal_stdlib>
using namespace metal;

struct VSIn {
    float3 position [[attribute(0)]];
    float3 color    [[attribute(1)]];
    float3 normal   [[attribute(2)]];
    float2 uv       [[attribute(3)]];
};

struct VSOut {
    float4 position [[position]];
    float3 color;
    float3 normal;
    float2 uv;
};

struct FrameUniforms {
    float4x4 viewProj;
};

struct DrawUniforms {
    float4x4 model;
};

vertex VSOut v_main(VSIn in                  [[stage_in]],
                    constant FrameUniforms& F [[buffer(1)]],
                    constant DrawUniforms&  D [[buffer(2)]])
{
    VSOut out;
    float4 worldPos = D.model * float4(in.position, 1.0);
    out.position = F.viewProj * worldPos;
    out.color = in.color;
    out.normal = normalize((D.model * float4(in.normal, 0.0)).xyz);
    out.uv = in.uv;
    return out;
}

fragment float4 f_main(VSOut in [[stage_in]],
                       texture2d<float> texture [[texture(0)]],
                       sampler textureSampler [[sampler(0)]],
                       constant bool& hasTexture [[buffer(0)]]) {
    float4 color = float4(in.color, 1.0);
    if (hasTexture) {
        float4 textureColor = texture.sample(textureSampler, in.uv);
        color *= textureColor;
    }
    return color;
}
