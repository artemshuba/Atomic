#include <metal_stdlib>
using namespace metal;

struct VertexIn {
    float3 pos;      // 3D position
    float4 color;
};

struct VSOut {
    float4 pos [[position]];
    float4 color;
    float3 worldPos;
    float3 normal;
};

// Uniform buffer structure matching Swift code
struct Uniforms {
    float4x4 mvp;
    float3x3 normalMatrix;
    float3 lightDir;
    float3 baseColor;
    float pad;
};

vertex VSOut vertex_main(uint vid [[vertex_id]],
                     const device VertexIn* verts [[buffer(0)]],
                     const device Uniforms& uniforms [[buffer(1)]]) {
    VSOut o;
    VertexIn v = verts[vid];
    
    // Transform vertex position from object space to clip space
    o.pos = uniforms.mvp * float4(v.pos, 1.0);
    
    // Pass color through
    o.color = v.color;
    
    // Calculate world position for lighting
    o.worldPos = v.pos;
    
    // For a cube, use the largest component to determine face normal
    float3 absPos = abs(v.pos);
    if (absPos.x > absPos.y && absPos.x > absPos.z) {
        o.normal = float3(sign(v.pos.x), 0, 0);
    } else if (absPos.y > absPos.z) {
        o.normal = float3(0, sign(v.pos.y), 0);
    } else {
        o.normal = float3(0, 0, sign(v.pos.z));
    }
    
    return o;
}

fragment float4 fragment_main(VSOut in [[stage_in]],
                             const device Uniforms& uniforms [[buffer(1)]]) {
    // No lighting - just return the pure vertex color
    return in.color;
}
