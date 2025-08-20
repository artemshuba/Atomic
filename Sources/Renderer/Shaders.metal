#include <metal_stdlib>
using namespace metal;

struct VertexIn {
    float2 pos;
    float4 color;
};

struct VSOut {
    float4 pos [[position]];
    float4 color;
};

vertex VSOut vertex_main(uint vid [[vertex_id]],
                     const device VertexIn* verts [[buffer(0)]]) {
    VSOut o;
    VertexIn v = verts[vid];
    o.pos = float4(v.pos, 0.0, 1.0);
    o.color = v.color;
    return o;
}

fragment float4 fragment_main(VSOut in [[stage_in]]) {
    return in.color;
}
