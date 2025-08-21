#include <metal_stdlib>
using namespace metal;

struct VertexIn {
    float3 pos;      // 3D position
    float4 color;
    float3 normal;   // Surface normal
    float2 uv;       // Texture coordinates
};

struct VSOut {
    float4 pos [[position]];
    float4 color;
    float3 worldPos;
    float3 normal;
    float2 uv;       // Pass UV coordinates to fragment shader
};

// Uniform buffer structure matching Swift code
struct Uniforms {
    float4x4 mvp;
    float3x3 normalMatrix;
    float3 lightDir;
    float3 baseColor;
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
    
       // Transform normal from object space to world space
   // Invert normals to fix rendering issues
   o.normal = normalize(uniforms.normalMatrix * v.normal);
   o.normal = -o.normal;  // Invert the final normal
   
   // Pass UV coordinates through
   o.uv = v.uv;
    
    return o;
}

fragment float4 fragment_main(VSOut in [[stage_in]],
                                     const device Uniforms& uniforms [[buffer(1)]],
                                     texture2d<float> texture [[texture(0)]]) {
    // Sample texture using UV coordinates with proper wrapping
    constexpr sampler textureSampler(mag_filter::linear, 
                                   min_filter::linear,
                                   address::repeat);  // Enable UV wrapping like Quake
    float4 textureColor = texture.sample(textureSampler, in.uv);
    
    // Debug: Show UV coordinates as colors to debug texture mapping
    //return float4(in.uv.x, in.uv.y, 0.0, 1.0);
    
    // Add subtle tinting based on base color to distinguish similar textures
//    float4 materialTint = float4(uniforms.baseColor, 1.0);
//    textureColor = mix(textureColor, materialTint, 0.2); // 20% tint
    
    // Calculate lighting
    float3 normal = normalize(in.normal);
    float3 lightDir = normalize(uniforms.lightDir);
    
    // Ambient lighting
    float ambient = 0.3;
    
    // Diffuse lighting
    float diffuse = max(dot(normal, lightDir), 0.0);
    
    // Combine lighting with texture
    float3 lighting = ambient + diffuse * 0.7;
    float4 finalColor = textureColor;// * float4(lighting, 1.0);
    
    return finalColor;
}

// MARK: - Texture Viewer Shaders

struct TextureViewerVertex {
    float2 position [[attribute(0)]];
    float2 uv [[attribute(1)]];
};

struct TextureViewerVSOut {
    float4 position [[position]];
    float2 uv;
};

vertex TextureViewerVSOut texture_viewer_vertex(TextureViewerVertex in [[stage_in]]) {
    TextureViewerVSOut out;
    out.position = float4(in.position, 0.0, 1.0);
    out.uv = in.uv;
    return out;
}

fragment float4 texture_viewer_fragment(TextureViewerVSOut in [[stage_in]],
                                      texture2d<float> texture [[texture(0)]]) {
    constexpr sampler textureSampler(mag_filter::nearest, min_filter::nearest);
    return texture.sample(textureSampler, in.uv);
}
