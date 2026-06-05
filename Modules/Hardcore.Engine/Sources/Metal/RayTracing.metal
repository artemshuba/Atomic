//
//  RayTracing.metal
//  Hardcore.Engine
//
//  Created by Artem Shuba on 27/11/2025.
//

#include <metal_stdlib>
#include <simd/simd.h>

using namespace metal;
using namespace metal::raytracing;

struct RayTracingUniforms {
    float4x4 viewInverse;
    float4x4 projectionInverse;
    uint2 resolution;
    uint lightCount;
    uint debugMode;
};

struct RTVertex {
    packed_float3 position;
    packed_float3 color;
    packed_float3 normal;
    packed_float2 uv;
};

struct RTInstanceData {
    float4x4 transformationMatrix;
    device RTVertex *vertexBuffer;
    device ushort *indexBuffer;
    int textureIndex;
    int padding;
};

struct LightData {
    float4 position;
    float4 color;
    float intensity;
    float range;
    float2 padding;
};

// Ray Tracing Kernel
kernel void rt_kernel(uint2 tid [[thread_position_in_grid]],
                      texture2d<float, access::write> output [[texture(0)]],
                      instance_acceleration_structure accelerationStructure [[buffer(1)]],
                      constant RayTracingUniforms &uniforms [[buffer(0)]],
                      device RTInstanceData *instanceData [[buffer(2)]],
                      device LightData *lights [[buffer(3)]],
                      array<texture2d<float>, 32> textures [[texture(1)]])
{
    if (tid.x >= uniforms.resolution.x || tid.y >= uniforms.resolution.y) {
        return;
    }
    
    // 1. Generate Ray
    float2 uv = (float2(tid) + float2(0.5)) / float2(uniforms.resolution);
    uv = uv * 2.0 - 1.0;
    uv.y = -uv.y; // Flip Y
    
    // Unproject
    float4 clipPos = float4(uv, 1.0, 1.0); // Far plane
    float4 viewPos = uniforms.projectionInverse * clipPos;
    viewPos /= viewPos.w;
    float4 worldPos = uniforms.viewInverse * viewPos;
    
    float3 origin = (uniforms.viewInverse * float4(0, 0, 0, 1)).xyz;
    float3 direction = normalize(worldPos.xyz - origin);
    
    ray r;
    r.origin = origin;
    r.direction = direction;
    r.min_distance = 0.001;
    r.max_distance = 1000.0;
    
    // 2. Intersect
    intersector<triangle_data, instancing> i;
    i.accept_any_intersection(false);
    i.set_triangle_cull_mode(triangle_cull_mode::none); // Disable culling to see all geometry
    
    intersection_result<triangle_data, instancing> intersection = i.intersect(r, accelerationStructure);
    
    float3 color = float3(0.0); // Background color (Black)
    
    if (intersection.type == intersection_type::triangle) {
        uint instanceID = intersection.instance_id;
        uint primitiveID = intersection.primitive_id;
        float2 bary = intersection.triangle_barycentric_coord;
        float3 bary3 = float3(1.0 - bary.x - bary.y, bary.x, bary.y);
        
        // Retrieve Instance Data
        device RTInstanceData &inst = instanceData[instanceID];
        
        // Retrieve Indices
        uint3 indices;
        if (inst.indexBuffer) {
            indices = uint3(inst.indexBuffer[primitiveID * 3 + 0],
                            inst.indexBuffer[primitiveID * 3 + 1],
                            inst.indexBuffer[primitiveID * 3 + 2]);
        } else {
            indices = uint3(primitiveID * 3 + 0,
                            primitiveID * 3 + 1,
                            primitiveID * 3 + 2);
        }
        
        // Retrieve Vertices
        RTVertex v0 = inst.vertexBuffer[indices.x];
        RTVertex v1 = inst.vertexBuffer[indices.y];
        RTVertex v2 = inst.vertexBuffer[indices.z];
        
        // Interpolate Attributes
        float2 uv = v0.uv * bary3.x + v1.uv * bary3.y + v2.uv * bary3.z;
        float3 normal = v0.normal * bary3.x + v1.normal * bary3.y + v2.normal * bary3.z;
        normal = normalize(normal); // Should transform by instance matrix inverse transpose!
        
        // Sample Texture
        if (inst.textureIndex >= 0) {
            constexpr sampler s(filter::linear, address::repeat);
            color = textures[inst.textureIndex].sample(s, uv).rgb;
        } else {
            // Fallback to vertex color or grey
            // color = v0.color * bary3.x + v1.color * bary3.y + v2.color * bary3.z;
            color = float3(0.6); // Grey
        }
        
        // Lighting
        float3 totalLight = float3(0.0);
        float3 viewDir = normalize(r.origin - (r.origin + r.direction * intersection.distance));
        
        // Debug Mode 1: Normals
        if (uniforms.debugMode == 1) {
            color = normal * 0.5 + 0.5;
            output.write(float4(color, 1.0), tid);
            return;
        }
        
        // Ambient
        totalLight += color * 0.1;
        
        uint lightsProcessed = 0;
        
        // Iterate Lights
        for (uint i = 0; i < uniforms.lightCount; i++) {
            device LightData &light = lights[i];
            
            float3 lightVec = light.position.xyz - (r.origin + r.direction * intersection.distance);
            float dist = length(lightVec);
            float3 L = normalize(lightVec);
            
            // Attenuation
            if (dist > light.range) continue;
            
            lightsProcessed++;
            
            float att = 1.0 - (dist / light.range);
            att = max(att, 0.0);
            att *= att;
            
            // Diffuse
            float nDotL = max(dot(normal, L), 0.0);
            
            // Shadow Ray
            ray shadowRay;
            shadowRay.origin = r.origin + r.direction * intersection.distance + normal * 0.01;
            shadowRay.direction = L;
            shadowRay.min_distance = 0.001;
            shadowRay.max_distance = dist - 0.01;
            
            intersector<triangle_data, instancing> shadowIntersector;
            shadowIntersector.accept_any_intersection(true);
            intersection_result<triangle_data, instancing> shadowHit = shadowIntersector.intersect(shadowRay, accelerationStructure);
            
            float shadow = 1.0;
            if (shadowHit.type == intersection_type::triangle) {
                shadow = 0.0;
            }
            
            // Debug Mode 3: Shadow Hits (Red = Shadow, Green = Lit)
            if (uniforms.debugMode == 3) {
                if (shadow < 0.5) {
                    color = float3(1, 0, 0); // Shadow
                } else {
                    color = float3(0, 1, 0); // Lit
                }
                output.write(float4(color, 1.0), tid);
                return;
            }
            
            totalLight += color * light.color.xyz * light.intensity * nDotL * att * shadow;
        }
        
        // Debug Mode 2: Heatmap (Lights touching pixel)
        if (uniforms.debugMode == 2) {
            float heat = float(lightsProcessed) / 10.0; // 10 lights = white
            color = float3(heat, heat * 0.5, 0);
            output.write(float4(color, 1.0), tid);
            return;
        }
        
        color = totalLight;
        
        // Tone mapping (simple reinhard)
        color = color / (color + 1.0);
        
    } else {
        // Sky
        color = float3(0.05, 0.05, 0.08);
    }
    
    output.write(float4(color, 1.0), tid);
}
