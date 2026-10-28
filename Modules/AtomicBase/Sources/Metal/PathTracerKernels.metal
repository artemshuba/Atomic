#include "PathTracer/PathTracerIntegrator.h"
using namespace raytracing;

// Portable GPU path-tracer path. It traces a CPU-built linear BVH in Metal compute,
// accumulates jittered samples in an HDR ping-pong buffer, and resolves through a small
// normal/depth-aware denoise filter. The goal is progressive still-preview quality on every
// Apple GPU, with Metal RT available as a backend-specific acceleration path.

// Software-BVH progressive sample pass: builds a BVHSceneQuery and accumulates one jittered sample.
kernel void path_tracer_first_hit(texture2d<float, access::read> previousAccumulation [[texture(0)]],
                                        texture2d<float, access::write> nextAccumulation [[texture(1)]],
                                        texture2d<float, access::write> attributes [[texture(2)]],
                                        texture2d<float, access::write> motion [[texture(4)]],
                                        texture2d<float, access::write> depth [[texture(5)]],
                                        texture2d<float, access::write> diffuseAlbedo [[texture(6)]],
                                        texture2d<float, access::write> specularAlbedo [[texture(7)]],
                                        texture2d<float, access::write> roughness [[texture(8)]],
                                        constant PathTracerTriangle* triangles [[buffer(0)]],
                                        constant PathTracerLight* lights [[buffer(1)]],
                                        constant PathTracerUniforms& uniforms [[buffer(2)]],
                                        constant PathTracerBVHNode* nodes [[buffer(3)]],
                                        texture2d<float> materialTextureAtlasSRGB8 [[texture(3)]],
                                        texture2d<float> materialTextureAtlasLinear8 [[texture(9)]],
                                        texture2d<float> materialTextureAtlasHDR [[texture(10)]],
                                        constant PathTracerTextureRegion* materialTextureRegions [[buffer(7)]],
                                        constant PathTracerEmissiveLight* emissiveLights [[buffer(8)]],
                                        const device PathTracerReservoir* prevReservoir [[buffer(9)]],
                                        device PathTracerReservoir* currentReservoir [[buffer(10)]],
                                        sampler materialSampler [[sampler(0)]],
                                        uint2 tid [[thread_position_in_grid]]) {
    uint width = nextAccumulation.get_width();
    uint height = nextAccumulation.get_height();
    if (tid.x >= width || tid.y >= height) {
        return;
    }

    uint triangleCount = (uint)round(uniforms.principalPointAndCounts.z);
    uint nodeCount = uniforms.acceleration.x;
    uint rootNodeIndex = uniforms.acceleration.y;
    PathTracerTextureAtlas materialTextureAtlas{materialTextureAtlasSRGB8, materialTextureAtlasLinear8, materialTextureAtlasHDR};
    // The traversal layer needs the atlas so a masked texel can be skipped during traversal itself
    // (see `PT_DEFINE_CUTOUT_CLOSEST_HIT`), not after the fact in shading.
    PathTracerCutoutContext cutout{materialTextureAtlas, materialTextureRegions,
                                   (uint)uniforms.accumulation.y, materialSampler};
    BVHSceneQuery scene{triangles, triangleCount, nodes, nodeCount, rootNodeIndex, cutout};
    preview_accumulate_pixel(scene, lights, emissiveLights, uniforms, materialTextureAtlas, materialTextureRegions,
                             materialSampler, previousAccumulation, nextAccumulation, attributes, motion, depth,
                             diffuseAlbedo, specularAlbedo, roughness,
                             prevReservoir, currentReservoir,
                             tid, width, height);
}

// Metal RT traversal path. It resolves camera hits, direct-light visibility, reflected specular
// rays, and the one diffuse bounce through the TLAS.
//
// Buffer index 3 (the CPU-built BVH node array the compute kernel above traverses) is deliberately
// absent: traversal goes through `accelerationStructure`, so declaring it would leave the host
// binding an argument this kernel never reads — an unused compute binding under Metal validation.
kernel void path_tracer_metal_rt_first_hit(texture2d<float, access::read> previousAccumulation [[texture(0)]],
                                                 texture2d<float, access::write> nextAccumulation [[texture(1)]],
                                                 texture2d<float, access::write> attributes [[texture(2)]],
                                                 texture2d<float, access::write> motion [[texture(4)]],
                                                 texture2d<float, access::write> depth [[texture(5)]],
                                                 texture2d<float, access::write> diffuseAlbedo [[texture(6)]],
                                                 texture2d<float, access::write> specularAlbedo [[texture(7)]],
                                                 texture2d<float, access::write> roughness [[texture(8)]],
                                                 constant PathTracerTriangle* triangles [[buffer(0)]],
                                                 constant PathTracerLight* lights [[buffer(1)]],
                                                 constant PathTracerUniforms& uniforms [[buffer(2)]],
                                                 constant uint* instancePrimitiveOffsets [[buffer(4)]],
                                                 constant uint* primitiveTriangleIndices [[buffer(5)]],
                                                 instance_acceleration_structure accelerationStructure [[buffer(6)]],
                                                 texture2d<float> materialTextureAtlasSRGB8 [[texture(3)]],
                                                 texture2d<float> materialTextureAtlasLinear8 [[texture(9)]],
                                                 texture2d<float> materialTextureAtlasHDR [[texture(10)]],
                                                 constant PathTracerTextureRegion* materialTextureRegions [[buffer(7)]],
                                                 constant PathTracerEmissiveLight* emissiveLights [[buffer(8)]],
                                                 const device PathTracerReservoir* prevReservoir [[buffer(9)]],
                                                 device PathTracerReservoir* currentReservoir [[buffer(10)]],
                                                 sampler materialSampler [[sampler(0)]],
                                                 uint2 tid [[thread_position_in_grid]]) {
    uint width = nextAccumulation.get_width();
    uint height = nextAccumulation.get_height();
    if (tid.x >= width || tid.y >= height) {
        return;
    }

    uint triangleCount = (uint)round(uniforms.principalPointAndCounts.z);
    PathTracerTextureAtlas materialTextureAtlas{materialTextureAtlasSRGB8, materialTextureAtlasLinear8, materialTextureAtlasHDR};
    PathTracerCutoutContext cutout{materialTextureAtlas, materialTextureRegions,
                                   (uint)uniforms.accumulation.y, materialSampler};
    RTSceneQuery scene{triangles, triangleCount, instancePrimitiveOffsets, primitiveTriangleIndices,
                       accelerationStructure, cutout};
    preview_accumulate_pixel(scene, lights, emissiveLights, uniforms, materialTextureAtlas, materialTextureRegions,
                             materialSampler, previousAccumulation, nextAccumulation, attributes, motion, depth,
                             diffuseAlbedo, specularAlbedo, roughness,
                             prevReservoir, currentReservoir,
                             tid, width, height);
}
