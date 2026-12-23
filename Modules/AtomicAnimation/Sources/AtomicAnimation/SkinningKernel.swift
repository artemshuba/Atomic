import AtomicBase
import Metal

/// The compute form of `SkinBinding.blend(_:palette:into:)`.
///
/// Compiled from source on its first use: a Metal file would give this module a resource bundle that every
/// host has to ship.
enum SkinningKernel {
    /// Shared by every skinned mesh.
    static let kernel = MeshDeformationKernel(
        identifier: "atomic.animation.linear-blend-skinning",
        functionName: "atomic_animation_skin_vertices",
        makeLibrary: { try $0.makeLibrary(source: source, options: nil) })

    /// Buffers from `MeshDeformationKernel.firstConstantBufferIndex` on: `SkinBinding.offsets`, `joints` and
    /// `weights`. The parameters are the palette, a matrix of four columns per skin joint.
    private static let source = """
    #include <metal_stdlib>
    using namespace metal;

    \(MeshDeformationKernel.vertexDeclaration)

    // VertexTangent's packing: 10 signed bits for each component, 2 for the bitangent's sign.
    constant float componentScale = 511.0;
    constant uint componentMask = 0x3FF;
    constant uint signBits = 0xC0000000;

    static float unpack_component(uint bits) {
        return max(float(int(bits << 22) >> 22) / componentScale, -1.0);
    }

    static float3 unpack_direction(uint bits) {
        return float3(unpack_component(bits), unpack_component(bits >> 10), unpack_component(bits >> 20));
    }

    static uint pack_direction(float3 direction) {
        int3 level = int3(round(clamp(direction, -1.0, 1.0) * componentScale));
        uint3 bits = uint3(level) & componentMask;
        return bits.x | bits.y << 10 | bits.z << 20;
    }

    kernel void atomic_animation_skin_vertices(
        const device AtomicMeshVertex *rest [[buffer(0)]],
        device AtomicMeshVertex *deformed [[buffer(1)]],
        constant float4x4 *palette [[buffer(2)]],
        const device int *offsets [[buffer(3)]],
        const device int *joints [[buffer(4)]],
        const device float *weights [[buffer(5)]],
        uint index [[thread_position_in_grid]])
    {
        AtomicMeshVertex v = rest[index];
        int start = offsets[index];
        int end = offsets[index + 1];
        if (start < end) {
            float4x4 blend = float4x4(0.0);
            for (int influence = start; influence < end; ++influence) {
                blend += palette[joints[influence]] * weights[influence];
            }

            float3x3 linear = float3x3(blend[0].xyz, blend[1].xyz, blend[2].xyz);
            v.position = linear * float3(v.position) + blend[3].xyz;

            float3 normal = linear * float3(v.normal);
            float normalLength = length(normal);
            if (normalLength > 0.0) { v.normal = normal / normalLength; }

            if (v.tangent != 0) {
                float3 tangent = linear * unpack_direction(v.tangent);
                float tangentLength = length(tangent);
                if (tangentLength > 0.0) {
                    v.tangent = pack_direction(tangent / tangentLength) | (v.tangent & signBits);
                }
            }
        }
        deformed[index] = v;
    }
    """
}
