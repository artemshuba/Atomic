import AtomicAnimation
import AtomicAnimationCore
@testable import AtomicBase
import Metal
import simd
import Testing

/// GPU skinning against the CPU deformer: the same vertices, whatever the number of influences.
@MainActor
struct GPUSkinningTests {
    /// Largest distance between a GPU and a CPU position, in the skeleton's units.
    private static let positionTolerance: Float = 2e-5
    /// Largest distance between unit normals.
    private static let normalTolerance: Float = 1e-4
    /// Two steps of the packed tangent's 10 bits: both sides round once.
    private static let tangentTolerance: Float = 2.5 / 511

    private static let jointCount = 80
    private static let vertexCount = 600

    private func makeSkeleton() throws -> Skeleton {
        try Skeleton(joints: (0..<Self.jointCount).map { index in
            .init(name: "joint\(index)", parent: index == 0 ? nil : (index - 1) / 2,
                  bindTransform: JointTransform(translation: SIMD3(0.1, 0.2, Float(index % 3) * 0.1)))
        })
    }

    /// Vertices with zero to seven influences each.
    private func makeGeometry(_ skeleton: Skeleton, using random: inout SplitMix) throws -> (SkinnedGeometry, Mesh) {
        var influences: [SkinBinding.Influence] = []
        for vertex in 0..<Self.vertexCount {
            for _ in 0..<(vertex % 8) {
                influences.append(.init(vertex: vertex, joint: Int(random.next() % UInt64(Self.jointCount)),
                                        weight: Float.random(in: 0.05...1, using: &random)))
            }
        }
        let positions = (0..<Self.vertexCount).map { _ in random.vector(in: -2...2) }
        let normals = (0..<Self.vertexCount).map { _ in simd_normalize(random.vector(in: -1...1)) }
        let skin = try Skin(jointNames: skeleton.joints.map(\.name),
                            binding: SkinBinding(vertexCount: Self.vertexCount, influences: influences),
                            boundTo: skeleton)
        // The template's packed tangents, so that both sides start from the same bits: a nearly singular joint
        // matrix magnifies what packing rounds off.
        let template = Mesh(vertices: (0..<Self.vertexCount).map { index in
            let tangent = random.vector(in: -1...1)
            return Vertex(position: .zero, color: Vector3(Float(index), 0.5, 1), normal: Vector3(0, 0, 1),
                          uv: Vector2(Float(index), 7),
                          tangent: VertexTangent(Vector3(tangent.x, tangent.y, tangent.z),
                                                 bitangentSign: index.isMultiple(of: 3) ? -1 : 1))
        })
        return (SkinnedGeometry(positions: positions, normals: normals, skin: skin), template)
    }

    private func randomPose(_ skeleton: Skeleton, using random: inout SplitMix) -> [simd_float4x4] {
        skeleton.joints.map { _ in
            // Any linear map, not only a rotation: a host may pass what TRS cannot express.
            var matrix = matrix_identity_float4x4
            matrix.columns.0 = SIMD4(random.vector(in: -1.2...1.2), 0)
            matrix.columns.1 = SIMD4(random.vector(in: -1.2...1.2), 0)
            matrix.columns.2 = SIMD4(random.vector(in: -1.2...1.2), 0)
            matrix.columns.3 = SIMD4(random.vector(in: -3...3), 1)
            return matrix
        }
    }

    private func readBack(_ buffer: MTLBuffer, count: Int, queue: MTLCommandQueue) throws -> [Vertex] {
        let length = count * MemoryLayout<Vertex>.stride
        let copy = try #require(queue.device.makeBuffer(length: length, options: .storageModeShared))
        let command = try #require(queue.makeCommandBuffer())
        let blit = try #require(command.makeBlitCommandEncoder())
        blit.copy(from: buffer, sourceOffset: 0, to: copy, destinationOffset: 0, size: length)
        blit.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        return Array(UnsafeBufferPointer(start: copy.contents().bindMemory(to: Vertex.self, capacity: count), count: count))
    }

    private func component(_ backend: SkinningBackend, _ skeleton: Skeleton,
                           _ content: (SkinnedGeometry, Mesh)) throws -> (AnimatorComponent, MeshComponent) {
        let animator = AnimatorComponent(skeleton: skeleton, skinning: backend)
        let node = try animator.addSkinnedMesh(content.0, template: content.1,
                                               material: BasicMaterial(color: Vector3(1, 1, 1)), name: "Skin")
        return (animator, try #require(node.getComponent(MeshComponent.self)))
    }

    private func expectSame(_ actual: [Vertex], _ expected: [Vertex]) {
        var position: Float = 0, normal: Float = 0, tangent: Float = 0
        var othersMatch = actual.count == expected.count
        for (a, e) in zip(actual, expected) {
            position = max(position, (a.position - e.position).length())
            normal = max(normal, (a.normal - e.normal).length())
            tangent = max(tangent, (a.tangent.direction - e.tangent.direction).length())
            othersMatch = othersMatch && a.color == e.color && a.uv == e.uv && a.uv1 == e.uv1
                && a.tangent.bitangentSign == e.tangent.bitangentSign
        }
        #expect(position <= Self.positionTolerance)
        #expect(normal <= Self.normalTolerance)
        #expect(tangent <= Self.tangentTolerance)
        #expect(othersMatch)
    }

    @Test func theGPUTheEvaluatorAndTheDeformerAgree() throws {
        let device = try #require(MTLCreateSystemDefaultDevice()), queue = try #require(device.makeCommandQueue())
        let cache = MetalResourceCache(device: device, deformationQueue: queue)
        var random = SplitMix(state: 7)
        let skeleton = try makeSkeleton()
        let content = try makeGeometry(skeleton, using: &random)
        let (gpu, gpuMesh) = try component(.gpu, skeleton, content)
        let (cpu, cpuMesh) = try component(.cpu, skeleton, content)
        var stats = RendererStats()
        _ = try #require(cache.buffers(for: gpuMesh.mesh, stats: &stats))
        cache.waitForDeformationPipelines()
        #expect(cpuMesh.mesh.deformation == nil)

        for _ in 0..<5 {
            let pose = randomPose(skeleton, using: &random)
            gpu.setModelTransforms(pose)
            cpu.setModelTransforms(pose)
            let computed = stats.gpuDeformedMeshCount
            let buffers = try #require(cache.buffers(for: gpuMesh.mesh, stats: &stats))
            #expect(stats.gpuDeformedMeshCount == computed + 1)
            expectSame(try readBack(buffers.vertexBuffer, count: Self.vertexCount, queue: queue), cpuMesh.mesh.vertices)
            expectSame(gpuMesh.mesh.deformedVertices, cpuMesh.mesh.vertices)
        }
    }

    @Test func jointBoundsEncloseEveryVertex() throws {
        var random = SplitMix(state: 11)
        let skeleton = try makeSkeleton()
        let (animator, mesh) = try component(.gpu, skeleton, try makeGeometry(skeleton, using: &random))
        for _ in 0..<20 {
            animator.setModelTransforms(randomPose(skeleton, using: &random))
            let bounds = try #require(mesh.mesh.bounds)
            let slack: Float = 1e-4
            let isInside = mesh.mesh.deformedVertices.allSatisfy { vertex in
                let p = vertex.position
                return p.x >= bounds.min.x - slack && p.y >= bounds.min.y - slack && p.z >= bounds.min.z - slack
                    && p.x <= bounds.max.x + slack && p.y <= bounds.max.y + slack && p.z <= bounds.max.z + slack
            }
            #expect(isInside)
        }
    }

    @Test(arguments: [SkinningBackend.gpu, .cpu], [true, false])
    func tangentsTurnWithTheJoints(backend: SkinningBackend, areAuthoredInTheGeometry: Bool) throws {
        let skeleton = try Skeleton(joints: [.init(name: "root", parent: nil, bindTransform: .identity)])
        let binding = SkinBinding(vertexCount: 1, influences: [.init(vertex: 0, joint: 0, weight: 1)])
        let geometry = SkinnedGeometry(positions: [.zero], normals: [SIMD3(0, 0, 1)],
                                       tangents: areAuthoredInTheGeometry ? [SIMD4(1, 0, 0, -1)] : [],
                                       skin: try Skin(jointNames: ["root"], binding: binding, boundTo: skeleton))
        let templateTangent = areAuthoredInTheGeometry ? .none : VertexTangent(Vector3(1, 0, 0), bitangentSign: -1)
        let template = Mesh(vertices: [Vertex(position: .zero, color: .zero, normal: Vector3(0, 0, 1), uv: .zero,
                                              tangent: templateTangent)])
        let (animator, mesh) = try component(backend, skeleton, (geometry, template))
        animator.setModelTransforms([simd_float4x4(simd_quatf(angle: .pi / 2, axis: SIMD3(0, 0, 1)))])
        let tangent = mesh.mesh.deformedVertices[0].tangent
        #expect((tangent.direction - Vector3(0, 1, 0)).length() < Self.tangentTolerance)
        #expect(tangent.bitangentSign == -1)
    }

    @Test func aMeshWithDrivenMorphsStaysOnTheCPU() throws {
        let skeleton = try Skeleton(joints: [.init(name: "root", parent: nil, bindTransform: .identity)],
                                    morphChannels: ["smile"])
        let binding = SkinBinding(vertexCount: 1, influences: [.init(vertex: 0, joint: 0, weight: 1)])
        let geometry = SkinnedGeometry(
            positions: [.zero], normals: [SIMD3(0, 0, 1)],
            skin: try Skin(jointNames: ["root"], binding: binding, boundTo: skeleton),
            morphs: [MorphTarget(channel: "smile", vertices: [0], positionDeltas: [SIMD3(1, 0, 0)])])
        let template = Mesh(vertices: [Vertex(position: .zero, color: .zero, normal: Vector3(0, 0, 1), uv: .zero)])
        let (_, mesh) = try component(.gpu, skeleton, (geometry, template))
        #expect(mesh.mesh.deformation == nil)
    }
}

/// A small deterministic generator, so that a failure repeats.
struct SplitMix: RandomNumberGenerator {
    var state: UInt64

    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }

    mutating func vector(in range: ClosedRange<Float>) -> SIMD3<Float> {
        SIMD3(.random(in: range, using: &self), .random(in: range, using: &self), .random(in: range, using: &self))
    }
}
