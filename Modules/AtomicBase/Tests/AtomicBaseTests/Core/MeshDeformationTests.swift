import Metal
import simd
import XCTest
@testable import AtomicBase

/// Meshes whose vertices the renderer computes (`MeshDeformer`): value semantics, the GPU pass and its CPU
/// fallback, buffer lifetime, and the CPU readers that must see the drawn vertices.
@MainActor
final class MeshDeformationTests: XCTestCase {
    /// Moves each vertex by the parameter's xyz times the vertex's own factor.
    private static let source = """
    #include <metal_stdlib>
    using namespace metal;
    \(MeshDeformationKernel.vertexDeclaration)
    kernel void push(const device AtomicMeshVertex *rest [[buffer(0)]],
                     device AtomicMeshVertex *deformed [[buffer(1)]],
                     constant float4 *offset [[buffer(2)]],
                     const device float *factors [[buffer(3)]],
                     uint index [[thread_position_in_grid]]) {
        AtomicMeshVertex v = rest[index];
        v.position = float3(v.position) + offset[0].xyz * factors[index];
        deformed[index] = v;
    }
    """

    private let device = MTLCreateSystemDefaultDevice()

    private func makeDeformer(_ mesh: Mesh, source: String = source, identifier: String = "test.push") -> MeshDeformer {
        let factors = mesh.vertices.indices.map { Float($0 % 5) * 0.25 }
        let kernel = MeshDeformationKernel(identifier: identifier, functionName: "push") {
            try $0.makeLibrary(source: source, options: nil)
        }
        return MeshDeformer(restVertices: mesh.vertices, kernel: kernel,
                            constants: [factors.withUnsafeBytes { Data($0) }]) { rest, parameters in
            var vertices = rest
            for index in vertices.indices {
                let offset = parameters[0] * factors[index]
                vertices[index].position = vertices[index].position + Vector3(offset.x, offset.y, offset.z)
            }
            return vertices
        }
    }

    private func pushed(_ mesh: inout Mesh, by offset: SIMD4<Float>, with deformer: MeshDeformer) {
        let reach = simd_length(offset)
        let bounds = mesh.bounds.map {
            AxisAlignedBoundingBox(min: $0.min - Vector3(reach, reach, reach), max: $0.max + Vector3(reach, reach, reach))
        }
        mesh.deform(with: deformer, parameters: [offset], bounds: bounds)
    }

    /// Reads back a buffer the CPU cannot map.
    private func vertices(of buffer: MTLBuffer, count: Int, queue: MTLCommandQueue) throws -> [Vertex] {
        let length = count * MemoryLayout<Vertex>.stride
        let copy = try XCTUnwrap(queue.device.makeBuffer(length: length, options: .storageModeShared))
        let command = try XCTUnwrap(queue.makeCommandBuffer())
        let blit = try XCTUnwrap(command.makeBlitCommandEncoder())
        blit.copy(from: buffer, sourceOffset: 0, to: copy, destinationOffset: 0, size: length)
        blit.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        XCTAssertEqual(command.status, .completed)
        return Array(UnsafeBufferPointer(start: copy.contents().bindMemory(to: Vertex.self, capacity: count), count: count))
    }

    private func assertEqual(_ actual: [Vertex], _ expected: [Vertex], accuracy: Float = 1e-6,
                             file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertEqual(actual.count, expected.count, file: file, line: line)
        for (a, e) in zip(actual, expected) {
            XCTAssertLessThanOrEqual((a.position - e.position).length(), accuracy, file: file, line: line)
            XCTAssertEqual(a.color, e.color, file: file, line: line)
            XCTAssertEqual(a.normal, e.normal, file: file, line: line)
            XCTAssertEqual(a.uv, e.uv, file: file, line: line)
            XCTAssertEqual(a.uv1, e.uv1, file: file, line: line)
            XCTAssertEqual(a.tangent, e.tangent, file: file, line: line)
        }
    }

    // MARK: Values

    func testDeformingKeepsIdentityAndTopologyAndEditingEndsIt() {
        var mesh = Primitives.cube(size: 1)
        let original = mesh
        let deformer = makeDeformer(mesh)
        pushed(&mesh, by: SIMD4(1, 0, 0, 0), with: deformer)

        XCTAssertEqual(mesh.id, original.id)
        XCTAssertNotEqual(mesh.contentVersion, original.contentVersion)
        XCTAssertNotEqual(mesh.vertexContentVersion, original.vertexContentVersion)
        XCTAssertEqual(mesh.topologyContentVersion, original.topologyContentVersion)
        XCTAssertEqual(mesh.vertices[3].position, original.vertices[3].position)
        XCTAssertEqual(mesh.deformedVertices[3].position.x, original.vertices[3].position.x + 0.75, accuracy: 1e-6)

        var reindexed = mesh
        reindexed.indices.reverse()
        XCTAssertNotNil(reindexed.deformation, "an index edit leaves the vertices alone")

        var edited = mesh
        edited.mutateVertices { $0[0].position.x += 1 }
        XCTAssertNil(edited.deformation)
        var streamed = mesh
        streamed.mutateVertices(conservativeBounds: mesh.bounds) { $0[0].position.x += 1 }
        XCTAssertNil(streamed.deformation)
    }

    func testCPUReadersSeeTheDeformedVertices() throws {
        var mesh = Primitives.cube(size: 1)
        let deformer = makeDeformer(mesh)
        pushed(&mesh, by: SIMD4(0, 0, 4, 0), with: deformer)
        let expected = mesh.deformedVertices

        assertEqual(MeshAsset(mesh: mesh).vertices, expected)

        let scene = Scene()
        let node = scene.addMesh(name: "Deformed", mesh: mesh, material: BasicMaterial(color: Vector3(1, 1, 1)))
        let camera = try XCTUnwrap(scene.addCamera(position: Vector3(0, 0, 10), lookAt: .zero)
            .getComponent(CameraComponent.self))
        let submission = SceneRenderCollector().collect(scene: scene, camera: camera)
        let item = try XCTUnwrap(submission.renderItems.first { $0.node === node })
        assertEqual(RenderGeometrySnapshot(item: item).vertices, expected)
    }

    // MARK: GPU

    func testTheGPUComputesWhatTheEvaluatorDoesAndKeepsTheIndexBuffer() throws {
        let device = try XCTUnwrap(device), queue = try XCTUnwrap(device.makeCommandQueue())
        let cache = MetalResourceCache(device: device, deformationQueue: queue)
        var mesh = Primitives.sphere(radius: 1)
        let deformer = makeDeformer(mesh)
        var stats = RendererStats()
        let rest = try XCTUnwrap(cache.buffers(for: mesh, stats: &stats))

        // The kernel compiles in the background; until then the CPU computes the vertices.
        pushed(&mesh, by: SIMD4(0.5, 0, 0, 0), with: deformer)
        let first = try XCTUnwrap(cache.buffers(for: mesh, stats: &stats))
        XCTAssertEqual(stats.cpuDeformedMeshCount, 1)
        XCTAssertEqual(stats.gpuDeformedMeshCount, 0)
        try assertEqual(vertices(of: first.vertexBuffer, count: mesh.vertices.count, queue: queue), mesh.deformedVertices)

        cache.waitForDeformationPipelines()
        let firstVertices = mesh.deformedVertices
        pushed(&mesh, by: SIMD4(0, -2, 1, 0), with: deformer)
        let second = try XCTUnwrap(cache.buffers(for: mesh, stats: &stats))
        XCTAssertEqual(stats.cpuDeformedMeshCount, 1)
        XCTAssertEqual(stats.gpuDeformedMeshCount, 1)
        XCTAssertEqual(second.vertexBuffer.storageMode, .private)
        XCTAssertTrue(second.indexBuffer === rest.indexBuffer)
        XCTAssertEqual(stats.meshIndexUploadCount, 1)
        try assertEqual(vertices(of: second.vertexBuffer, count: mesh.vertices.count, queue: queue), mesh.deformedVertices)
        // A frame still drawing the earlier generation keeps its vertices.
        try assertEqual(vertices(of: first.vertexBuffer, count: mesh.vertices.count, queue: queue), firstVertices)
    }

    func testAFramesDeformationsRunInItsOwnCommandBuffer() throws {
        let device = try XCTUnwrap(device), queue = try XCTUnwrap(device.makeCommandQueue())
        let cache = MetalResourceCache(device: device, deformationQueue: queue)
        var meshes = [Primitives.cube(size: 1), Primitives.sphere(radius: 1)]
        var stats = RendererStats()
        for index in meshes.indices {
            pushed(&meshes[index], by: SIMD4(1, 2, 3, 0), with: makeDeformer(meshes[index]))
            _ = cache.buffers(for: meshes[index], stats: &stats)
        }
        cache.waitForDeformationPipelines()

        for index in meshes.indices {
            pushed(&meshes[index], by: SIMD4(3, 2, 1, 0), with: try XCTUnwrap(meshes[index].deformation).deformer)
        }
        stats = RendererStats()
        let command = try XCTUnwrap(queue.makeCommandBuffer())
        XCTAssertTrue(cache.uploadBuffers(for: meshes.map(MetalMeshBufferUploadRequest.init(mesh:)),
                                          commandBuffer: command, stats: &stats))
        XCTAssertEqual(stats.gpuDeformedMeshCount, 2)
        XCTAssertEqual(command.status, .notEnqueued, "the frame commits its own command buffer")
        command.commit()
        for mesh in meshes {
            let buffers = try XCTUnwrap(cache.cachedBuffers(for: MetalMeshBufferUploadRequest(mesh: mesh).key))
            try assertEqual(vertices(of: buffers.vertexBuffer, count: mesh.vertices.count, queue: queue), mesh.deformedVertices)
        }
    }

    func testAKernelThatDoesNotBuildLeavesItsMeshesToTheCPU() throws {
        let device = try XCTUnwrap(device), queue = try XCTUnwrap(device.makeCommandQueue())
        let cache = MetalResourceCache(device: device, deformationQueue: queue)
        var mesh = Primitives.cube(size: 1)
        let deformer = makeDeformer(mesh, source: "not a kernel", identifier: "test.broken")
        var stats = RendererStats()
        for step in 1...3 {
            pushed(&mesh, by: SIMD4(Float(step), 0, 0, 0), with: deformer)
            let buffers = try XCTUnwrap(cache.buffers(for: mesh, stats: &stats))
            try assertEqual(vertices(of: buffers.vertexBuffer, count: mesh.vertices.count, queue: queue), mesh.deformedVertices)
            cache.waitForDeformationPipelines()
        }
        XCTAssertEqual(stats.cpuDeformedMeshCount, 3)
        XCTAssertEqual(stats.gpuDeformedMeshCount, 0)
    }

    func testADeformersBuffersGoWithIt() throws {
        let device = try XCTUnwrap(device), queue = try XCTUnwrap(device.makeCommandQueue())
        let cache = MetalResourceCache(device: device, deformationQueue: queue)
        var stats = RendererStats()
        try autoreleasepool {
            var mesh = Primitives.cube(size: 1)
            let deformer = makeDeformer(mesh)
            pushed(&mesh, by: SIMD4(1, 0, 0, 0), with: deformer)
            _ = try XCTUnwrap(cache.buffers(for: mesh, stats: &stats))
            cache.waitForDeformationPipelines()
            for step in 0..<10 {
                pushed(&mesh, by: SIMD4(Float(step), 0, 0, 0), with: deformer)
                _ = try XCTUnwrap(cache.buffers(for: mesh, stats: &stats))
                cache.pruneMeshBufferCache(retaining: [mesh.id], generations: [MetalMeshBufferUploadRequest(mesh: mesh).key])
                XCTAssertEqual(cache.meshBufferCacheCount, 1)
                XCTAssertEqual(cache.residentDeformerCount, 1)
            }
        }
        cache.pruneMeshBufferCache(retaining: [], generations: [])
        XCTAssertEqual(cache.residentDeformerCount, 0)
    }

    // MARK: Pictures

    func testADeformedMeshDrawsAndCastsShadowsLikeItsVertices() async throws {
        let renderer = try MetalRenderer()
        let rest = Primitives.sphere(radius: 0.7)
        let deformer = makeDeformer(rest)
        var deformed = rest
        pushed(&deformed, by: SIMD4(0.3, 0.4, 0, 0), with: deformer)

        let warmUp = await render(deformed, with: renderer)
        XCTAssertNotNil(warmUp)
        renderer.waitForDeformationPipelinesForTesting()
        // A new generation, so that the GPU computes it.
        pushed(&deformed, by: SIMD4(0.3, 0.4, 0, 0), with: deformer)
        let onGPU = await render(deformed, with: renderer)
        var baked = rest
        baked.vertices = deformed.deformedVertices
        let onCPU = await render(baked, with: renderer)
        let undeformed = await render(rest, with: renderer)

        let pixels = try XCTUnwrap(onGPU).rgba8Pixels, expected = try XCTUnwrap(onCPU).rgba8Pixels
        let differing = zip(pixels, expected).filter { abs(Int($0) - Int($1)) > 2 }.count
        XCTAssertLessThan(differing, pixels.count / 1000)
        XCTAssertNotEqual(pixels, undeformed?.rgba8Pixels)
    }

    private func render(_ mesh: Mesh, with renderer: MetalRenderer) async -> RenderedImage? {
        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0.1, 0.1, 0.12)),
                                                        ambientLight: .color(Vector3(0.2, 0.2, 0.2))))
        let camera = scene.addCamera(position: Vector3(0, 2, 5), lookAt: Vector3(0, 0.3, 0), fov: 50)
        scene.addLight(type: .directional, intensity: 1, rotation: Vector3(-0.9, 0.6, 0))
        scene.addMesh(name: "Deformed", mesh: mesh, material: BasicMaterial(color: Vector3(0.8, 0.5, 0.3)))
        scene.addMesh(name: "Floor", mesh: Primitives.cube(size: 1), material: BasicMaterial(color: Vector3(0.5, 0.5, 0.5)),
                      position: Vector3(0, -0.8, 0), scale: Vector3(8, 0.1, 8))
        return await renderer.renderImage(scene: scene, camera: camera, size: CGSize(width: 128, height: 128),
                                          options: RenderImageOptions())
    }
}
