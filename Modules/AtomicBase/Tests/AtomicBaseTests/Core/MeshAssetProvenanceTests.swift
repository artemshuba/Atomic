import Metal
import XCTest
@testable import AtomicBase

@MainActor
final class MeshAssetProvenanceTests: XCTestCase {
    func testCopiedSourceMaterializesOneImmutableGeneration() {
        let source = MeshAsset(mesh: Primitives.cube())
        let copy = source
        let first = source.makeMesh(), second = copy.makeMesh()
        XCTAssertEqual(first.contentVersion, second.contentVersion)
        XCTAssertEqual(first.vertexContentVersion, second.vertexContentVersion)
        XCTAssertEqual(first.topologyContentVersion, second.topologyContentVersion)
        XCTAssertEqual(first.vertices, second.vertices)
        XCTAssertEqual(first.indices, second.indices)
        XCTAssertEqual(first.bounds, second.bounds)
        var edited = second
        edited.mutateVertices { $0[0].position.x = -7 }
        XCTAssertNotEqual(edited.contentVersion, first.contentVersion)
        XCTAssertEqual(first.bounds?.min.x, -0.5)
        XCTAssertEqual(source.makeMesh().contentVersion, first.contentVersion)
    }

    func testAssetVertexIndexAndIdentityWritesDetachCopiedSource() {
        let source = MeshAsset(mesh: Primitives.cube())
        let original = source.makeMesh()
        var vertices = source
        vertices.vertices[0].position.x = -7
        let changed = vertices.makeMesh()
        XCTAssertEqual(changed.bounds?.min.x, -7)
        XCTAssertNotEqual(changed.contentVersion, original.contentVersion)
        XCTAssertEqual(changed.topologyContentVersion, original.topologyContentVersion)
        var indices = source
        indices.indices.swapAt(0, 1)
        let changedIndices = indices.makeMesh()
        XCTAssertEqual(changedIndices.indices[0], original.indices[1])
        XCTAssertEqual(changedIndices.vertexContentVersion, original.vertexContentVersion)
        XCTAssertNotEqual(changedIndices.topologyContentVersion, original.topologyContentVersion)
        var identity = source
        identity.id = UUID()
        XCTAssertNotEqual(identity.makeMesh().id, original.id)
        XCTAssertNotEqual(identity.makeMesh().contentVersion, original.contentVersion)
        XCTAssertEqual(source.makeMesh().contentVersion, original.contentVersion)
        XCTAssertEqual(source.vertices, original.vertices)
        XCTAssertEqual(source.indices, original.indices)
    }

    func testIndependentSameIDAssetsNeverAliasAndCapturedMeshRetainsProvenance() {
        let mesh = Primitives.cube()
        let captured = MeshAsset(mesh: mesh)
        let independent = MeshAsset(id: mesh.id, vertices: mesh.vertices, indices: mesh.indices)
        XCTAssertEqual(captured.makeMesh().contentVersion, mesh.contentVersion)
        XCTAssertNotEqual(independent.makeMesh().contentVersion, mesh.contentVersion)
        var changed = independent
        changed.vertices = Primitives.cube(size: 3).vertices
        XCTAssertEqual(changed.makeMesh().bounds?.max.x, 1.5)
        XCTAssertEqual(captured.makeMesh().bounds?.max.x, 0.5)
    }

    func testImmediateAndResponsiveAssemblyPreserveSharedSource() async throws {
        let source = MeshAsset(mesh: Primitives.cube())
        let asset = SceneAsset(nodes: (0..<8).map { SceneNodeAsset(name: "Instance \($0)",
            position: Vector3(Float($0), 0, 0), mesh: source) })
        for responsive in [false, true] {
            let scene = Scene()
            if responsive { await scene.addSceneAsset(asset, commitOptions: .responsive) }
            else { scene.addSceneAsset(asset) }
            let components = try scene.root.children.map { try XCTUnwrap($0.getComponent(MeshComponent.self)) }
            XCTAssertEqual(components.count, 8)
            XCTAssertEqual(Set(components.map { $0.mesh.contentVersion }).count, 1)
            XCTAssertEqual(scene.root.children.map(\.position.x), (0..<8).map(Float.init))
            components[0].mesh.mutateVertices { $0[0].position.x = -9 }
            XCTAssertEqual(components[0].mesh.bounds?.min.x, -9)
            XCTAssertEqual(components[1].mesh.bounds?.min.x, -0.5)
        }
    }

    func testImportedSourceBuildsOneBLASAndEditsSplitItSafely() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        try XCTSkipUnless(device.supportsRaytracing, "Hardware ray tracing required")
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let builder = MetalRTAccelerationStructureBuilder(device: device)
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 8), lookAt: .zero)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let source = MeshAsset(mesh: Primitives.cube())
        let nodes = (0..<4).map { scene.addMesh(name: "Imported \($0)", meshAsset: source,
            position: Vector3(Float($0) - 1.5, 0, 0)) }
        func build() throws -> MetalRTAccelerationStructureBuildResult {
            let command = try XCTUnwrap(queue.makeCommandBuffer())
            let result = builder.makeFrameResult(snapshot: SceneRenderSnapshot.make(scene: scene, camera: camera), commandBuffer: command)
            let frame = try XCTUnwrap(result.frame)
            command.commit()
            command.waitUntilCompleted()
            XCTAssertEqual(command.status, .completed)
            XCTAssertNil(command.error)
            XCTAssertEqual(frame.instanceCount, 4)
            XCTAssertEqual(frame.primitiveCount, 48)
            return result
        }
        let cold = try build()
        XCTAssertEqual(cold.buildStats.bottomLevelBuilt, 1)
        XCTAssertEqual(Set(try XCTUnwrap(cold.frame).bottomLevelAccelerationStructures.map { ObjectIdentifier($0) }).count, 1)
        nodes[0].position.y = 0.2
        XCTAssertEqual(try build().buildStats.bottomLevelBuilt, 0)
        let edited = try XCTUnwrap(nodes[0].getComponent(MeshComponent.self))
        edited.mesh.mutateVertices { $0[0].position.x = -2 }
        let split = try build()
        XCTAssertEqual(split.buildStats.bottomLevelBuilt, 1)
        XCTAssertEqual(Set(try XCTUnwrap(split.frame).bottomLevelAccelerationStructures.map { ObjectIdentifier($0) }).count, 2)
        XCTAssertEqual(try XCTUnwrap(nodes[1].getComponent(MeshComponent.self)).mesh.bounds?.min.x, -0.5)
    }

    func testConcurrentCopiedAssetsResolveEditedBoundsWithoutSharingMutations() async {
        var edited = MeshAsset(mesh: Primitives.cube())
        edited.vertices[0].position.x = -11
        let source = edited
        let meshes = await withTaskGroup(of: Mesh.self, returning: [Mesh].self) { group in
            for _ in 0..<16 { group.addTask { source.makeMesh() } }
            var result: [Mesh] = []
            for await mesh in group { result.append(mesh) }
            return result
        }
        XCTAssertEqual(meshes.count, 16)
        XCTAssertEqual(Set(meshes.map(\.contentVersion)).count, 1)
        XCTAssertTrue(meshes.allSatisfy { $0.bounds?.min.x == -11 })
        edited.vertices[0].position.x = -17
        XCTAssertEqual(edited.makeMesh().bounds?.min.x, -17)
        XCTAssertEqual(source.makeMesh().bounds?.min.x, -11)
    }

    func testMaterializedInstancesRenderPixelExactWithScalarPath() async throws {
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        let scene = Scene(environment: SceneEnvironment(background: .color(.zero, colorEncoding: .linear)))
        let camera = scene.addCamera(position: Vector3(0, 0, 8), lookAt: .zero)
        let source = MeshAsset(mesh: Primitives.cube())
        let asset = SceneAsset(nodes: (0..<4).map { SceneNodeAsset(name: "Shared \($0)",
            position: Vector3(Float($0) * 1.5 - 2.25, 0, 0), mesh: source,
            material: .basic(BasicMaterialDescriptor(color: Vector3(0.2, 0.6, 0.9), lightingEnabled: false))) })
        scene.addSceneAsset(asset, deduplicateInlineMaterials: true)
        renderer.usesInstancedMeshDrawing = false
        let scalarResult = await renderer.renderImage(scene: scene, camera: camera, size: CGSize(width: 192, height: 128), supersampleFactor: 1)
        let scalar = try XCTUnwrap(scalarResult)
        let scalarStats = renderer.lastOffscreenRasterStats
        renderer.usesInstancedMeshDrawing = true
        let instancedResult = await renderer.renderImage(scene: scene, camera: camera, size: CGSize(width: 192, height: 128), supersampleFactor: 1)
        let instanced = try XCTUnwrap(instancedResult)
        let stats = renderer.lastOffscreenRasterStats
        XCTAssertEqual(instanced.rgba8Pixels, scalar.rgba8Pixels)
        XCTAssertEqual(scalarStats.forwardMeshDrawCallCount, 4)
        XCTAssertEqual(stats.forwardMeshDrawCallCount, 1)
        XCTAssertEqual(stats.instancedDrawCallCount, 1)
        XCTAssertEqual(stats.drawnMeshInstanceCount, 4)
        XCTAssertEqual(stats.largestInstanceBatch, 4)
        // Interior pixel of the second cube: a blue surface must actually be present, not two black images.
        let pixel = (64 * instanced.width + 80) * 4
        XCTAssertGreaterThan(instanced.rgba8Pixels[pixel + 2], 100)
        XCTAssertGreaterThan(instanced.rgba8Pixels[pixel + 2], instanced.rgba8Pixels[pixel])
    }

    func testNativeCacheReloadAndGPUResourcesPreserveSourceIsolation() async throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appendingPathComponent("source.amesh")
        var authored = MeshAsset(mesh: Primitives.cube())
        try authored.encodedAsBinaryContainer().write(to: url)
        let registry = AssetRegistry(loaders: [AtomicMeshAssetLoader()])
        let context = AssetLoadingContext(registry: registry)
        func load(reload: Bool = false) async throws -> MeshAsset {
            let value = try await registry.load(AssetLoadRequest(url: url, requestedKind: .mesh,
                cachePolicy: reload ? .reloadIgnoringCache : .useCached), context: context)
            guard case .mesh(let asset) = value else { throw CocoaError(.coderInvalidValue) }
            return asset
        }
        let first = try await load(), cached = try await load()
        XCTAssertEqual(first.makeMesh().contentVersion, cached.makeMesh().contentVersion)
        let resources = MetalResourceCache(device: device)
        var stats = RendererStats()
        let buffers = try (0..<4).map { _ in try XCTUnwrap(resources.buffers(for: first.makeMesh(), stats: &stats)) }
        XCTAssertEqual(stats.meshUploadCount, 1)
        XCTAssertEqual(Set(buffers.map { ObjectIdentifier($0.vertexBuffer) }).count, 1)
        authored.vertices = Primitives.cube(size: 3).vertices
        try authored.encodedAsBinaryContainer().write(to: url, options: .atomic)
        let reloaded = try await load(reload: true)
        XCTAssertEqual(reloaded.id, first.id)
        XCTAssertNotEqual(reloaded.makeMesh().contentVersion, first.makeMesh().contentVersion)
        XCTAssertEqual(reloaded.makeMesh().bounds?.max.x, 1.5)
        XCTAssertEqual(first.makeMesh().bounds?.max.x, 0.5)
        let replacement = try XCTUnwrap(resources.buffers(for: reloaded.makeMesh(), stats: &stats))
        XCTAssertNotEqual(ObjectIdentifier(replacement.vertexBuffer), ObjectIdentifier(buffers[0].vertexBuffer))
        XCTAssertEqual(stats.meshUploadCount, 2)
        resources.clear()
        XCTAssertEqual(resources.meshBufferCacheCount, 0)
        withExtendedLifetime(buffers) {}
    }
}
