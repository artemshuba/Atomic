import Metal
import XCTest
@testable import AtomicBase

@MainActor
final class MeshIdentityRegressionTests: XCTestCase {
    private func divergentCopies() -> (Mesh, Mesh) {
        let original = Primitives.cube()
        var first = original
        var second = original
        first.mutateVertices { vertices in
            for index in vertices.indices { vertices[index].position.x += 1 }
        }
        second.mutateVertices { vertices in
            for index in vertices.indices { vertices[index].position.x -= 1 }
        }
        return (first, second)
    }

    func testReplacingDivergentValuePublishesItsActualGeometry() throws {
        for indexed in [false, true] {
            let (first, second) = divergentCopies()
            XCTAssertEqual(first.id, second.id)
            XCTAssertNotEqual(first.contentVersion, second.contentVersion)
            let scene = Scene()
            let cameraNode = scene.addCamera(position: Vector3(0, 0, 10), lookAt: .zero)
            let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
            let node = scene.addMesh(name: "Branching value", mesh: first)
            let component = try XCTUnwrap(node.getComponent(MeshComponent.self))
            let collector = SceneRenderCollector()
            collector.useSpatialIndex = indexed
            _ = collector.collect(scene: scene, camera: camera)
            component.mesh = second
            let rendered = try XCTUnwrap(collector.collect(scene: scene, camera: camera).renderItems.first)
            XCTAssertEqual(rendered.mesh.vertices[0].position, second.vertices[0].position)
            XCTAssertEqual(rendered.worldBounds, component.worldBounds)
        }
    }

    func testIndependentConstructionWithOneLogicalIDCannotAlias() {
        let first = Primitives.cube()
        var vertices = first.vertices
        vertices[0].position.x += 2
        let second = Mesh(id: first.id, vertices: vertices, indices: first.indices)
        XCTAssertNotEqual(first.contentVersion, second.contentVersion)
        XCTAssertNotEqual(first.vertexContentVersion, second.vertexContentVersion)
    }

    func testLegacyAuthoredGenerationDoesNotAuthorizeDifferentBytes() {
        let original = Primitives.cube()
        var vertices = original.vertices
        vertices[0].position.x += 2
        let first = Mesh(id: original.id, vertices: original.vertices, indices: original.indices, vertexGeneration: .max)
        var second = Mesh(id: original.id, vertices: vertices, indices: original.indices, vertexGeneration: .max)
        XCTAssertNotEqual(first.contentVersion, second.contentVersion)
        second.mutateVertices { $0[0].position.y += 1 }
        XCTAssertNotEqual(first.contentVersion, second.contentVersion)
        XCTAssertNotEqual(second.contentVersion, 0, "Runtime identity must never wrap to an old generation")
    }

    func testUnchangedCopiesAndSampledFramesRetainIdentity() throws {
        let mesh = Primitives.cube()
        let copied = mesh
        XCTAssertEqual(mesh.contentVersion, copied.contentVersion)
        var nextVertices = mesh.vertices
        nextVertices[0].position.x += 1
        let animation = try XCTUnwrap(KeyframedMesh(frames: [mesh.vertices, nextVertices], indices: mesh.indices))
        let first = animation.mesh(atFrame: 0)
        let next = animation.mesh(atFrame: 1)
        XCTAssertEqual(first.contentVersion, animation.mesh(atFrame: 0).contentVersion)
        XCTAssertNotEqual(first.contentVersion, next.contentVersion)
        XCTAssertEqual(first.topologyContentVersion, next.topologyContentVersion)
    }

    func testTwoDivergentCopiesHaveDistinctFrameSlotsAndGPUBytes() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        let (first, second) = divergentCopies()
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 10), lookAt: .zero)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let material = BasicMaterial()
        scene.addMesh(name: "First", mesh: first, material: material)
        scene.addMesh(name: "Second", mesh: second, material: material)
        let submission = SceneRenderCollector().collect(scene: scene, camera: camera)
        XCTAssertEqual(Set(submission.renderItems.map(\.meshIdentitySlot)).count, 2)
        let cache = MetalResourceCache(device: device)
        var stats = RendererStats()
        cache.uploadBuffers(for: [MetalMeshBufferUploadRequest(mesh: first), MetalMeshBufferUploadRequest(mesh: second)], stats: &stats)
        for mesh in [first, second] {
            let key = RenderMeshResourceKey(meshID: mesh.id, contentVersion: mesh.contentVersion)
            let buffers = try XCTUnwrap(cache.cachedBuffers(for: key))
            XCTAssertEqual(buffers.vertexBuffer.contents().load(as: Vertex.self).position, mesh.vertices[0].position)
        }
    }
    func testConcurrentProducersAllocateDistinctGenerations() async {
        let values = await withTaskGroup(of: [UInt64].self) { group in
            for _ in 0..<8 {
                group.addTask { (0..<256).map { _ in Mesh(vertices: []).contentVersion } }
            }
            var collected: [UInt64] = []
            for await batch in group { collected.append(contentsOf: batch) }
            return collected
        }
        XCTAssertEqual(values.count, 2048)
        XCTAssertEqual(Set(values).count, 2048)
        XCTAssertFalse(values.contains(0))
    }

    func testEncodedReaderKeepsOriginalBytesAfterSlotReuseAndPruning() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let command = try XCTUnwrap(queue.makeCommandBuffer())
        let cache = MetalResourceCache(device: device)
        var mesh = Primitives.cube()
        var stats = RendererStats()
        let first = try XCTUnwrap(cache.buffers(for: mesh, frameSlot: 0, stats: &stats))
        let position = mesh.vertices[0].position
        let readback = try XCTUnwrap(device.makeBuffer(length: first.vertexBuffer.length, options: .storageModeShared))
        let blit = try XCTUnwrap(command.makeBlitCommandEncoder())
        blit.copy(from: first.vertexBuffer, sourceOffset: 0, to: readback, destinationOffset: 0,
                  size: first.vertexBuffer.length)
        blit.endEncoding()
        mesh.mutateVertices { $0[0].position.x += 3 }
        let updated = try XCTUnwrap(cache.buffers(for: mesh, frameSlot: 0, stats: &stats))
        XCTAssertTrue(first.indexBuffer === updated.indexBuffer)
        XCTAssertEqual(cache.meshBufferMemoryByteCount,
                       first.vertexBuffer.length + updated.vertexBuffer.length + (first.indexBuffer?.length ?? 0))
        cache.pruneMeshBufferCache(retaining: [mesh.id], generations: [
            RenderMeshResourceKey(meshID: mesh.id, contentVersion: mesh.contentVersion)
        ])
        XCTAssertEqual(cache.meshBufferCacheCount, 1)
        command.commit()
        command.waitUntilCompleted()
        XCTAssertEqual(command.status, .completed)
        XCTAssertNil(command.error)
        XCTAssertEqual(readback.contents().load(as: Vertex.self).position, position)
        XCTAssertEqual(updated.vertexBuffer.contents().load(as: Vertex.self).position, mesh.vertices[0].position)
        cache.pruneMeshBufferCache(retaining: [])
        XCTAssertEqual(cache.meshBufferCacheCount, 0)
        XCTAssertEqual(cache.meshBufferMemoryByteCount, 0)
    }

    func testDivergentCopiesRenderAtTheirOwnPositions() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal unavailable") }
        let original = Primitives.quad(size: 1.5)
        var left = original
        var right = original
        left.mutateVertices { vertices in
            for index in vertices.indices { vertices[index].position.x -= 1.2 }
        }
        right.mutateVertices { vertices in
            for index in vertices.indices { vertices[index].position.x += 1.2 }
        }
        let red = BasicMaterial(color: Vector3(1, 0, 0))
        red.lightingEnabled = false
        let green = BasicMaterial(color: Vector3(0, 1, 0))
        green.lightingEnabled = false
        let scene = Scene()
        let camera = scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero, fov: 60)
        scene.addMesh(name: "Left", mesh: left, material: red)
        scene.addMesh(name: "Right", mesh: right, material: green)
        let renderer = try MetalRenderer(configuration: RenderConfiguration(bloom: RendererBloomSettings(isEnabled: false)))
        let rendered = await renderer.renderImage(scene: scene, camera: camera,
            size: CGSize(width: 64, height: 64), options: RenderImageOptions(includesPostProcessing: false))
        let image = try XCTUnwrap(rendered)
        let leftPixel = (32 * 64 + 19) * 4
        let rightPixel = (32 * 64 + 45) * 4
        XCTAssertGreaterThan(image.rgba8Pixels[leftPixel], 240)
        XCTAssertLessThan(image.rgba8Pixels[leftPixel + 1], 10)
        XCTAssertLessThan(image.rgba8Pixels[rightPixel], 10)
        XCTAssertGreaterThan(image.rgba8Pixels[rightPixel + 1], 240)
    }

    func testRepeatedOffscreenDeformationRetainsOnlyTheActiveGeneration() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal unavailable") }
        let scene = Scene()
        let camera = scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero)
        let node = scene.addMesh(name: "Streaming still", mesh: Primitives.cube())
        let component = try XCTUnwrap(node.getComponent(MeshComponent.self))
        let renderer = try MetalRenderer()
        renderer.collectsDetailedStats = true
        var expectedBytes: Int?
        for frame in 0..<20 {
            component.mesh.mutateVertices { $0[0].position.x = Float(frame) * 0.001 }
            let image = await renderer.renderImage(scene: scene, camera: camera,
                size: CGSize(width: 32, height: 32), options: RenderImageOptions(includesPostProcessing: false))
            XCTAssertNotNil(image)
            XCTAssertEqual(renderer.lastOffscreenRasterStats.meshBufferCacheCount, 1)
            let bytes = renderer.lastOffscreenRasterStats.meshBufferMemoryByteCount
            if let expectedBytes { XCTAssertEqual(bytes, expectedBytes) }
            else { expectedBytes = bytes; XCTAssertGreaterThan(bytes, 0) }
        }
    }

    func testInterleavedCollectionCannotReuseAnOlderGeometrySnapshot() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let node = scene.addMesh(name: "Edited between consumers", mesh: Primitives.cube())
        let component = try XCTUnwrap(node.getComponent(MeshComponent.self))
        let collector = SceneRenderCollector()
        let live = RenderFrameSnapshot(submission: collector.collect(scene: scene, camera: camera), camera: camera)
        component.mesh.mutateVertices { $0[0].position.x += 0.2 }
        // An offscreen consumer advances the collector, but not the last live frame snapshot.
        _ = collector.collect(scene: scene, camera: camera)
        let current = collector.collect(scene: scene, camera: camera)
        XCTAssertTrue(collector.lastCollectWasCacheHit)
        let next = RenderFrameSnapshot(reusingItemStoresFrom: live, submission: current, camera: camera,
                                       settings: live.settings, target: live.target, time: 1)
        XCTAssertFalse(next.reusedItemStores)
        XCTAssertEqual(next.visibleItems.first?.mesh.contentVersion, component.mesh.contentVersion)
    }

}
