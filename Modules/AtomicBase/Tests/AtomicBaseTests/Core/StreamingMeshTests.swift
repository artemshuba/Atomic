import Metal
import XCTest
@testable import AtomicBase

final class MeshGenerationVersionTests: XCTestCase {
    func testVertexAndTopologyVersionsAdvanceIndependently() {
        var mesh = Primitives.cube(size: 1)
        let initialContent = mesh.contentVersion
        let initialVertices = mesh.vertexContentVersion
        let initialTopology = mesh.topologyContentVersion

        mesh.mutateVertices { $0[0].position.x += 0.25 }

        XCTAssertNotEqual(mesh.contentVersion, initialContent)
        XCTAssertNotEqual(mesh.vertexContentVersion, initialVertices)
        XCTAssertEqual(mesh.topologyContentVersion, initialTopology)

        let changedVertexGeneration = mesh.vertexContentVersion
        let changedContentGeneration = mesh.contentVersion
        mesh.mutateIndices { $0.reverse() }

        XCTAssertNotEqual(mesh.contentVersion, changedContentGeneration)
        XCTAssertEqual(mesh.vertexContentVersion, changedVertexGeneration)
        XCTAssertNotEqual(mesh.topologyContentVersion, initialTopology)
    }
}

@MainActor
final class StreamingMeshRenderIndexTests: XCTestCase {
    func testStableIDGeometryRefreshesCachedMeshAndBoundsWithoutFullIndexRebuild() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(
            position: Vector3(0, 0, 10),
            lookAt: .zero,
            fov: 90,
            far: 100
        )
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let meshNode = scene.addMesh(
            name: "stream",
            mesh: Primitives.cube(size: 1),
            material: BasicMaterial(),
            position: .zero
        )
        let component = try XCTUnwrap(meshNode.getComponent(MeshComponent.self))
        let collector = SceneRenderCollector()
        collector.useSpatialIndex = true

        let warm = collector.collect(scene: scene, camera: camera)
        XCTAssertEqual(warm.indexRebuildCount, 1)
        let stableID = component.mesh.id
        let oldContentRevision = scene.revisions.contentRevision
        let oldGeometryRevision = scene.revisions.geometryRevision

        var nextGeneration = component.mesh
        nextGeneration.mutateVertices { vertices in
            for index in vertices.indices {
                vertices[index].position = vertices[index].position * Float(1.5)
            }
        }
        component.mesh = nextGeneration

        XCTAssertEqual(component.mesh.id, stableID)
        XCTAssertEqual(scene.revisions.contentRevision, oldContentRevision)
        XCTAssertEqual(scene.revisions.geometryRevision, oldGeometryRevision &+ 1)

        let updated = collector.collect(scene: scene, camera: camera)
        XCTAssertEqual(updated.indexRebuildCount, 0)
        XCTAssertEqual(updated.indexEntriesUpdated, 1)
        XCTAssertEqual(updated.indexRefitCount, 0)
        let item = try XCTUnwrap(updated.renderItems.first { $0.node === meshNode })
        XCTAssertEqual(item.mesh.id, stableID)
        XCTAssertEqual(item.mesh.contentVersion, component.mesh.contentVersion)
        XCTAssertEqual(item.mesh.bounds?.min.x, -0.75)
        XCTAssertEqual(item.mesh.bounds?.max.x, 0.75)
        XCTAssertEqual(item.worldBounds?.min.x, -0.75)
        XCTAssertEqual(item.worldBounds?.max.x, 0.75)
    }
}

@MainActor
final class StreamingMeshIndexBufferTests: XCTestCase {
    func testFixedTopologyDoesNotRewriteIndexBuffersAfterFrameSlotWarmup() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("No Metal device available")
        }

        let cache = MetalResourceCache(device: device)
        var stats = RendererStats()
        var mesh = Primitives.cube(size: 1)
        var indexBuffers: [MTLBuffer] = []

        // All generations share immutable fixed-topology bytes, regardless of their frame slot.
        for slot in 0..<3 {
            mesh.mutateVertices { $0[0].position.x += 0.01 }
            let buffers = try XCTUnwrap(cache.buffers(for: mesh, frameSlot: slot, stats: &stats))
            indexBuffers.append(try XCTUnwrap(buffers.indexBuffer))
        }
        XCTAssertEqual(stats.meshIndexUploadCount, 1)
        let writesAfterWarmup = stats.meshIndexUploadCount

        for frame in 3..<15 {
            let slot = frame % 3
            mesh.mutateVertices { $0[0].position.x += 0.01 }
            let buffers = try XCTUnwrap(cache.buffers(for: mesh, frameSlot: slot, stats: &stats))
            XCTAssertTrue(buffers.indexBuffer === indexBuffers[slot])
            XCTAssertEqual(buffers.topologyContentVersion, mesh.topologyContentVersion)
        }

        XCTAssertEqual(
            stats.meshIndexUploadCount,
            writesAfterWarmup,
            "vertex-only generations must not copy or recreate the unchanged index buffer"
        )
        XCTAssertEqual(stats.meshUploadCount, 15, "each vertex generation still uploads its vertex data")
    }

    func testTopologyEditPerformsAnIndexWrite() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("No Metal device available")
        }

        let cache = MetalResourceCache(device: device)
        var stats = RendererStats()
        var mesh = Primitives.cube(size: 1)
        _ = try XCTUnwrap(cache.buffers(for: mesh, stats: &stats))
        let initialWrites = stats.meshIndexUploadCount

        mesh.mutateIndices { $0.reverse() }
        let buffers = try XCTUnwrap(cache.buffers(for: mesh, stats: &stats))

        XCTAssertEqual(stats.meshIndexUploadCount, initialWrites + 1)
        XCTAssertEqual(buffers.topologyContentVersion, mesh.topologyContentVersion)
    }
}
