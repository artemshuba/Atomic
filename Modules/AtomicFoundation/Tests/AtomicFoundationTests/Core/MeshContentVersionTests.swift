import XCTest
import Metal
@testable import AtomicFoundation

final class MeshContentVersionTests: XCTestCase {
    func testVertexMutationBumpsContentVersionAndBounds() {
        var mesh = Primitives.cube(size: 1)
        let initialVersion = mesh.contentVersion
        let initialBounds = mesh.bounds

        mesh.vertices = Primitives.cube(size: 2).vertices

        XCTAssertGreaterThan(mesh.contentVersion, initialVersion)
        XCTAssertNotNil(mesh.bounds)
        XCTAssertNotEqual(mesh.bounds?.max.x, initialBounds?.max.x)
    }

    func testIndexMutationBumpsContentVersion() {
        var mesh = Primitives.cube(size: 1)
        let initialVersion = mesh.contentVersion

        mesh.indices = Array(mesh.indices.reversed())

        XCTAssertGreaterThan(mesh.contentVersion, initialVersion)
    }

    func testContentVersionKeepsStableMeshIdentity() {
        var mesh = Primitives.cube(size: 1)
        let id = mesh.id

        mesh.vertices = Primitives.cube(size: 2).vertices

        XCTAssertEqual(mesh.id, id)
    }
}

@MainActor
final class MetalResourceCacheContentVersionTests: XCTestCase {
    func testInPlaceMeshMutationInvalidatesCachedBuffers() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("No Metal device available")
        }

        let cache = MetalResourceCache(device: device)
        var stats = RendererStats()
        var mesh = Primitives.cube(size: 1)

        let initialBuffers = try XCTUnwrap(cache.buffers(for: mesh, stats: &stats))
        XCTAssertEqual(stats.meshUploadCount, 1)

        let cachedBuffers = try XCTUnwrap(cache.buffers(for: mesh, stats: &stats))
        XCTAssertEqual(stats.meshCacheHitCount, 1)
        XCTAssertTrue(cachedBuffers.vertexBuffer === initialBuffers.vertexBuffer)

        mesh.vertices = Primitives.cube(size: 2).vertices

        let rebuiltBuffers = try XCTUnwrap(cache.buffers(for: mesh, stats: &stats))
        XCTAssertEqual(stats.meshUploadCount, 2)
        XCTAssertFalse(rebuiltBuffers.vertexBuffer === initialBuffers.vertexBuffer)
        XCTAssertEqual(rebuiltBuffers.contentVersion, mesh.contentVersion)

        // The rebuilt entry replaces the stale one instead of growing the cache.
        XCTAssertEqual(cache.meshBufferCacheCount, 1)
    }
}
