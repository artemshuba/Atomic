import AtomicStreamGrid
import Metal
import XCTest
@testable import AtomicBase

/// The frame-path resource counters of the world-streaming referee:
/// synchronous texture loads and their time,
/// first-use upload bytes, and re-decodes of content the renderer released earlier in the run.
/// Uses one cell of the reduced `streamGrid`, whose textures are real PNG files.
@MainActor
final class FramePathResourceCounterTests: XCTestCase {
    private static let imageSize = CGSize(width: 96, height: 96)

    private func makeGridWithOneCell() throws -> (grid: StreamGrid, cell: StreamGridCell) {
        let grid = try StressSceneFactory.streamGrid(scale: .ci)
        let cell = grid.cell(StreamGridCellID(column: 1, row: 1))
        grid.world.addChild(cell.root)
        grid.camera.position = cell.center + Vector3(0, 70, 0)
        grid.camera.lookAt(target: cell.center, up: Vector3(0, 0, -1))
        return (grid, cell)
    }

    private func render(_ grid: StreamGrid, with renderer: MetalRenderer) async throws -> RendererStats {
        let image = await renderer.renderImage(scene: grid.scene, camera: grid.camera, size: Self.imageSize,
                                               supersampleFactor: 1)
        XCTAssertNotNil(image)
        return renderer.lastOffscreenRasterStats
    }

    private func assertSettled(_ stats: RendererStats, _ message: String, line: UInt = #line) {
        XCTAssertEqual(stats.synchronousTextureLoadCount, 0, message, line: line)
        XCTAssertEqual(stats.synchronousTextureLoadMilliseconds, 0, message, line: line)
        XCTAssertEqual(stats.framePathUploadByteCount, 0, message, line: line)
        XCTAssertEqual(stats.textureRedecodeCount, 0, message, line: line)
        XCTAssertEqual(stats.meshBufferReuploadCount, 0, message, line: line)
        XCTAssertEqual(stats.indexRebuildCount, 0, message, line: line)
    }

    func testFirstUseLoadsBothTexturesInTheFrameAndASettledFrameReportsNothing() async throws {
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        let (grid, cell) = try makeGridWithOneCell()

        let first = try await render(grid, with: renderer)
        XCTAssertEqual(first.synchronousTextureLoadCount, StreamGridConfiguration.texturesPerCell)
        XCTAssertGreaterThan(first.synchronousTextureLoadMilliseconds, 0)
        XCTAssertEqual(first.meshUploadCount, grid.configuration.meshesPerCell)
        // Mesh bytes are exact; each 64² RGBA8 texture adds at least its base level.
        let textureBytes = first.framePathUploadByteCount - cell.meshByteCount
        XCTAssertGreaterThanOrEqual(textureBytes, StreamGridConfiguration.texturesPerCell * 64 * 64 * 4)
        XCTAssertLessThan(textureBytes, StreamGridConfiguration.texturesPerCell * 64 * 64 * 4 * 4)
        XCTAssertEqual(first.textureRedecodeCount, 0, "a first load is not a re-decode")
        XCTAssertEqual(first.meshBufferReuploadCount, 0, "a first upload is not a re-upload")
        XCTAssertEqual(first.indexRebuildCount, 1, "offscreen stats publish the cold index build")

        assertSettled(try await render(grid, with: renderer), "a settled frame does no frame-path resource work")
    }

    func testReleasedCellReloadsAsRedecodesAndReuploads() async throws {
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        let (grid, cell) = try makeGridWithOneCell()
        _ = try await render(grid, with: renderer)

        cell.root.removeFromParent()
        let detached = try await render(grid, with: renderer)
        XCTAssertEqual(detached.indexRebuildCount, 1, "a detach is a structural edit: the whole index rebuilds")
        XCTAssertEqual(detached.synchronousTextureLoadCount, 0, "detaching releases without loading")
        XCTAssertEqual(detached.framePathUploadByteCount, 0, "detaching releases without loading")
        XCTAssertEqual(detached.texturePruneCount, StreamGridConfiguration.texturesPerCell,
                       "residency equals scene membership: both textures are released at once")

        grid.world.addChild(cell.root)
        let returned = try await render(grid, with: renderer)
        XCTAssertEqual(returned.synchronousTextureLoadCount, StreamGridConfiguration.texturesPerCell)
        XCTAssertEqual(returned.textureRedecodeCount, StreamGridConfiguration.texturesPerCell)
        XCTAssertEqual(returned.meshBufferReuploadCount, grid.configuration.meshesPerCell)
        XCTAssertGreaterThanOrEqual(returned.framePathUploadByteCount, cell.meshByteCount)
        XCTAssertEqual(returned.indexRebuildCount, 1)

        assertSettled(try await render(grid, with: renderer), "one release is counted once")
    }

    func testClearResourceCacheForgetsReleases() async throws {
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        let (grid, cell) = try makeGridWithOneCell()
        _ = try await render(grid, with: renderer)
        cell.root.removeFromParent()
        _ = try await render(grid, with: renderer)

        renderer.clearResourceCache()
        grid.world.addChild(cell.root)
        let reloaded = try await render(grid, with: renderer)
        XCTAssertEqual(reloaded.synchronousTextureLoadCount, StreamGridConfiguration.texturesPerCell)
        XCTAssertEqual(reloaded.textureRedecodeCount, 0, "a run ends at clearResourceCache()")
        XCTAssertEqual(reloaded.meshBufferReuploadCount, 0, "a run ends at clearResourceCache()")
    }

    func testSupersededGenerationOfALiveMeshIsReplacedNotReleased() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let cache = MetalResourceCache(device: device)
        var mesh = Primitives.cube(size: 1)
        var stats = RendererStats()
        let original = MetalMeshBufferUploadRequest(mesh: mesh)
        XCTAssertNotNil(cache.uploadBuffers(for: original, stats: &stats))
        XCTAssertEqual(stats.framePathUploadByteCount,
                       mesh.vertices.count * MemoryLayout<Vertex>.stride + mesh.indices.count * MemoryLayout<UInt32>.stride)

        // A deforming mesh: new vertices, same topology, same ID. The old generation is superseded.
        mesh.mutateVertices { vertices in
            for index in vertices.indices { vertices[index].position.y += 0.25 }
        }
        stats = RendererStats()
        let deformed = MetalMeshBufferUploadRequest(mesh: mesh)
        XCTAssertNotNil(cache.uploadBuffers(for: deformed, stats: &stats))
        XCTAssertEqual(stats.framePathUploadByteCount, mesh.vertices.count * MemoryLayout<Vertex>.stride,
                       "the unchanged index buffer is shared, so only the vertices upload")
        cache.pruneMeshBufferCache(retaining: [mesh.id], generations: [deformed.key])
        XCTAssertEqual(cache.releaseHistoryCount.meshGenerations, 0,
                       "a deforming mesh must not fill the release history")

        // The mesh leaves the scene: its live generation is released, and its return is a re-upload.
        cache.pruneMeshBufferCache(retaining: [], generations: [])
        XCTAssertEqual(cache.releaseHistoryCount.meshGenerations, 1)
        stats = RendererStats()
        XCTAssertNotNil(cache.uploadBuffers(for: deformed, stats: &stats))
        XCTAssertEqual(stats.meshBufferReuploadCount, 1)
        XCTAssertEqual(cache.releaseHistoryCount.meshGenerations, 0)
    }

    func testReleaseHistoryRemembersTheMostRecentCapacityAndStaysBounded() {
        var history = MetalResourceReleaseHistory<Int>(capacity: 4)
        for key in 0..<1_000 { history.recordRelease(key) }
        XCTAssertLessThanOrEqual(history.count, 8, "memory stays below two generations")
        for key in 996..<1_000 {
            XCTAssertTrue(history.consumeRelease(of: key), "the \(history.capacity) most recent releases are remembered")
        }
        XCTAssertFalse(history.consumeRelease(of: 999), "a release is counted at most once")
        XCTAssertFalse(history.consumeRelease(of: 0), "an old release is forgotten")
        XCTAssertEqual(MetalResourceCache.releaseHistoryCapacity, 4096,
                       "RendererStats documents the 4,096 most recent releases per kind")
    }
}
