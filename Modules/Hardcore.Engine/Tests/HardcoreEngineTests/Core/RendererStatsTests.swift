import MetalKit
import XCTest
import HardcoreEngine

final class RendererStatsTests: XCTestCase {
    func testRendererStatsDefaultsRepresentNoRenderedFrame() {
        let stats = RendererStats()

        XCTAssertEqual(stats.frameIndex, 0)
        XCTAssertEqual(stats.frameStatus, .idle)
        XCTAssertFalse(stats.didRenderFrame)
        XCTAssertEqual(stats.framesPerSecond, 0)
        XCTAssertEqual(stats.cpuFrameTimeSeconds, 0)
        XCTAssertEqual(stats.drawCallCount, 0)
        XCTAssertEqual(stats.drawnVertexCount, 0)
        XCTAssertEqual(stats.drawnTriangleCount, 0)
        XCTAssertEqual(stats.sceneVertexCount, 0)
        XCTAssertEqual(stats.sceneTriangleCount, 0)
        XCTAssertEqual(stats.meshUploadCount, 0)
        XCTAssertEqual(stats.meshBufferCacheCount, 0)
        XCTAssertEqual(stats.textureCacheHitCount, 0)
        XCTAssertEqual(stats.textureCacheMissCount, 0)
        XCTAssertEqual(stats.textureUploadCount, 0)
        XCTAssertEqual(stats.textureResourceCacheCount, 0)
    }

    @MainActor
    func testRendererStatsArePartOfPublicRendererContract() throws {
        let renderer = StatsPublishingRenderer()
        let erased: any Renderer = renderer

        renderer.publishedStats = RendererStats(
            frameIndex: 7,
            frameStatus: .rendered,
            didRenderFrame: true,
            framesPerSecond: 60,
            cpuFrameTimeSeconds: 0.001,
            visitedNodeCount: 4,
            drawCallCount: 2,
            drawnVertexCount: 24,
            drawnTriangleCount: 12,
            sceneVertexCount: 30,
            sceneTriangleCount: 14,
            meshCacheHitCount: 1,
            meshCacheMissCount: 1,
            meshUploadCount: 1,
            meshBufferCacheCount: 2,
            textureCacheHitCount: 3,
            textureCacheMissCount: 1,
            textureUploadCount: 1,
            textureResourceCacheCount: 1,
            lightCount: 1
        )

        XCTAssertEqual(erased.stats.frameIndex, 7)
        XCTAssertEqual(erased.stats.frameStatus, .rendered)
        XCTAssertTrue(erased.stats.didRenderFrame)
        XCTAssertEqual(erased.stats.framesPerSecond, 60)
        XCTAssertEqual(erased.stats.drawCallCount, 2)
        XCTAssertEqual(erased.stats.drawnVertexCount, 24)
        XCTAssertEqual(erased.stats.drawnTriangleCount, 12)
        XCTAssertEqual(erased.stats.sceneVertexCount, 30)
        XCTAssertEqual(erased.stats.sceneTriangleCount, 14)
        XCTAssertEqual(erased.stats.meshBufferCacheCount, 2)
        XCTAssertEqual(erased.stats.textureResourceCacheCount, 1)
    }
}

@MainActor
private final class StatsPublishingRenderer: Renderer {
    let device: MTLDevice = MTLCreateSystemDefaultDevice()!
    var isWireframeModeEnabled = false
    var publishedStats = RendererStats()

    var stats: RendererStats {
        publishedStats
    }

    func attachTo(view: MTKView) throws {}

    func updateDrawableSize(to size: CGSize) {}

    func render(scene: HardcoreEngine.Scene) {}
}
