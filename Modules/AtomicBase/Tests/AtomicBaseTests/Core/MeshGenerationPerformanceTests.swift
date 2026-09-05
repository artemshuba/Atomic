import Metal
import XCTest
@testable import AtomicBase

/// Opt-in CPU allocation/upload/pruning characterization. This does not measure GPU execution or
/// pending-frame high-water memory; the reader-lifetime tests own those measurements.
@MainActor
final class MeshGenerationPerformanceTests: XCTestCase {
    func testThirtyTwoImmutableUploadsWith65536Vertices() throws {
        try XCTSkipUnless(ProcessInfo.processInfo.environment["ATOMIC_CPU_PERF"] == "1",
                          "Set ATOMIC_CPU_PERF=1 for Release performance characterization")
        #if DEBUG
        throw XCTSkip("Performance measurements require Release")
        #else
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        let vertices = Array(repeating: Vertex(position: .zero, color: Vector3(1, 1, 1)), count: 65_536)
        let indices = (0..<65_535).map(UInt32.init)
        let bounds = AxisAlignedBoundingBox(min: Vector3(-1, -1, -1), max: Vector3(1, 1, 1))
        let options = XCTMeasureOptions()
        options.iterationCount = 5
        options.invocationOptions = [.manuallyStart, .manuallyStop]
        measure(metrics: [XCTClockMetric(), XCTMemoryMetric()], options: options) {
            var mesh = Mesh(vertices: vertices, indices: indices)
            let cache = MetalResourceCache(device: device)
            var stats = RendererStats()
            XCTAssertNotNil(cache.buffers(for: mesh, stats: &stats))
            startMeasuring()
            for frame in 0..<32 {
                autoreleasepool {
                    mesh.mutateVertices(conservativeBounds: bounds) { $0[0].position.x = Float(frame) / 100 }
                    _ = cache.buffers(for: mesh, frameSlot: frame % 3, stats: &stats)
                    cache.pruneMeshBufferCache(retaining: [mesh.id], generations: [
                        RenderMeshResourceKey(meshID: mesh.id, contentVersion: mesh.contentVersion)
                    ])
                }
            }
            stopMeasuring()
            XCTAssertEqual(stats.meshUploadCount, 33)
            XCTAssertEqual(stats.meshIndexUploadCount, 1)
            XCTAssertEqual(cache.meshBufferCacheCount, 1)
        }
        #endif
    }
}
