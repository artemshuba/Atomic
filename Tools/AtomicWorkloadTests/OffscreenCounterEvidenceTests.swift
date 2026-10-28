import Foundation
import XCTest
@testable import AtomicBase
@testable import AtomicWorkload

@MainActor
final class OffscreenCounterEvidenceTests: XCTestCase {
    func testMeasuredDeformationAndWarmFramesUseStillCounters() async throws {
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        let fixture = try DenseFixture(scenario: .deformOne, renderer: renderer)
        let record = try await CounterEvidence.measure(fixture: fixture, renderer: renderer,
                                                       size: CGSize(width: 256, height: 144))
        XCTAssertEqual(record.rows.count, 6)
        for row in record.rows {
            XCTAssertEqual(row.stats.width, 256)
            XCTAssertEqual(row.stats.height, 144)
            XCTAssertEqual(row.stats.samples, 1)
            XCTAssertEqual(row.stats.meshUploads, row.kind == "changed" ? 1 : 0)
            XCTAssertEqual(row.stats.textureUploads, 0)
            XCTAssertEqual(row.stats.meshIndexUploads, 0)
            if row.kind == "warm" { XCTAssertEqual(row.stats.forwardDrawBufferAllocations, 0) }
            XCTAssertGreaterThan(row.stats.meshCacheCount, 0)
        }
        XCTAssertEqual(renderer.stats.meshUploadCount, 0, "offscreen must not masquerade as live statistics")
        renderer.clearResourceCache()
        let empty = Scene()
        let camera = empty.addCamera(position: .zero)
        let image = await renderer.renderImage(scene: empty, camera: camera,
                                              size: CGSize(width: 32, height: 32), options: .init())
        XCTAssertNotNil(image)
        XCTAssertEqual(renderer.lastOffscreenRasterStats.meshBufferCacheCount, 0)
        XCTAssertEqual(renderer.lastOffscreenRasterStats.textureResourceCacheCount, 0)
    }
}
