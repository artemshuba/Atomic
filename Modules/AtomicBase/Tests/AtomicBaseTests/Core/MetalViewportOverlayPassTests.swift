import XCTest
@testable import AtomicBase

final class MetalViewportOverlayPassTests: XCTestCase {
    func testProjectedOverlayLineClipsWhenOnlyEndIsOutsideViewport() {
        let clipped = MetalViewportOverlayPass.clipLineSegmentToClipVolume(
            start: SIMD4<Float>(0, 0, 0.5, 1),
            end: SIMD4<Float>(0, 2, 0.5, 1)
        )

        XCTAssertNotNil(clipped)
        XCTAssertEqual(clipped?.start.x ?? .nan, 0, accuracy: 0.0001)
        XCTAssertEqual(clipped?.start.y ?? .nan, 0, accuracy: 0.0001)
        XCTAssertEqual(clipped?.end.x ?? .nan, 0, accuracy: 0.0001)
        XCTAssertEqual(clipped?.end.y ?? .nan, 1, accuracy: 0.0001)
        XCTAssertEqual(clipped?.startWasClipped, false)
        XCTAssertEqual(clipped?.endWasClipped, true)
    }

    func testProjectedOverlayLineClipsWhenOnlyStartIsOutsideViewport() {
        let clipped = MetalViewportOverlayPass.clipLineSegmentToClipVolume(
            start: SIMD4<Float>(-2, 0, 0.5, 1),
            end: SIMD4<Float>(0, 0, 0.5, 1)
        )

        XCTAssertNotNil(clipped)
        XCTAssertEqual(clipped?.start.x ?? .nan, -1, accuracy: 0.0001)
        XCTAssertEqual(clipped?.start.y ?? .nan, 0, accuracy: 0.0001)
        XCTAssertEqual(clipped?.end.x ?? .nan, 0, accuracy: 0.0001)
        XCTAssertEqual(clipped?.end.y ?? .nan, 0, accuracy: 0.0001)
        XCTAssertEqual(clipped?.startWasClipped, true)
        XCTAssertEqual(clipped?.endWasClipped, false)
    }

    func testProjectedOverlayLineFullyOutsideSamePlaneIsDropped() {
        let clipped = MetalViewportOverlayPass.clipLineSegmentToClipVolume(
            start: SIMD4<Float>(0, 1.2, 0.5, 1),
            end: SIMD4<Float>(0.2, 1.4, 0.5, 1)
        )

        XCTAssertNil(clipped)
    }

    func testProjectedOverlayLinesClipInsteadOfDroppingPartialSegments() throws {
        let sourceURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/Metal/MetalViewportOverlayPass.swift")
        let source = try String(contentsOf: sourceURL, encoding: .utf8)

        XCTAssertTrue(source.contains("clipLineSegmentToClipVolume"))
        XCTAssertTrue(source.contains("endWasClipped"))
        XCTAssertFalse(source.contains("guard let start = project(\n                worldPosition: line.start"))
    }
}
