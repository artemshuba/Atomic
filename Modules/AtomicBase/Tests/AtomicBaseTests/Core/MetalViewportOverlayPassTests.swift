import XCTest
@testable import AtomicBase

final class MetalViewportOverlayPassTests: XCTestCase {
    func testBillboardOverlayDefaultsAndSanitization() {
        let billboard = RendererOverlayBillboard(
            id: 7,
            worldPosition: Vector3(1, 2, 3),
            color: Vector3(0.25, 0.5, 0.75),
            alpha: 4,
            sizeInPixels: -12,
            rotationRadians: 0.5
        )

        XCTAssertEqual(billboard.id, 7)
        XCTAssertEqual(billboard.alpha, 1)
        XCTAssertEqual(billboard.sizeInPixels, 0.5)
        XCTAssertEqual(billboard.rotationRadians, 0.5, accuracy: 0.000_001)

        let batch = RendererOverlayBillboardBatch(instances: [billboard], revision: 12)
        XCTAssertEqual(batch.depthMode, .depthTested)
        XCTAssertEqual(batch.blendMode, .alpha)
        XCTAssertEqual(batch.shape, .softCircle)
        XCTAssertEqual(batch.revision, 12)
    }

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

    func testBillboardBatchesUseInstancedGpuProjectionAndRevisionCaching() throws {
        let sourceURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/Metal/MetalViewportOverlayPass.swift")
        let source = try String(contentsOf: sourceURL, encoding: .utf8)

        XCTAssertTrue(source.contains("drawBillboardBatchesIfNeeded"))
        XCTAssertTrue(source.contains("cachedBillboardBatchBuffers"))
        XCTAssertTrue(source.contains("batch.revision != 0"))
        XCTAssertTrue(source.contains("encoder.drawPrimitives(\n                type: .triangle"))
        XCTAssertTrue(source.contains("instanceCount: batch.instances.count"))
        XCTAssertFalse(source.contains("settings.billboardBatches.flatMap"))
    }

    /// The light gizmo draws a filled body (bulb + base) for viewport legibility (editor QA Batch B / B4).
    /// Both the instanced-template path and the CPU fallback must emit the filled fans so the two renderers
    /// stay in sync.
    func testLightGizmoIconFillsBulbBodyOnBothPaths() throws {
        let sourceURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/Metal/MetalViewportOverlayPass.swift")
        let source = try String(contentsOf: sourceURL, encoding: .utf8)

        // Instanced-template path (authoritative fast path).
        XCTAssertTrue(source.contains("appendTemplateFilledCircle(center: bulbCenter"))
        XCTAssertTrue(source.contains("appendTemplateFilledPolygon(base"))
        // CPU fallback path stays in sync.
        XCTAssertTrue(source.contains("appendFilledCircle(center: bulbCenter"))
        XCTAssertTrue(source.contains("appendFilledPolygon(base"))
    }
}
