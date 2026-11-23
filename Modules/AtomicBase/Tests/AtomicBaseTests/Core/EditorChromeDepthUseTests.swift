import XCTest
@testable import AtomicBase

/// Under render scale the chrome's depth is a full-size redraw of the scene, so a frame draws it only
/// for chrome that the scene can hide.
final class EditorChromeDepthUseTests: XCTestCase {
    private final class Target {}

    private let token = Target()

    private var target: Set<RendererObjectID> { [RendererObjectID(rawValue: ObjectIdentifier(token))] }

    func testNoChromeNeedsNoDepth() {
        XCTAssertEqual(use(), .none)
        XCTAssertEqual(use(outlines: RendererObjectOutlineSettings(occlusionMode: .depthTested)), .none)
        XCTAssertEqual(
            use(outlines: RendererObjectOutlineSettings(
                isEnabled: false, targetIDs: target, occlusionMode: .depthTested)),
            .none
        )
    }

    func testChromeDrawnOnTopOnlyNeedsTheAttachment() {
        XCTAssertEqual(
            use(outlines: RendererObjectOutlineSettings(targetIDs: target, occlusionMode: .visibleThroughScene)),
            .attachmentOnly
        )
        XCTAssertEqual(use(overlaysHaveWork: true), .attachmentOnly)
        XCTAssertEqual(
            use(overlays: overlays(lines: .alwaysVisible, billboards: .alwaysVisible), overlaysHaveWork: true),
            .attachmentOnly
        )
    }

    func testChromeTheSceneHidesNeedsItsDepth() {
        XCTAssertEqual(
            use(outlines: RendererObjectOutlineSettings(targetIDs: target, occlusionMode: .depthTested)),
            .depthTested
        )
        XCTAssertEqual(
            use(overlays: overlays(lines: .depthTested, billboards: .alwaysVisible), overlaysHaveWork: true),
            .depthTested
        )
        XCTAssertEqual(
            use(overlays: overlays(lines: .alwaysVisible, billboards: .depthTested), overlaysHaveWork: true),
            .depthTested
        )
    }

    /// Switched-off overlays draw nothing, so their depth-tested lines ask for nothing.
    func testDisabledOverlaysDoNotAskForDepth() {
        var settings = overlays(lines: .depthTested, billboards: .depthTested)
        settings.isEnabled = false
        XCTAssertEqual(use(overlays: settings, overlaysHaveWork: true), .attachmentOnly)
    }

    func testHighlightsAreHiddenByTheScene() {
        XCTAssertEqual(use(highlights: RendererObjectHighlightSettings(targetIDs: target)), .depthTested)
        XCTAssertEqual(use(highlights: RendererObjectHighlightSettings()), .none)
    }

    private func use(
        highlights: RendererObjectHighlightSettings? = nil,
        outlines: RendererObjectOutlineSettings? = nil,
        overlays: RendererViewportOverlaySettings? = nil,
        overlaysHaveWork: Bool = false
    ) -> EditorChromeDepthUse {
        EditorChromeDepthUse(highlights: highlights, outlines: outlines, overlays: overlays, overlaysHaveWork: overlaysHaveWork)
    }

    private func overlays(
        lines: RendererOverlayDepthMode,
        billboards: RendererOverlayDepthMode
    ) -> RendererViewportOverlaySettings {
        RendererViewportOverlaySettings(
            lines3D: [RendererOverlayLine3D(
                start: Vector3(0, 0, 0), end: Vector3(1, 0, 0), color: Vector3(1, 1, 1), depthMode: lines)],
            billboardBatches: [RendererOverlayBillboardBatch(
                instances: [RendererOverlayBillboard(id: 1, worldPosition: Vector3(0, 0, 0), color: Vector3(1, 1, 1))],
                depthMode: billboards)]
        )
    }
}
