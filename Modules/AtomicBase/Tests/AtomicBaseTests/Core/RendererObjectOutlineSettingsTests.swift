import XCTest
@testable import AtomicBase

/// API-contract coverage for `RendererObjectOutlineSettings.outlineStyle` and its source-compatible
/// `edgeStyle` bridge. Guards the additive, default-preserving
/// contract: the default is `.featureEdges` (historical behavior) and the legacy `edgeStyle:` path
/// maps onto the style losslessly.
final class RendererObjectOutlineSettingsTests: XCTestCase {
    /// The default style is `.featureEdges` with the default overlay — old hosts that never set a
    /// style keep the historical feature-edge look.
    func testDefaultStyleIsFeatureEdges() {
        let settings = RendererObjectOutlineSettings()
        XCTAssertEqual(settings.outlineStyle, .featureEdges())
        XCTAssertEqual(settings.edgeStyle, .featureEdges())
    }

    /// `.silhouette` resolves to no feature-edge overlay, so the wire pass skips extraction.
    func testSilhouetteStyleResolvesToNoEdgeStyle() {
        let settings = RendererObjectOutlineSettings(outlineStyle: .silhouette)
        XCTAssertNil(settings.edgeStyle)
        XCTAssertEqual(settings.outlineStyle, .silhouette)
    }

    /// The legacy `edgeStyle:` initializer maps a non-`nil` overlay to `.featureEdges(_:)` and `nil`
    /// to `.silhouette`, preserving the exact pre-`outlineStyle` behavior at every call site.
    func testEdgeStyleInitializerMapsToStyle() {
        let custom = RendererObjectEdgeStyle.featureEdges(featureAngleDegrees: 60)
        let withEdges = RendererObjectOutlineSettings(edgeStyle: custom)
        XCTAssertEqual(withEdges.outlineStyle, .featureEdges(custom))
        XCTAssertEqual(withEdges.edgeStyle, custom)

        let silhouette = RendererObjectOutlineSettings(edgeStyle: nil)
        XCTAssertEqual(silhouette.outlineStyle, .silhouette)
        XCTAssertNil(silhouette.edgeStyle)
    }

    /// Assigning `edgeStyle` drives `outlineStyle` (the bridge is bidirectional), so hosts that mutate
    /// the property in place still switch modes correctly.
    func testAssigningEdgeStyleDrivesOutlineStyle() {
        var settings = RendererObjectOutlineSettings(outlineStyle: .featureEdges())
        settings.edgeStyle = nil
        XCTAssertEqual(settings.outlineStyle, .silhouette)

        let custom = RendererObjectEdgeStyle.featureEdges(featureAngleDegrees: 12)
        settings.edgeStyle = custom
        XCTAssertEqual(settings.outlineStyle, .featureEdges(custom))
    }

    /// The two initializers agree: building with `outlineStyle: .featureEdges(x)` equals building with
    /// `edgeStyle: x` (same resulting value), proving the compat overload is a pure relabeling.
    func testInitializersAgree() {
        let overlay = RendererObjectEdgeStyle.featureEdges(featureAngleDegrees: 42)
        let viaStyle = RendererObjectOutlineSettings(
            targetIDs: [], thicknessInPixels: 4, outlineStyle: .featureEdges(overlay))
        let viaEdgeStyle = RendererObjectOutlineSettings(
            targetIDs: [], thicknessInPixels: 4, edgeStyle: overlay)
        XCTAssertEqual(viaStyle, viaEdgeStyle)
    }
}
