import XCTest
@testable import AtomicBase

final class RenderFeatureDecisionEvaluatorTests: XCTestCase {
    /// All features on and satisfied.
    private func allOn() -> RenderFeatureGateInputs {
        RenderFeatureGateInputs(
            taaRequested: true, sceneColorActive: true, velocityReady: true, taaResolveReady: true,
            shadedView: true, taaActive: true, hdrOrderingActive: true,
            ssgiEnabled: true, ssgiReady: true, ssgiActive: true, ssrEnabled: true
        )
    }

    private func reason(_ decisions: [RenderFeatureDecision], _ feature: String) -> RenderFeatureDecision.Reason? {
        decisions.first { $0.feature == feature }?.reason
    }

    func testAllEnabled() {
        let d = RenderFeatureDecisionEvaluator.evaluate(allOn())
        XCTAssertEqual(d.count, 4)
        XCTAssertTrue(d.allSatisfy { $0.enabled })
        XCTAssertTrue(d.allSatisfy { $0.reason == .enabled })
    }

    func testTAADisabledBySettings() {
        var i = allOn()
        i.taaRequested = false; i.taaActive = false
        i.hdrOrderingActive = false; i.ssgiActive = false
        let d = RenderFeatureDecisionEvaluator.evaluate(i)
        XCTAssertEqual(reason(d, "temporalAntiAliasing"), .disabledBySettings)
        XCTAssertEqual(reason(d, "hdrSceneColorOrdering"), .missingInput) // depends on TAA
    }

    func testTAAIncompatibleViewMode() {
        var i = allOn()
        i.shadedView = false; i.taaActive = false
        XCTAssertEqual(reason(RenderFeatureDecisionEvaluator.evaluate(i), "temporalAntiAliasing"), .incompatibleMode)
    }

    func testTAAUnsupportedWhenPassesNotReady() {
        var i = allOn()
        i.velocityReady = false; i.taaActive = false
        XCTAssertEqual(reason(RenderFeatureDecisionEvaluator.evaluate(i), "temporalAntiAliasing"), .unsupportedCapability)
    }

    func testHDROrderingFallbackWhenTAAActiveButPipelineFailed() {
        var i = allOn()
        i.hdrOrderingActive = false; i.ssgiActive = false
        XCTAssertEqual(reason(RenderFeatureDecisionEvaluator.evaluate(i), "hdrSceneColorOrdering"), .fallbackSelected)
    }

    func testSSGIMissingInputWhenChainIncomplete() {
        var i = allOn()
        i.hdrOrderingActive = false; i.ssgiActive = false
        // ssgiEnabled stays true, but the HDR chain is incomplete → missingInput (not disabledBySettings).
        XCTAssertEqual(reason(RenderFeatureDecisionEvaluator.evaluate(i), "screenSpaceGlobalIllumination"), .missingInput)
    }

    func testSSGIDisabledBySettings() {
        var i = allOn()
        i.ssgiEnabled = false; i.ssgiActive = false
        XCTAssertEqual(reason(RenderFeatureDecisionEvaluator.evaluate(i), "screenSpaceGlobalIllumination"), .disabledBySettings)
    }

    func testSSRDisabledBySettings() {
        var i = allOn()
        i.ssrEnabled = false
        let d = RenderFeatureDecisionEvaluator.evaluate(i)
        XCTAssertEqual(reason(d, "screenSpaceReflections"), .disabledBySettings)
        XCTAssertFalse(d.first { $0.feature == "screenSpaceReflections" }?.enabled ?? true)
    }
}
