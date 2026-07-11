import XCTest
@testable import AtomicBase

/// The generic reduced-resolution opt-in API + its plumbing
/// through the `ShaderMaterial` flag and the render snapshot. No rendering behavior yet — this guards the
/// value-type contract (clamping, identity, snapshot round-trip).
final class ReducedResolutionSettingsTests: XCTestCase {
    func testScaleClampingAndIdentity() {
        XCTAssertEqual(RendererReducedResolutionSettings(scale: 0.5).scale, 0.5, accuracy: 1e-6)
        XCTAssertTrue(RendererReducedResolutionSettings(scale: 0.5).reducesResolution)

        // scale == 1 is the identity path (no reduction).
        let identity = RendererReducedResolutionSettings(scale: 1)
        XCTAssertEqual(identity.scale, 1, accuracy: 1e-6)
        XCTAssertFalse(identity.reducesResolution)

        // Clamped to (0, 1].
        XCTAssertEqual(RendererReducedResolutionSettings(scale: 4).scale, 1, accuracy: 1e-6)
        XCTAssertGreaterThan(RendererReducedResolutionSettings(scale: -1).scale, 0)
    }

    func testDefaults() {
        let settings = RendererReducedResolutionSettings(scale: 0.5)
        XCTAssertEqual(settings.temporal, .off)
        XCTAssertEqual(settings.upsample, .bilinear)
        XCTAssertEqual(settings.effectiveShaderMaterialUpsampleFilter, .bilinear)
    }

    func testShaderMaterialDepthAwareRequestFallsBackToValidBilinearPath() {
        let settings = RendererReducedResolutionSettings(scale: 0.5, upsample: .depthAware)

        XCTAssertEqual(settings.upsample, .depthAware)
        XCTAssertEqual(settings.effectiveShaderMaterialUpsampleFilter, .bilinear)
    }

    func testShaderMaterialDefaultsToFullResolution() {
        XCTAssertNil(ShaderMaterial(shaderID: "x").reducedResolution)
    }

    func testFlagRoundTripsThroughSnapshot() {
        let settings = RendererReducedResolutionSettings(
            scale: 0.5,
            temporal: .reconstruct(sampleFraction: 1.0 / 16, historyReprojection: true),
            upsample: .depthAware)
        let material = ShaderMaterial(shaderID: "ocean", rasterBlendMode: .alphaBlend, reducedResolution: settings)
        let snapshot = RasterShaderMaterialSnapshot(material: material)
        XCTAssertEqual(snapshot.reducedResolution, settings)

        // A material with no opt-in snapshots as nil (full res, unchanged).
        XCTAssertNil(RasterShaderMaterialSnapshot(material: ShaderMaterial(shaderID: "y")).reducedResolution)
    }
}
