import XCTest
@testable import AtomicBase

/// Planetary atmospheric scattering: the additive, default-off data
/// model and its plumbing. No rendering yet — these assert defaults, clamping, and snapshot carriage.
@MainActor
final class RendererAtmosphereTests: XCTestCase {
    func testDefaultsAreDisabledSoExistingScenesAreUnchanged() {
        let settings = RendererAtmosphereSettings()
        XCTAssertFalse(settings.isEnabled)
        XCTAssertEqual(settings, settings.sanitized())
        XCTAssertFalse(RenderConfiguration().atmosphere.isEnabled,
                       "atmosphere must default off")
    }

    func testProfileInitClampsInvalidValues() {
        let profile = AtmosphereProfile(
            bottomRadius: -10,
            topRadius: -50,
            rayleighScattering: Vector3(-1, -2, -3),
            rayleighScaleHeight: 0,
            mieScattering: -5,
            mieScaleHeight: -1,
            mieAnisotropy: 5,
            ozoneAbsorption: Vector3(-1, 0, -2),
            groundAlbedo: Vector3(2, -1, 0.5),
            intensity: -3)

        XCTAssertGreaterThan(profile.bottomRadius, 0)
        XCTAssertGreaterThan(profile.topRadius, profile.bottomRadius)
        XCTAssertEqual(profile.rayleighScattering, Vector3(0, 0, 0))
        XCTAssertGreaterThan(profile.rayleighScaleHeight, 0)
        XCTAssertEqual(profile.mieScattering, 0)
        XCTAssertGreaterThan(profile.mieScaleHeight, 0)
        XCTAssertEqual(profile.mieAnisotropy, 0.999, accuracy: 1e-6)
        XCTAssertEqual(profile.ozoneAbsorption, Vector3(0, 0, 0))
        XCTAssertEqual(profile.groundAlbedo, Vector3(1, 0, 0.5))
        XCTAssertEqual(profile.intensity, 0)
    }

    func testSanitizedReClampsMutatedFields() {
        var settings = RendererAtmosphereSettings(isEnabled: true)
        settings.profile.topRadius = settings.profile.bottomRadius - 100 // invalid: top < bottom
        settings.profile.intensity = -1

        let clean = settings.sanitized()
        XCTAssertTrue(clean.isEnabled)
        XCTAssertGreaterThan(clean.profile.topRadius, clean.profile.bottomRadius)
        XCTAssertEqual(clean.profile.intensity, 0)
    }

    func testRendererSanitizesOnAssignment() throws {
        let renderer = try MetalRenderer()
        renderer.atmosphere = RendererAtmosphereSettings(
            isEnabled: true,
            profile: AtmosphereProfile(bottomRadius: 100, topRadius: 50)) // top < bottom
        XCTAssertTrue(renderer.atmosphere.isEnabled)
        XCTAssertGreaterThan(renderer.atmosphere.profile.topRadius,
                             renderer.atmosphere.profile.bottomRadius,
                             "didSet must sanitize the assigned profile")
    }

    func testFrameSettingsSnapshotCarriesAtmosphere() {
        let snapshot = RenderFrameSettingsSnapshot(
            atmosphere: RendererAtmosphereSettings(isEnabled: true))
        XCTAssertTrue(snapshot.atmosphere.isEnabled,
                      "the per-frame settings snapshot must carry atmosphere to the off-main worker")
    }

    func testOzoneFramePackingIncludesShellThickness() {
        let profile = AtmosphereProfile(
            bottomRadius: 10, topRadius: 13,
            ozoneAbsorption: Vector3(0.1, 0.2, 0.3))
        let settings = RendererAtmosphereSettings(isEnabled: true, profile: profile)
        XCTAssertEqual(settings.gpuOzone, SIMD4<Float>(0.1, 0.2, 0.3, 3))
    }
}
