import XCTest
@testable import AtomicBase

/// `SceneRenderSettings` sanitizes *every* nested settings group, not just the post stack.
///
/// The groups are plain `var`s, so a host that mutates one in place — the Inspector writes through
/// the render-settings schema — can leave a value the group's own `init` would have rejected.
/// `shadow`, `fog`, and `volumetric` used to pass through raw, so such a value stayed live in
/// memory and only snapped on the next `.ascene` load: the scene rendered one way, reloaded another.
final class SceneRenderSettingsSanitizationTests: XCTestCase {
    func testShadowMapSizesAreQuantizedWhenMutatedInPlace() {
        var settings = SceneRenderSettings()
        settings.shadow.mapSize = 3152
        settings.shadow.spotShadowMapSize = 1600

        let sanitized = settings.sanitized()

        XCTAssertEqual(sanitized.shadow.mapSize, 2048)
        XCTAssertEqual(sanitized.shadow.spotShadowMapSize, 1024)
    }

    func testFogAndVolumetricAreClampedWhenMutatedInPlace() {
        var settings = SceneRenderSettings()
        settings.fog.density = -1
        settings.fog.maxOpacity = 4
        settings.volumetric.sampleCount = 512
        settings.volumetric.anisotropy = 3
        settings.volumetric.resolutionScale = 0

        let sanitized = settings.sanitized()

        XCTAssertEqual(sanitized.fog.density, 0)
        XCTAssertEqual(sanitized.fog.maxOpacity, 1)
        XCTAssertEqual(sanitized.volumetric.sampleCount, 32)
        XCTAssertEqual(sanitized.volumetric.anisotropy, 0.95)
        XCTAssertEqual(sanitized.volumetric.resolutionScale, 0.25)
    }

    /// Sanitization must be a fixed point: `Scene.renderSettings` re-sanitizes on every assignment,
    /// so a non-idempotent rule would keep rewriting authored values.
    func testSanitizationIsIdempotent() {
        var settings = SceneRenderSettings()
        settings.shadow.mapSize = 3152
        settings.exposure = 99
        settings.volumetric.maxDistance = -5

        let once = settings.sanitized()
        XCTAssertEqual(once.sanitized(), once)
    }

    @MainActor
    func testSceneNormalizesRenderSettingsOnAssignment() {
        let scene = Scene()
        var settings = scene.renderSettings
        settings.shadow.mapSize = 3152
        scene.renderSettings = settings

        XCTAssertEqual(scene.renderSettings.shadow.mapSize, 2048)
    }
}
