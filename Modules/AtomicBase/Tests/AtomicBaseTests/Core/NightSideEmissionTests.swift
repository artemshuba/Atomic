import XCTest
@testable import AtomicBase

/// Light-gated (night-side) emission. Verifies the public gating API maps to the
/// expected lit-side suppression and that it packs into the material uniform (`emissionTextureOptions.z`)
/// without disturbing the texture/lightmap flags. Default `.always` keeps existing scenes unchanged.
final class NightSideEmissionTests: XCTestCase {
    func testGatingSuppressionMapping() {
        XCTAssertEqual(EmissionLightGating.always.daylightSuppression, 0)
        XCTAssertEqual(EmissionLightGating.nightSide.daylightSuppression, 1)
        XCTAssertEqual(EmissionLightGating.daylightSuppression(0.4).daylightSuppression, 0.4, accuracy: 1e-6)
        XCTAssertEqual(EmissionLightGating.daylightSuppression(-2).daylightSuppression, 0, "clamps below 0")
        XCTAssertEqual(EmissionLightGating.daylightSuppression(3).daylightSuppression, 1, "clamps above 1")
    }

    func testSurfaceDefaultIsAlways() {
        XCTAssertEqual(SurfaceProperties().emissionLightGating, .always)
    }

    func testUniformPacksSuppressionIntoEmissionTextureOptionsZ() {
        XCTAssertEqual(MaterialUniforms.surface(emissionStrength: 2).emissionTextureOptions.z, 0,
                       "default = unconditional")
        XCTAssertEqual(MaterialUniforms.surface(emissionDaylightSuppression: 1).emissionTextureOptions.z, 1)
        XCTAssertEqual(MaterialUniforms.surface(emissionDaylightSuppression: 0.6).emissionTextureOptions.z,
                       0.6, accuracy: 1e-6)
        XCTAssertEqual(MaterialUniforms.surface(emissionDaylightSuppression: 5).emissionTextureOptions.z, 1,
                       "clamped to 1")
    }

    func testGatingDoesNotDisturbTextureOrLightmapFlags() {
        let uniforms = MaterialUniforms.surface(
            hasEmissionTexture: true,
            hasLightmap: true,
            emissionDaylightSuppression: 0.5)
        XCTAssertEqual(uniforms.emissionTextureOptions.x, 1, "emission texture flag preserved")
        XCTAssertEqual(uniforms.emissionTextureOptions.y, 1, "lightmap flag preserved")
        XCTAssertEqual(uniforms.emissionTextureOptions.z, 0.5, accuracy: 1e-6)
    }
}
