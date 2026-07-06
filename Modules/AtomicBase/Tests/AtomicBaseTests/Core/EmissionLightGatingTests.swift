import XCTest
@testable import AtomicBase

/// Light-gated emission: the public gating API maps to the expected key-light
/// suppression and packs into the material uniform (`emissionTextureOptions.z`) without disturbing the
/// texture/lightmap flags. Default `.always` keeps existing scenes unchanged.
final class EmissionLightGatingTests: XCTestCase {
    func testGatingSuppressionMapping() {
        XCTAssertEqual(EmissionLightGating.always.keyLightSuppression, 0)
        XCTAssertEqual(EmissionLightGating.keyLightShadowed.keyLightSuppression, 1)
        XCTAssertEqual(EmissionLightGating.keyLightSuppression(0.4).keyLightSuppression, 0.4, accuracy: 1e-6)
        XCTAssertEqual(EmissionLightGating.keyLightSuppression(-2).keyLightSuppression, 0, "clamps below 0")
        XCTAssertEqual(EmissionLightGating.keyLightSuppression(3).keyLightSuppression, 1, "clamps above 1")
    }

    func testSurfaceDefaultIsAlways() {
        XCTAssertEqual(SurfaceProperties().emissionLightGating, .always)
    }

    func testUniformPacksSuppressionIntoEmissionTextureOptionsZ() {
        XCTAssertEqual(MaterialUniforms.surface(emissionStrength: 2).emissionTextureOptions.z, 0,
                       "default = unconditional")
        XCTAssertEqual(MaterialUniforms.surface(emissionKeyLightSuppression: 1).emissionTextureOptions.z, 1)
        XCTAssertEqual(MaterialUniforms.surface(emissionKeyLightSuppression: 0.6).emissionTextureOptions.z,
                       0.6, accuracy: 1e-6)
        XCTAssertEqual(MaterialUniforms.surface(emissionKeyLightSuppression: 5).emissionTextureOptions.z, 1,
                       "clamped to 1")
    }

    func testGatingDoesNotDisturbTextureOrLightmapFlags() {
        let uniforms = MaterialUniforms.surface(
            hasEmissionTexture: true,
            lightmapLayerCount: 1,
            emissionKeyLightSuppression: 0.5)
        XCTAssertEqual(uniforms.emissionTextureOptions.x, 1, "emission texture flag preserved")
        XCTAssertEqual(uniforms.emissionTextureOptions.y, 1, "single baked-lighting layer preserved")
        XCTAssertEqual(uniforms.emissionTextureOptions.z, 0.5, accuracy: 1e-6)
    }
}
