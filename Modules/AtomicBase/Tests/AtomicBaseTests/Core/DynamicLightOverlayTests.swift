import XCTest
@testable import AtomicBase

/// Additive dynamic-light overlay + per-light distance falloff: the public API maps to the expected
/// GPU packing (`MaterialUniforms.clearcoat.zw`, `GPULight.volumetricData.z`) without disturbing the
/// neighboring channels, and every default preserves existing behavior (overlay off, smooth falloff).
@MainActor
final class DynamicLightOverlayTests: XCTestCase {
    func testOverlayDefaultsAndClamping() {
        XCTAssertEqual(DynamicLightOverlay.disabled.isEnabled, false)
        XCTAssertEqual(DynamicLightOverlay().isEnabled, true, "explicit construction means opt-in")
        XCTAssertEqual(DynamicLightOverlay().normalInfluence, 1)
        XCTAssertEqual(DynamicLightOverlay(normalInfluence: -2).normalInfluence, 0, "clamps below 0")
        XCTAssertEqual(DynamicLightOverlay(normalInfluence: 3).normalInfluence, 1, "clamps above 1")

        var overlay = DynamicLightOverlay()
        overlay.normalInfluence = -1
        XCTAssertEqual(overlay.normalInfluence, 0, "clamps on assignment")
    }

    func testSurfaceDefaultIsDisabled() {
        XCTAssertEqual(SurfaceProperties().dynamicLightOverlay, .disabled)
    }

    func testUniformPacksOverlayIntoClearcoatZW() {
        let defaults = MaterialUniforms.surface()
        XCTAssertEqual(defaults.clearcoat.z, 0, "default = overlay off")
        XCTAssertEqual(defaults.clearcoat.w, 0,
                       "disabled overlay keeps the uniform byte-identical to the pre-feature encoding")

        let enabled = MaterialUniforms.surface(
            dynamicLightOverlay: DynamicLightOverlay(normalInfluence: 0.25),
            clearcoat: 0.5,
            clearcoatRoughness: 0.3)
        XCTAssertEqual(enabled.clearcoat.x, 0.5, "clearcoat amount preserved")
        XCTAssertEqual(enabled.clearcoat.y, 0.3, accuracy: 1e-6, "clearcoat roughness preserved")
        XCTAssertEqual(enabled.clearcoat.z, 1)
        XCTAssertEqual(enabled.clearcoat.w, 0.25, accuracy: 1e-6)
    }

    func testFalloffShaderValueMapping() {
        XCTAssertEqual(LightDistanceFalloff.smooth.shaderValue, 0)
        XCTAssertEqual(LightDistanceFalloff.linear.shaderValue, 1)
        XCTAssertEqual(LightDistanceFalloff.inverseSquare.shaderValue, 2)
        XCTAssertEqual(LightComponent().distanceFalloff, .smooth, "default preserves existing look")
        XCTAssertEqual(
            RenderLight(type: .point, position: .zero, direction: Vector3(0, -1, 0),
                        color: Vector3(1, 1, 1), intensity: 1, range: 10).distanceFalloff,
            .smooth)
    }

    func testPathTracerLightPackingCarriesFalloff() {
        let lights = [
            RenderLight(type: .point, position: .zero, direction: Vector3(0, -1, 0),
                        color: Vector3(1, 1, 1), intensity: 1, range: 10, distanceFalloff: .linear),
            RenderLight(type: .spot, position: .zero, direction: Vector3(0, -1, 0),
                        color: Vector3(1, 1, 1), intensity: 1, range: 10)
        ]
        let packed = MetalPathTracerPass.packLights(lights)
        XCTAssertEqual(packed[0].volumetricData.z, 1, "linear falloff reaches the GPU light")
        XCTAssertEqual(packed[1].volumetricData.z, 0, "smooth default stays 0")
    }
}
