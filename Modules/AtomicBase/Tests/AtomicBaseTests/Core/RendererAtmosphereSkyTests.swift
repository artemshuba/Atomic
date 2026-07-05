import Metal
import XCTest
@testable import AtomicBase

/// The sky shader consuming the transmittance LUT for single
/// scattering. Renders a planet from space against a black procedural sky and asserts that enabling
/// the atmosphere adds blue-dominant (Rayleigh) radiance — the limb glow — over the unchanged background.
@MainActor
final class RendererAtmosphereSkyTests: XCTestCase {
    /// A black procedural sky lit by a sun behind the camera, so the only colour in the difference of
    /// the two renders comes from the atmosphere itself.
    private func spaceScene() -> (scene: Scene, camera: Node) {
        let sky = ProceduralSky(
            zenithColor: Vector3(0, 0, 0),
            horizonColor: Vector3(0, 0, 0),
            groundColor: Vector3(0, 0, 0),
            colorEncoding: .linear,
            sunDirection: Vector3(0, 0, 1),
            sunColor: Vector3(1, 1, 1),
            sunIntensity: 20,
            sunGlowExponent: 600)
        let scene = Scene(environment: SceneEnvironment(background: .proceduralSky(sky)))
        let camera = scene.addCamera(position: Vector3(0, 0, 4), lookAt: Vector3(0, 0, 0), fov: 50)
        return (scene, camera)
    }

    /// Strong, blue-biased, unit-scale shell so the scattering is unambiguous at 8-bit output.
    private func testProfile() -> AtmosphereProfile {
        AtmosphereProfile(
            bottomRadius: 1.0,
            topRadius: 1.6,
            rayleighScattering: Vector3(0.3, 0.7, 1.6),
            rayleighScaleHeight: 0.2,
            mieScattering: 0.2,
            mieAbsorption: 0.05,
            mieScaleHeight: 0.08,
            mieAnisotropy: 0.76,
            intensity: 1)
    }

    func testEnablingAtmosphereAddsBlueLimbGlow() async throws {
        let renderer = try MetalRenderer()
        let setup = spaceScene()
        let size = CGSize(width: 64, height: 64)

        renderer.atmosphere = RendererAtmosphereSettings(isEnabled: false, profile: testProfile())
        let __pt66 = await renderer.renderImage(scene: setup.scene, camera: setup.camera,
                                                     size: size, supersampleFactor: 1)
        let off = try XCTUnwrap(__pt66)
        renderer.atmosphere = RendererAtmosphereSettings(isEnabled: true, profile: testProfile())
        let __pt67 = await renderer.renderImage(scene: setup.scene, camera: setup.camera,
                                                    size: size, supersampleFactor: 1)
        let on = try XCTUnwrap(__pt67)

        XCTAssertEqual(off.width, on.width)
        XCTAssertNotEqual(off.rgba8Pixels, on.rgba8Pixels, "enabling the atmosphere must change the image")

        var sumRedOff = 0, sumBlueOff = 0, sumRedOn = 0, sumBlueOn = 0
        var maxDelta = -1, maxDeltaR = 0, maxDeltaG = 0, maxDeltaB = 0
        let count = on.width * on.height
        for i in 0..<count {
            let j = i * 4
            let rOff = Int(off.rgba8Pixels[j]), gOff = Int(off.rgba8Pixels[j + 1]), bOff = Int(off.rgba8Pixels[j + 2])
            let rOn = Int(on.rgba8Pixels[j]), gOn = Int(on.rgba8Pixels[j + 1]), bOn = Int(on.rgba8Pixels[j + 2])
            sumRedOff += rOff; sumBlueOff += bOff; sumRedOn += rOn; sumBlueOn += bOn
            let delta = (rOn - rOff) + (gOn - gOff) + (bOn - bOff)
            if delta > maxDelta {
                maxDelta = delta
                maxDeltaR = rOn - rOff; maxDeltaG = gOn - gOff; maxDeltaB = bOn - bOff
            }
        }

        // The atmosphere only adds radiance, and Rayleigh scatters blue most.
        XCTAssertGreaterThan(sumBlueOn, sumBlueOff, "the atmosphere must add blue in-scattered light")
        XCTAssertGreaterThan(sumBlueOn - sumBlueOff, sumRedOn - sumRedOff,
                             "the added light must be more blue than red (Rayleigh)")
        XCTAssertGreaterThan(maxDelta, 0, "the brightest atmosphere pixel must be brighter than without it")
        XCTAssertGreaterThanOrEqual(maxDeltaB, maxDeltaR,
                                    "the strongest atmosphere contribution is blue-dominant vs red")
        XCTAssertGreaterThanOrEqual(maxDeltaB, maxDeltaG,
                                    "the strongest atmosphere contribution is blue-dominant vs green")
    }

    func testDisabledAtmosphereLeavesSkyUnchanged() async throws {
        // With atmosphere off, the LUT path is skipped and the sky is byte-identical to a renderer
        // that never had atmosphere configured.
        let setup = spaceScene()
        let size = CGSize(width: 32, height: 32)

        let plain = try MetalRenderer()
        let __pt68 = await plain.renderImage(scene: setup.scene, camera: setup.camera,
                                                         size: size, supersampleFactor: 1)
        let plainImage = try XCTUnwrap(__pt68)
        let configured = try MetalRenderer()
        configured.atmosphere = RendererAtmosphereSettings(isEnabled: false, profile: testProfile())
        let __pt69 = await configured.renderImage(scene: setup.scene, camera: setup.camera,
                                                                  size: size, supersampleFactor: 1)
        let configuredImage = try XCTUnwrap(__pt69)
        XCTAssertEqual(plainImage.rgba8Pixels, configuredImage.rgba8Pixels,
                       "a disabled atmosphere must not change the rendered sky")
    }
}
