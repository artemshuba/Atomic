import Metal
import XCTest
@testable import AtomicBase

/// Aerial perspective on scene geometry. A surface seen through the
/// atmosphere is attenuated (extinction) and gains in-scattered light, so enabling the atmosphere must
/// change lit geometry that the view ray crosses the shell to reach — while a disabled atmosphere is a
/// byte-for-byte no-op.
@MainActor
final class RendererAtmosphereAerialPerspectiveTests: XCTestCase {
    /// Planet centre below the surface object so the cube sits inside the shell, above the ground, and
    /// the space camera's view ray crosses the atmosphere to reach it.
    private func profile() -> AtmosphereProfile {
        AtmosphereProfile(
            planetCenter: Vector3(0, -3, 0),
            bottomRadius: 2.5,
            topRadius: 4.0,
            rayleighScattering: Vector3(0.3, 0.7, 1.6),
            rayleighScaleHeight: 0.6,
            mieScattering: 0.1,
            mieAbsorption: 0.02,
            mieScaleHeight: 0.3,
            mieAnisotropy: 0.7,
            intensity: 1)
    }

    private func litScene() -> (scene: Scene, camera: Node) {
        let sky = ProceduralSky(
            zenithColor: Vector3(0, 0, 0), horizonColor: Vector3(0, 0, 0), groundColor: Vector3(0, 0, 0),
            colorEncoding: .linear, sunDirection: Vector3(0, 1, 0.4),
            sunColor: Vector3(1, 1, 1), sunIntensity: 6)
        let scene = Scene(environment: SceneEnvironment(background: .proceduralSky(sky)))
        scene.addLight(name: "Sun", type: .directional, color: Vector3(1, 1, 1), intensity: 4,
                       rotation: Vector3(-1.2, 0, 0))
        scene.addMesh(name: "Surface", mesh: Primitives.cube(), material: BasicMaterial(), position: .zero)
        let camera = scene.addCamera(position: Vector3(0, 0, 8), lookAt: Vector3(0, 0, 0), fov: 45)
        return (scene, camera)
    }

    func testAerialPerspectiveChangesLitGeometry() async throws {
        let renderer = try MetalRenderer()
        let size = CGSize(width: 64, height: 64)

        let off = litScene()
        renderer.atmosphere = RendererAtmosphereSettings(isEnabled: false, profile: profile())
        let __pt62 = await renderer.renderImage(scene: off.scene, camera: off.camera,
                                                          size: size, supersampleFactor: 1)
        let offImage = try XCTUnwrap(__pt62)
        let on = litScene()
        renderer.atmosphere = RendererAtmosphereSettings(isEnabled: true, profile: profile())
        let __pt63 = await renderer.renderImage(scene: on.scene, camera: on.camera,
                                                        size: size, supersampleFactor: 1)
        let onImage = try XCTUnwrap(__pt63)

        XCTAssertNotEqual(offImage.rgba8Pixels, onImage.rgba8Pixels,
                          "aerial perspective must affect geometry the view ray reaches through the shell")

        // Rayleigh in-scatter is blue-dominant; on a bright lit surface blue-heavy extinction competes,
        // so look for a pixel where the atmosphere clearly *adds* blue (the in-scatter halo / dimmer
        // regions, where extinction does not dominate).
        var foundBlueInscatter = false
        for i in 0..<(onImage.width * onImage.height) {
            let j = i * 4
            let r = Int(onImage.rgba8Pixels[j]) - Int(offImage.rgba8Pixels[j])
            let g = Int(onImage.rgba8Pixels[j + 1]) - Int(offImage.rgba8Pixels[j + 1])
            let b = Int(onImage.rgba8Pixels[j + 2]) - Int(offImage.rgba8Pixels[j + 2])
            if b >= 3 && b >= r && b >= g { foundBlueInscatter = true; break }
        }
        XCTAssertTrue(foundBlueInscatter,
                      "aerial perspective must add blue-dominant Rayleigh in-scatter somewhere")
    }

    func testDisabledAerialPerspectiveIsNoOp() async throws {
        let size = CGSize(width: 48, height: 48)
        let plain = try MetalRenderer()
        let s1 = litScene()
        let __pt64 = await plain.renderImage(scene: s1.scene, camera: s1.camera,
                                                size: size, supersampleFactor: 1)
        let a = try XCTUnwrap(__pt64)
        let configured = try MetalRenderer()
        configured.atmosphere = RendererAtmosphereSettings(isEnabled: false, profile: profile())
        let s2 = litScene()
        let __pt65 = await configured.renderImage(scene: s2.scene, camera: s2.camera,
                                                     size: size, supersampleFactor: 1)
        let b = try XCTUnwrap(__pt65)
        XCTAssertEqual(a.rgba8Pixels, b.rgba8Pixels, "a disabled atmosphere must not change lit geometry")
    }
}
