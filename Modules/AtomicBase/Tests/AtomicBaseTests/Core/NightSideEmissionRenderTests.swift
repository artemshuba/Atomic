import XCTest
import CoreGraphics
@testable import AtomicBase

/// Night-side emission, end-to-end through the forward shader. A sphere is lit by a
/// side directional light so the terminator crosses the visible disc; bright emission is added on a dark
/// albedo so emission dominates. Comparing total rendered brightness validates the shader gating without
/// depending on the exact light direction:
///   - `.always`   emission shows on the whole disc;
///   - `.nightSide` emission is suppressed on the lit half but kept on the unlit half.
@MainActor
final class NightSideEmissionRenderTests: XCTestCase {
    private func renderTotalBrightness(
        gating: EmissionLightGating,
        emissionStrength: Float,
        renderer: MetalRenderer
    ) throws -> Int {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0)),
            ambientLight: .none))
        let camera = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero, fov: 50)
        // Side light: forward (-Z) rotated +90° about Y → travels toward -X, lighting the +X hemisphere,
        // so the disc the camera sees has a lit (+X) half and an unlit (-X) half.
        scene.addLight(type: .directional, intensity: 1, rotation: Vector3(0, .pi / 2, 0))

        let material = BasicMaterial(
            color: Vector3(0.04, 0.04, 0.04),
            emissionColor: Vector3(1, 1, 1),
            emissionStrength: emissionStrength)
        material.surface.emissionLightGating = gating
        scene.addMesh(name: "Planet", mesh: Primitives.sphere(radius: 1), material: material)

        let image = try XCTUnwrap(renderer.renderImage(
            scene: scene,
            camera: camera,
            size: CGSize(width: 64, height: 64),
            supersampleFactor: 1))

        var total = 0
        for i in stride(from: 0, to: image.rgba8Pixels.count, by: 4) {
            total += Int(image.rgba8Pixels[i]) + Int(image.rgba8Pixels[i + 1]) + Int(image.rgba8Pixels[i + 2])
        }
        return total
    }

    func testNightSideGatingSuppressesLitEmissionButKeepsDarkSide() throws {
        let renderer = try MetalRenderer()
        let baseline = try renderTotalBrightness(gating: .always, emissionStrength: 0, renderer: renderer)
        let always = try renderTotalBrightness(gating: .always, emissionStrength: 3, renderer: renderer)
        let night = try renderTotalBrightness(gating: .nightSide, emissionStrength: 3, renderer: renderer)

        XCTAssertGreaterThan(always, baseline, "emission must brighten the disc")
        XCTAssertGreaterThan(always, night, "night-side gating suppresses emission on the lit hemisphere")
        XCTAssertGreaterThan(night, baseline, "night-side gating keeps emission on the unlit hemisphere")
    }
}
