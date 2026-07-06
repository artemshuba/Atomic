import XCTest
import CoreGraphics
@testable import AtomicBase

/// Light-gated emission, end-to-end through the forward shader. A sphere is lit by
/// a side directional light so the incidence boundary crosses the visible disc; bright emission is added
/// on a dark albedo so emission dominates. Comparing total rendered brightness validates the shader gating
/// without depending on the exact light direction:
///   - `.always`            emission shows on the whole disc;
///   - `.keyLightShadowed`  emission is suppressed where the key light hits but kept where it is shadowed.
@MainActor
final class EmissionLightGatingRenderTests: XCTestCase {
    private func renderTotalBrightness(
        gating: EmissionLightGating,
        emissionStrength: Float,
        renderer: MetalRenderer
    ) async throws -> Int {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0)),
            ambientLight: .none))
        let camera = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero, fov: 50)
        // Side light: forward (-Z) rotated +90° about Y → travels toward -X, lighting the +X hemisphere,
        // so the disc the camera sees has a lit (+X) half and a shadowed (-X) half.
        scene.addLight(type: .directional, intensity: 1, rotation: Vector3(0, .pi / 2, 0))

        let material = BasicMaterial(
            color: Vector3(0.04, 0.04, 0.04),
            emissionColor: Vector3(1, 1, 1),
            emissionStrength: emissionStrength)
        material.surface.emissionLightGating = gating
        scene.addMesh(name: "Planet", mesh: Primitives.sphere(radius: 1), material: material)

        let __pt2 = await renderer.renderImage(
            scene: scene,
            camera: camera,
            size: CGSize(width: 64, height: 64),
            supersampleFactor: 1)
        let image = try XCTUnwrap(__pt2)

        var total = 0
        for i in stride(from: 0, to: image.rgba8Pixels.count, by: 4) {
            total += Int(image.rgba8Pixels[i]) + Int(image.rgba8Pixels[i + 1]) + Int(image.rgba8Pixels[i + 2])
        }
        return total
    }

    func testKeyLightShadowedGatingSuppressesLitEmissionButKeepsShadowedSide() async throws {
        let renderer = try MetalRenderer()
        let baseline = try await renderTotalBrightness(gating: .always, emissionStrength: 0, renderer: renderer)
        let always = try await renderTotalBrightness(gating: .always, emissionStrength: 3, renderer: renderer)
        let shadowed = try await renderTotalBrightness(gating: .keyLightShadowed, emissionStrength: 3, renderer: renderer)

        XCTAssertGreaterThan(always, baseline, "emission must brighten the disc")
        XCTAssertGreaterThan(always, shadowed, "gating suppresses emission where the key light hits")
        XCTAssertGreaterThan(shadowed, baseline, "gating keeps emission where the surface is shadowed")
    }
}
