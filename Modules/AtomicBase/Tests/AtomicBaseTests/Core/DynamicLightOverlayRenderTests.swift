import XCTest
import CoreGraphics
@testable import AtomicBase

/// Additive dynamic-light overlay, end-to-end through the forward shader: an **unlit** sphere (the
/// baked-lightmap stand-in — the same shader path composes `albedo × lightmap` first) plus a point
/// light. Without the overlay the unlit path ignores scene lights entirely; with it, local punctual
/// lights brighten the surface additively while the at-rest look (no light in range) stays
/// byte-identical. Also covers the per-light distance falloff (`.linear` vs `.smooth`) and the
/// overlay's `normalInfluence` orientation gate, both through the full raster path.
@MainActor
final class DynamicLightOverlayRenderTests: XCTestCase {
    private struct RenderResult {
        var pixels: [UInt8]
        var total: Int
    }

    private func render(
        overlay: DynamicLightOverlay?,
        lightPosition: Vector3?,
        lightRange: Float = 4,
        falloff: LightDistanceFalloff = .smooth,
        renderer: MetalRenderer
    ) async throws -> RenderResult {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0)),
            ambientLight: .none))
        let camera = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero, fov: 50)
        if let lightPosition {
            scene.addLight(type: .point, intensity: 3, range: lightRange,
                           distanceFalloff: falloff, position: lightPosition)
        }

        let material = BasicMaterial(color: Vector3(0.5, 0.5, 0.5), lightingEnabled: false)
        if let overlay {
            material.surface.dynamicLightOverlay = overlay
        }
        scene.addMesh(name: "Baked", mesh: Primitives.sphere(radius: 1), material: material)

        let rendered = await renderer.renderImage(
            scene: scene,
            camera: camera,
            size: CGSize(width: 64, height: 64),
            supersampleFactor: 1)
        let image = try XCTUnwrap(rendered)

        var total = 0
        for i in stride(from: 0, to: image.rgba8Pixels.count, by: 4) {
            total += Int(image.rgba8Pixels[i]) + Int(image.rgba8Pixels[i + 1]) + Int(image.rgba8Pixels[i + 2])
        }
        return RenderResult(pixels: image.rgba8Pixels, total: total)
    }

    func testOverlayDisabledIgnoresLightAndEnabledPreservesRestLook() async throws {
        let renderer = try MetalRenderer()
        // Light close in front of the sphere (near surface distance ≈ 1.2, well inside range 4).
        let lightPosition = Vector3(0, 0, 2.2)

        let baseline = try await render(overlay: nil, lightPosition: nil, renderer: renderer)
        let offWithLight = try await render(overlay: nil, lightPosition: lightPosition, renderer: renderer)
        XCTAssertEqual(offWithLight.pixels, baseline.pixels,
                       "without the overlay the unlit path must ignore scene lights (previous behavior)")

        let onWithoutLight = try await render(
            overlay: DynamicLightOverlay(), lightPosition: nil, renderer: renderer)
        XCTAssertEqual(onWithoutLight.pixels, baseline.pixels,
                       "enabling the overlay with no light in the scene must not change the at-rest look")

        let outOfRange = try await render(
            overlay: DynamicLightOverlay(), lightPosition: Vector3(0, 0, 40), renderer: renderer)
        XCTAssertEqual(outOfRange.pixels, baseline.pixels,
                       "a light beyond its range contributes exactly zero overlay")

        let onWithLight = try await render(
            overlay: DynamicLightOverlay(), lightPosition: lightPosition, renderer: renderer)
        XCTAssertGreaterThan(onWithLight.total, baseline.total + 20_000,
                             "the overlay adds the point light onto the unlit base by a visible margin")
    }

    func testLinearFalloffOutshinesSmoothAtMidRange() async throws {
        let renderer = try MetalRenderer()
        // Near-surface distance ≈ 1.0 with range 2.5 → d/r ≈ 0.4: linear window 0.6 vs smooth 0.36.
        let lightPosition = Vector3(0, 0, 2.0)

        let smooth = try await render(
            overlay: DynamicLightOverlay(), lightPosition: lightPosition, lightRange: 2.5,
            falloff: .smooth, renderer: renderer)
        let linear = try await render(
            overlay: DynamicLightOverlay(), lightPosition: lightPosition, lightRange: 2.5,
            falloff: .linear, renderer: renderer)
        XCTAssertGreaterThan(linear.total, smooth.total + 10_000,
                             "linear falloff keeps visibly more energy at mid-range than the smooth window")
    }

    func testNormalInfluenceGatesBackLight() async throws {
        let renderer = try MetalRenderer()
        // Light *behind* the sphere: every camera-visible fragment faces away from it.
        let lightPosition = Vector3(0, 0, -2.2)

        let baseline = try await render(overlay: nil, lightPosition: nil, renderer: renderer)
        let lambert = try await render(
            overlay: DynamicLightOverlay(normalInfluence: 1), lightPosition: lightPosition,
            renderer: renderer)
        let uniform = try await render(
            overlay: DynamicLightOverlay(normalInfluence: 0), lightPosition: lightPosition,
            renderer: renderer)

        XCTAssertGreaterThan(uniform.total, baseline.total + 20_000,
                             "orientation-independent overlay reaches surfaces facing away (classic bleed)")
        XCTAssertGreaterThan(uniform.total, lambert.total + 10_000,
                             "Lambert gating suppresses the back light that the uniform mode passes")
    }
}
