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

    /// The baked-base model: a runtime light must **add to** the bake, not be multiplied
    /// by it — `albedo × (bake + Σ lights)`. Renders the same lit quad over a dark and a bright baked
    /// layer and asserts the light's *added* contribution is the same in both, which is exactly the
    /// property the old `albedo × bake × (1 + Σ)` composition could not produce (its dark-bake delta
    /// was ~0: the corners a runtime light exists to reach could never be lit).
    private func renderBakedQuad(
        bakeValue: UInt8,
        withLight: Bool,
        renderer: MetalRenderer
    ) async throws -> RenderResult {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0)),
            ambientLight: .none))
        let camera = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero, fov: 50)
        if withLight {
            scene.addLight(type: .point, intensity: 3, range: 6, position: Vector3(0, 0, 2.2))
        }

        let bakeBytes = Array(repeating: [bakeValue, bakeValue, bakeValue, UInt8(255)], count: 4)
            .flatMap { $0 }
        let bake = DynamicTextureAsset(width: 2, height: 2, mipmapped: false, initialBytes: bakeBytes)
        let material = TextureMaterial()
        material.surface.baseColor = Vector3(0.5, 0.5, 0.5)
        material.lightingEnabled = false
        material.lightmapTexture = .dynamic(bake, colorEncoding: .linear)
        material.lightLayerWeights = [1]
        material.surface.dynamicLightOverlay = DynamicLightOverlay(isEnabled: true)
        // Double-sided: the raster path back-face-culls, and the plane's winding after this rotation
        // is orientation-sensitive — the test cares about composition, not culling.
        material.cullMode = .none
        let quad = scene.addMesh(name: "Baked", mesh: Primitives.plane(width: 2.4, depth: 2.4), material: material)
        quad.rotation = Vector3(-Float.pi / 2, 0, 0)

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

    func testRuntimeLightAddsTheSameEnergyOverDarkAndBrightBakes() async throws {
        let renderer = try MetalRenderer()

        let darkRest = try await renderBakedQuad(bakeValue: 5, withLight: false, renderer: renderer)
        let darkLit = try await renderBakedQuad(bakeValue: 5, withLight: true, renderer: renderer)
        let brightRest = try await renderBakedQuad(bakeValue: 128, withLight: false, renderer: renderer)
        let brightLit = try await renderBakedQuad(bakeValue: 128, withLight: true, renderer: renderer)

        let darkDelta = darkLit.total - darkRest.total
        let brightDelta = brightLit.total - brightRest.total

        XCTAssertGreaterThan(
            darkDelta, 20_000,
            "a dark-baked surface must be lightable at all — the light adds under the bake"
        )
        // The added contribution is bake-independent in the additive model. sRGB encoding of the summed
        // result makes the byte-space deltas differ somewhat (the bright variant sits higher on the
        // curve, where equal linear additions encode smaller), so assert the same order of magnitude
        // rather than equality: under the old multiplicative model darkDelta was ~2% of brightDelta.
        XCTAssertGreaterThan(
            Double(darkDelta), Double(brightDelta) * 0.5,
            "the dark-bake delta must be comparable to the bright-bake delta, not scaled away by the bake"
        )
    }

    func testAreaLightContributesToTheOverlay() async throws {
        let renderer = try MetalRenderer()

        func render(withAreaLight: Bool, range: Float = 8) async throws -> RenderResult {
            let scene = Scene(environment: SceneEnvironment(
                background: .color(Vector3(0, 0, 0)),
                ambientLight: .none))
            let camera = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero, fov: 50)
            if withAreaLight {
                // A 1×1 rect half a unit in front of the sphere, facing it (rect forward = -Z toward
                // the surface at the origin).
                // Node forward is -Z at identity rotation, already pointing at the sphere.
                scene.addLight(
                    type: .area, intensity: 4, range: range,
                    areaWidth: 1, areaHeight: 1,
                    position: Vector3(0, 0, 1.6))
            }
            let material = BasicMaterial(color: Vector3(0.5, 0.5, 0.5), lightingEnabled: false)
            material.surface.dynamicLightOverlay = DynamicLightOverlay(isEnabled: true)
            scene.addMesh(name: "Baked", mesh: Primitives.sphere(radius: 1), material: material)
            let rendered = await renderer.renderImage(
                scene: scene, camera: camera, size: CGSize(width: 64, height: 64), supersampleFactor: 1)
            let image = try XCTUnwrap(rendered)
            var total = 0
            for i in stride(from: 0, to: image.rgba8Pixels.count, by: 4) {
                total += Int(image.rgba8Pixels[i]) + Int(image.rgba8Pixels[i + 1]) + Int(image.rgba8Pixels[i + 2])
            }
            return RenderResult(pixels: image.rgba8Pixels, total: total)
        }

        let rest = try await render(withAreaLight: false)
        let lit = try await render(withAreaLight: true)
        XCTAssertGreaterThan(
            lit.total, rest.total + 20_000,
            "a rect area light must illuminate an overlay surface — hosts were collapsing fixtures to points"
        )

        // The range window still applies: a rect far outside its range contributes exactly zero.
        let outOfRange = try await {
            let scene = Scene(environment: SceneEnvironment(
                background: .color(Vector3(0, 0, 0)),
                ambientLight: .none))
            let camera = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero, fov: 50)
            scene.addLight(
                type: .area, intensity: 4, range: 3,
                areaWidth: 1, areaHeight: 1,
                position: Vector3(0, 0, 40))
            let material = BasicMaterial(color: Vector3(0.5, 0.5, 0.5), lightingEnabled: false)
            material.surface.dynamicLightOverlay = DynamicLightOverlay(isEnabled: true)
            scene.addMesh(name: "Baked", mesh: Primitives.sphere(radius: 1), material: material)
            let rendered = await renderer.renderImage(
                scene: scene, camera: camera, size: CGSize(width: 64, height: 64), supersampleFactor: 1)
            let image = try XCTUnwrap(rendered)
            var total = 0
            for i in stride(from: 0, to: image.rgba8Pixels.count, by: 4) {
                total += Int(image.rgba8Pixels[i]) + Int(image.rgba8Pixels[i + 1]) + Int(image.rgba8Pixels[i + 2])
            }
            return RenderResult(pixels: image.rgba8Pixels, total: total)
        }()
        XCTAssertEqual(outOfRange.pixels, rest.pixels,
                       "an out-of-range rect keeps the at-rest look byte-identical")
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
