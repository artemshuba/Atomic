import CoreGraphics
import XCTest
@testable import AtomicBase

/// A light-source visual (disc at the light's angular size + HDR glare) for the
/// primary directional light. Depth-tested in HDR scene color before bloom/tone mapping.
@MainActor
final class LightVisualTests: XCTestCase {
    // MARK: - Settings

    /// Settings sanitize out-of-range values so host UI/sliders cannot push invalid parameters into the
    /// disc/glare shader.
    func testSettingsClampToValidRanges() {
        let settings = RendererLightVisualSettings(
            angularDiameter: 10,
            discColor: Vector3(-1, 2, 3),
            glareIntensity: 1000,
            glareFalloff: 100)
        XCTAssertEqual(settings.angularDiameter, Float.pi, accuracy: 1e-5)
        XCTAssertEqual(settings.discColor.x, 0)
        XCTAssertEqual(settings.discColor.y, 2)
        XCTAssertEqual(settings.glareIntensity, 64)
        XCTAssertEqual(settings.glareFalloff, 16)

        XCTAssertEqual(RendererLightVisualSettings(angularDiameter: -5).angularDiameter, 0.00001, accuracy: 1e-6)
        XCTAssertEqual(RendererLightVisualSettings(glareFalloff: 0).glareFalloff, 0.25)
        XCTAssertTrue(RendererLightVisualSettings().sanitized() == RendererLightVisualSettings())
    }

    /// The visual is off by default — enabling it is an explicit opt-in (it adds a pass).
    func testDisabledByDefault() {
        XCTAssertFalse(RendererLightVisualSettings().isEnabled)
    }

    /// Direct member mutation of the renderer's setting is re-sanitized.
    func testRendererReSanitizesMemberMutation() throws {
        let renderer = try MetalRenderer()
        renderer.lightVisual.glareIntensity = 10_000
        renderer.lightVisual.angularDiameter = -1
        XCTAssertEqual(renderer.lightVisual.glareIntensity, 64)
        XCTAssertEqual(renderer.lightVisual.angularDiameter, 0.00001, accuracy: 1e-6)
    }

    // MARK: - Helpers

    /// A scene with a black background and a primary directional light aimed so it faces the camera
    /// (disc centered on screen). The camera sits at the origin looking down -Z.
    private func makeScene(fovDegrees: Float) -> (Scene, Node) {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear),
            ambientLight: .none))
        let camera = scene.addCamera(position: .zero, lookAt: Vector3(0, 0, -1), fov: fovDegrees)
        // Directional light whose travel direction is +Z, so the direction *toward* the light is -Z,
        // matching the camera's forward — the disc lands at screen center.
        let light = scene.addLight(name: "Key", type: .directional, color: Vector3(1, 1, 1), intensity: 1)
        light.lookAt(target: light.worldPosition + Vector3(0, 0, 1))
        return (scene, camera)
    }

    /// Renders a still with the given light-visual settings, no post-processing (so the raw disc lands
    /// in scene color without tone mapping reshaping its edge).
    private func render(
        scene: Scene,
        camera: Node,
        dimension: Int,
        settings: RendererLightVisualSettings
    ) async throws -> RenderedImage {
        let renderer = try MetalRenderer()
        renderer.lightVisual = settings
        let __pt23 = await renderer.renderImage(
            scene: scene,
            camera: camera,
            size: CGSize(width: dimension, height: dimension),
            options: RenderImageOptions(supersampleFactor: 1, includesPostProcessing: false))
        return try XCTUnwrap(__pt23)
    }

    /// Counts pixels whose green channel is at least `threshold` — the lit disc body (discColor white).
    private func litPixelCount(_ image: RenderedImage, threshold: UInt8 = 200) -> Int {
        var count = 0
        var index = 0
        while index < image.rgba8Pixels.count {
            if image.rgba8Pixels[index + 1] >= threshold { count += 1 }
            index += 4
        }
        return count
    }

    /// Analytic on-screen disc radius, in pixels, for a square image: the disc subtends `angularRadius`
    /// and the vertical half-extent maps `tan(angularRadius) / tan(fovY/2)` into `dimension/2` pixels.
    private func analyticRadiusPixels(angularDiameter: Float, fovDegrees: Float, dimension: Int) -> Float {
        let angularRadius = angularDiameter * 0.5
        let halfFovY = (fovDegrees * .pi / 180) * 0.5
        return Float(dimension) * 0.5 * tanf(angularRadius) / tanf(halfFovY)
    }

    // MARK: - Acceptance

    /// A 0.53deg disc reads at the analytically-expected on-screen radius, at two different FOVs. The
    /// disc scales with FOV like a real angular size (narrower FOV -> larger on-screen disc).
    func testDiscRadiusMatchesAnalyticAtTwoFOVs() async throws {
        let dimension = 256
        let angularDiameter: Float = 0.00925 // ~0.53 degrees
        // Only the disc contributes (no glare), so lit pixels are the disc area alone.
        let settings = RendererLightVisualSettings(
            isEnabled: true, angularDiameter: angularDiameter,
            discColor: Vector3(1, 1, 1), glareIntensity: 0, glareFalloff: 3)

        for fov: Float in [30, 60] {
            let (scene, camera) = makeScene(fovDegrees: fov)
            let image = try await render(scene: scene, camera: camera, dimension: dimension, settings: settings)
            let measuredRadius = sqrtf(Float(litPixelCount(image)) / .pi)
            let expected = analyticRadiusPixels(
                angularDiameter: angularDiameter, fovDegrees: fov, dimension: dimension)
            XCTAssertGreaterThan(measuredRadius, 1, "disc must be visible at fov=\(fov)")
            // ~1px edge AA + area-from-count discretization -> a small absolute tolerance.
            XCTAssertEqual(measuredRadius, expected, accuracy: max(1.5, expected * 0.12),
                           "disc radius must match analytic expectation at fov=\(fov) " +
                           "(measured \(measuredRadius), expected \(expected))")
        }
    }

    /// Occlusion: a sphere between the camera and the light direction carves a clean partial eclipse —
    /// disc pixels behind the sphere are gone, disc pixels beside it remain.
    func testSpherePartiallyEclipsesDisc() async throws {
        let dimension = 256
        // A larger disc so the geometry can eclipse part of it while leaving a visible crescent.
        let angularDiameter: Float = 0.2
        let settings = RendererLightVisualSettings(
            isEnabled: true, angularDiameter: angularDiameter,
            discColor: Vector3(1, 1, 1), glareIntensity: 0, glareFalloff: 3)

        let (scene, camera) = makeScene(fovDegrees: 60)
        let full = try await render(scene: scene, camera: camera, dimension: dimension, settings: settings)
        let fullLit = litPixelCount(full)
        XCTAssertGreaterThan(fullLit, 50, "unobstructed disc must be clearly visible")

        // Place an opaque sphere offset to one side, between the camera and the light, covering part of
        // the disc. A dark unlit material so it does not add lit pixels of its own.
        let occluder = BasicMaterial(color: Vector3(0, 0, 0))
        scene.addMesh(
            name: "Occluder", mesh: Primitives.sphere(radius: 0.25),
            material: occluder, position: Vector3(0.1, 0, -2))

        let eclipsed = try await render(scene: scene, camera: camera, dimension: dimension, settings: settings)
        let eclipsedLit = litPixelCount(eclipsed)

        // A partial eclipse: fewer disc pixels than unobstructed, but not all of them gone.
        XCTAssertLessThan(eclipsedLit, fullLit, "the sphere must occlude part of the disc")
        XCTAssertGreaterThan(eclipsedLit, 0, "the sphere offset to one side must leave a visible crescent")
    }

    /// Disabled (the default) is byte-identical to a scene rendered with no light visual: the pass must
    /// add nothing when off.
    func testDisabledIsByteIdentical() async throws {
        let dimension = 128
        let (scene, camera) = makeScene(fovDegrees: 60)

        let baseline = try await render(
            scene: scene, camera: camera, dimension: dimension,
            settings: RendererLightVisualSettings()) // default: disabled
        let explicitDisabled = try await render(
            scene: scene, camera: camera, dimension: dimension,
            settings: RendererLightVisualSettings(
                isEnabled: false, angularDiameter: 0.2,
                discColor: Vector3(4, 4, 4), glareIntensity: 8, glareFalloff: 3))

        XCTAssertEqual(baseline.rgba8Pixels, explicitDisabled.rgba8Pixels,
                       "disabled light visual must be byte-identical to no visual, even with non-default params")
    }

    /// The glare halo extends the lit region beyond the bare disc and carries HDR energy for bloom.
    func testGlareAddsHaloAroundDisc() async throws {
        let dimension = 256
        let angularDiameter: Float = 0.05
        let (scene, camera) = makeScene(fovDegrees: 60)

        let discOnly = try await render(
            scene: scene, camera: camera, dimension: dimension,
            settings: RendererLightVisualSettings(
                isEnabled: true, angularDiameter: angularDiameter,
                discColor: Vector3(1, 1, 1), glareIntensity: 0, glareFalloff: 3))
        let withGlare = try await render(
            scene: scene, camera: camera, dimension: dimension,
            settings: RendererLightVisualSettings(
                isEnabled: true, angularDiameter: angularDiameter,
                discColor: Vector3(1, 1, 1), glareIntensity: 8, glareFalloff: 2))

        // Any non-black pixel counts as touched by the visual.
        func touched(_ image: RenderedImage) -> Int {
            var count = 0
            var index = 0
            while index < image.rgba8Pixels.count {
                let r = image.rgba8Pixels[index]
                let g = image.rgba8Pixels[index + 1]
                let b = image.rgba8Pixels[index + 2]
                if Int(r) + Int(g) + Int(b) > 0 { count += 1 }
                index += 4
            }
            return count
        }

        XCTAssertGreaterThan(touched(withGlare), touched(discOnly),
                             "the glare halo must spread the lit region beyond the bare disc")
    }
}
