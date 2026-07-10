import CoreGraphics
import XCTest
@testable import AtomicBase

/// World-space SSAO radius: `.world` mode projects a metre radius to pixels
/// per fragment, so wall/floor junction contact darkening exists at any output resolution, while the
/// default `.pixels` mode stays byte-for-byte the historical output. End-to-end offscreen renders of
/// an interior corner (floor + wall) drive the assertions.
final class WorldSpaceAmbientOcclusionTests: XCTestCase {
    private static let imageOptions = RenderImageOptions(supersampleFactor: 1, includesPostProcessing: true)

    /// Builds a wall/floor corner scene: floor top face at y = 0, wall front face at z = 0, so the
    /// junction is the world line (x, 0, 0). Flat gray under full white ambient light, no direct
    /// lights, so any junction darkening comes from the AO post pass alone.
    @MainActor
    private func makeCornerScene() -> Scene {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear),
            ambientLight: .color(Vector3(1, 1, 1))))
        let gray = BasicMaterial(color: Vector3(0.7, 0.7, 0.7))
        scene.addMesh(
            name: "Floor", mesh: Primitives.cube(size: 4), material: gray,
            position: Vector3(0, -2, 0))
        scene.addMesh(
            name: "Wall", mesh: Primitives.cube(size: 4), material: gray,
            position: Vector3(0, 2, -2))
        scene.addCamera(position: Vector3(0, 1.2, 2.5), lookAt: Vector3(0, 0.3, 0), fov: 60)
        return scene
    }

    /// Projects a world point through the camera (matched to the image aspect) and returns its
    /// pixel coordinate, mirroring the renderer's viewport mapping.
    @MainActor
    private func pixel(
        of worldPoint: Vector3, camera cameraNode: Node, width: Int, height: Int
    ) throws -> (x: Int, y: Int) {
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        camera.setAspect(width: Float(width), height: Float(height))
        let viewProjection = camera.projectionMatrix * camera.viewMatrix
        let clip = viewProjection * Vector4(worldPoint.x, worldPoint.y, worldPoint.z, 1)
        XCTAssertGreaterThan(clip.w, 0, "test point must be in front of the camera")
        let ndcX = clip.x / clip.w
        let ndcY = clip.y / clip.w
        return (
            x: Int(((ndcX * 0.5 + 0.5) * Float(width)).rounded()),
            y: Int(((1 - (ndcY * 0.5 + 0.5)) * Float(height)).rounded())
        )
    }

    /// Average 3×3 luminance sum around a pixel; the world AO estimator dithers per pixel, so
    /// single-pixel sampling would be noisy.
    private func averageLuma(_ image: RenderedImage, _ x: Int, _ y: Int) -> Float {
        var total = 0
        for dy in -1...1 {
            for dx in -1...1 {
                let sx = min(max(x + dx, 0), image.width - 1)
                let sy = min(max(y + dy, 0), image.height - 1)
                let i = (sy * image.width + sx) * 4
                total += Int(image.rgba8Pixels[i]) + Int(image.rgba8Pixels[i + 1]) + Int(image.rgba8Pixels[i + 2])
            }
        }
        return Float(total) / 9
    }

    @MainActor
    private func renderCorner(
        renderer: MetalRenderer, scene: Scene, dimension: Int
    ) async throws -> RenderedImage {
        let __pt81 = await renderer.renderImage(
            scene: scene,
            camera: try XCTUnwrap(scene.activeCamera),
            size: CGSize(width: dimension, height: dimension),
            options: Self.imageOptions)
        return try XCTUnwrap(__pt81)
    }

    @MainActor
    func testWorldRadiusModeDarkensWallFloorJunction() async throws {
        let renderer = try MetalRenderer()
        let scene = makeCornerScene()
        let dimension = 128

        renderer.ambientOcclusion = RendererAmbientOcclusionSettings(isEnabled: false)
        let baseline = try await renderCorner(renderer: renderer, scene: scene, dimension: dimension)

        renderer.ambientOcclusion = RendererAmbientOcclusionSettings(
            isEnabled: true, intensity: 1, radiusMode: .world, worldRadius: 0.5)
        let occluded = try await renderCorner(renderer: renderer, scene: scene, dimension: dimension)

        let cameraNode = try XCTUnwrap(scene.activeCamera)
        // On the floor 0.15 m in front of the wall — inside the 0.5 m occlusion reach.
        let junction = try pixel(
            of: Vector3(0, 0, 0.15), camera: cameraNode, width: dimension, height: dimension)
        // Open floor 1.6 m from the wall — outside the reach; must stay (nearly) untouched.
        let openFloor = try pixel(
            of: Vector3(0, 0, 1.6), camera: cameraNode, width: dimension, height: dimension)

        let junctionBase = averageLuma(baseline, junction.x, junction.y)
        let junctionAO = averageLuma(occluded, junction.x, junction.y)
        XCTAssertGreaterThan(junctionBase, 60, "corner scene must not start black")
        // ≥7%: presence guard. The horizon kernel's ~9% here matches the converged reference
        // (ScreenSpaceEstimatorCorrectnessTests corner test); the old ≥10% bar was calibrated to
        // the removed paired-sample heuristic, whose saturating contact term exaggerated junctions.
        XCTAssertLessThan(
            junctionAO, junctionBase * 0.93,
            "world-radius AO must darken the wall/floor junction")

        let openBase = averageLuma(baseline, openFloor.x, openFloor.y)
        let openAO = averageLuma(occluded, openFloor.x, openFloor.y)
        XCTAssertGreaterThan(
            openAO, openBase * 0.92,
            "open floor outside the world radius must keep its brightness (occlusion is local)")
    }

    @MainActor
    func testWorldRadiusReachIsResolutionIndependent() async throws {
        let renderer = try MetalRenderer()
        let scene = makeCornerScene()

        var ratios: [Float] = []
        for dimension in [96, 192] {
            renderer.ambientOcclusion = RendererAmbientOcclusionSettings(isEnabled: false)
            let baseline = try await renderCorner(renderer: renderer, scene: scene, dimension: dimension)
            renderer.ambientOcclusion = RendererAmbientOcclusionSettings(
                isEnabled: true, intensity: 1, radiusMode: .world, worldRadius: 0.5)
            let occluded = try await renderCorner(renderer: renderer, scene: scene, dimension: dimension)

            let junction = try pixel(
                of: Vector3(0, 0, 0.15), camera: try XCTUnwrap(scene.activeCamera),
                width: dimension, height: dimension)
            let base = averageLuma(baseline, junction.x, junction.y)
            XCTAssertGreaterThan(base, 60)
            ratios.append(averageLuma(occluded, junction.x, junction.y) / base)
        }

        // Presence at the miniature size: at 96 px the projected radius sits near the texel-fade
        // floor (the fade that kills far-distance false occlusion), so the junction softens to
        // ~7% — production viewports are an order of magnitude larger.
        XCTAssertLessThan(
            ratios[0], 0.95, "junction darkening must be present at the smaller resolution")
        XCTAssertEqual(
            ratios[0], ratios[1], accuracy: 0.15,
            "metre-based occlusion reach must give a comparable junction darkening ratio when the output resolution doubles")
    }

    @MainActor
    func testPixelRadiusModeIgnoresWorldRadiusField() async throws {
        let renderer = try MetalRenderer()
        let scene = makeCornerScene()
        let dimension = 96

        renderer.ambientOcclusion = RendererAmbientOcclusionSettings(isEnabled: false)
        let baseline = try await renderCorner(renderer: renderer, scene: scene, dimension: dimension)

        renderer.ambientOcclusion = RendererAmbientOcclusionSettings(
            isEnabled: true, intensity: 1, radius: 6)
        let historical = try await renderCorner(renderer: renderer, scene: scene, dimension: dimension)

        renderer.ambientOcclusion = RendererAmbientOcclusionSettings(
            isEnabled: true, intensity: 1, radius: 6, radiusMode: .pixels, worldRadius: 3)
        let withWorldField = try await renderCorner(renderer: renderer, scene: scene, dimension: dimension)

        XCTAssertEqual(
            historical.rgba8Pixels, withWorldField.rgba8Pixels,
            ".pixels mode must render byte-for-byte the same regardless of worldRadius")
        // Regression guard for the offscreen depth store: pixel-mode AO must actually darken
        // stills (it silently no-oped when the still forward pass discarded its depth).
        XCTAssertNotEqual(
            historical.rgba8Pixels, baseline.rgba8Pixels,
            "pixel-mode AO must be applied to post-enabled stills")
    }
}
