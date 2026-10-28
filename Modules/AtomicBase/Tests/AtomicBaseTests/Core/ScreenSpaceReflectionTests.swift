import Metal
import XCTest
@testable import AtomicBase

@MainActor
final class ScreenSpaceReflectionTests: XCTestCase {
    /// Settings sanitize out-of-range values so host UI/sliders cannot push invalid SSR parameters.
    func testSettingsClampToValidRanges() {
        let settings = RendererScreenSpaceReflectionSettings(
            intensity: 1.5,
            maxRayDistance: -10,
            thickness: 0,
            maxRoughness: 2,
            edgeFade: 1,
            stepCount: 1000)
        XCTAssertEqual(settings.intensity, 1)
        XCTAssertGreaterThan(settings.maxRayDistance, 0)
        XCTAssertGreaterThan(settings.thickness, 0)
        XCTAssertEqual(settings.maxRoughness, 1)
        XCTAssertEqual(settings.edgeFade, 0.5)
        XCTAssertEqual(settings.stepCount, 256)

        XCTAssertEqual(RendererScreenSpaceReflectionSettings(stepCount: 2).stepCount, 8)
        XCTAssertTrue(RendererScreenSpaceReflectionSettings().sanitized() == RendererScreenSpaceReflectionSettings())
    }

    /// Cone-blur strength clamps to `0...4`; the temporal-stabilization flag round-trips. Defaults:
    /// blur strength 1 (rough surfaces blur instead of fading), stabilization on (engages only
    /// while TAA is active, so TAA-off frames are unaffected by the default).
    func testConeBlurAndTemporalSettingsSanitize() {
        XCTAssertEqual(RendererScreenSpaceReflectionSettings(coneBlurStrength: 9).coneBlurStrength, 4)
        XCTAssertEqual(RendererScreenSpaceReflectionSettings(coneBlurStrength: -1).coneBlurStrength, 0)
        let defaults = RendererScreenSpaceReflectionSettings()
        XCTAssertEqual(defaults.coneBlurStrength, 1)
        XCTAssertTrue(defaults.isTemporalStabilizationEnabled)
        XCTAssertFalse(
            RendererScreenSpaceReflectionSettings(isTemporalStabilizationEnabled: false)
                .sanitized().isTemporalStabilizationEnabled)
    }

    /// SSR is off by default — enabling it is an explicit opt-in (it adds passes).
    func testDisabledByDefault() {
        XCTAssertFalse(RendererScreenSpaceReflectionSettings().isEnabled)
    }

    /// An SSR settings change defers a history reset to the next frame top (the race-free scheme the
    /// SSGI toggle uses), so parameter edits never blend two looks across the temporal history.
    func testSettingsChangeDefersHistoryInvalidation() throws {
        let renderer = try MetalRenderer()
        XCTAssertFalse(renderer.ssrHistoryInvalidationIsPendingForTesting)
        renderer.screenSpaceReflection.coneBlurStrength = 2
        XCTAssertTrue(renderer.ssrHistoryInvalidationIsPendingForTesting)
    }

    /// Direct member mutation of the renderer's SSR settings is re-sanitized, so out-of-range values
    /// never reach the ray-march shader loop.
    func testRendererReSanitizesMemberMutation() throws {
        let renderer = try MetalRenderer()
        renderer.screenSpaceReflection.stepCount = 1_000_000
        renderer.screenSpaceReflection.intensity = 5
        renderer.screenSpaceReflection.maxRoughness = -3
        XCTAssertEqual(renderer.screenSpaceReflection.stepCount, 256)
        XCTAssertEqual(renderer.screenSpaceReflection.intensity, 1)
        XCTAssertEqual(renderer.screenSpaceReflection.maxRoughness, 0)
    }

    /// The G-buffer prepass targets allocate at the requested size, in the documented format, and are
    /// reused until the size changes.
    func testGBufferTargetsAllocateInFormatAndReuse() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let pass = MetalScreenSpaceReflectionPass(device: device)

        let first = try XCTUnwrap(pass.gBufferTargets(width: 64, height: 48))
        XCTAssertEqual(first.color.width, 64)
        XCTAssertEqual(first.color.height, 48)
        XCTAssertEqual(first.color.pixelFormat, MetalScreenSpaceReflectionPass.gBufferPixelFormat)
        XCTAssertEqual(first.depth.pixelFormat, MetalScreenSpaceReflectionPass.gBufferDepthFormat)

        let reused = try XCTUnwrap(pass.gBufferTargets(width: 64, height: 48))
        XCTAssertTrue(reused.color === first.color, "same size should reuse the target")

        let resized = try XCTUnwrap(pass.gBufferTargets(width: 128, height: 96))
        XCTAssertFalse(resized.color === first.color, "a size change should reallocate")

        XCTAssertNil(pass.gBufferTargets(width: 0, height: 0))
    }

    // MARK: - End-to-end rendering

    private func totalRed(_ image: RenderedImage) -> Int {
        var sum = 0
        var index = 0
        while index < image.rgba8Pixels.count {
            sum += Int(image.rgba8Pixels[index])
            index += 4
        }
        return sum
    }

    private func renderReflectiveFloor(ssrEnabled: Bool) async throws -> RenderedImage {
        let renderer = try MetalRenderer()
        renderer.screenSpaceReflection = RendererScreenSpaceReflectionSettings(
            isEnabled: ssrEnabled,
            intensity: 1,
            maxRayDistance: 60,
            thickness: 2,
            maxRoughness: 0.9,
            edgeFade: 0.05,
            stepCount: 128)

        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear)))
        let cameraNode = scene.addCamera(position: Vector3(0, 3, 9), lookAt: Vector3(0, 0.5, -2), fov: 60)

        // A mirror-smooth metal floor: black without reflections (metals have no diffuse and there is
        // no light/IBL), so any red it shows comes from SSR.
        scene.addMesh(
            name: "Floor",
            mesh: Primitives.plane(width: 60, depth: 60),
            material: BasicMaterial(color: Vector3(0.5, 0.5, 0.5), roughness: 0, metallic: 1))

        // A bright red emissive object floating above the floor, to be reflected.
        let red = scene.addMesh(
            name: "Red",
            mesh: Primitives.cube(size: 1.6),
            material: BasicMaterial(color: Vector3(1, 0, 0), isEmissive: true, lightingEnabled: false))
        red.position = Vector3(0, 2, -2)

        let __pt70 = await renderer.renderImage(
            scene: scene, camera: cameraNode,
            size: CGSize(width: 96, height: 96), supersampleFactor: 1)
        return try XCTUnwrap(__pt70)
    }

    /// Enabling SSR makes the metal floor reflect the red object, adding red the disabled render lacks.
    /// (The red object itself renders identically in both, so the difference isolates the reflection.)
    func testReflectiveFloorReflectsObjectWhenEnabled() async throws {
        let withoutSSR = try await renderReflectiveFloor(ssrEnabled: false)
        let withSSR = try await renderReflectiveFloor(ssrEnabled: true)
        XCTAssertGreaterThan(
            totalRed(withSSR), totalRed(withoutSSR) + 500,
            "SSR should add the red reflection of the object in the floor")
    }
}
