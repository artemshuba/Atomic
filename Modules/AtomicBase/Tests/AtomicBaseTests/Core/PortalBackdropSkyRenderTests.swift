import XCTest
import CoreGraphics
import Metal
@testable import AtomicBase

/// End-to-end portal-backdrop sky behavior through the real renderers.
/// Raster: the GPU projection stays in lockstep with the CPU reference
/// (`PortalBackdropProjection.projectedUV`) via the UV debug view, and the manual animation clock
/// is deterministic (equal phases → byte-identical frames; advancing the phase moves the layers).
/// Path tracer: portal openings show the projected, textured backdrop instead of the flat fallback
/// colour.
@MainActor
final class PortalBackdropSkyRenderTests: XCTestCase {
    /// Camera forward chosen so both projections land far from a fract wrap boundary at the image
    /// center (a wrap would make the pixel comparison unstable under the half-pixel offset).
    private static let lookAt = Vector3(0.3, 0.4, -1)

    private func makeScene(material: PortalBackdropMaterial) -> (Scene, Node) {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear),
            ambientLight: .none))
        let camera = scene.addCamera(position: .zero, lookAt: Self.lookAt, fov: 50)
        // A large quad well behind the look-at direction so every center pixel hits the portal.
        scene.addMesh(
            name: "Portal",
            mesh: Primitives.quad(size: 60),
            material: material,
            position: Vector3(0, 0, -6))
        return (scene, camera)
    }

    private func centerPixel(_ image: RenderedImage, size: Int) -> SIMD3<Float> {
        let x = size / 2
        let y = size / 2
        let index = (y * size + x) * 4
        return SIMD3<Float>(
            Float(image.rgba8Pixels[index]) / 255,
            Float(image.rgba8Pixels[index + 1]) / 255,
            Float(image.rgba8Pixels[index + 2]) / 255)
    }

    // MARK: - GPU/CPU projection lockstep (UV debug view)

    private func renderCenterUV(
        projection: PortalBackdropProjection,
        renderer: MetalRenderer
    ) async throws -> SIMD3<Float> {
        let material = PortalBackdropMaterial(
            layers: [PortalBackdropLayer()],
            projection: projection)
        let (scene, camera) = makeScene(material: material)
        renderer.debugViewMode = .uv
        defer { renderer.debugViewMode = .shaded }
        let rendered = await renderer.renderImage(
            scene: scene, camera: camera, size: CGSize(width: 64, height: 64), supersampleFactor: 1)
        let image = try XCTUnwrap(rendered)
        // The debug view writes linear UV values into the sRGB output — decode the readback so the
        // comparison happens in the value space the shader wrote.
        let encoded = centerPixel(image, size: 64)
        return SIMD3<Float>(
            ColorEncoding.sRGB.decodeToLinear(encoded.x),
            ColorEncoding.sRGB.decodeToLinear(encoded.y),
            ColorEncoding.sRGB.decodeToLinear(encoded.z))
    }

    func testBackdropProjectionMatchesCPUReferenceAtImageCenter() async throws {
        let renderer = try MetalRenderer()
        // The center pixel's ray is the camera forward direction (up to a half-pixel offset — the
        // 0.06 tolerance covers it plus 8-bit quantization).
        let forward = Self.lookAt.normalized()

        let equirect = PortalBackdropProjection.cameraDirection
        let equirectExpected = equirect.projectedUV(direction: forward)
        let equirectRendered = try await renderCenterUV(projection: equirect, renderer: renderer)
        XCTAssertEqual(equirectRendered.x, equirectExpected.x.truncatingRemainder(dividingBy: 1), accuracy: 0.06)
        XCTAssertEqual(equirectRendered.y, equirectExpected.y.truncatingRemainder(dividingBy: 1), accuracy: 0.06)

        let flattened = PortalBackdropProjection.flattenedDirection(
            upAxis: .y, upScale: 3, uvScale: 2.953125)
        let expected = flattened.projectedUV(direction: forward)
        let expectedFract = SIMD2<Float>(
            expected.x - expected.x.rounded(.down),
            expected.y - expected.y.rounded(.down))
        let rendered = try await renderCenterUV(projection: flattened, renderer: renderer)
        XCTAssertEqual(rendered.x, expectedFract.x, accuracy: 0.06,
                       "GPU flattened projection must match the CPU reference formula")
        XCTAssertEqual(rendered.y, expectedFract.y, accuracy: 0.06)
    }

    // MARK: - Manual animation clock

    /// Layer texture: left half green, right half red, split along U at 0.5 (64×2 so the halves
    /// stay far from bilinear boundary blending at the sampled UV).
    private func makeHalfSplitTexture() -> TextureReference {
        let width = 64
        let height = 2
        var bytes = [UInt8]()
        bytes.reserveCapacity(width * height * 4)
        for _ in 0..<height {
            for x in 0..<width {
                if x < width / 2 {
                    bytes.append(contentsOf: [0, 255, 0, 255])
                } else {
                    bytes.append(contentsOf: [255, 0, 0, 255])
                }
            }
        }
        let asset = TextureAsset(width: width, height: height, pixelFormat: .rgba8Unorm, bytes: bytes)
        return TextureReference(source: .generated(asset), colorEncoding: .linear)
    }

    private func makeManualClockMaterial(phase: Float) -> PortalBackdropMaterial {
        PortalBackdropMaterial(
            layers: [PortalBackdropLayer(
                texture: makeHalfSplitTexture(),
                scrollVelocity: Vector2(0.25, 0))],
            projection: .flattenedDirection(upAxis: .y, upScale: 3, uvScale: 2.953125),
            fallbackColor: Vector3(0, 0, 1),
            colorEncoding: .linear,
            timeSource: .manual,
            animationPhase: phase)
    }

    private func renderManualClockImage(phase: Float, renderer: MetalRenderer) async throws -> RenderedImage {
        let (scene, camera) = makeScene(material: makeManualClockMaterial(phase: phase))
        let rendered = await renderer.renderImage(
            scene: scene, camera: camera, size: CGSize(width: 64, height: 64), supersampleFactor: 1)
        return try XCTUnwrap(rendered)
    }

    func testManualClockIsDeterministicAndAdvancesLayers() async throws {
        let renderer = try MetalRenderer()

        // Paused clock: equal phases render byte-identical frames.
        let pausedA = try await renderManualClockImage(phase: 0.75, renderer: renderer)
        let pausedB = try await renderManualClockImage(phase: 0.75, renderer: renderer)
        XCTAssertEqual(pausedA.rgba8Pixels, pausedB.rgba8Pixels,
                       "a paused manual clock must render byte-identical consecutive frames")

        // Advancing the phase by 2 s at scroll 0.25 shifts the layer UV by exactly 0.5: the
        // half-split texture swaps its colour at the image center. Predict both colours from the
        // CPU reference so the assertion tracks the projection, not hardcoded pixels.
        let forward = Self.lookAt.normalized()
        let baseU = PortalBackdropProjection.flattenedDirection(
            upAxis: .y, upScale: 3, uvScale: 2.953125).projectedUV(direction: forward).x
        func expectedIsRed(atPhase phase: Float) -> Bool {
            let u = baseU + 0.25 * phase
            return (u - u.rounded(.down)) >= 0.5
        }
        XCTAssertNotEqual(expectedIsRed(atPhase: 0.75), expectedIsRed(atPhase: 2.75),
                          "test setup: the 0.5-UV shift must swap halves at the center")

        let advanced = try await renderManualClockImage(phase: 2.75, renderer: renderer)
        let before = centerPixel(pausedA, size: 64)
        let after = centerPixel(advanced, size: 64)
        let beforeIsRed = before.x > before.y
        let afterIsRed = after.x > after.y
        XCTAssertEqual(beforeIsRed, expectedIsRed(atPhase: 0.75))
        XCTAssertEqual(afterIsRed, expectedIsRed(atPhase: 2.75))
        XCTAssertNotEqual(beforeIsRed, afterIsRed,
                          "advancing the manual clock must move the scrolled layer")
    }

    // MARK: - Path tracer presentation

    func testPathTracerShowsTexturedBackdropInsteadOfFallback() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let library = try makeAtomicBaseLibrary(device: device)
        let renderer = await RenderActor.shared.run {
            MetalPathTracerStillImageRenderer(device: device, queue: queue)
        }

        // Solid red opaque layer over a blue fallback: any portal pixel must read red, and would
        // read blue if the path tracer still fell back to the flat colour.
        let redAsset = TextureAsset(
            width: 2, height: 2, pixelFormat: .rgba8Unorm,
            bytes: Array(repeating: [255, 0, 0, 255] as [UInt8], count: 4).flatMap { $0 })
        let material = PortalBackdropMaterial(
            layers: [PortalBackdropLayer(
                texture: TextureReference(source: .generated(redAsset), colorEncoding: .linear))],
            projection: .flattenedDirection(upAxis: .y, upScale: 3, uvScale: 2.953125),
            fallbackColor: Vector3(0, 0, 1),
            colorEncoding: .linear)
        let (scene, camera) = makeScene(material: material)
        let cameraComponent = try XCTUnwrap(camera.getComponent(CameraComponent.self))
        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: cameraComponent)

        let rendered = await renderer.renderImage(
            snapshot: snapshot,
            backend: .compute,
            targetWidth: 32,
            targetHeight: 32,
            supersampleFactor: 1,
            exposure: 0,
            toneMappingMode: .none,
            qualitySettings: RendererPathTracerSettings(),
            library: library,
            resourceCache: MetalResourceCache(device: device)
        )
        let image = try XCTUnwrap(rendered)
        let center = centerPixel(image, size: 32)
        XCTAssertGreaterThan(center.x, 0.25, "portal pixels must show the layer texture")
        XCTAssertGreaterThan(center.x, center.z * 2,
                             "red layer must win over the blue fallback (no flat-colour hole)")
    }

    private func makeAtomicBaseLibrary(device: MTLDevice) throws -> MTLLibrary {
        let testBundle = Bundle(for: PortalBackdropSkyRenderTests.self)
        for bundle in [testBundle, Bundle.main] {
            if let url = bundle.url(forResource: "Atomic_AtomicBase", withExtension: "bundle"),
               let resourceBundle = Bundle(url: url),
               let library = try? device.makeDefaultLibrary(bundle: resourceBundle) {
                return library
            }
            if let library = try? device.makeDefaultLibrary(bundle: bundle) {
                return library
            }
        }
        throw XCTSkip("AtomicBase Metal library unavailable")
    }
}
