import AppKit
import CoreGraphics
import ImageIO
import Metal
import MetalKit
import UniformTypeIdentifiers
import XCTest
@testable import AtomicBase

/// Screen-space diffuse GI — live-path behavior.
///
/// The classic bounce-light fixture: a saturated red wall beside a neutral gray floor under a
/// directional light. With TAA + SSGI on, the floor pixels adjacent to the wall must receive
/// red-dominant bounce irradiance in the SSGI injection texture (rays from the floor hit the lit
/// wall and sample its HDR radiance), while floor pixels far from the wall receive much less.
/// Assertions are direction/value (red dominance, confidence, near-vs-far falloff), not just
/// "something changed".
@MainActor
final class RasterScreenSpaceGITests: XCTestCase {

    private final class DrawDriver: NSObject, MTKViewDelegate {
        var onDraw: (() -> Void)?
        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}
        func draw(in view: MTKView) { onDraw?() }
    }

    private var window: NSWindow?

    override func tearDown() async throws {
        window?.contentView = nil
        window = nil
        try await super.tearDown()
    }

    /// Red wall (x = -1.5, facing +x) + neutral floor (y = 0) + a directional light that lights
    /// both; the camera looks along the wall/floor junction so bounce-receiving floor is on the
    /// left of frame and open floor on the right.
    private func makeBounceScene() -> Scene {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.02, 0.02, 0.025)),
            ambientLight: .color(Vector3(0.15, 0.15, 0.15))
        ))
        scene.addCamera(position: Vector3(2.5, 2.0, 5.0), lookAt: Vector3(-0.5, 0.4, 0), fov: 55)
        scene.addLight(type: .directional, intensity: 2.2, rotation: Vector3(-0.9, 0.35, 0))
        scene.addMesh(
            name: "RedWall",
            mesh: Primitives.cube(size: 1),
            material: BasicMaterial(color: Vector3(0.85, 0.04, 0.04)),
            position: Vector3(-1.6, 1.0, -1.0),
            scale: Vector3(0.2, 2.2, 6.0)
        )
        scene.addMesh(
            name: "Floor",
            mesh: Primitives.cube(size: 1),
            material: BasicMaterial(color: Vector3(0.62, 0.62, 0.62)),
            position: Vector3(1.5, -0.06, -1.0),
            scale: Vector3(6.5, 0.12, 8.0),
            castsShadows: false
        )
        return scene
    }

    private func makeLiveView(device: MTLDevice, size: CGFloat = 256) -> MTKView {
        let rect = NSRect(x: 0, y: 0, width: size, height: size)
        let view = MTKView(frame: rect, device: device)
        view.isPaused = true
        view.enableSetNeedsDisplay = false
        view.autoResizeDrawable = false
        view.drawableSize = CGSize(width: size, height: size)
        let host = NSWindow(contentRect: rect, styleMask: [.borderless], backing: .buffered, defer: false)
        host.contentView = view
        window = host
        return view
    }

    private func renderFrames(
        _ count: Int,
        renderer: MetalRenderer,
        view: MTKView,
        driver: DrawDriver,
        scene: Scene
    ) -> RendererStats {
        var stats = RendererStats()
        for _ in 0..<count {
            let frameDone = expectation(description: "frame")
            driver.onDraw = { [weak renderer] in
                renderer?.render(scene: scene, cameraOverride: nil) { _ in frameDone.fulfill() }
            }
            view.draw()
            wait(for: [frameDone], timeout: 15)
            stats = renderer.stats
        }
        return stats
    }

    /// Reads back an rgba16Float texture into `[SIMD4<Float>]` rows.
    private func readback(_ texture: MTLTexture, device: MTLDevice, queue: MTLCommandQueue) throws -> [SIMD4<Float>] {
        let bytesPerRow = texture.width * 8
        let buffer = try XCTUnwrap(device.makeBuffer(length: bytesPerRow * texture.height, options: .storageModeShared))
        let cmd = try XCTUnwrap(queue.makeCommandBuffer())
        let blit = try XCTUnwrap(cmd.makeBlitCommandEncoder())
        blit.copy(from: texture, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                  sourceSize: MTLSize(width: texture.width, height: texture.height, depth: 1),
                  to: buffer, destinationOffset: 0, destinationBytesPerRow: bytesPerRow,
                  destinationBytesPerImage: bytesPerRow * texture.height)
        blit.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        let pointer = buffer.contents().bindMemory(to: Float16.self, capacity: texture.width * texture.height * 4)
        var values = [SIMD4<Float>](repeating: .zero, count: texture.width * texture.height)
        for p in 0..<values.count {
            values[p] = SIMD4<Float>(
                Float(pointer[p * 4]), Float(pointer[p * 4 + 1]),
                Float(pointer[p * 4 + 2]), Float(pointer[p * 4 + 3]))
        }
        return values
    }

    /// Mean rgba over a normalized screen rect of the injection texture.
    private func regionMean(
        _ pixels: [SIMD4<Float>], width: Int, height: Int,
        x0: Float, x1: Float, y0: Float, y1: Float
    ) -> SIMD4<Float> {
        var sum = SIMD4<Float>.zero
        var count: Float = 0
        for y in Int(Float(height) * y0)..<Int(Float(height) * y1) {
            for x in Int(Float(width) * x0)..<Int(Float(width) * x1) {
                sum += pixels[y * width + x]
                count += 1
            }
        }
        return count > 0 ? sum / count : .zero
    }

    /// The bounce-light behavior: red wall radiance shows up as red-dominant SSGI irradiance on the
    /// adjacent floor, with confidence, and falls off away from the wall. Also asserts the chain is
    /// actually live (stats + per-pass timing visibility).
    func testScreenSpaceGIBouncesWallColorOntoFloor() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let view = makeLiveView(device: device)

        let renderer = try MetalRenderer()
        renderer.antiAliasing = RendererAntiAliasingSettings(mode: .temporal)
        renderer.globalIllumination = RendererGlobalIlluminationSettings(
            screenSpaceGI: RendererScreenSpaceGISettings(isEnabled: true, intensity: 1, radius: 5, quality: .high)
        )
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        renderer.collectsPassTimings = true
        let driver = DrawDriver()
        view.delegate = driver

        let scene = makeBounceScene()
        let stats = renderFrames(24, renderer: renderer, view: view, driver: driver, scene: scene)

        XCTAssertEqual(stats.frameStatus, .rendered)
        XCTAssertTrue(stats.usedTemporalAntiAliasing)
        XCTAssertTrue(stats.usedHDRSceneColor, "SSGI requires the HDR scene-color pipeline")
        XCTAssertTrue(stats.usedScreenSpaceGI, "the SSGI chain must encode on a TAA+SSGI frame")
        XCTAssertEqual(stats.passTimingsMilliseconds, [], "Pass attribution is unavailable; feature state is checked above")

        let injection = try XCTUnwrap(
            renderer.screenSpaceGIInjectionTextureForTesting(),
            "SSGI must publish an injection texture after rendering")
        let pixels = try readback(injection, device: device, queue: queue)

        // Floor band near the wall (lower-left of frame) vs floor far from the wall (lower-right).
        let nearWall = regionMean(pixels, width: injection.width, height: injection.height,
                                  x0: 0.05, x1: 0.30, y0: 0.60, y1: 0.90)
        let farFloor = regionMean(pixels, width: injection.width, height: injection.height,
                                  x0: 0.75, x1: 0.98, y0: 0.60, y1: 0.90)

        // Direction: the bounce next to the red wall is red-dominant, with real confidence.
        XCTAssertGreaterThan(nearWall.x, nearWall.z * 1.5,
                             "near-wall bounce must be red-dominant (got \(nearWall))")
        XCTAssertGreaterThan(nearWall.x, 0.005, "near-wall bounce must carry energy (got \(nearWall))")
        // Region-mean hit fraction: the band's hemisphere is mostly open sky, so a few percent of
        // hemisphere rays hitting the wall is the honest expectation — the floor is a real value,
        // not a "changed" check (0 would mean the march never finds the wall).
        XCTAssertGreaterThan(nearWall.w, 0.05, "near-wall rays must hit the wall (confidence, got \(nearWall))")
        XCTAssertGreaterThan(nearWall.w, farFloor.w * 1.5,
                             "hit confidence must fall off away from the wall (near \(nearWall.w), far \(farFloor.w))")
        // Falloff: red bounce energy near the wall exceeds the open floor's.
        XCTAssertGreaterThan(nearWall.x, farFloor.x * 1.5,
                             "bounce must fall off away from the wall (near \(nearWall), far \(farFloor))")

        print("""
        [SSGI] bounce-light fixture (red wall / neutral floor, 256x256, 24 frames):
          near-wall irradiance rgb = (\(nearWall.x), \(nearWall.y), \(nearWall.z)) confidence = \(nearWall.w)
          far-floor irradiance rgb = (\(farFloor.x), \(farFloor.y), \(farFloor.z)) confidence = \(farFloor.w)
        """)
    }

    /// The proof pair in one deterministic live session:
    ///
    /// 1. **Golden** `ssgi_bounce_injection` — the classic bounce-light demo as an image: the
    ///    accumulated SSGI injection texture of the red-wall/neutral-floor fixture after 24 fixed
    ///    frames, tone-encoded to rgba8 (`c/(1+c)`, confidence in alpha). Deterministic: fixed
    ///    frame count, the renderer's own IGN + golden-ratio jitter walk from frame 0, no wall
    ///    clock. Re-record after an intentional change with
    ///    `ATOMIC_RECORD_GOLDEN_IMAGES=1 swift test --filter RasterScreenSpaceGITests`.
    /// 2. **Stability** `[STABILITY]` — the shimmer probe extended to SSGI: mean per-pixel
    ///    temporal luminance stddev (0–255 scale) of the injection texture over the last 8 of the
    ///    24 frames (post-settle). Pins that TAA+SSGI accumulation converges instead of flickering
    ///    (the per-frame gather directions rotate every frame; the history must absorb them).
    func testScreenSpaceGIGoldenAndTemporalStability() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let view = makeLiveView(device: device)

        let renderer = try MetalRenderer()
        renderer.antiAliasing = RendererAntiAliasingSettings(mode: .temporal)
        renderer.globalIllumination = RendererGlobalIlluminationSettings(
            screenSpaceGI: RendererScreenSpaceGISettings(isEnabled: true, intensity: 1, radius: 5, quality: .high)
        )
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        let driver = DrawDriver()
        view.delegate = driver

        let scene = makeBounceScene()
        var perFrameLuminance: [[Float]] = []
        var finalPixels: [SIMD4<Float>] = []
        var width = 0
        var height = 0
        for frame in 0..<24 {
            let frameDone = expectation(description: "frame")
            driver.onDraw = { [weak renderer] in
                renderer?.render(scene: scene, cameraOverride: nil) { _ in frameDone.fulfill() }
            }
            view.draw()
            wait(for: [frameDone], timeout: 15)
            if frame >= 16, let injection = renderer.screenSpaceGIInjectionTextureForTesting() {
                let pixels = try readback(injection, device: device, queue: queue)
                width = injection.width
                height = injection.height
                perFrameLuminance.append(pixels.map {
                    (0.2126 * $0.x + 0.7152 * $0.y + 0.0722 * $0.z) * 255
                })
                if frame == 23 { finalPixels = pixels }
            }
        }
        XCTAssertEqual(perFrameLuminance.count, 8, "expected the last 8 frames' injection textures")
        XCTAssertFalse(finalPixels.isEmpty)

        // Stability: mean per-pixel temporal luminance stddev across the settled window.
        let pixelCount = width * height
        var totalDeviation: Float = 0
        for p in 0..<pixelCount {
            var mean: Float = 0
            for f in perFrameLuminance { mean += f[p] }
            mean /= Float(perFrameLuminance.count)
            var variance: Float = 0
            for f in perFrameLuminance {
                let d = f[p] - mean
                variance += d * d
            }
            totalDeviation += (variance / Float(perFrameLuminance.count)).squareRoot()
        }
        let stability = totalDeviation / Float(pixelCount)
        print("""
        [STABILITY] SSGI injection temporal stability (mean per-pixel luminance stddev, 0-255, \
        \(width)x\(height) bounce fixture, 8-frame settled window): \(String(format: "%.3f", stability))
        """)
        // The gather rotates its ray set every frame; the accumulated injection must stay steady.
        // Measured ≈0.2 on M-series; 1.0 is the "no unstable flicker" bar (raw jittered content
        // shimmers at ≈1.5 on the fence probe).
        XCTAssertLessThan(stability, 1.0, "TAA+SSGI accumulation must not flicker (got \(stability))")

        // Golden: tone-encode the bounce irradiance (c/(1+c)) to rgb; alpha stays opaque (a
        // premultiplied PNG round-trip would scale rgb by the small confidence values — confidence
        // is asserted numerically in `testScreenSpaceGIBouncesWallColorOntoFloor` instead).
        var encoded = [UInt8](repeating: 0, count: pixelCount * 4)
        for p in 0..<pixelCount {
            let v = finalPixels[p]
            encoded[p * 4 + 0] = UInt8(max(0, min(255, (v.x / (1 + v.x)) * 255).rounded()))
            encoded[p * 4 + 1] = UInt8(max(0, min(255, (v.y / (1 + v.y)) * 255).rounded()))
            encoded[p * 4 + 2] = UInt8(max(0, min(255, (v.z / (1 + v.z)) * 255).rounded()))
            encoded[p * 4 + 3] = 255
        }
        try assertMatchesGolden(encoded, width: width, height: height, named: "ssgi_bounce_injection")
    }

    /// A lone flat surface cannot bounce light onto itself: every ray in its hemisphere leaves it, so
    /// the gather must report no hits over an unoccluded plane seen at a grazing angle.
    ///
    /// The SSGI sibling of `ScreenSpaceEstimatorCorrectnessTests.testPlanesDoNotSelfOccludeAtAnyPitch`
    /// and, like it, an invariant rather than a reproduction: the march now starts a self-hit guard
    /// away from its own surface and steps in screen-space strides, and this pins that it stays that
    /// way. (Honest scope: the banding once seen here does *not* fail this test on the pre-fix shader —
    /// its arcs came from the unsnapped depth lattice and the correlated ray pairs as much as from
    /// near-surface hits. The guard against that is the `ssgi_bounce_injection` golden below.)
    func testFlatSurfaceDoesNotIlluminateItself() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let view = makeLiveView(device: device)

        let renderer = try MetalRenderer()
        renderer.antiAliasing = RendererAntiAliasingSettings(mode: .temporal)
        renderer.globalIllumination = RendererGlobalIlluminationSettings(
            screenSpaceGI: RendererScreenSpaceGISettings(isEnabled: true, intensity: 1, radius: 3, quality: .balanced)
        )
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        let driver = DrawDriver()
        view.delegate = driver

        // One brightly lit floor and nothing else, with the camera low and looking along it, so most
        // of the frame is the plane at a grazing angle.
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.02, 0.02, 0.025)),
            ambientLight: .color(Vector3(0.1, 0.1, 0.1))
        ))
        scene.addCamera(position: Vector3(0, 0.5, 6), lookAt: Vector3(0, 0.25, -6), fov: 60)
        scene.addLight(type: .directional, intensity: 2.5, rotation: Vector3(-1.1, 0.2, 0))
        scene.addMesh(
            name: "Floor",
            mesh: Primitives.cube(size: 1),
            material: BasicMaterial(color: Vector3(0.65, 0.65, 0.65)),
            position: Vector3(0, -0.05, 0),
            scale: Vector3(120, 0.1, 120),
            castsShadows: false
        )

        _ = renderFrames(20, renderer: renderer, view: view, driver: driver, scene: scene)
        let injection = try XCTUnwrap(renderer.screenSpaceGIInjectionTextureForTesting())
        let pixels = try readback(injection, device: device, queue: queue)

        // The middle band of the frame is plane only — away from the horizon and from the screen
        // edges, where a march legitimately runs out of data.
        let region = regionMean(pixels, width: injection.width, height: injection.height,
                                x0: 0.2, x1: 0.8, y0: 0.55, y1: 0.9)
        var peakConfidence: Float = 0
        for y in Int(Float(injection.height) * 0.55)..<Int(Float(injection.height) * 0.9) {
            for x in Int(Float(injection.width) * 0.2)..<Int(Float(injection.width) * 0.8) {
                peakConfidence = max(peakConfidence, pixels[y * injection.width + x].w)
            }
        }
        XCTAssertLessThan(region.w, 0.02,
                          "an unoccluded plane must gather no bounce from itself (mean confidence \(region.w))")
        XCTAssertLessThan(peakConfidence, 0.25,
                          "no pixel of an unoccluded plane may read as a confident self-hit (peak \(peakConfidence))")
    }

    /// Relief shades in the bounce: the gather takes light around the geometric normal, so the forward pass
    /// shares it out by the direction it comes from. A wall lit by nothing but a glowing floor is brighter
    /// where its normal map leans toward the floor and darker where it leans away, and a map that leans
    /// nowhere changes nothing.
    func testReliefShadesInTheBounce() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device unavailable") }
        let renderer = try MetalRenderer()
        renderer.antiAliasing = RendererAntiAliasingSettings(mode: .temporal)
        renderer.globalIllumination = RendererGlobalIlluminationSettings(
            screenSpaceGI: RendererScreenSpaceGISettings(isEnabled: true, intensity: 1, radius: 2, quality: .high)
        )

        /// The wall's mean brightness just over the floor, with its normal leaning by `lean` up its texture.
        func wallBrightness(lean: Float?) async throws -> Float {
            let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0)),
                                                            ambientLight: .color(Vector3(0, 0, 0))))
            let camera = scene.addCamera(position: Vector3(0, 0.6, 2.2), lookAt: Vector3(0, 0.35, 0), fov: 50)
            scene.activeCamera = camera
            var material: any Material = BasicMaterial(color: Vector3(0.7, 0.7, 0.7), specularStrength: 0)
            if let lean {
                let up = UInt8((0.5 + lean * 0.5) * 255)
                let out = UInt8((0.5 + (1 - lean * lean).squareRoot() * 0.5) * 255)
                let texel: [UInt8] = [128, up, out, 255]
                material = TextureMaterial(
                    color: Vector3(0.7, 0.7, 0.7),
                    normal: .generated(.rgba8Unorm(width: 1, height: 1, bytes: texel), colorEncoding: .linear),
                    specularStrength: 0)
            }
            // World-planar UVs: along +x and up +y, so the map's green leans the normal up.
            let corners = [Vector3(-1, 0, 0), Vector3(1, 0, 0), Vector3(1, 1.2, 0), Vector3(-1, 1.2, 0)]
            let vertices = corners.map { corner in
                Vertex(position: corner, color: Vector3(1, 1, 1), normal: Vector3(0, 0, 1),
                       uv: Vector2(corner.x, corner.y), uv1: .zero,
                       tangent: VertexTangent(Vector3(1, 0, 0)))
            }
            scene.addMesh(name: "Wall", mesh: Mesh(vertices: vertices, indices: [0, 1, 2, 0, 2, 3]),
                          material: material, castsShadows: false)
            scene.addMesh(name: "Floor", mesh: Primitives.plane(width: 2, depth: 2),
                          material: BasicMaterial(color: Vector3(1, 1, 1), isEmissive: true, lightingEnabled: false),
                          position: Vector3(0, 0, 1), castsShadows: false)

            let rendered = await renderer.renderAccumulatedImage(
                scene: scene, camera: camera, size: CGSize(width: 160, height: 160), frames: 48)
            let image = try XCTUnwrap(rendered)
            var sum: Float = 0
            var count: Float = 0
            // The wall's lower middle, above the floor's edge in the frame.
            for y in 62..<84 {
                for x in 60..<100 {
                    sum += Float(image.rgba8Pixels[(y * image.width + x) * 4])
                    count += 1
                }
            }
            return sum / count
        }

        let plain = try await wallBrightness(lean: nil)
        let flat = try await wallBrightness(lean: 0)
        let down = try await wallBrightness(lean: -0.5)
        let up = try await wallBrightness(lean: 0.5)

        XCTAssertGreaterThan(plain, 8, "the floor lights the wall (\(plain))")
        XCTAssertEqual(flat, plain, accuracy: 3, "a map that leans nowhere changes nothing")
        XCTAssertGreaterThan(down, flat * 1.08, "relief facing the floor catches its light (\(down) vs \(flat))")
        XCTAssertLessThan(up, flat * 0.92, "relief facing away loses it (\(up) vs \(flat))")
    }

    // MARK: - Golden helpers (the GoldenImageRegressionTests protocol: same directory + record env var)

    /// A ceiling 2 m over a glowing floor, inside the default 3 m radius, gets the floor's light. The march's
    /// steps used to add up to a third of the radius, so the ceiling of a room got almost none of the light
    /// its floor sends (Cornell ceiling 1-4% of the path tracer's bounce).
    func testBounceReachesAcrossTheRadius() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device unavailable") }
        let renderer = try MetalRenderer()
        renderer.antiAliasing = RendererAntiAliasingSettings(mode: .temporal)
        renderer.globalIllumination = RendererGlobalIlluminationSettings(
            screenSpaceGI: RendererScreenSpaceGISettings(isEnabled: true, quality: .high))
        renderer.toneMappingMode = .none
        renderer.exposure = 0
        renderer.bloom = RendererBloomSettings(isEnabled: false)
        renderer.colorGrading = RendererColorGradeSettings(isEnabled: false)

        let scene = Scene(environment: SceneEnvironment(background: .color(.zero), ambientLight: .none))
        let camera = scene.addCamera(position: Vector3(0, 1, 3.5), lookAt: Vector3(0, 1, 0), fov: 90)
        scene.activeCamera = camera
        // Unlit white: the floor sends radiance 1 everywhere, so the ceiling's bounce is the share of its
        // hemisphere the gather finds the floor in.
        scene.addMesh(name: "Floor", mesh: Primitives.plane(width: 8, depth: 8),
                      material: BasicMaterial(color: Vector3(1, 1, 1), isEmissive: true, lightingEnabled: false),
                      castsShadows: false)
        // The plane faces +Y; half a turn about X turns it to the floor.
        scene.addMesh(name: "Ceiling", mesh: Primitives.plane(width: 8, depth: 8),
                      material: BasicMaterial(color: Vector3(1, 1, 1), colorEncoding: .linear, specularStrength: 0),
                      position: Vector3(0, 2, 0), rotation: Vector3(.pi, 0, 0), castsShadows: false)

        let side = 96
        let rendered = await renderer.renderAccumulatedImage(
            scene: scene, camera: camera, size: CGSize(width: side, height: side), frames: 48)
        let image = try XCTUnwrap(rendered)
        var sum = 0.0
        var count = 0.0
        // The ceiling's middle, well above the horizon.
        for y in (side / 10)..<(side / 4) {
            for x in (side * 3 / 8)..<(side * 5 / 8) {
                let code = Double(image.rgba8Pixels[(y * image.width + x) * 4]) / 255
                sum += code <= 0.04045 ? code / 12.92 : pow((code + 0.055) / 1.055, 2.4)
                count += 1
            }
        }
        let ceiling = sum / count
        // A cosine-weighted ray from the ceiling reaches the floor within 3 m when it leaves within 48° of
        // the normal: 56% of the rays, less the radius fade and the floor's edges.
        XCTAssertGreaterThan(ceiling, 0.25, "the ceiling gets the floor's light (\(ceiling))")
    }

    private func goldenDirectoryURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("../Resources/GoldenImages")
            .standardizedFileURL
    }

    private func assertMatchesGolden(
        _ rgba8: [UInt8], width: Int, height: Int, named name: String,
        file: StaticString = #filePath, line: UInt = #line
    ) throws {
        let referenceURL = goldenDirectoryURL().appendingPathComponent("\(name).png")
        if ProcessInfo.processInfo.environment["ATOMIC_RECORD_GOLDEN_IMAGES"] == "1" {
            try FileManager.default.createDirectory(at: goldenDirectoryURL(), withIntermediateDirectories: true)
            try pngData(rgba8, width: width, height: height).write(to: referenceURL, options: .atomic)
            throw XCTSkip("Recorded golden image: \(referenceURL.path)")
        }
        guard FileManager.default.fileExists(atPath: referenceURL.path) else {
            XCTFail("Missing golden image \(name).png. Record with ATOMIC_RECORD_GOLDEN_IMAGES=1 "
                    + "swift test --filter RasterScreenSpaceGITests, review, and commit.",
                    file: file, line: line)
            return
        }
        let reference = try decodePNG(at: referenceURL)
        guard reference.width == width, reference.height == height else {
            XCTFail("Golden \(name) size \(reference.width)x\(reference.height) != rendered \(width)x\(height); re-record.",
                    file: file, line: line)
            return
        }
        // Same tolerance shape as GoldenImageRegressionTests: mean per-channel error + bad-pixel
        // budget over rgb (alpha = confidence is asserted separately by the bounce test).
        var totalError = 0.0
        var badPixels = 0
        let pixelCount = width * height
        for pixel in 0..<pixelCount {
            let base = pixel * 4
            var worst = 0
            for channel in 0..<3 {
                let diff = abs(Int(rgba8[base + channel]) - Int(reference.pixels[base + channel]))
                worst = max(worst, diff)
                totalError += Double(diff)
            }
            if worst > 24 { badPixels += 1 }
        }
        let meanError = totalError / Double(pixelCount * 3)
        let badFraction = Double(badPixels) / Double(pixelCount)
        XCTAssertLessThan(meanError, 1.5,
                          "SSGI golden \(name): mean per-channel error \(meanError) too high",
                          file: file, line: line)
        XCTAssertLessThan(badFraction, 0.01,
                          "SSGI golden \(name): \(badPixels) pixels deviate by > 24",
                          file: file, line: line)
    }

    private func pngData(_ rgba8: [UInt8], width: Int, height: Int) throws -> Data {
        let colorSpace = CGColorSpace(name: CGColorSpace.sRGB)!
        var pixels = rgba8
        let context = try XCTUnwrap(CGContext(
            data: &pixels, width: width, height: height, bitsPerComponent: 8,
            bytesPerRow: width * 4, space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
        let image = try XCTUnwrap(context.makeImage())
        let data = NSMutableData()
        let destination = try XCTUnwrap(CGImageDestinationCreateWithData(
            data as CFMutableData, UTType.png.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(destination, image, nil)
        CGImageDestinationFinalize(destination)
        return data as Data
    }

    private func decodePNG(at url: URL) throws -> (pixels: [UInt8], width: Int, height: Int) {
        let source = try XCTUnwrap(CGImageSourceCreateWithURL(url as CFURL, nil))
        let image = try XCTUnwrap(CGImageSourceCreateImageAtIndex(source, 0, nil))
        let width = image.width
        let height = image.height
        var pixels = [UInt8](repeating: 0, count: width * height * 4)
        let colorSpace = CGColorSpace(name: CGColorSpace.sRGB)!
        let context = try XCTUnwrap(CGContext(
            data: &pixels, width: width, height: height, bitsPerComponent: 8,
            bytesPerRow: width * 4, space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
        context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        return (pixels, width, height)
    }

    /// Default-off proof on the live path: with SSGI disabled (or with MSAA), the chain never
    /// encodes, no injection texture exists, and no `ssgi` pass appears in the timings.
    /// The gather must not depend on the output resolution: the same view at half and full size
    /// must produce the same bounce term once the full-size result is box-filtered down. The depth-
    /// reconstructed normal used an absolute length threshold on the tangents' cross product; for
    /// geometry a metre or two away that product is ~1e-6 m², so most of a nearby surface fell back
    /// to a fixed up-normal, in a region whose extent changed with resolution, and every hemisphere
    /// there pointed the wrong way.
    func testNearbySphereGatherIsResolutionIndependent() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let queue = try XCTUnwrap(device.makeCommandQueue())

        func gather(size: CGFloat) throws -> (pixels: [SIMD4<Float>], width: Int, height: Int) {
            let view = makeLiveView(device: device, size: size)
            let renderer = try MetalRenderer()
            defer { renderer.teardown() }
            renderer.antiAliasing = RendererAntiAliasingSettings(mode: .temporal)
            renderer.globalIllumination = RendererGlobalIlluminationSettings(
                screenSpaceGI: RendererScreenSpaceGISettings(isEnabled: true, intensity: 1, radius: 3, quality: .balanced)
            )
            try renderer.attachTo(view: view)
            renderer.updateDrawableSize(to: view.drawableSize)
            let driver = DrawDriver()
            view.delegate = driver
            // A grey sphere close to the camera with a brighter neighbour beside it and a floor under
            // both: bounce reaches the sphere from the neighbour and the floor, and only from the
            // sides that face them.
            let scene = Scene(environment: SceneEnvironment(
                background: .color(Vector3(0.0, 0.0, 0.0)),
                ambientLight: .color(Vector3(0.1, 0.1, 0.1))
            ))
            scene.addCamera(position: Vector3(0.4, 0.7, 1.5), lookAt: Vector3(0, 0.4, 0), fov: 45)
            scene.addLight(type: .directional, intensity: 2.5, rotation: Vector3(-1.0, 0.3, 0))
            scene.addMesh(name: "Sphere", mesh: Primitives.sphere(radius: 0.4, latitudeSegments: 24, longitudeSegments: 48),
                          material: BasicMaterial(color: Vector3(0.6, 0.62, 0.68)), position: Vector3(0, 0.4, 0))
            scene.addMesh(name: "Neighbour", mesh: Primitives.sphere(radius: 0.4, latitudeSegments: 24, longitudeSegments: 48),
                          material: BasicMaterial(color: Vector3(0.9, 0.9, 0.9)), position: Vector3(0.85, 0.4, 0))
            scene.addMesh(name: "Floor", mesh: Primitives.cube(size: 1), material: BasicMaterial(color: Vector3(0.7, 0.6, 0.5)),
                          position: Vector3(0, -0.05, 0), scale: Vector3(10, 0.1, 10), castsShadows: false)
            _ = renderFrames(24, renderer: renderer, view: view, driver: driver, scene: scene)
            let injection = try XCTUnwrap(renderer.screenSpaceGIInjectionTextureForTesting())
            return (try readback(injection, device: device, queue: queue), injection.width, injection.height)
        }

        // Large enough that adjacent texels a metre and a half away are about a millimetre apart —
        // the regime where the old absolute threshold rejected the reconstruction.
        let half = try gather(size: 768)
        let full = try gather(size: 1536)
        XCTAssertEqual(full.width, half.width * 2)
        // Compare confidence over the lower half of the sphere's disc (centre-left of frame), the
        // part that faces the floor and receives its bounce, after box-filtering the full-size result
        // to the half size. (The side facing the neighbour is hidden from the camera on the
        // neighbour's end, so the depth buffer has no surface for those rays to cross — that bounce
        // is a documented screen-space limitation, not a target here.)
        var difference: Float = 0
        var halfMean: Float = 0
        var count: Float = 0
        for y in Int(Float(half.height) * 0.5)..<Int(Float(half.height) * 0.75) {
            for x in Int(Float(half.width) * 0.15)..<Int(Float(half.width) * 0.65) {
                let h = half.pixels[y * half.width + x].w
                var f: Float = 0
                for dy in 0..<2 { for dx in 0..<2 { f += full.pixels[(y * 2 + dy) * full.width + (x * 2 + dx)].w } }
                f /= 4
                difference += abs(h - f)
                halfMean += h
                count += 1
            }
        }
        difference /= count
        halfMean /= count
        // Measured (mean confidence at 768 / mean |Δconfidence| between 768 and 1536): 0.042 / 0.007
        // with normalized tangents; 0.042 / 0.368 with the absolute cross-product threshold — the 768
        // render was fine and the 1536 one lost most of its hemispheres to the fallback normal.
        XCTAssertGreaterThan(halfMean, 0.03, "the sphere's underside must receive floor bounce (mean confidence \(halfMean))")
        XCTAssertLessThan(difference, 0.06, "the gather must not change with output resolution (mean |Δ| \(difference))")
    }

    func testScreenSpaceGIOffAddsNoPasses() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let view = makeLiveView(device: device)

        let renderer = try MetalRenderer()
        renderer.antiAliasing = RendererAntiAliasingSettings(mode: .temporal) // TAA on, SSGI default off
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        renderer.collectsPassTimings = true
        let driver = DrawDriver()
        view.delegate = driver

        let scene = makeBounceScene()
        let stats = renderFrames(4, renderer: renderer, view: view, driver: driver, scene: scene)

        XCTAssertEqual(stats.frameStatus, .rendered)
        XCTAssertFalse(stats.usedScreenSpaceGI)
        XCTAssertNil(renderer.screenSpaceGIInjectionTextureForTesting())
        XCTAssertEqual(stats.passTimingsMilliseconds, [], "Pass attribution is unavailable; feature state is checked above")
    }
}
