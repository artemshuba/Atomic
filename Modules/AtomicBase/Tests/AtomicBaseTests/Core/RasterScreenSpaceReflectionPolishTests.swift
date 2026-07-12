import CoreGraphics
import ImageIO
import Metal
import MetalKit
import UniformTypeIdentifiers
import XCTest
@testable import AtomicBase

/// SSR polish behavior (stages 1a/1b):
///
/// 1. **Cone blur (1a):** on a rough reflective floor, `coneBlurStrength > 0` samples a
///    roughness-scaled mip of the prefiltered scene-color copy, so the reflection *spreads*
///    (blurred lobe) instead of staying a sharp fading mirror image. Pinned behaviorally
///    (coverage grows vs the legacy sharp path) and by the golden `ssr_cone_blur`.
/// 2. **Temporal stabilization (1b):** on the live TAA path the march writes a dedicated
///    reflection target that accumulates over a velocity-reprojected history before compositing.
///    Pinned by the `usedScreenSpaceReflectionTemporal` stat, the `ssr` pass timing, and the
///    `[STABILITY]` probe — mean per-pixel temporal luminance stddev of the accumulated
///    reflection buffer over the settled window (the SSGI `[STABILITY]` metric).
@MainActor
final class RasterScreenSpaceReflectionPolishTests: XCTestCase {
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

    // MARK: - Fixtures

    /// A rough metal floor (black without reflections: metals have no diffuse and the scene has no
    /// light/IBL) under two touching emissive cubes — red|green. Any color on the floor is SSR
    /// contribution. The cubes touch, so their shared boundary in the reflection is *interior* to
    /// the march's hit region — the seam the cone blur must soften. (Silhouette edges are hit/miss
    /// boundaries the prefilter can never soften: past the cubes the ray misses and samples
    /// nothing.) Roughness 0.35 sits under the 0.9 cutoff, so both paths reflect.
    private func makeRoughFloorScene() -> (Scene, Node) {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear)))
        let cameraNode = scene.addCamera(position: Vector3(0, 3, 9), lookAt: Vector3(0, 0.5, -2), fov: 60)
        scene.addMesh(
            name: "Floor",
            mesh: Primitives.plane(width: 60, depth: 60),
            material: BasicMaterial(color: Vector3(0.5, 0.5, 0.5), roughness: 0.35, metallic: 1))
        let red = scene.addMesh(
            name: "Red",
            mesh: Primitives.cube(size: 1.6),
            material: BasicMaterial(color: Vector3(1, 0, 0), isEmissive: true, lightingEnabled: false))
        red.position = Vector3(-0.81, 2, -2)
        let green = scene.addMesh(
            name: "Green",
            mesh: Primitives.cube(size: 1.6),
            material: BasicMaterial(color: Vector3(0, 1, 0), isEmissive: true, lightingEnabled: false))
        green.position = Vector3(0.81, 2, -2)
        return (scene, cameraNode)
    }

    private func ssrSettings(coneBlurStrength: Float) -> RendererScreenSpaceReflectionSettings {
        RendererScreenSpaceReflectionSettings(
            isEnabled: true,
            intensity: 1,
            maxRayDistance: 60,
            thickness: 2,
            maxRoughness: 0.9,
            edgeFade: 0.05,
            stepCount: 128,
            coneBlurStrength: coneBlurStrength)
    }

    private func renderRoughFloor(coneBlurStrength: Float, size: Int = 96) async throws -> RenderedImage {
        let renderer = try MetalRenderer()
        renderer.screenSpaceReflection = ssrSettings(coneBlurStrength: coneBlurStrength)
        let (scene, camera) = makeRoughFloorScene()
        let image = await renderer.renderImage(
            scene: scene, camera: camera,
            size: CGSize(width: size, height: size), supersampleFactor: 1)
        return try XCTUnwrap(image)
    }

    /// The sharpest *interior* color seam in the reflection (bottom half): max horizontal gradient
    /// of `r − g` between two pixels that are both lit — the reflected red|green cube boundary.
    /// Requiring both neighbors lit excludes silhouette (hit/miss) edges, which SSR's
    /// prefiltered-source sampling can never soften (a miss samples nothing); the interior seam is
    /// exactly what the cone blur must turn from a hard step into a multi-pixel ramp.
    private func maxInteriorSeamGradient(_ image: RenderedImage) -> Int {
        var maxGradient = 0
        for y in (image.height / 2)..<image.height {
            for x in 1..<image.width {
                let index = (y * image.width + x) * 4
                let leftR = Int(image.rgba8Pixels[index - 4])
                let leftG = Int(image.rgba8Pixels[index - 3])
                let hereR = Int(image.rgba8Pixels[index])
                let hereG = Int(image.rgba8Pixels[index + 1])
                guard max(leftR, leftG) > 30, max(hereR, hereG) > 30 else { continue }
                maxGradient = max(maxGradient, abs((hereR - hereG) - (leftR - leftG)))
            }
        }
        return maxGradient
    }

    // MARK: - 1a cone blur

    /// Cone blur softens the reflected content: the red|green seam interior to the reflection
    /// becomes a multi-pixel ramp, so its sharpest per-pixel gradient drops well below the legacy
    /// sharp march's. (The reflection's *silhouette* cannot soften — past the cubes the march
    /// misses and samples nothing — and the total energy shift is small: the softer roughness fade
    /// offsets the energy the prefilter mixes out of the sampled window. The interior seam is the
    /// robust signal; the golden pins the look.) The legacy path (strength 0) must still produce a
    /// hard seam — preserved, not replaced.
    func testConeBlurSoftensReflectedContentSeam() async throws {
        let sharp = try await renderRoughFloor(coneBlurStrength: 0)
        let blurred = try await renderRoughFloor(coneBlurStrength: 2)
        let sharpGradient = maxInteriorSeamGradient(sharp)
        let blurredGradient = maxInteriorSeamGradient(blurred)
        print("[CONE BLUR] reflected seam max gradient: sharp \(sharpGradient) → blurred \(blurredGradient) "
              + "(\(String(format: "%.2f", Double(blurredGradient) / Double(max(sharpGradient, 1))))×)")
        XCTAssertGreaterThan(sharpGradient, 100,
                             "legacy sharp SSR must reflect a hard red|green seam at roughness 0.35")
        XCTAssertLessThan(
            blurredGradient, sharpGradient * 7 / 10,
            "cone blur should soften the reflected seam into a ramp "
            + "(sharp max seam gradient \(sharpGradient), blurred \(blurredGradient))")
    }

    /// Golden `ssr_cone_blur`: the rough-floor fixture at the shipped default strength (1) — pins
    /// the cone-blur look. Offscreen still path: deterministic (no TAA, no jitter).
    func testConeBlurGolden() async throws {
        let image = try await renderRoughFloor(coneBlurStrength: 1, size: 128)
        try assertMatchesGolden(image.rgba8Pixels, width: image.width, height: image.height,
                                named: "ssr_cone_blur")
    }

    // MARK: - 1b temporal stabilization

    private func makeLiveView(device: MTLDevice) -> MTKView {
        let rect = NSRect(x: 0, y: 0, width: 256, height: 256)
        let view = MTKView(frame: rect, device: device)
        view.isPaused = true
        view.enableSetNeedsDisplay = false
        view.autoResizeDrawable = false
        view.drawableSize = CGSize(width: 256, height: 256)
        let host = NSWindow(contentRect: rect, styleMask: [.borderless], backing: .buffered, defer: false)
        host.contentView = view
        window = host
        return view
    }

    /// The live-path proof for stage 1b, in one fixture run:
    ///
    /// 1. **Engagement** — a TAA + SSR frame runs the stabilized chain
    ///    (`usedScreenSpaceReflectionTemporal`), the `ssr` pass stays visible in timings, and the
    ///    accumulated reflection texture is published.
    /// 2. **`[STABILITY]`** — mean per-pixel temporal luminance stddev (0–255) of the
    ///    accumulated reflection buffer over the last 8 of 24 frames. The TAA jitter wobbles the
    ///    G-buffer/march every frame; the history must absorb it instead of flickering. Bar 1.0 —
    ///    the same scale as the R0/R2 probes (raw jittered content shimmers at ≈1.5).
    func testTemporalStabilizationEngagesAndStabilizes() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let view = makeLiveView(device: device)

        let renderer = try MetalRenderer()
        renderer.antiAliasing = RendererAntiAliasingSettings(mode: .temporal)
        renderer.screenSpaceReflection = ssrSettings(coneBlurStrength: 1)
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        renderer.collectsPassTimings = true
        let driver = DrawDriver()
        view.delegate = driver

        let (scene, _) = makeRoughFloorScene()
        var perFrameLuminance: [[Float]] = []
        var width = 0
        var height = 0
        var stats = RendererStats()
        for frame in 0..<24 {
            let frameDone = expectation(description: "frame")
            driver.onDraw = { [weak renderer] in
                renderer?.render(scene: scene, cameraOverride: nil) { _ in frameDone.fulfill() }
            }
            view.draw()
            wait(for: [frameDone], timeout: 15)
            stats = renderer.stats
            if frame >= 16, let accumulated = renderer.screenSpaceReflectionAccumulationTextureForTesting() {
                let pixels = try readback(accumulated, device: device, queue: queue)
                width = accumulated.width
                height = accumulated.height
                perFrameLuminance.append(pixels.map {
                    (0.2126 * $0.x + 0.7152 * $0.y + 0.0722 * $0.z) * 255
                })
            }
        }

        XCTAssertEqual(stats.frameStatus, .rendered)
        XCTAssertTrue(stats.usedTemporalAntiAliasing)
        XCTAssertTrue(stats.usedScreenSpaceReflectionTemporal,
                      "the stabilized SSR chain must encode on a TAA+SSR frame")
        let names = Set(stats.passTimingsMilliseconds.map(\.name))
        XCTAssertTrue(names.contains("ssr"), "ssr pass must be visible in timings; got \(names)")
        XCTAssertEqual(perFrameLuminance.count, 8, "expected the last 8 frames' accumulated buffers")

        let pixelCount = width * height
        var totalDeviation: Float = 0
        for pixel in 0..<pixelCount {
            var mean: Float = 0
            for frame in perFrameLuminance { mean += frame[pixel] }
            mean /= Float(perFrameLuminance.count)
            var variance: Float = 0
            for frame in perFrameLuminance {
                let delta = frame[pixel] - mean
                variance += delta * delta
            }
            totalDeviation += sqrt(variance / Float(perFrameLuminance.count))
        }
        let stability = totalDeviation / Float(pixelCount)
        // Guard against a trivially stable (black) buffer: the accumulated reflections must carry
        // energy — the red lobe on the floor — before the stability number means anything.
        let finalMeanLuminance = perFrameLuminance[perFrameLuminance.count - 1]
            .reduce(0, +) / Float(pixelCount)
        XCTAssertGreaterThan(finalMeanLuminance, 0.2,
                             "accumulated reflection buffer should contain the reflected lobe")
        print("""
        [STABILITY] SSR accumulated-reflection temporal stability (mean per-pixel luminance \
        stddev, 0-255, \(width)x\(height) rough-floor fixture, 8-frame settled window): \
        \(String(format: "%.3f", stability)); mean luminance \
        \(String(format: "%.3f", finalMeanLuminance))
        """)
        XCTAssertLessThan(stability, 1.0,
                          "stabilized SSR should converge instead of flickering under TAA jitter")
    }

    /// Stabilization is TAA-gated: with MSAA the direct additive path runs (no temporal chain, no
    /// accumulated texture), so offscreen stills and TAA-off frames keep the legacy pass structure.
    func testTemporalStabilizationRequiresTAA() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let view = makeLiveView(device: device)

        let renderer = try MetalRenderer()
        renderer.antiAliasing = RendererAntiAliasingSettings(mode: .msaa(4))
        renderer.screenSpaceReflection = ssrSettings(coneBlurStrength: 1)
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        let driver = DrawDriver()
        view.delegate = driver

        let (scene, _) = makeRoughFloorScene()
        var stats = RendererStats()
        for _ in 0..<4 {
            let frameDone = expectation(description: "frame")
            driver.onDraw = { [weak renderer] in
                renderer?.render(scene: scene, cameraOverride: nil) { _ in frameDone.fulfill() }
            }
            view.draw()
            wait(for: [frameDone], timeout: 15)
            stats = renderer.stats
        }

        XCTAssertEqual(stats.frameStatus, .rendered)
        XCTAssertFalse(stats.usedScreenSpaceReflectionTemporal)
        XCTAssertNil(renderer.screenSpaceReflectionAccumulationTextureForTesting())
    }

    // MARK: - Readback + golden helpers (the GoldenImageRegressionTests protocol)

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
                    + "swift test --filter RasterScreenSpaceReflectionPolishTests, review, and commit.",
                    file: file, line: line)
            return
        }
        let reference = try decodePNG(at: referenceURL)
        guard reference.width == width, reference.height == height else {
            XCTFail("Golden \(name) size \(reference.width)x\(reference.height) != rendered \(width)x\(height); re-record.",
                    file: file, line: line)
            return
        }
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
                          "SSR golden \(name): mean per-channel error \(meanError) too high",
                          file: file, line: line)
        XCTAssertLessThan(badFraction, 0.01,
                          "SSR golden \(name): \(badPixels) pixels deviate by > 24",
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
}
