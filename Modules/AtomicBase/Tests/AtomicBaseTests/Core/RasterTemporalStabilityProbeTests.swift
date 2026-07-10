import AppKit
import Metal
import MetalKit
import XCTest
@testable import AtomicBase

/// Stability proof: the shimmer metric.
///
/// A subpixel-detail scene (a fence of thin boxes receding at an angle) is rendered 16 times with
/// the camera nudged by the renderer's exact Halton(2,3) jitter sequence (one sub-pixel rotation
/// per frame — the sampling-position walk a jittered projection produces). The **shimmer metric**
/// is the mean per-pixel temporal standard deviation of luminance across those frames:
///
/// - TAA OFF: the raw jittered frames — every subpixel edge crawls with the jitter.
/// - TAA ON: the same frames fed through the `MetalTemporalAAPass` resolve chain (zero motion —
///   projection jitter is invisible to jitter-free motion vectors by convention); the metric is
///   taken over the second jitter cycle, after history has converged.
///
/// The numbers print as `[STABILITY]`.
/// The assertion pins the direction and magnitude: TAA must
/// cut the shimmer variance by well over half.
@MainActor
final class RasterTemporalStabilityProbeTests: XCTestCase {

    private let imageSize = CGSize(width: 160, height: 120)
    private let frameCount = 16

    /// Thin geometry at grazing angles: sub-pixel vertical slats receding from the camera, plus a
    /// thin horizontal bar — the classic shimmer content.
    private func makeSubpixelDetailScene(lookAtOffset: Vector3) -> (Scene, Node) {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.03, 0.04, 0.06)),
            ambientLight: .color(Vector3(0.2, 0.2, 0.22))
        ))
        let cameraNode = scene.addCamera(
            position: Vector3(0, 1.0, 6),
            lookAt: Vector3(0, 0.8, 0) + lookAtOffset,
            fov: 45
        )
        scene.addLight(type: .directional, intensity: 1.1, rotation: Vector3(-0.7, 0.5, 0))
        let slat = BasicMaterial(color: Vector3(0.85, 0.83, 0.8))
        for index in 0..<24 {
            let z = -Float(index) * 0.9
            scene.addMesh(
                name: "Slat\(index)",
                mesh: Primitives.cube(size: 1),
                material: slat,
                position: Vector3(-1.5 + Float(index) * 0.14, 0.9, z),
                scale: Vector3(0.02, 1.8, 0.02)
            )
        }
        scene.addMesh(
            name: "Bar",
            mesh: Primitives.cube(size: 1),
            material: BasicMaterial(color: Vector3(0.75, 0.4, 0.3)),
            position: Vector3(0, 1.62, -4),
            scale: Vector3(6, 0.015, 0.015)
        )
        scene.addMesh(
            name: "Floor",
            mesh: Primitives.cube(size: 1),
            material: BasicMaterial(color: Vector3(0.3, 0.3, 0.33)),
            position: Vector3(0, -0.05, -8),
            scale: Vector3(12, 0.1, 26),
            castsShadows: false
        )
        return (scene, cameraNode)
    }

    /// Renders the probe scene with the camera's look direction nudged by the renderer's jitter
    /// offset for `frameIndex` — one sub-pixel image shift per frame, the same sampling walk the
    /// live jittered projection produces.
    private func renderJitteredFrame(renderer: MetalRenderer, frameIndex: UInt32) async throws -> RenderedImage {
        let jitter = MetalTemporalAAPass.jitterOffset(index: frameIndex)
        // One pixel subtends (fovY / heightPixels) radians; at the look-at distance d that is a
        // world-space offset of d * angle. fov 45°, 120 px tall, d = 6.03.
        let fovY: Float = 45 * .pi / 180
        let pixelAngle = fovY / Float(imageSize.height)
        let distance: Float = 6.03
        let worldPerPixel = distance * pixelAngle
        let offset = Vector3(jitter.x * worldPerPixel, -jitter.y * worldPerPixel, 0)
        let (scene, camera) = makeSubpixelDetailScene(lookAtOffset: offset)
        let rendered = await renderer.renderImage(
            scene: scene, camera: camera, size: imageSize, supersampleFactor: 1)
        return try XCTUnwrap(rendered)
    }

    /// Mean per-pixel temporal standard deviation of luminance (0...255 scale) across `frames`.
    private func shimmerMetric(frames: [[Float]]) -> Float {
        guard let first = frames.first, !frames.isEmpty else { return 0 }
        let pixelCount = first.count
        let n = Float(frames.count)
        var total: Float = 0
        for p in 0..<pixelCount {
            var mean: Float = 0
            for f in frames { mean += f[p] }
            mean /= n
            var variance: Float = 0
            for f in frames {
                let d = f[p] - mean
                variance += d * d
            }
            total += (variance / n).squareRoot()
        }
        return total / Float(pixelCount)
    }

    private func luminance(_ image: RenderedImage) -> [Float] {
        var values = [Float](repeating: 0, count: image.width * image.height)
        for p in 0..<values.count {
            let base = p * 4
            values[p] = 0.2126 * Float(image.rgba8Pixels[base])
                + 0.7152 * Float(image.rgba8Pixels[base + 1])
                + 0.0722 * Float(image.rgba8Pixels[base + 2])
        }
        return values
    }

    private func luminance(texture: MTLTexture, device: MTLDevice, queue: MTLCommandQueue) throws -> [Float] {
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
        var values = [Float](repeating: 0, count: texture.width * texture.height)
        for p in 0..<values.count {
            let base = p * 4
            values[p] = (0.2126 * Float(pointer[base])
                + 0.7152 * Float(pointer[base + 1])
                + 0.0722 * Float(pointer[base + 2])) * 255
        }
        return values
    }

    private func makeTexture(from image: RenderedImage, device: MTLDevice) throws -> MTLTexture {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba8Unorm_srgb, width: image.width, height: image.height, mipmapped: false)
        descriptor.usage = [.shaderRead]
        descriptor.storageMode = .shared
        let texture = try XCTUnwrap(device.makeTexture(descriptor: descriptor))
        image.rgba8Pixels.withUnsafeBytes { bytes in
            texture.replace(
                region: MTLRegionMake2D(0, 0, image.width, image.height), mipmapLevel: 0,
                withBytes: bytes.baseAddress!, bytesPerRow: image.width * 4)
        }
        return texture
    }

    private func makeFilledTexture(
        device: MTLDevice, queue: MTLCommandQueue, width: Int, height: Int,
        pixelFormat: MTLPixelFormat, valuesPerPixel: Int, value: Float16
    ) throws -> MTLTexture {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: pixelFormat, width: width, height: height, mipmapped: false)
        descriptor.usage = [.shaderRead]
        descriptor.storageMode = .private
        let texture = try XCTUnwrap(device.makeTexture(descriptor: descriptor))
        if pixelFormat == .depth32Float {
            var floats = [Float](repeating: Float(value), count: width * height)
            let bytesPerRow = width * 4
            let staging = try XCTUnwrap(device.makeBuffer(bytes: &floats, length: bytesPerRow * height, options: .storageModeShared))
            let cmd = try XCTUnwrap(queue.makeCommandBuffer())
            let blit = try XCTUnwrap(cmd.makeBlitCommandEncoder())
            blit.copy(from: staging, sourceOffset: 0, sourceBytesPerRow: bytesPerRow,
                      sourceBytesPerImage: bytesPerRow * height,
                      sourceSize: MTLSize(width: width, height: height, depth: 1),
                      to: texture, destinationSlice: 0, destinationLevel: 0,
                      destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0))
            blit.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
        } else {
            let halfs = [Float16](repeating: value, count: width * height * valuesPerPixel)
            let bytesPerRow = width * valuesPerPixel * 2
            let staging = try XCTUnwrap(halfs.withUnsafeBytes { bytes in
                device.makeBuffer(bytes: bytes.baseAddress!, length: bytes.count, options: .storageModeShared)
            })
            let cmd = try XCTUnwrap(queue.makeCommandBuffer())
            let blit = try XCTUnwrap(cmd.makeBlitCommandEncoder())
            blit.copy(from: staging, sourceOffset: 0, sourceBytesPerRow: bytesPerRow,
                      sourceBytesPerImage: bytesPerRow * height,
                      sourceSize: MTLSize(width: width, height: height, depth: 1),
                      to: texture, destinationSlice: 0, destinationLevel: 0,
                      destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0))
            blit.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
        }
        return texture
    }

    /// The probe: renders the jittered sequence once, measures shimmer raw (TAA off) and through
    /// the TAA resolve (TAA on), prints both, and pins the improvement.
    func testTemporalAAReducesShimmerOnSubpixelDetail() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let renderer = try MetalRenderer()
        let library = try makeAtomicBaseLibrary(device: device)
        let taaPass = MetalTemporalAAPass(device: device)
        try taaPass.configure(library: library)

        // Render the jittered sequence (the renderer's exact Halton walk, two full cycles).
        var rawFrames: [RenderedImage] = []
        for index in 0..<frameCount {
            rawFrames.append(try await renderJitteredFrame(renderer: renderer, frameIndex: UInt32(index)))
        }
        let width = rawFrames[0].width
        let height = rawFrames[0].height

        // TAA OFF: shimmer of the raw jittered frames (second cycle, same window as ON).
        let offFrames = rawFrames.suffix(8).map { luminance($0) }
        let shimmerOff = shimmerMetric(frames: Array(offFrames))

        // TAA ON: the same frames through the resolve chain (zero motion, flat depth), measuring
        // the second jitter cycle after history has converged. (Synchronous helper: Metal's
        // `waitUntilCompleted` is unavailable inside async test bodies.)
        let resolvedLuminances = try resolveSequence(
            rawFrames: rawFrames, taaPass: taaPass, device: device, queue: queue,
            width: width, height: height)
        let shimmerOn = shimmerMetric(frames: resolvedLuminances)

        let reduction = shimmerOff / max(shimmerOn, 1e-4)
        print("""
        [STABILITY] shimmer metric (mean per-pixel temporal luminance stddev, 0-255, \
        \(width)x\(height) subpixel-fence scene, 8-frame window over the second Halton cycle):
          TAA off: \(String(format: "%.3f", shimmerOff))
          TAA on : \(String(format: "%.3f", shimmerOn))
          reduction: \(String(format: "%.1f", reduction))x
        """)

        XCTAssertGreaterThan(shimmerOff, 1.0, "probe setup: the jittered fence must actually shimmer")
        XCTAssertLessThan(shimmerOn, shimmerOff * 0.5,
                          "TAA must cut shimmer by well over half (off \(shimmerOff), on \(shimmerOn))")
    }

    /// Feeds the jittered frames through the TAA resolve (zero motion, flat depth) and returns the
    /// luminances of the final 8 resolved frames.
    private func resolveSequence(
        rawFrames: [RenderedImage],
        taaPass: MetalTemporalAAPass,
        device: MTLDevice,
        queue: MTLCommandQueue,
        width: Int,
        height: Int
    ) throws -> [[Float]] {
        let motion = try makeFilledTexture(
            device: device, queue: queue, width: width, height: height,
            pixelFormat: .rg16Float, valuesPerPixel: 2, value: 0)
        let depth = try makeFilledTexture(
            device: device, queue: queue, width: width, height: height,
            pixelFormat: .depth32Float, valuesPerPixel: 1, value: 0.5)
        var resolvedLuminances: [[Float]] = []
        for (index, frame) in rawFrames.enumerated() {
            let current = try makeTexture(from: frame, device: device)
            let cmd = try XCTUnwrap(queue.makeCommandBuffer())
            let resolved = try XCTUnwrap(taaPass.encode(
                sceneColor: current, motion: motion, motionDepth: depth,
                width: width, height: height, feedback: 0.9, commandBuffer: cmd))
            cmd.commit()
            cmd.waitUntilCompleted()
            if index >= rawFrames.count - 8 {
                resolvedLuminances.append(try luminance(texture: resolved, device: device, queue: queue))
            }
        }
        return resolvedLuminances
    }

    // MARK: - Per-pass GPU timing visibility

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

    /// The new graph passes must be visible in the per-pass GPU timing diagnostics: with TAA on
    /// and timing collection opted in, `velocity` and `taa` buckets appear alongside the standard
    /// passes. Device-gated like the other timing tests.
    func testVelocityAndTAAPassesAppearInPassTimings() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        try XCTSkipUnless(
            MetalPassTimingSampler.make(device: device) != nil,
            "device does not support GPU-timestamp counter sampling at a stage boundary")

        let rect = NSRect(x: 0, y: 0, width: 256, height: 256)
        let view = MTKView(frame: rect, device: device)
        view.isPaused = true
        view.enableSetNeedsDisplay = false
        view.autoResizeDrawable = false
        view.drawableSize = CGSize(width: 256, height: 256)
        let host = NSWindow(contentRect: rect, styleMask: [.borderless], backing: .buffered, defer: false)
        host.contentView = view
        window = host

        let renderer = try MetalRenderer()
        renderer.antiAliasing = RendererAntiAliasingSettings(mode: .temporal)
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        renderer.collectsPassTimings = true
        let driver = DrawDriver()
        view.delegate = driver

        let scene = Scene()
        scene.addCamera(position: Vector3(0, 1, 4), lookAt: .zero, fov: 60)
        scene.addLight(type: .directional, intensity: 1, rotation: Vector3(-0.8, 0.4, 0))
        scene.addMesh(name: "Cube", mesh: Primitives.cube(size: 1), material: BasicMaterial())

        var stats = RendererStats()
        for _ in 0..<6 {
            let frameDone = expectation(description: "frame")
            driver.onDraw = { [weak renderer] in
                renderer?.render(scene: scene, cameraOverride: nil) { _ in frameDone.fulfill() }
            }
            view.draw()
            wait(for: [frameDone], timeout: 15)
            stats = renderer.stats
        }

        XCTAssertEqual(stats.frameStatus, .rendered)
        XCTAssertTrue(stats.usedTemporalAntiAliasing)
        // HDR ordering: a live TAA frame must actually run the scene-referred HDR pipeline
        // (format-matched pipelines built, deferred view transform, HDR resolve) — not silently
        // fall back to the display-referred path.
        XCTAssertTrue(stats.usedHDRSceneColor,
                      "TAA frames must run the scene-referred HDR pipeline (HDR ordering)")
        let names = Set(stats.passTimingsMilliseconds.map(\.name))
        XCTAssertTrue(names.contains("velocity"), "velocity pass must be visible in timings; got \(names)")
        XCTAssertTrue(names.contains("taa"), "taa pass must be visible in timings; got \(names)")
    }

    // MARK: - Helpers

    private func makeAtomicBaseLibrary(device: MTLDevice) throws -> MTLLibrary {
        for bundle in [Bundle(for: RasterTemporalStabilityProbeTests.self), Bundle.main] {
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
