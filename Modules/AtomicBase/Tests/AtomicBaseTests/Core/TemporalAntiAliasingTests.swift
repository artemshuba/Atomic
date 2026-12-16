import AppKit
import MetalKit
import XCTest
@testable import AtomicBase

/// Raster TAA: the settings contract, the Halton jitter
/// sequence, the resolve pass driven at pass level (passthrough / convergence / clamp
/// rejection), and the live-path contracts with TAA ON — the static-scene zero-upload settle
/// assertions and the on-demand idle contract (`wantsContinuousRendering` is a *bounded* settle
/// window that re-arms on motion and reads zero once converged —
/// keepalives must be genuine pending work).
@MainActor
final class TemporalAntiAliasingTests: XCTestCase {

    // MARK: - Settings contract

    func testAntiAliasingSettingsClampAndDefaults() {
        let defaults = RendererAntiAliasingSettings()
        XCTAssertEqual(defaults.mode, .msaa(4), "default must preserve the historical MSAA pipeline")
        XCTAssertFalse(defaults.isTemporal)
        XCTAssertEqual(defaults.temporalFeedback, 0.9)

        XCTAssertEqual(RendererAntiAliasingSettings(mode: .msaa(16)).mode, .msaa(4))
        XCTAssertEqual(RendererAntiAliasingSettings(mode: .msaa(0)).mode, .msaa(1))
        XCTAssertEqual(RendererAntiAliasingSettings(temporalFeedback: 0.1).temporalFeedback, 0.5)
        XCTAssertEqual(RendererAntiAliasingSettings(temporalFeedback: 1.5).temporalFeedback, 0.98)
        XCTAssertGreaterThan(RendererAntiAliasingSettings(temporalCameraTeleportDistance: -3).temporalCameraTeleportDistance, 0)
        XCTAssertTrue(RendererAntiAliasingSettings(mode: .temporal).isTemporal)
    }

    func testConfigurationDerivesAndOverridesSampleCount() {
        // Default: AA mode derives from rasterSampleCount (no conflicting knobs).
        let derived = RenderConfiguration(rasterSampleCount: 2)
        XCTAssertEqual(derived.antiAliasing.mode, .msaa(2))
        // Explicit AA settings win and write back through rasterSampleCount (one source of truth).
        let explicit = RenderConfiguration(rasterSampleCount: 4, antiAliasing: RendererAntiAliasingSettings(mode: .msaa(2)))
        XCTAssertEqual(explicit.antiAliasing.mode, .msaa(2))
        XCTAssertEqual(explicit.rasterSampleCount, 2)
        let temporal = RenderConfiguration(antiAliasing: RendererAntiAliasingSettings(mode: .temporal))
        XCTAssertTrue(temporal.antiAliasing.isTemporal)
    }

    // MARK: - Jitter sequence

    /// Halton(2,3), centered, cycling over 8 frames — the documented sequence choice (matches the
    /// PT preview's jitter so both temporal lanes sample the pixel identically).
    func testJitterSequenceIsCenteredDistinctAndCyclic() {
        let length = MetalTemporalAAPass.jitterSequenceLength
        XCTAssertEqual(length, 8)
        var offsets: [SIMD2<Float>] = []
        for index in 0..<length {
            let offset = MetalTemporalAAPass.jitterOffset(index: index)
            XCTAssertGreaterThan(offset.x, -0.5)
            XCTAssertLessThan(offset.x, 0.5)
            XCTAssertGreaterThan(offset.y, -0.5)
            XCTAssertLessThan(offset.y, 0.5)
            offsets.append(offset)
        }
        // Distinct sub-pixel positions within a cycle; the cycle repeats exactly.
        for i in 0..<offsets.count {
            for j in (i + 1)..<offsets.count {
                XCTAssertNotEqual(offsets[i], offsets[j], "jitter points \(i) and \(j) must differ")
            }
        }
        XCTAssertEqual(MetalTemporalAAPass.jitterOffset(index: 8), offsets[0])
        XCTAssertEqual(MetalTemporalAAPass.jitterOffset(index: 13), offsets[5])
        // Centered: the cycle mean stays near the pixel center (low-discrepancy, not biased).
        let mean = offsets.reduce(SIMD2<Float>.zero, +) / Float(offsets.count)
        XCTAssertLessThan(abs(mean.x), 0.15)
        XCTAssertLessThan(abs(mean.y), 0.15)
    }

    // MARK: - Resolve pass (GPU, pass level)

    private struct Harness {
        let device: MTLDevice
        let queue: MTLCommandQueue
        let pass: MetalTemporalAAPass
    }

    private let size = 8

    private func makeHarness() throws -> Harness {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let library = try makeAtomicBaseLibrary(device: device)
        let pass = MetalTemporalAAPass(device: device)
        try pass.configure(library: library)
        return Harness(device: device, queue: queue, pass: pass)
    }

    /// Fills an rgba16Float texture from per-pixel RGBA values.
    private func makeColorTexture(_ harness: Harness, value: (Int, Int) -> SIMD4<Float>) throws -> MTLTexture {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba16Float, width: size, height: size, mipmapped: false)
        descriptor.usage = [.shaderRead]
        descriptor.storageMode = .private
        let texture = try XCTUnwrap(harness.device.makeTexture(descriptor: descriptor))
        var values = [Float16]()
        values.reserveCapacity(size * size * 4)
        for y in 0..<size {
            for x in 0..<size {
                let v = value(x, y)
                values.append(Float16(v.x)); values.append(Float16(v.y))
                values.append(Float16(v.z)); values.append(Float16(v.w))
            }
        }
        try blit(harness, values: values, bytesPerPixel: 8, to: texture)
        return texture
    }

    private func makeZeroMotionTexture(_ harness: Harness) throws -> MTLTexture {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rg16Float, width: size, height: size, mipmapped: false)
        descriptor.usage = [.shaderRead]
        descriptor.storageMode = .private
        let texture = try XCTUnwrap(harness.device.makeTexture(descriptor: descriptor))
        let values = [Float16](repeating: 0, count: size * size * 2)
        try blit(harness, values: values, bytesPerPixel: 4, to: texture)
        return texture
    }

    private func makeFlatDepthTexture(_ harness: Harness) throws -> MTLTexture {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float, width: size, height: size, mipmapped: false)
        descriptor.usage = [.shaderRead]
        descriptor.storageMode = .private
        let texture = try XCTUnwrap(harness.device.makeTexture(descriptor: descriptor))
        var values = [Float](repeating: 0.5, count: size * size)
        let bytesPerRow = size * MemoryLayout<Float>.stride
        let staging = try XCTUnwrap(harness.device.makeBuffer(
            bytes: &values, length: bytesPerRow * size, options: .storageModeShared))
        try blit(harness, staging: staging, bytesPerRow: bytesPerRow, to: texture)
        return texture
    }

    private func blit<T>(_ harness: Harness, values: [T], bytesPerPixel: Int, to texture: MTLTexture) throws {
        let bytesPerRow = size * bytesPerPixel
        let staging = try XCTUnwrap(values.withUnsafeBytes { bytes in
            harness.device.makeBuffer(bytes: bytes.baseAddress!, length: bytes.count, options: .storageModeShared)
        })
        try blit(harness, staging: staging, bytesPerRow: bytesPerRow, to: texture)
    }

    private func blit(_ harness: Harness, staging: MTLBuffer, bytesPerRow: Int, to texture: MTLTexture) throws {
        let cmd = try XCTUnwrap(harness.queue.makeCommandBuffer())
        let encoder = try XCTUnwrap(cmd.makeBlitCommandEncoder())
        encoder.copy(from: staging, sourceOffset: 0, sourceBytesPerRow: bytesPerRow,
                     sourceBytesPerImage: bytesPerRow * size,
                     sourceSize: MTLSize(width: size, height: size, depth: 1),
                     to: texture, destinationSlice: 0, destinationLevel: 0,
                     destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0))
        encoder.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
    }

    private func readPixel(_ harness: Harness, texture: MTLTexture, x: Int, y: Int) throws -> SIMD4<Float> {
        let bytesPerRow = texture.width * 8
        let buffer = try XCTUnwrap(harness.device.makeBuffer(length: bytesPerRow * texture.height, options: .storageModeShared))
        let cmd = try XCTUnwrap(harness.queue.makeCommandBuffer())
        let encoder = try XCTUnwrap(cmd.makeBlitCommandEncoder())
        encoder.copy(from: texture, sourceSlice: 0, sourceLevel: 0,
                     sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                     sourceSize: MTLSize(width: texture.width, height: texture.height, depth: 1),
                     to: buffer, destinationOffset: 0, destinationBytesPerRow: bytesPerRow,
                     destinationBytesPerImage: bytesPerRow * texture.height)
        encoder.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        let pointer = buffer.contents().bindMemory(to: Float16.self, capacity: texture.width * texture.height * 4)
        let base = (y * texture.width + x) * 4
        return SIMD4<Float>(Float(pointer[base]), Float(pointer[base + 1]),
                            Float(pointer[base + 2]), Float(pointer[base + 3]))
    }

    private func encodeResolve(
        _ harness: Harness, current: MTLTexture, motion: MTLTexture, depth: MTLTexture, feedback: Float = 0.9
    ) throws -> MTLTexture {
        let cmd = try XCTUnwrap(harness.queue.makeCommandBuffer())
        let resolved = try XCTUnwrap(harness.pass.encode(
            sceneColor: current, motion: motion, motionDepth: depth,
            width: size, height: size, feedback: feedback, commandBuffer: cmd))
        cmd.commit()
        cmd.waitUntilCompleted()
        return resolved
    }

    /// Invalid history (first frame / after invalidation) must pass the current frame through
    /// unblended — the restart contract every invalidation trigger relies on.
    func testFirstFramePassesCurrentThrough() throws {
        let harness = try makeHarness()
        let current = try makeColorTexture(harness) { _, _ in SIMD4<Float>(0.25, 0.5, 0.75, 1) }
        let motion = try makeZeroMotionTexture(harness)
        let depth = try makeFlatDepthTexture(harness)

        let resolved = try encodeResolve(harness, current: current, motion: motion, depth: depth)
        let pixel = try readPixel(harness, texture: resolved, x: 4, y: 4)
        XCTAssertEqual(pixel.x, 0.25, accuracy: 0.01)
        XCTAssertEqual(pixel.y, 0.5, accuracy: 0.01)
        XCTAssertEqual(pixel.z, 0.75, accuracy: 0.01)
    }

    /// A static frame sequence is a fixed point: blending identical current and history values
    /// must return the same value (no drift, no darkening).
    func testStaticSequenceIsAFixedPoint() throws {
        let harness = try makeHarness()
        let current = try makeColorTexture(harness) { _, _ in SIMD4<Float>(0.6, 0.3, 0.1, 1) }
        let motion = try makeZeroMotionTexture(harness)
        let depth = try makeFlatDepthTexture(harness)

        var resolved: MTLTexture?
        for _ in 0..<4 {
            resolved = try encodeResolve(harness, current: current, motion: motion, depth: depth)
        }
        let pixel = try readPixel(harness, texture: try XCTUnwrap(resolved), x: 3, y: 5)
        XCTAssertEqual(pixel.x, 0.6, accuracy: 0.01)
        XCTAssertEqual(pixel.y, 0.3, accuracy: 0.01)
        XCTAssertEqual(pixel.z, 0.1, accuracy: 0.01)
    }

    /// History blends where it fits the current neighborhood: a mid-gray history under a
    /// black/white checkerboard current stays (the neighborhood spans it), and the resolve
    /// converges toward the temporal mean instead of echoing the checkerboard — the actual
    /// anti-aliasing mechanism.
    func testHistoryBlendsWithinNeighborhoodBounds() throws {
        let harness = try makeHarness()
        let gray = try makeColorTexture(harness) { _, _ in SIMD4<Float>(0.5, 0.5, 0.5, 1) }
        let checker = try makeColorTexture(harness) { x, y in
            (x + y).isMultiple(of: 2) ? SIMD4<Float>(0, 0, 0, 1) : SIMD4<Float>(1, 1, 1, 1)
        }
        let motion = try makeZeroMotionTexture(harness)
        let depth = try makeFlatDepthTexture(harness)

        _ = try encodeResolve(harness, current: gray, motion: motion, depth: depth) // history = 0.5
        let resolved = try encodeResolve(harness, current: checker, motion: motion, depth: depth, feedback: 0.9)
        // A black checker pixel with 0.5 history: mix(0, 0.5, 0.9) = 0.45.
        let blackPixel = try readPixel(harness, texture: resolved, x: 4, y: 4)
        XCTAssertEqual(blackPixel.x, 0.45, accuracy: 0.02, "history within bounds must blend at the feedback rate")
        // A white checker pixel: mix(1, 0.5, 0.9) = 0.55.
        let whitePixel = try readPixel(harness, texture: resolved, x: 4, y: 5)
        XCTAssertEqual(whitePixel.x, 0.55, accuracy: 0.02)
    }

    /// Stale history far outside the current neighborhood must be clamped away — the ghosting /
    /// disocclusion rejection: a red history under a uniformly blue frame resolves to blue.
    func testStaleHistoryIsClampedAway() throws {
        let harness = try makeHarness()
        let red = try makeColorTexture(harness) { _, _ in SIMD4<Float>(1, 0, 0, 1) }
        let blue = try makeColorTexture(harness) { _, _ in SIMD4<Float>(0, 0, 1, 1) }
        let motion = try makeZeroMotionTexture(harness)
        let depth = try makeFlatDepthTexture(harness)

        _ = try encodeResolve(harness, current: red, motion: motion, depth: depth) // history = red
        let resolved = try encodeResolve(harness, current: blue, motion: motion, depth: depth, feedback: 0.98)
        let pixel = try readPixel(harness, texture: resolved, x: 4, y: 4)
        XCTAssertEqual(pixel.x, 0, accuracy: 0.02, "red ghost must be clamped out (r)")
        XCTAssertEqual(pixel.z, 1, accuracy: 0.02, "clamped history must resolve to the current blue (b)")
    }

    /// A frame at another scale takes the history over; one of another shape starts over.
    func testHistoryCarriesOnAcrossARenderScaleButNotAnotherShape() throws {
        let device = try makeHarness().device
        var history = TemporalHistoryTextures(format: .r16Float, usage: .shaderRead, label: "Test")

        _ = try XCTUnwrap(history.textures(width: 3024, height: 1704, device: device))
        XCTAssertNil(history.accumulated, "nothing accumulated yet")
        history.advance()
        let full = try XCTUnwrap(history.accumulated)

        for (width, height) in [(2570, 1448), (2117, 1193), (1814, 1022), (3024, 1704)] {
            let pair = try XCTUnwrap(history.textures(width: width, height: height, device: device))
            XCTAssertTrue(history.isValid, "\(width)")
            XCTAssertEqual(pair.write.width, width)
            XCTAssertEqual(pair.write.height, height)
            if width == 2570 { XCTAssertTrue(pair.read === full) }
            history.advance()
        }

        _ = history.textures(width: 3024, height: 1500, device: device)
        XCTAssertFalse(history.isValid)
    }

    /// `invalidateHistory` restarts accumulation: the next frame is a passthrough even though
    /// history exists.
    func testInvalidateHistoryRestartsAccumulation() throws {
        let harness = try makeHarness()
        let red = try makeColorTexture(harness) { _, _ in SIMD4<Float>(1, 0, 0, 1) }
        let gray = try makeColorTexture(harness) { _, _ in SIMD4<Float>(0.5, 0.5, 0.5, 1) }
        let motion = try makeZeroMotionTexture(harness)
        let depth = try makeFlatDepthTexture(harness)

        _ = try encodeResolve(harness, current: red, motion: motion, depth: depth)
        harness.pass.invalidateHistory()
        let resolved = try encodeResolve(harness, current: gray, motion: motion, depth: depth)
        let pixel = try readPixel(harness, texture: resolved, x: 2, y: 2)
        XCTAssertEqual(pixel.x, 0.5, accuracy: 0.01, "after invalidation the frame must pass through unblended")
    }

    // MARK: - Live path with TAA ON (zero-upload settle + idle contract)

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

    private func makeHostedView(size: CGFloat = 256) throws -> MTKView {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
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

    private func makeStaticScene() -> (scene: Scene, cameraNode: Node) {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.02, 0.03, 0.05)),
            ambientLight: .color(Vector3(0.05, 0.05, 0.06))
        ))
        let cameraNode = scene.addCamera(position: Vector3(0, 1.5, 6), lookAt: Vector3(0, 0.4, 0), fov: 55)
        scene.addLight(type: .directional, intensity: 1, rotation: Vector3(-0.9, 0.6, 0))
        for index in 0..<3 {
            scene.addMesh(
                name: "Mesh\(index)",
                mesh: index.isMultiple(of: 2) ? Primitives.sphere(radius: 0.45) : Primitives.cube(size: 0.8),
                material: BasicMaterial(color: Vector3(0.6, 0.5, 0.4)),
                position: Vector3(Float(index) * 1.2 - 1.2, 0.4, 0)
            )
        }
        return (scene, cameraNode)
    }

    @discardableResult
    private func renderFrame(
        renderer: MetalRenderer, scene: Scene, view: MTKView, driver: DrawDriver, timeout: TimeInterval = 15
    ) -> RendererStats {
        let frameDone = expectation(description: "frame completion")
        driver.onDraw = { [weak renderer] in
            renderer?.render(scene: scene, cameraOverride: nil) { _ in
                frameDone.fulfill()
            }
        }
        view.draw()
        wait(for: [frameDone], timeout: timeout)
        return renderer.stats
    }

    /// The static-scene settle contract must hold with TAA ON: rendered frames run the resolve
    /// (`usedTemporalAntiAliasing`, single-sample), and after warm-up there are **zero uploads**
    /// and no cache growth — TAA history/velocity are render targets, not uploads.
    func testLiveTemporalAAFramesSettleWithZeroUploads() throws {
        let view = try makeHostedView()
        let renderer = try MetalRenderer()
        renderer.antiAliasing = RendererAntiAliasingSettings(mode: .temporal)
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        renderer.collectsDetailedStats = true
        let driver = DrawDriver()
        view.delegate = driver
        let (scene, _) = makeStaticScene()

        for _ in 0..<8 {
            renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        }
        let settledCacheCount = renderer.stats.meshBufferCacheCount
        XCTAssertGreaterThan(settledCacheCount, 0)

        for frame in 0..<6 {
            let stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
            XCTAssertEqual(stats.frameStatus, .rendered, "frame \(frame)")
            XCTAssertTrue(stats.usedTemporalAntiAliasing, "TAA must run on frame \(frame)")
            XCTAssertEqual(stats.rasterSampleCount, 1, "TAA replaces MSAA (single-sample)")
            XCTAssertEqual(stats.meshUploadCount, 0, "TAA frame \(frame) uploaded meshes on a static scene")
            XCTAssertEqual(stats.textureUploadCount, 0, "TAA frame \(frame) uploaded textures on a static scene")
            XCTAssertEqual(stats.meshBufferCacheCount, settledCacheCount, "mesh cache grew under TAA")
        }
    }

    /// The on-demand idle contract with TAA ON: `wantsContinuousRendering` is a *bounded* settle
    /// window — true while history converges after a wake, **zero once converged** (the viewport
    /// idles), and re-armed by real motion (camera move), converging back to zero. Never armed by
    /// the mere existence of an in-flight frame (which would keep the viewport awake forever).
    /// A frame that changes only the lighting blends a tenth of the change into the history, so a
    /// settings switch looked unchanged until the camera moved. New render settings, environment or
    /// lights must re-arm the settle window, so the on-demand viewport keeps drawing until it shows.
    /// A host that rebuilds its model as a new scene gives the viewport the next frame of the same picture:
    /// accumulation carries on, or the whole viewport blinks with every edit. An unrelated scene cuts.
    func testAReplacedSceneCarriesAccumulationOn() throws {
        let view = try makeHostedView()
        let renderer = try MetalRenderer()
        renderer.antiAliasing = RendererAntiAliasingSettings(mode: .temporal)
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        let driver = DrawDriver()
        view.delegate = driver
        let loop = RenderLoop(renderer: renderer)
        func settle(_ scene: Scene) {
            for _ in 0..<20 where renderer.wantsContinuousRendering {
                renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
            }
        }

        let (scene, _) = makeStaticScene()
        loop.setScene(scene)
        renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        settle(scene)
        XCTAssertFalse(renderer.wantsContinuousRendering)

        let (rebuilt, _) = makeStaticScene()
        loop.replaceScene(rebuilt)
        renderFrame(renderer: renderer, scene: rebuilt, view: view, driver: driver)
        XCTAssertEqual(renderer.sceneCutCountForTesting, 0, "the history is kept")
        XCTAssertTrue(renderer.wantsContinuousRendering, "what changed settles in")
        settle(rebuilt)
        XCTAssertFalse(renderer.wantsContinuousRendering)

        let (other, _) = makeStaticScene()
        loop.setScene(other)
        renderFrame(renderer: renderer, scene: other, view: view, driver: driver)
        XCTAssertEqual(renderer.sceneCutCountForTesting, 1, "an unrelated scene starts over")
    }

    func testLightingChangesReArmTheSettleWindow() throws {
        let view = try makeHostedView()
        let renderer = try MetalRenderer()
        renderer.antiAliasing = RendererAntiAliasingSettings(mode: .temporal)
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        let driver = DrawDriver()
        view.delegate = driver
        let (scene, _) = makeStaticScene()
        func settle() {
            for _ in 0..<20 where renderer.wantsContinuousRendering {
                renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
            }
        }

        renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        settle()
        XCTAssertFalse(renderer.wantsContinuousRendering)

        var ambientOcclusion = renderer.ambientOcclusion
        ambientOcclusion.isEnabled.toggle()
        renderer.ambientOcclusion = ambientOcclusion
        renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertTrue(renderer.wantsContinuousRendering, "a settings switch must keep the viewport drawing")
        settle()

        scene.environment.ambientLight = .color(Vector3(0.2, 0.2, 0.2))
        renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertTrue(renderer.wantsContinuousRendering, "a new ambient must keep the viewport drawing")
        settle()

        let light = try XCTUnwrap(scene.root.children.compactMap { $0.getComponent(LightComponent.self) }.first)
        light.intensity = 2
        renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertTrue(renderer.wantsContinuousRendering, "a brighter light must keep the viewport drawing")
        settle()
        XCTAssertFalse(renderer.wantsContinuousRendering, "and it idles again once settled")
    }

    func testOnDemandIdleSettlesAndReArmsWithTemporalAAOn() throws {
        let view = try makeHostedView()
        let renderer = try MetalRenderer()
        renderer.antiAliasing = RendererAntiAliasingSettings(mode: .temporal)
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        let driver = DrawDriver()
        view.delegate = driver
        let (scene, cameraNode) = makeStaticScene()

        // First frame arms the settle window (fresh history is converging work).
        renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertTrue(renderer.wantsContinuousRendering,
                      "fresh TAA history must keep the on-demand viewport awake while it converges")

        // A static scene must settle to idle within the bounded window (12 settle frames + slack).
        var framesUntilIdle = 0
        for _ in 0..<20 {
            guard renderer.wantsContinuousRendering else { break }
            renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
            framesUntilIdle += 1
        }
        XCTAssertFalse(renderer.wantsContinuousRendering,
                       "a static scene must settle to zero within the bounded window (ran \(framesUntilIdle) frames)")

        // Idle is stable: further static frames must not re-arm the window.
        renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertFalse(renderer.wantsContinuousRendering, "a rendered static frame must not re-arm the settle window")

        // Real motion re-arms it...
        cameraNode.position = Vector3(0.4, 1.5, 6)
        renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertTrue(renderer.wantsContinuousRendering, "camera motion must re-arm the settle window")

        // ...and it converges back to zero once the camera stops.
        var framesUntilReIdle = 0
        for _ in 0..<20 {
            guard renderer.wantsContinuousRendering else { break }
            renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
            framesUntilReIdle += 1
        }
        XCTAssertFalse(renderer.wantsContinuousRendering,
                       "the window must settle back to zero after motion stops (ran \(framesUntilReIdle) frames)")
    }

    /// The default configuration must not run TAA: MSAA(4) frames report no temporal resolve —
    /// the byte-identical-goldens guarantee in live form.
    func testDefaultMSAAFramesDoNotRunTemporalAA() throws {
        let view = try makeHostedView()
        let renderer = try MetalRenderer()
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        let driver = DrawDriver()
        view.delegate = driver
        let (scene, _) = makeStaticScene()

        let stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertEqual(renderer.antiAliasing.mode, .msaa(renderer.rasterSampleCount))
        XCTAssertFalse(stats.usedTemporalAntiAliasing, "default MSAA frames must not touch the TAA path")
        XCTAssertFalse(renderer.wantsContinuousRendering, "MSAA realtime frames must not keep the viewport awake")
    }

    // MARK: - Helpers

    private func makeAtomicBaseLibrary(device: MTLDevice) throws -> MTLLibrary {
        for bundle in [Bundle(for: TemporalAntiAliasingTests.self), Bundle.main] {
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
