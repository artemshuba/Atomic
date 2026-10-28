import AppKit
import MetalKit
import XCTest
@testable import AtomicBase

/// Coverage for the RT-preview particle composite (depth-aware post-composite over the traced image)
/// and the progressive-accumulation invariant that transient particles must not reset it.
///
/// Frames run through the live `MetalRenderer.render(scene:)` path against a real `MTKView` drawable
/// in path-tracer mode, matching the editor's `SceneView`. Pixel checks read back the presented
/// drawable (the view is created non-`framebufferOnly` so the texture is blittable).
@MainActor
final class ParticleRTCompositeTests: XCTestCase {
    /// A deterministic game-style ``ParticleSource``: a fixed burst of camera-facing squares at a
    /// world position, optionally animated by an externally-set frame index (so a "burst" changes
    /// every frame without any change to scene geometry, camera, lights, or materials).
    private final class BurstSource: Component, ParticleSource {
        weak var node: Node?
        var instanceCount: Int
        var color: Vector3
        var size: Float
        /// Animation phase; bumped per frame to move the particles (proving accumulation-no-reset).
        var phase: Float = 0

        init(instanceCount: Int, color: Vector3, size: Float) {
            self.instanceCount = instanceCount
            self.color = color
            self.size = size
        }

        func captureParticleBatch() -> ParticleBatchSnapshot? {
            guard instanceCount > 0, let origin = node?.worldPosition else { return nil }
            let side = max(1, Int(Double(instanceCount).squareRoot().rounded(.up)))
            var instances: [ParticleInstance] = []
            instances.reserveCapacity(instanceCount)
            for i in 0..<instanceCount {
                let row = Float(i / side) - Float(side) * 0.5
                let column = Float(i % side) - Float(side) * 0.5
                let jitter = sin(phase + Float(i)) * 0.02
                instances.append(ParticleInstance(
                    worldPosition: origin + Vector3(column * 0.06 + jitter, row * 0.06, 0),
                    size: size,
                    color: color,
                    alpha: 1
                ))
            }
            return ParticleBatchSnapshot(instances: instances, blendMode: .alpha, shape: .square)
        }
    }

    private final class DrawDriver: NSObject, MTKViewDelegate {
        var onDraw: ((MTKView) -> Void)?
        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}
        func draw(in view: MTKView) { onDraw?(view) }
    }

    private var window: NSWindow?

    override func tearDown() async throws {
        window?.contentView = nil
        window = nil
        try await super.tearDown()
    }

    private func makeHostedView(size: CGFloat = 256) throws -> MTKView {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let rect = NSRect(x: 0, y: 0, width: size, height: size)
        let view = MTKView(frame: rect, device: device)
        view.isPaused = true
        view.enableSetNeedsDisplay = false
        view.autoResizeDrawable = false
        view.framebufferOnly = false // allow blitting the presented drawable for pixel readback
        view.drawableSize = CGSize(width: size, height: size)
        let host = NSWindow(contentRect: rect, styleMask: [.borderless], backing: .buffered, defer: false)
        host.contentView = view
        window = host
        return view
    }

    private struct RenderedFrame {
        let stats: RendererStats
        let drawable: any CAMetalDrawable
    }

    /// Drives one async live frame, retaining the exact drawable acquired during this delegate call.
    /// The renderer completion means presentation work was queued; the drawable's presented handler is
    /// the GPU/display completion fence required before a deterministic readback from another queue.
    @discardableResult
    private func renderFrame(
        renderer: MetalRenderer,
        scene: Scene,
        view: MTKView,
        driver: DrawDriver,
        timeout: TimeInterval = 30
    ) throws -> RenderedFrame {
        let frameQueued = expectation(description: "frame queued")
        let framePresented = expectation(description: "frame presented")
        var renderedDrawable: (any CAMetalDrawable)?
        driver.onDraw = { [weak renderer] drawingView in
            guard let renderer else {
                XCTFail("renderer released before draw")
                frameQueued.fulfill()
                framePresented.fulfill()
                return
            }
            guard let drawable = drawingView.currentDrawable else {
                XCTFail("drawable unavailable during draw")
                frameQueued.fulfill()
                framePresented.fulfill()
                return
            }
            renderedDrawable = drawable
            drawable.addPresentedHandler { _ in
                framePresented.fulfill()
            }
            renderer.render(scene: scene, cameraOverride: nil) { outcome in
                XCTAssertEqual(outcome, .presented)
                frameQueued.fulfill()
            }
        }
        view.draw()
        wait(for: [frameQueued, framePresented], timeout: timeout)
        return RenderedFrame(
            stats: renderer.stats,
            drawable: try XCTUnwrap(renderedDrawable, "rendered drawable unavailable")
        )
    }

    /// Reads back the presented drawable into RGBA8 pixels (top-left origin).
    private func readbackDrawable(
        _ drawable: any CAMetalDrawable
    ) throws -> (pixels: [UInt8], width: Int, height: Int) {
        let texture = drawable.texture
        let device = texture.device
        guard let queue = device.makeCommandQueue() else {
            throw XCTSkip("no presented drawable to read back")
        }
        let width = texture.width
        let height = texture.height
        let bytesPerRow = width * 4
        guard let buffer = device.makeBuffer(length: bytesPerRow * height, options: .storageModeShared),
              let cmd = queue.makeCommandBuffer(),
              let blit = cmd.makeBlitCommandEncoder() else {
            throw XCTSkip("readback resources unavailable")
        }
        blit.copy(
            from: texture, sourceSlice: 0, sourceLevel: 0,
            sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
            sourceSize: MTLSize(width: width, height: height, depth: 1),
            to: buffer, destinationOffset: 0,
            destinationBytesPerRow: bytesPerRow, destinationBytesPerImage: bytesPerRow * height
        )
        blit.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        let raw = buffer.contents().bindMemory(to: UInt8.self, capacity: bytesPerRow * height)
        var pixels = [UInt8](repeating: 0, count: bytesPerRow * height)
        for i in 0..<(bytesPerRow * height) { pixels[i] = raw[i] }
        // Drawable formats are commonly BGRA; normalize to RGBA by swizzling if needed.
        if texture.pixelFormat == .bgra8Unorm || texture.pixelFormat == .bgra8Unorm_srgb {
            var i = 0
            while i < pixels.count {
                pixels.swapAt(i, i + 2)
                i += 4
            }
        }
        return (pixels, width, height)
    }

    private func pixel(_ px: (pixels: [UInt8], width: Int, height: Int), x: Int, y: Int)
        -> (r: Int, g: Int, b: Int, a: Int) {
        let index = (y * px.width + x) * 4
        return (Int(px.pixels[index]), Int(px.pixels[index + 1]), Int(px.pixels[index + 2]), Int(px.pixels[index + 3]))
    }

    private func makePTRenderer(view: MTKView) throws -> MetalRenderer {
        let renderer = try MetalRenderer()
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        renderer.collectsDetailedStats = true
        renderer.renderMode = .pathTracer
        return renderer
    }

    // MARK: - Composite presence + depth occlusion

    /// A particle burst in front of the scene renders in the RT preview (bright particle color appears
    /// over the traced image), and the same burst placed behind a wall is occluded (the wall pixels do
    /// not take the particle color) — proving the composite depth-tests against the traced-scene depth.
    func testPTPreviewCompositesParticlesWithDepthOcclusion() throws {
        let view = try makeHostedView(size: 128)
        let renderer = try makePTRenderer(view: view)
        let driver = DrawDriver()
        view.delegate = driver

        func makeScene(particlesBehindWall: Bool) -> Scene {
            let scene = Scene(environment: SceneEnvironment(
                background: .color(Vector3(0, 0, 0), colorEncoding: .linear),
                ambientLight: .color(Vector3(0.3, 0.3, 0.3))
            ))
            _ = scene.addCamera(position: Vector3(0, 0, 6), lookAt: .zero, fov: 50)
            scene.addLight(type: .directional, intensity: 2, rotation: Vector3(-0.4, 0.2, 0))
            // A large wall quad at z=0 blocking the camera's view of anything behind it.
            scene.addMesh(
                name: "Wall",
                mesh: Primitives.cube(size: 1),
                material: BasicMaterial(color: Vector3(0.5, 0.5, 0.5)),
                position: Vector3(0, 0, 0),
                scale: Vector3(4, 4, 0.2)
            )
            // Particles are bright green. In front: z=+2 (between wall and camera). Behind: z=-2.
            let node = scene.addNode(
                name: "Burst",
                position: Vector3(0, 0, particlesBehindWall ? -2 : 2)
            )
            node.addComponent(BurstSource(instanceCount: 400, color: Vector3(0, 8, 0), size: 0.35))
            return scene
        }

        // Particles in front of the wall: converge a few PT samples, then read the center pixel. The
        // wall is neutral grey, so a green-dominant center means the (green) particles composited.
        let frontScene = makeScene(particlesBehindWall: false)
        var frontFrame: RenderedFrame?
        for _ in 0..<4 {
            frontFrame = try renderFrame(renderer: renderer, scene: frontScene, view: view, driver: driver)
        }
        let front = try readbackDrawable(XCTUnwrap(frontFrame).drawable)
        let frontCenter = pixel(front, x: 64, y: 64)
        XCTAssertGreaterThan(frontCenter.g, 120, "particles in front should tint the center green")
        let frontGreenDominance = frontCenter.g - max(frontCenter.r, frontCenter.b)
        XCTAssertGreaterThan(frontGreenDominance, 40, "front center should be green-dominant (particles on top)")

        // Same burst moved behind the wall: the wall must occlude it. The wall is neutral grey, so the
        // center should lose its green dominance (it is now wall, not particle).
        let behindScene = makeScene(particlesBehindWall: true)
        var behindFrame: RenderedFrame?
        for _ in 0..<4 {
            behindFrame = try renderFrame(renderer: renderer, scene: behindScene, view: view, driver: driver)
        }
        let behind = try readbackDrawable(XCTUnwrap(behindFrame).drawable)
        let behindCenter = pixel(behind, x: 64, y: 64)
        let behindGreenDominance = behindCenter.g - max(behindCenter.r, behindCenter.b)
        XCTAssertLessThan(behindGreenDominance, 20,
                          "particles behind the wall must be occluded (center should be neutral wall, not green)")
        XCTAssertLessThan(behindGreenDominance, frontGreenDominance - 30,
                          "occluded center must be markedly less green than the in-front center")
    }

    // MARK: - Accumulation-no-reset

    /// Progressive accumulation must keep growing across frames while a particle burst animates: the
    /// particles composite in the chrome buffer and never enter the traced snapshot, so the PT sample
    /// count monotonically increases even though the burst moves every frame.
    func testPTPreviewParticleAnimationDoesNotResetAccumulation() throws {
        let view = try makeHostedView(size: 128)
        let renderer = try makePTRenderer(view: view)
        let driver = DrawDriver()
        view.delegate = driver

        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.02, 0.02, 0.03)),
            ambientLight: .color(Vector3(0.2, 0.2, 0.2))
        ))
        _ = scene.addCamera(position: Vector3(0, 0, 6), lookAt: .zero, fov: 50)
        scene.addLight(type: .directional, intensity: 2, rotation: Vector3(-0.4, 0.2, 0))
        scene.addMesh(
            name: "Box",
            mesh: Primitives.cube(size: 1),
            material: BasicMaterial(color: Vector3(0.6, 0.4, 0.3)),
            position: .zero
        )
        let node = scene.addNode(name: "Burst", position: Vector3(0, 0, 2))
        let burst = BurstSource(instanceCount: 300, color: Vector3(4, 2, 0), size: 0.2)
        node.addComponent(burst)

        // Warm-up frame (first frame resets by definition), then confirm the sample count climbs.
        try renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        var previousSampleCount = renderer.stats.pathTracerSampleCount
        var sawGrowth = false
        for frame in 1...6 {
            burst.phase = Float(frame) * 0.7 // animate the burst every frame
            let stats = try renderFrame(renderer: renderer, scene: scene, view: view, driver: driver).stats
            XCTAssertEqual(stats.frameStatus, .rendered, "PT frame \(frame) status: \(stats.frameStatus)")
            XCTAssertGreaterThanOrEqual(
                stats.pathTracerSampleCount, previousSampleCount,
                "animating particles must not reset PT accumulation (frame \(frame))")
            if stats.pathTracerSampleCount > previousSampleCount { sawGrowth = true }
            XCTAssertGreaterThan(stats.particleInstanceCount, 0, "particles should composite in PT frame \(frame)")
            previousSampleCount = stats.pathTracerSampleCount
        }
        XCTAssertTrue(sawGrowth, "PT accumulation should progress across frames with a static scene")
    }
}
