import AppKit
import Metal
import MetalKit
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
                renderer?.render(scene: scene, cameraOverride: nil) { frameDone.fulfill() }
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
        let names = Set(stats.passTimingsMilliseconds.map(\.name))
        XCTAssertTrue(names.contains("ssgi"), "ssgi pass must be visible in timings; got \(names)")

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

    /// Default-off proof on the live path: with SSGI disabled (or with MSAA), the chain never
    /// encodes, no injection texture exists, and no `ssgi` pass appears in the timings.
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
        let names = Set(stats.passTimingsMilliseconds.map(\.name))
        XCTAssertFalse(names.contains("ssgi"), "SSGI-off frames must not encode an ssgi pass")
    }
}
