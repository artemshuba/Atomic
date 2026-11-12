import AppKit
import MetalKit
import XCTest
@testable import AtomicBase

/// GPU cost of forward lighting with the camera **inside** a lit interior — the shape
/// screen-space light tiles once degenerated for: nearby
/// lights' range boxes straddle the eye plane and were binned into every tile.
///
/// A 30 × 30 m hall with a 3 m ceiling, 121 ceiling point lights on a 3 m grid (range 6 m, four of
/// them shadow-casting) and 25 pillars. Two camera poses at eye height: looking across the hall, and
/// standing near a wall. Prints the median whole-frame GPU time per pose; it asserts nothing about
/// time (a clock is not a pass/fail signal). Compare revisions with
/// interleaved runs of this test on the same machine.
///
/// Opt-in and Release only:
///
///     ATOMIC_LIGHT_CULLING_PERF=1 swift test -c release --filter ForwardLightCullingCostTests
///
/// `ATOMIC_LIGHT_CULLING_SCALE=2` measures at 3840 × 2160.
@MainActor
final class ForwardLightCullingCostTests: XCTestCase {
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

    func testInteriorHallForwardLightingGPUTime() throws {
        #if DEBUG
        throw XCTSkip("Release only: a -Onone timing is not a signal")
        #else
        guard ProcessInfo.processInfo.environment["ATOMIC_LIGHT_CULLING_PERF"] == "1" else {
            throw XCTSkip("Set ATOMIC_LIGHT_CULLING_PERF=1 to measure")
        }
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }

        // `ATOMIC_LIGHT_CULLING_SCALE=2` renders at 3840 × 2160: a light frame at 1080p leaves the GPU
        // idle between the synchronously driven frames, and its clock drops, which shows up as noise.
        let scale = Int(ProcessInfo.processInfo.environment["ATOMIC_LIGHT_CULLING_SCALE"] ?? "1") ?? 1
        let width = 1920 * max(1, scale)
        let height = 1080 * max(1, scale)
        let view = makeLiveView(device: device, width: width, height: height)
        let renderer = try MetalRenderer()
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        let driver = DrawDriver()
        view.delegate = driver

        let (scene, camera) = makeHall()
        let poses: [(name: String, position: Vector3, target: Vector3)] = [
            ("across-hall", Vector3(0, 1.6, 6), Vector3(0, 1.4, -10)),
            ("near-wall", Vector3(-12.5, 1.6, -3), Vector3(-15, 1.5, -3.5)),
        ]
        for pose in poses {
            camera.position = pose.position
            camera.lookAt(target: pose.target)
            for _ in 0..<12 {
                renderOneFrame(renderer: renderer, scene: scene, view: view, driver: driver)
            }
            var samples: [Double] = []
            for _ in 0..<60 {
                let stats = renderOneFrame(renderer: renderer, scene: scene, view: view, driver: driver)
                samples.append(stats.gpuFrameTimeSeconds * 1000)
            }
            samples.sort()
            let median = samples[samples.count / 2]
            let p10 = samples[samples.count / 10]
            let p90 = samples[samples.count * 9 / 10]
            print(String(format: "LIGHTCULL: pose=%@ gpuMedianMs=%.3f p10=%.3f p90=%.3f lights=%d",
                         pose.name, median, p10, p90, renderer.stats.lightCount))
        }
        #endif
    }

    // MARK: - Fixture

    private func makeHall() -> (Scene, Node) {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.02, 0.02, 0.025)),
            ambientLight: .color(Vector3(0.02, 0.02, 0.02))))
        let camera = scene.addCamera(position: Vector3(0, 1.6, 6), lookAt: Vector3(0, 1.4, -10), fov: 60)
        let floor = BasicMaterial(color: Vector3(0.55, 0.52, 0.48), roughness: 0.6)
        let wall = BasicMaterial(color: Vector3(0.75, 0.74, 0.7), roughness: 0.8)
        scene.addMesh(name: "Floor", mesh: Primitives.cube(size: 1), material: floor,
                      position: Vector3(0, -0.05, 0), scale: Vector3(30, 0.1, 30))
        scene.addMesh(name: "Ceiling", mesh: Primitives.cube(size: 1), material: wall,
                      position: Vector3(0, 3.05, 0), scale: Vector3(30, 0.1, 30))
        for (index, placement) in [
            (Vector3(0, 1.5, -15), Vector3(30, 3, 0.2)), (Vector3(0, 1.5, 15), Vector3(30, 3, 0.2)),
            (Vector3(-15, 1.5, 0), Vector3(0.2, 3, 30)), (Vector3(15, 1.5, 0), Vector3(0.2, 3, 30)),
        ].enumerated() {
            scene.addMesh(name: "Wall\(index)", mesh: Primitives.cube(size: 1), material: wall,
                          position: placement.0, scale: placement.1)
        }
        for ix in -2...2 {
            for iz in -2...2 {
                scene.addMesh(name: "Pillar\(ix)_\(iz)", mesh: Primitives.cube(size: 1), material: wall,
                              position: Vector3(Float(ix) * 6 + 1.5, 1.5, Float(iz) * 6 + 1.5),
                              scale: Vector3(0.5, 3, 0.5))
            }
        }
        for ix in -5...5 {
            for iz in -5...5 {
                let shadowed = abs(ix) <= 1 && iz >= 0 && iz <= 1 && (ix + iz) % 2 == 0
                scene.addLight(type: .point, color: Vector3(1, 0.9, 0.8), intensity: 1.5, range: 6,
                               castsShadows: shadowed,
                               position: Vector3(Float(ix) * 3, 2.7, Float(iz) * 3))
            }
        }
        return (scene, camera)
    }

    // MARK: - Live frame driving

    @discardableResult
    private func renderOneFrame(
        renderer: MetalRenderer, scene: Scene, view: MTKView, driver: DrawDriver
    ) -> RendererStats {
        let frameDone = expectation(description: "frame")
        driver.onDraw = { [weak renderer] in
            renderer?.render(scene: scene, cameraOverride: nil) { _ in frameDone.fulfill() }
        }
        view.draw()
        wait(for: [frameDone], timeout: 30)
        return renderer.stats
    }

    private func makeLiveView(device: MTLDevice, width: Int, height: Int) -> MTKView {
        let rect = NSRect(x: 0, y: 0, width: width, height: height)
        let view = MTKView(frame: rect, device: device)
        view.isPaused = true
        view.enableSetNeedsDisplay = false
        view.autoResizeDrawable = false
        view.drawableSize = CGSize(width: width, height: height)
        let host = NSWindow(contentRect: rect, styleMask: [.borderless], backing: .buffered, defer: false)
        host.contentView = view
        window = host
        return view
    }
}
