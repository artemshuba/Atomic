import AppKit
import MetalKit
import XCTest
@testable import AtomicBase

/// An object highlight marks its objects' visible pixels, the same on any material, and touches nothing the
/// scene is lit with.
@MainActor
final class ObjectHighlightTests: XCTestCase {
    private final class DrawDriver: NSObject, MTKViewDelegate {
        var onDraw: (() -> Void)?
        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}
        func draw(in view: MTKView) { onDraw?() }
    }

    private static let side = 128

    private var window: NSWindow?

    override func tearDown() async throws {
        window?.contentView = nil
        window = nil
        try await super.tearDown()
    }

    /// A cube with a smaller one in front of its middle, both in unlit `color`.
    private static func scene(_ color: Vector3) -> (scene: Scene, camera: Node, cube: Node) {
        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0.1, 0.2, 0.3)), ambientLight: .none))
        let camera = scene.addCamera(position: Vector3(1.5, 1.5, 4), lookAt: .zero, fov: 40)
        scene.activeCamera = camera
        let cube = scene.addMesh(name: "Cube", mesh: Primitives.cube(size: 1.4),
                                 material: BasicMaterial(color: color, isEmissive: true, lightingEnabled: false))
        scene.addMesh(name: "In front", mesh: Primitives.cube(size: 0.3),
                      material: BasicMaterial(color: Vector3(0, 0, 1), isEmissive: true, lightingEnabled: false),
                      position: Vector3(0.75, 0.75, 2))
        return (scene, camera, cube)
    }

    /// An unshown view: the editor chrome is drawn only by a renderer attached to one.
    private func hostedView() throws -> MTKView {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let rect = NSRect(x: 0, y: 0, width: Self.side, height: Self.side)
        let view = MTKView(frame: rect, device: device)
        view.isPaused = true
        view.enableSetNeedsDisplay = false
        view.autoResizeDrawable = false
        view.drawableSize = rect.size
        let host = NSWindow(contentRect: rect, styleMask: [.borderless], backing: .buffered, defer: false)
        host.contentView = view
        window = host
        return view
    }

    private func image(_ subject: (scene: Scene, camera: Node, cube: Node), highlighted: Bool,
                       scale: Float = 1) async throws -> RenderedImage {
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        try renderer.attachTo(view: hostedView())
        renderer.rasterResolutionScale = scale
        if highlighted {
            renderer.objectHighlights = RendererObjectHighlightSettings(targetIDs: [RendererObjectID(node: subject.cube)],
                                                                        opacity: 0.2)
        }
        let side = CGFloat(Self.side)
        let image = await renderer.renderAccumulatedImage(scene: subject.scene, camera: subject.camera,
                                                          size: CGSize(width: side, height: side), frames: 2)
        return try XCTUnwrap(image)
    }

    private static func pixel(_ image: RenderedImage, _ x: Int, _ y: Int) -> [Int] {
        let offset = (y * image.width + x) * 4
        return image.rgba8Pixels[offset..<offset + 3].map(Int.init)
    }

    /// Every pixel of the object's inside is lifted (nothing flickers against its own depth), the object in
    /// front of it and the background are left as they were.
    func testHighlightCoversTheObjectsVisiblePixelsOnly() async throws {
        let subject = Self.scene(Vector3(0.8, 0.1, 0.1))
        for scale in [Float(1), 0.5] {
            let plain = try await image(subject, highlighted: false, scale: scale)
            let marked = try await image(subject, highlighted: true, scale: scale)
            var lifted = 0
            var missed = 0
            for y in 0..<Self.side {
                for x in 0..<Self.side {
                    let before = Self.pixel(plain, x, y)
                    let after = Self.pixel(marked, x, y)
                    let isCube = before[0] > 200 && before[2] < 110
                    if isCube {
                        if after[2] > before[2] + 10 { lifted += 1 } else { missed += 1 }
                    } else if before[2] > 250 || before == Self.pixel(plain, 2, 2) {
                        XCTAssertEqual(after, before, "scale \(scale), (\(x), \(y)) is not the object's")
                    }
                }
            }
            XCTAssertGreaterThan(lifted, 1500, "scale \(scale)")
            // An edge pixel may belong to what is next to the object.
            XCTAssertLessThan(Float(missed) / Float(lifted), scale == 1 ? 0.02 : 0.08, "scale \(scale)")
        }
    }

    /// The wash is a step to the eye: a dark object lifts visibly, and no less than a light one.
    func testDarkAndLightObjectsLiftAlike() async throws {
        func lift(_ grey: Float) async throws -> Int {
            let subject = Self.scene(Vector3(grey, grey, grey))
            let plain = try await image(subject, highlighted: false)
            let marked = try await image(subject, highlighted: true)
            // Grey is the object's alone here.
            let pixels = (0..<Self.side * Self.side).map { ($0 % Self.side, $0 / Self.side) }
            let grey = pixels.filter { x, y in Set(Self.pixel(plain, x, y)).count == 1 }
            let (x, y) = try XCTUnwrap(grey.isEmpty ? nil : grey[grey.count / 2])
            return Self.pixel(marked, x, y)[0] - Self.pixel(plain, x, y)[0]
        }

        let dark = try await lift(0.05)
        let light = try await lift(0.5)
        XCTAssertGreaterThan(dark, 25)
        XCTAssertGreaterThan(light, 15)
        XCTAssertGreaterThanOrEqual(dark, light)
    }

    /// A highlight coming and going leaves every cached shadow, the sky occlusion and the probes as they are.
    func testHighlightRecomputesNoLighting() throws {
        let view = try hostedView()
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        renderer.cacheStaticShadows = true
        renderer.ambientOcclusion.isEnabled = true
        var shadows = renderer.shadowSettings
        shadows.skyOcclusion = RendererSkyOcclusionSettings(isEnabled: true)
        renderer.shadowSettings = shadows

        let scene = Scene()
        scene.addCamera(position: Vector3(0, 2, 6), lookAt: .zero)
        let cube = scene.addMesh(name: "Cube", mesh: Primitives.cube(), material: BasicMaterial(color: Vector3(0.2, 0.2, 0.2)))
        scene.addMesh(name: "Floor", mesh: Primitives.cube(), position: Vector3(0, -0.6, 0), scale: Vector3(8, 0.1, 8))
        scene.addLight(type: .directional, intensity: 1, rotation: Vector3(-0.9, 0.6, 0))
        scene.addLight(name: "Point", type: .point, range: 10, castsShadows: true, position: Vector3(1, 3, 1))
        scene.addLight(name: "Spot", type: .spot, range: 10, castsShadows: true, position: Vector3(-1, 3, 1))

        let driver = DrawDriver()
        view.delegate = driver
        func frame() -> RendererStats {
            let done = expectation(description: "frame")
            driver.onDraw = { renderer.render(scene: scene, cameraOverride: nil) { _ in done.fulfill() } }
            view.draw()
            wait(for: [done], timeout: 15)
            return renderer.stats
        }
        func recomputed(_ stats: RendererStats) -> [Int] {
            [stats.pointShadowRerenderCount, stats.spotShadowRerenderCount, stats.skyOcclusionRedrawCount,
             stats.probeVolumeUpdateCycleCount, stats.iblPrepareCount]
        }

        for _ in 0..<6 { _ = frame() }
        let settled = frame()
        XCTAssertEqual(recomputed(settled), [0, 0, 0, 0, 0])

        for highlight in [RendererObjectHighlightSettings(targetIDs: [RendererObjectID(node: cube)]), nil] {
            renderer.objectHighlights = highlight
            let stats = frame()
            XCTAssertEqual(stats.frameStatus, .rendered)
            XCTAssertEqual(recomputed(stats), [0, 0, 0, 0, 0], highlight == nil ? "gone" : "shown")
            XCTAssertEqual(stats.shadowDrawCallCount, settled.shadowDrawCallCount)
        }

        cube.position = Vector3(0.5, 0, 0)
        XCTAssertNotEqual(recomputed(frame()), [0, 0, 0, 0, 0], "the test sees a recompute when there is one")
    }

    func testEmptyOrClearHighlightDrawsNothing() {
        let target = RendererObjectID(node: Node(name: "Target"))
        XCTAssertFalse(RendererObjectHighlightSettings().isVisible)
        XCTAssertFalse(RendererObjectHighlightSettings(targetIDs: [target], opacity: 0).isVisible)
        XCTAssertTrue(RendererObjectHighlightSettings(targetIDs: [target]).isVisible)
        XCTAssertEqual(RendererObjectHighlightSettings(targetIDs: [target], opacity: 4).opacity, 1)
    }
}
