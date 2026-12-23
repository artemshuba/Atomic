import AppKit
import MetalKit
import XCTest
import Synchronization
@testable import AtomicBase

/// Automated coverage for the *live* frame path — `MetalRenderer.render(scene:)` against a real
/// `MTKView` drawable, including the async render worker, frames-in-flight throttle, and
/// present/commit — which previously only manual editor runs exercised.
///
/// The settle assertions encode the "Regression Triggers" contract
/// as machine checks:
///   - `Status` must be `rendered`;
///   - `Uploads` / `Tex Uploads` must be 0 after warm-up on a static scene;
///   - renderer cache counts must not grow on a static scene.
///
/// Frames are driven through an `MTKViewDelegate` inside `view.draw()` — the same call shape the
/// editor's `SceneView` uses — with each frame's completion awaited before the next draw, so every
/// asserted frame is a real (non-coalesced) frame.
@MainActor
final class LiveRenderPathSmokeTests: XCTestCase {
    private final class DrawDriver: NSObject, MTKViewDelegate {
        var onDraw: (() -> Void)?
        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}
        func draw(in view: MTKView) { onDraw?() }
    }

    /// Seconds a test waits for a surface shadow bake, its kernels compiling first on a cold Metal cache.
    private static let bakeTimeout: TimeInterval = 20
    /// Rays the surface atlas may trace in one live frame: its largest budget, at a light's 16 rays per texel.
    private static let maximumLiveRayCount = MetalSurfaceShadowCache.initialTexelsPerFrame
        * Int(SurfaceShadowTraceBudget.maximumScale) * 16

    private var window: NSWindow?

    // `async` so the override inherits the class's `@MainActor` isolation (a sync `tearDown` override is
    // nonisolated and can't touch the main-actor-isolated `window`).
    override func tearDown() async throws {
        window?.contentView = nil
        window = nil
        try await super.tearDown()
    }

    private func makeHostedView(size: CGFloat = 512) throws -> MTKView {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let rect = NSRect(x: 0, y: 0, width: size, height: size)
        let view = MTKView(frame: rect, device: device)
        view.isPaused = true
        view.enableSetNeedsDisplay = false
        view.autoResizeDrawable = false
        view.drawableSize = CGSize(width: size, height: size)
        // Host in an (unshown) window so the layer has a proper backing context.
        let host = NSWindow(contentRect: rect, styleMask: [.borderless], backing: .buffered, defer: false)
        host.contentView = view
        window = host
        return view
    }

    private func makeStaticScene(meshCount: Int = 4) -> Scene {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.02, 0.03, 0.05)),
            ambientLight: .color(Vector3(0.05, 0.05, 0.06))
        ))
        _ = scene.addCamera(position: Vector3(0, 1.5, 6), lookAt: Vector3(0, 0.4, 0), fov: 55)
        scene.addLight(type: .directional, intensity: 1, rotation: Vector3(-0.9, 0.6, 0))
        scene.addLight(type: .point, intensity: 0.6, range: 12, position: Vector3(2, 2, 2))

        for index in 0..<meshCount {
            let material = BasicMaterial(color: Vector3(0.6, 0.5 + 0.1 * Float(index % 3), 0.4))
            material.roughness = 0.2 + 0.2 * Float(index % 4)
            material.metallic = index.isMultiple(of: 2) ? 0.9 : 0.0
            scene.addMesh(
                name: "Mesh\(index)",
                mesh: index.isMultiple(of: 2) ? Primitives.sphere(radius: 0.45) : Primitives.cube(size: 0.8),
                material: material,
                position: Vector3(Float(index) * 1.2 - Float(meshCount - 1) * 0.6, 0.4, 0)
            )
        }
        scene.addMesh(
            name: "Floor",
            mesh: Primitives.cube(size: 1),
            material: BasicMaterial(color: Vector3(0.35, 0.35, 0.38)),
            position: Vector3(0, -0.55, 0),
            scale: Vector3(10, 0.1, 10),
            castsShadows: false
        )
        return scene
    }

    /// Renders exactly one real frame (completion awaited) and returns the published stats.
    @discardableResult
    private func renderFrame(
        renderer: MetalRenderer,
        scene: Scene,
        view: MTKView,
        driver: DrawDriver,
        timeout: TimeInterval = 15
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

    /// Draws live frames until every shader material on screen draws its own pipeline, and returns the last one's stats.
    @discardableResult
    private func renderUntilShaderMaterialsAreReady(
        renderer: MetalRenderer, scene: Scene, view: MTKView, driver: DrawDriver, timeout: TimeInterval = 15
    ) -> RendererStats {
        let deadline = Date(timeIntervalSinceNow: timeout)
        var stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        while renderer.hasPendingShaderMaterialPipelines, Date() < deadline {
            Thread.sleep(forTimeInterval: 0.005)
            stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        }
        XCTAssertFalse(renderer.hasPendingShaderMaterialPipelines, "the pipelines must land")
        return stats
    }

    // MARK: - Static-scene settle contract (live raster path)

    func testSurfaceShadowFadeReversesAndFinishes() {
        typealias Transition = MetalSurfaceShadowCache.Transition
        var fade = Transition()
        let fadeIn = Transition.fadeInDuration
        let fadeOut = Transition.fadeOutDuration
        XCTAssertEqual(fade.fadeIn(at: 1), 0)
        // Halfway in, the smoothstep is at its midpoint too.
        XCTAssertEqual(fade.fadeIn(at: 1 + fadeIn / 2), 0.5, accuracy: 0.001)
        // A reversal starts from where the fade in stood, then halves that level: 0.25 eases to 0.15625.
        XCTAssertEqual(fade.fadeOut(at: 2), 0.5, accuracy: 0.001)
        XCTAssertEqual(fade.fadeOut(at: 2 + fadeOut / 2), 0.15625, accuracy: 0.001)
        XCTAssertEqual(fade.fadeOut(at: 2 + fadeOut), 0)
        XCTAssertEqual(fade.fadeIn(at: 3), 0)
        XCTAssertEqual(fade.fadeIn(at: 3 + fadeIn + 0.01), 1)
    }

    /// A moved caster re-traces only the atlas texels whose light it can change, never letting the maps take the
    /// whole atlas over, and leaves the atlas as a full trace of the new scene would.
    func testMovedCasterUpdatesTheSurfaceShadowAtlasLocally() throws {
        guard MTLCreateSystemDefaultDevice()?.supportsRaytracing == true else { throw XCTSkip("No hardware RT") }
        let view = try makeHostedView(size: 128)
        let driver = DrawDriver()
        view.delegate = driver
        func makeScene(boxX: Float) -> (scene: Scene, box: Node) {
            let scene = Scene()
            scene.addCamera(position: Vector3(0, 3, 5), lookAt: .zero)
            scene.addMesh(name: "Floor", mesh: Primitives.plane(width: 8, depth: 8).withLightmapCharts(),
                          material: BasicMaterial())
            let box = scene.addMesh(name: "Box", mesh: Primitives.cube(size: 0.6), material: BasicMaterial())
            box.position = Vector3(boxX, 0.3, 0)
            let other = scene.addMesh(name: "Other", mesh: Primitives.cube(size: 0.5), material: BasicMaterial())
            other.position = Vector3(2.5, 0.3, 2.5)
            scene.addLight(type: .directional, intensity: 1, castsShadows: true, shadowTechnique: .rayTraced,
                           rotation: Vector3(-0.9, 0.4, 0))
            scene.addLight(type: .point, intensity: 1, range: 8, castsShadows: true,
                           shadowTechnique: .rayTraced, position: Vector3(0, 2, 0))
            return (scene, box)
        }
        func makeRenderer() throws -> MetalRenderer {
            let renderer = try MetalRenderer()
            try renderer.attachTo(view: view)
            renderer.updateDrawableSize(to: view.drawableSize)
            renderer.shadowSettings.cachesRayTracedShadowsOnSurfaces = true
            return renderer
        }
        // By time, not frames: the atlas is laid out and its texels picked on a background queue, which a busy
        // machine can hold back for many frames.
        func settle(_ renderer: MetalRenderer, _ scene: Scene, each: (RendererStats) -> Void = { _ in }) {
            let deadline = Date().addingTimeInterval(30)
            while Date() < deadline {
                let stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
                each(stats)
                if !stats.surfaceShadowBakePending { return }
            }
            XCTFail("The surface shadow atlas never settled")
        }

        let renderer = try makeRenderer()
        defer { renderer.teardown() }
        let (scene, box) = makeScene(boxX: -1)
        var fullRays = 0
        settle(renderer, scene) { fullRays += $0.rayTracedShadowRayCount }
        XCTAssertGreaterThan(fullRays, 0)

        box.position.x = -0.4
        var retraced = 0
        var sawRegions = false
        var layerBakes = 0
        settle(renderer, scene) { stats in
            retraced += stats.surfaceShadowRetracedTexelCount
            layerBakes += stats.surfaceShadowLayerBakeCount
            sawRegions = sawRegions || stats.surfaceShadowRegionCount > 0
            XCTAssertEqual(stats.rayTracedShadowLightCount, 2, "the maps took the whole atlas over")
        }
        XCTAssertTrue(sawRegions)
        XCTAssertEqual(layerBakes, 0)
        XCTAssertGreaterThan(retraced, 0)
        XCTAssertLessThan(retraced * 16, fullRays / 2, "a local update traced most of the atlas")
        let settled = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertEqual(settled.rayTracedShadowLightCount, 2)
        XCTAssertEqual(settled.surfaceShadowRegionCount, 0)
        let updated = try XCTUnwrap(try atlasBytes(renderer))

        let fresh = try makeRenderer()
        defer { fresh.teardown() }
        let moved = makeScene(boxX: -0.4)
        settle(fresh, moved.scene)
        let traced = try XCTUnwrap(try atlasBytes(fresh))
        XCTAssertEqual(updated.count, traced.count)
        let differing = zip(updated, traced).filter { abs(Int($0) - Int($1)) > 2 }.count
        XCTAssertLessThan(differing, max(1, traced.count / 2000), "\(differing) of \(traced.count) texels differ")
    }

    /// The lights' layers show as soon as they are traced, before the sky's, which costs far more; and a light that
    /// changes takes the maps back for itself alone: the sky stays.
    func testTheSkyLayerComesAndStaysApartFromTheLights() throws {
        guard MTLCreateSystemDefaultDevice()?.supportsRaytracing == true else { throw XCTSkip("No hardware RT") }
        let view = try makeHostedView(size: 128)
        let driver = DrawDriver()
        view.delegate = driver
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        renderer.shadowSettings.cachesRayTracedShadowsOnSurfaces = true
        renderer.shadowSettings.interiorDaylight.tracesSkyOnSurfaces = true
        let scene = Scene()
        scene.addCamera(position: Vector3(0, 5, 8), lookAt: .zero)
        scene.addMesh(name: "Floor", mesh: Primitives.plane(width: 20, depth: 20).withLightmapCharts(),
                      material: BasicMaterial())
        scene.addMesh(name: "Box", mesh: Primitives.cube(size: 1), material: BasicMaterial())
        let sun = scene.addLight(type: .directional, intensity: 1, castsShadows: true, shadowTechnique: .rayTraced,
                                 rotation: Vector3(-0.9, 0.4, 0))

        func settle(_ each: (RendererStats) -> Void) {
            let deadline = Date().addingTimeInterval(30)
            while Date() < deadline {
                let stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
                each(stats)
                if !renderer.isSurfaceShadowAtlasChanging { return }
            }
            XCTFail("The surface atlas never settled")
        }

        var lightsAlone = 0
        var arriving = [Float]()
        settle { stats in
            if stats.rayTracedShadowLightCount == 1, stats.surfaceSkyWeight == 0 { lightsAlone += 1 }
            if stats.surfaceSkyWeight > 0 { arriving.append(stats.surfaceSkyWeight) }
        }
        XCTAssertGreaterThan(lightsAlone, 0, "the lights waited for the sky")
        XCTAssertEqual(arriving, arriving.sorted())
        XCTAssertEqual(arriving.last, 1)
        XCTAssertTrue(arriving.contains { $0 < 1 }, "the sky came in at once")

        sun.rotation.y += 0.4
        var mapFrames = 0
        settle { stats in
            XCTAssertEqual(stats.surfaceSkyWeight, 1, "the sky left with the sun's shadows")
            if stats.rayTracedShadowLightCount == 0 { mapFrames += 1 }
        }
        XCTAssertGreaterThan(mapFrames, 0)

        renderer.shadowSettings.isPreviewingLightChange = true
        sun.rotation.y += 0.4
        let preview = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertEqual(preview.surfaceSkyWeight, 1)
        XCTAssertEqual(preview.rayTracedShadowLightCount, 0)
        XCTAssertEqual(preview.rayTracedShadowRayCount, 0)
    }

    /// A room that comes to see another opening has its own sky traced again, and only it: the lights' layers and the
    /// other room's sky stay, and the layer comes out as a whole trace leaves it.
    func testAnOpeningOneRoomComesToSeeTracesThatRoomsSkyAlone() throws {
        guard MTLCreateSystemDefaultDevice()?.supportsRaytracing == true else { throw XCTSkip("No hardware RT") }
        let view = try makeHostedView(size: 128)
        let driver = DrawDriver()
        view.delegate = driver
        let scene = Scene()
        scene.addCamera(position: Vector3(0, 5, 8), lookAt: .zero)
        scene.addMesh(name: "Floor", mesh: Primitives.plane(width: 8, depth: 8).withLightmapCharts(),
                      material: BasicMaterial())
        scene.addLight(type: .directional, intensity: 1, castsShadows: true, shadowTechnique: .rayTraced,
                       rotation: Vector3(-0.9, 0.4, 0))

        // Two rooms over the floor's halves, and an opening at each end.
        let side = 8
        let cells = (0..<side * side).map { index in
            RendererRoomLightGrid.Cell(bounce: .zero, skyShare: 0.1, room: index % side < side / 2 ? 0 : 1)
        }
        let rooms = RendererRoomLightGrid(origin: SIMD2(-4, -4), cellSize: 1, columns: side, rows: side,
                                          floorHeight: -1, ceilingHeight: 3, cells: cells)
        let portals = [Float(-4), 4].map {
            RendererSkyPortal(center: Vector3($0, 1.25, 0), normal: Vector3(1, 0, 0), widthAxis: Vector3(0, 0, 1),
                              width: 4, height: 2.5)
        }
        func makeRenderer(roomPortals: [[Int]]) throws -> MetalRenderer {
            let renderer = try MetalRenderer()
            try renderer.attachTo(view: view)
            renderer.updateDrawableSize(to: view.drawableSize)
            renderer.shadowSettings.cachesRayTracedShadowsOnSurfaces = true
            renderer.shadowSettings.interiorDaylight = RendererInteriorDaylightSettings(
                tracesSkyOnSurfaces: true, rooms: rooms, portals: portals, roomPortals: roomPortals)
            return renderer
        }
        func settle(_ renderer: MetalRenderer, each: (RendererStats) -> Void = { _ in }) {
            let deadline = Date().addingTimeInterval(30)
            while Date() < deadline {
                let stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
                each(stats)
                if !stats.surfaceShadowBakePending, !renderer.isSurfaceShadowAtlasChanging { return }
            }
            XCTFail("The surface atlas never settled")
        }

        let renderer = try makeRenderer(roomPortals: [[0], [1]])
        defer { renderer.teardown() }
        settle(renderer)
        let before = try XCTUnwrap(try atlasBytes(renderer))

        renderer.shadowSettings.interiorDaylight.roomPortals = [[0, 1], [1]]
        var retraced = 0
        settle(renderer) { stats in
            retraced += stats.surfaceShadowRetracedTexelCount
            XCTAssertEqual(stats.rayTracedShadowLightCount, 1, "the maps took the sun over")
            XCTAssertEqual(stats.surfaceSkyWeight, 1, "the sky left while it was traced")
            XCTAssertEqual(stats.surfaceShadowLayerBakeCount, 0)
        }
        XCTAssertGreaterThan(retraced, 0)
        XCTAssertLessThan(retraced, before.count / 2 * 3 / 4, "more than the one room was traced")
        let updated = try XCTUnwrap(try atlasBytes(renderer))
        XCTAssertNotEqual(updated, before)

        let fresh = try makeRenderer(roomPortals: [[0, 1], [1]])
        defer { fresh.teardown() }
        settle(fresh)
        XCTAssertEqual(updated, try XCTUnwrap(try atlasBytes(fresh)))
    }

    /// A live edit that gives a room another sky and another bounce eases both in, with fades on; off, both are there
    /// at once.
    func testTheRoomsLightEasesFromOneEditToTheNext() throws {
        guard MTLCreateSystemDefaultDevice()?.supportsRaytracing == true else { throw XCTSkip("No hardware RT") }
        let view = try makeHostedView(size: 128)
        let driver = DrawDriver()
        view.delegate = driver
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        let scene = Scene()
        scene.addCamera(position: Vector3(0, 5, 8), lookAt: .zero)
        scene.addMesh(name: "Floor", mesh: Primitives.plane(width: 8, depth: 8).withLightmapCharts(),
                      material: BasicMaterial())

        func daylight(bounce: Float, portals: [Int]) -> RendererInteriorDaylightSettings {
            let cell = RendererRoomLightGrid.Cell(bounce: SIMD3(repeating: bounce), skyShare: 0.1, room: 0)
            return RendererInteriorDaylightSettings(
                tracesSkyOnSurfaces: true,
                rooms: RendererRoomLightGrid(origin: SIMD2(-4, -4), cellSize: 1, columns: 8, rows: 8, floorHeight: -1,
                                             ceilingHeight: 3, cells: Array(repeating: cell, count: 64)),
                portals: [Float(-4), 4].map {
                    RendererSkyPortal(center: Vector3($0, 1.25, 0), normal: Vector3(1, 0, 0),
                                      widthAxis: Vector3(0, 0, 1), width: 4, height: 2.5)
                },
                roomPortals: [portals])
        }
        func settle() -> [RendererStats] {
            var frames = [RendererStats]()
            let deadline = Date().addingTimeInterval(30)
            while Date() < deadline {
                frames.append(renderFrame(renderer: renderer, scene: scene, view: view, driver: driver))
                if !renderer.isSurfaceShadowAtlasChanging { return frames }
            }
            XCTFail("The rooms' light never settled")
            return frames
        }

        renderer.shadowSettings.cachesRayTracedShadowsOnSurfaces = true
        renderer.shadowSettings.fadesSurfaceShadows = true
        renderer.shadowSettings.interiorDaylight = daylight(bounce: 0.1, portals: [0])
        XCTAssertEqual(settle().last?.surfaceSkyWeight, 1, "The first sky was left half way in")

        renderer.shadowSettings.interiorDaylight = daylight(bounce: 0.4, portals: [0, 1])
        let frames = settle()
        let bounce = frames.map(\.oldRoomLightShare)
        XCTAssertGreaterThan(try XCTUnwrap(bounce.first), 0.5, "The old bounce is still there at first")
        XCTAssertEqual(bounce, bounce.sorted(by: >))
        XCTAssertEqual(bounce.last, 0)
        let arriving = frames.map(\.surfaceSkyWeight).filter { $0 < 1 }
        XCTAssertFalse(arriving.isEmpty, "The new sky came in at once")
        XCTAssertEqual(arriving, arriving.sorted())

        renderer.shadowSettings.fadesSurfaceShadows = false
        renderer.shadowSettings.interiorDaylight = daylight(bounce: 0.1, portals: [0])
        for frame in settle() {
            XCTAssertEqual(frame.oldRoomLightShare, 0)
            XCTAssertEqual(frame.surfaceSkyWeight, 1)
        }
    }

    /// Every layer of the renderer's surface shadow atlas in use, read back as the high bytes of its texels: not the
    /// spare one after the sky's, which holds a replaced sky while the new one eases in.
    private func atlasBytes(_ renderer: MetalRenderer) throws -> [UInt8]? {
        guard let atlas = renderer.rtShadowPass?.surfaceCache.atlas,
              let queue = atlas.device.makeCommandQueue(),
              let commands = queue.makeCommandBuffer(), let blit = commands.makeBlitCommandEncoder() else { return nil }
        let layerCount = atlas.arrayLength - (renderer.tracesSkyOnSurfaces ? 1 : 0)
        let rowBytes = atlas.width * MemoryLayout<UInt16>.stride
        let layerBytes = rowBytes * atlas.height
        let buffer = try XCTUnwrap(atlas.device.makeBuffer(length: layerBytes * layerCount,
                                                           options: .storageModeShared))
        for layer in 0..<layerCount {
            blit.copy(from: atlas, sourceSlice: layer, sourceLevel: 0, sourceOrigin: MTLOrigin(),
                      sourceSize: MTLSize(width: atlas.width, height: atlas.height, depth: 1), to: buffer,
                      destinationOffset: layer * layerBytes, destinationBytesPerRow: rowBytes,
                      destinationBytesPerImage: layerBytes)
        }
        blit.endEncoding()
        commands.commit()
        commands.waitUntilCompleted()
        let texels = UnsafeBufferPointer(start: buffer.contents().assumingMemoryBound(to: UInt16.self),
                                         count: buffer.length / MemoryLayout<UInt16>.stride)
        return texels.map { UInt8($0 >> 8) }
    }

    func testSurfaceShadowAnimationUsesMapsThenSettlesInBoundedSlices() throws {
        guard MTLCreateSystemDefaultDevice()?.supportsRaytracing == true else { throw XCTSkip("No hardware RT") }
        let view = try makeHostedView(size: 128)
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        renderer.shadowSettings.cachesRayTracedShadowsOnSurfaces = true
        let driver = DrawDriver()
        view.delegate = driver
        let scene = Scene()
        scene.addCamera(position: Vector3(0, 3, 5), lookAt: .zero)
        let floor = scene.addMesh(name: "Floor", mesh: Primitives.plane(width: 6, depth: 6).withLightmapCharts(),
                                  material: BasicMaterial())
        let box = scene.addMesh(name: "Box", mesh: Primitives.cube(size: 1), material: BasicMaterial())
        let sun = scene.addLight(type: .directional, intensity: 1, castsShadows: true, shadowTechnique: .rayTraced,
                       rotation: Vector3(-1, 0, 0))
        scene.addLight(type: .point, intensity: 1, range: 6, castsShadows: true,
                       shadowTechnique: .rayTraced, position: Vector3(1, 2, 0))
        func frame() -> RendererStats {
            renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        }
        for step in 0..<8 {
            floor.position.y = Float(step) / 100
            let stats = frame()
            XCTAssertTrue(stats.surfaceShadowBakePending)
            XCTAssertTrue(renderer.wantsContinuousRendering)
            XCTAssertEqual(stats.rayTracedShadowRayCount, 0)
            XCTAssertEqual(stats.rayTracedShadowLightCount, 0)
        }
        // Waits by the clock: the kernels compile in the background while frames here take a millisecond or two.
        var deadline = Date(timeIntervalSinceNow: Self.bakeTimeout)
        var slices = 0
        var changed = false
        while Date() < deadline {
            let stats = frame()
            XCTAssertLessThanOrEqual(stats.rayTracedShadowRayCount, Self.maximumLiveRayCount)
            if stats.rayTracedShadowRayCount > 0 {
                slices += 1
                if !changed {
                    floor.position.y += 0.1
                    changed = true
                }
            }
            if !stats.surfaceShadowBakePending { break }
            XCTAssertEqual(stats.rayTracedShadowLightCount, 0)
        }
        XCTAssertGreaterThan(slices, 2)
        let settled = frame()
        XCTAssertFalse(settled.surfaceShadowBakePending)
        XCTAssertEqual(settled.rayTracedShadowRayCount, 0)
        XCTAssertEqual(settled.rayTracedShadowLightCount, 2)

        renderer.shadowSettings.isPreviewingLightChange = true
        renderer.shadowSettings.fadesSurfaceShadows = true
        sun.rotation.y += 0.35
        for _ in 0..<8 {
            let stats = frame()
            XCTAssertFalse(stats.surfaceShadowBakePending)
            XCTAssertEqual(stats.rayTracedShadowRayCount, 0)
        }
        renderer.shadowSettings.isPreviewingLightChange = false
        deadline = Date(timeIntervalSinceNow: Self.bakeTimeout)
        var completed = 0
        var blending = false
        while Date() < deadline {
            let stats = frame()
            completed += stats.surfaceShadowLayerBakeCount
            if stats.surfaceShadowMapWeight > 0 {
                blending = true
                XCTAssertTrue(renderer.wantsContinuousRendering)
            } else if !stats.surfaceShadowBakePending { break }
        }
        XCTAssertEqual(completed, 1)
        XCTAssertTrue(blending)
        XCTAssertEqual(frame().surfaceShadowMapWeight, 0)
        box.position.x += 0.1
        let moving = frame()
        XCTAssertTrue(moving.surfaceShadowBakePending)
        XCTAssertEqual(moving.rayTracedShadowLightCount, 2)
        XCTAssertEqual(moving.rayTracedShadowRayCount, 0)
        floor.position.y += 0.2
        XCTAssertEqual(frame().rayTracedShadowLightCount, 0)
    }

    func testLiveGPUOverflowHasExactFrameIdentityAndTeardownOwnership() throws {
        let view = try makeHostedView(size: 128)
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        XCTAssertNil(renderer.lightTilingHandler)
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        let driver = DrawDriver()
        view.delegate = driver
        let scene = Scene()
        scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero)
        scene.addMesh(name: "receiver", mesh: Primitives.cube(size: 1), material: BasicMaterial(), castsShadows: false)
        let lights = (0..<512).map { _ in scene.addLight(type: .directional, intensity: 0.01) }
        let samples = Mutex<[RenderLightTilingSample]>([])
        let denseDone = expectation(description: "dense GPU readback")
        renderer.lightTilingHandler = { sample in
            samples.withLock { $0.append(sample) }
            denseDone.fulfill()
        }
        let dense = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        wait(for: [denseDone], timeout: 5)
        XCTAssertTrue(dense.usedGPULightTiling)
        XCTAssertEqual(samples.withLock { $0 }, [RenderLightTilingSample(frameIndex: dense.frameIndex,
            gpuGridCount: 1, gpuTileCount: 16, gpuOverflowCount: 0)])
        for light in lights.dropFirst() { light.isVisible = false }
        let sparseDone = expectation(description: "sparse GPU readback")
        renderer.lightTilingHandler = { sample in
            samples.withLock { $0.append(sample) }
            sparseDone.fulfill()
        }
        let sparse = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        wait(for: [sparseDone], timeout: 5)
        XCTAssertEqual(samples.withLock { $0.last }, RenderLightTilingSample(frameIndex: sparse.frameIndex,
            gpuGridCount: 1, gpuTileCount: 16, gpuOverflowCount: 0))
        renderer.teardown()
        XCTAssertNil(renderer.lightTilingHandler)
        renderer.lightTilingHandler = { _ in XCTFail("torn-down renderer must reject installation") }
        XCTAssertNil(renderer.lightTilingHandler)
    }

    func testCPUOverflowBelongsToCurrentEncodingAndResetsOnGPUTransition() throws {
        let view = try makeHostedView(size: 128)
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        renderer.useGPULightTiling = false
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        let driver = DrawDriver()
        view.delegate = driver
        let scene = Scene()
        scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero)
        scene.addMesh(name: "receiver", mesh: Primitives.cube(size: 1), material: BasicMaterial(), castsShadows: false)
        let lights = (0..<512).map { _ in scene.addLight(type: .directional, intensity: 0.01) }
        var stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertEqual(stats.frameStatus, .rendered)
        XCTAssertFalse(stats.usedGPULightTiling)
        XCTAssertEqual(stats.lightCount, 512)
        XCTAssertEqual(stats.forwardTileLightOverflowCount, 0, "first frame must retain all 512 overlapping lights")
        for light in lights.dropFirst() { light.isVisible = false }
        stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertEqual(stats.lightCount, 1)
        XCTAssertEqual(stats.forwardTileLightOverflowCount, 0, "previous dense frame must not leak into a sparse frame")
        for light in lights { light.isVisible = true }
        stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertEqual(stats.forwardTileLightOverflowCount, 0)
        renderer.useGPULightTiling = true
        stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertTrue(stats.usedGPULightTiling)
        XCTAssertEqual(stats.forwardTileLightOverflowCount, 0, "CPU counter must reset; GPU overflow uses its separate completion sample")
    }

    func testUnusedReducedGridDoesNotRetainPreviousFrameOverflow() throws {
        let view = try makeHostedView(size: 128)
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        renderer.useGPULightTiling = false
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        let driver = DrawDriver()
        view.delegate = driver
        let source = try ShaderMaterialABISource.header() + """
        fragment float4 f_overflow_shell(ShaderMaterialVertex in [[stage_in]],
                                        constant ShaderMaterialParameters& params [[buffer(5)]]) {
            return params.vector0;
        }
        """
        let library = try renderer.device.makeLibrary(source: source, options: nil)
        try renderer.registerShaderMaterial(MetalShaderMaterialDefinition(
            shaderID: "atomic.test.overflow.shell", fragmentFunctionName: "f_overflow_shell", library: library))
        let scene = Scene()
        scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero)
        scene.addMesh(name: "receiver", mesh: Primitives.cube(size: 1), material: BasicMaterial(), castsShadows: false)
        let shell = scene.addMesh(name: "shell", mesh: Primitives.sphere(radius: 1.5), material: ShaderMaterial(
            shaderID: "atomic.test.overflow.shell", parameters: ShaderMaterialParameters([SIMD4<Float>(0, 1, 0, 0.5)]),
            fallbackSurface: SurfaceProperties(transmission: 0.5), rasterBlendMode: .alphaBlend,
            reducedResolution: RendererReducedResolutionSettings(scale: 0.5, upsample: .bilinear)), castsShadows: false)
        for _ in 0..<512 { scene.addLight(type: .directional, intensity: 0.01) }
        var stats = renderUntilShaderMaterialsAreReady(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertEqual(stats.frameStatus, .rendered)
        XCTAssertEqual(stats.forwardTileLightOverflowCount, 0, "full and reduced tiles retain all 512 overlapping lights")
        shell.isVisible = false
        stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertEqual(stats.forwardTileLightOverflowCount, 0, "unused reduced grid must contribute zero")
        renderer.useGPULightTiling = true
        shell.isVisible = true
        let samples = Mutex<[RenderLightTilingSample]>([])
        let twoGrids = expectation(description: "both GPU grids")
        renderer.lightTilingHandler = { sample in
            samples.withLock { $0.append(sample) }
            twoGrids.fulfill()
        }
        stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        wait(for: [twoGrids], timeout: 5)
        XCTAssertEqual(samples.withLock { $0.last }, RenderLightTilingSample(frameIndex: stats.frameIndex,
            gpuGridCount: 2, gpuTileCount: 20, gpuOverflowCount: 0))
        shell.isVisible = false
        let oneGrid = expectation(description: "only primary GPU grid")
        renderer.lightTilingHandler = { sample in
            samples.withLock { $0.append(sample) }
            oneGrid.fulfill()
        }
        stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        wait(for: [oneGrid], timeout: 5)
        XCTAssertEqual(samples.withLock { $0.last }, RenderLightTilingSample(frameIndex: stats.frameIndex,
            gpuGridCount: 1, gpuTileCount: 16, gpuOverflowCount: 0))
    }

    /// Engine Metal-scan coverage for the alpha-cutout pipelines. A cutout material is drawn through
    /// pipeline *variants* the ordinary path never uses — the forward pass reads an extra texture slot,
    /// and the depth prepass, the directional cascade, the spot and point cube shadow passes and the
    /// velocity pass each swap to an alpha-tested pipeline that binds a mask texture and a small
    /// uniform block. Those binds are only correct if every one of them is a slot the chosen pipeline
    /// actually reads, so this frame has to be inside the debug-layer scan (`verify_atomic.sh
    /// --engine-metal-scan` filters to this suite): an unscanned path is an unvalidated path.
    ///
    /// The scene mixes cutout and opaque casters under all three shadowed light types with temporal AA
    /// on (so the velocity pass encodes), which is exactly the mix that makes each pass switch pipelines
    /// mid-encoder and back.
    func testLiveFramePathDrawsAlphaCutoutCastersUnderEveryShadowedLight() throws {
        let view = try makeHostedView(size: 128)
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        renderer.antiAliasing = RendererAntiAliasingSettings(mode: .temporal)
        let driver = DrawDriver()
        view.delegate = driver

        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.02, 0.03, 0.05)),
            ambientLight: .color(Vector3(0.05, 0.05, 0.06))))
        _ = scene.addCamera(position: Vector3(0, 1.5, 6), lookAt: Vector3(0, 0.4, 0), fov: 55)
        scene.addLight(type: .directional, intensity: 1, castsShadows: true,
                       rotation: Vector3(-0.9, 0.6, 0))
        scene.addLight(type: .point, intensity: 0.6, range: 12, castsShadows: true,
                       position: Vector3(2, 2, 2))
        scene.addLight(type: .spot, intensity: 0.8, range: 12, castsShadows: true,
                       position: Vector3(-2, 3, 2), rotation: Vector3(-1.0, 0.3, 0))

        // Left half opaque, right half masked out — the same half-and-half mask the cutout regression
        // tests use, so the pipelines run over texels that actually discard.
        var bytes: [UInt8] = []
        for _ in 0..<8 {
            for x in 0..<8 { bytes.append(contentsOf: [255, 255, 255, x < 4 ? 255 : 0]) }
        }
        let mask = DynamicTextureAsset(width: 8, height: 8, mipmapped: false, initialBytes: bytes)
        let cutout = TextureMaterial(
            diffuse: .dynamic(mask, colorEncoding: .sRGB),
            opacityThreshold: 0.5,
            cullMode: .none)
        scene.addMesh(name: "Cutout", mesh: Primitives.quad(size: 1.6), material: cutout,
                      position: Vector3(-0.8, 0.8, 0))
        // A second cutout sharing the material exercises the instanced run path.
        scene.addMesh(name: "Cutout2", mesh: Primitives.quad(size: 1.6), material: cutout,
                      position: Vector3(0.8, 0.8, 0))
        // Opaque casters on either side, so every pass switches to the cutout pipeline and back.
        scene.addMesh(name: "Opaque", mesh: Primitives.sphere(radius: 0.45),
                      material: BasicMaterial(color: Vector3(0.6, 0.5, 0.4)),
                      position: Vector3(0, 0.4, 1.2))
        scene.addMesh(name: "Floor", mesh: Primitives.cube(size: 1),
                      material: BasicMaterial(color: Vector3(0.35, 0.35, 0.38)),
                      position: Vector3(0, -0.55, 0), scale: Vector3(10, 0.1, 10),
                      castsShadows: false)

        // Two frames: the second has a velocity history, so the velocity pass encodes for real. The
        // cascades are drawn on the first; the second keeps them (`DirectionalShadowCache`).
        let first = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        let stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertGreaterThan(stats.drawCallCount, 0, "the cutout frame must actually draw")
        XCTAssertGreaterThan(first.shadowDrawCallCount, 0,
                             "cutout casters must reach the shadow passes, not be skipped")
    }

    /// Engine Metal-scan coverage (`verify_atomic.sh --engine-metal-scan`, zero-warning) for host
    /// shader materials whose fragments read only their parameter block: one opaque and one
    /// alpha-blended in the main encoders plus a reduced-resolution shell in its side encoder — first
    /// with a stock mesh alongside (mixed buckets), then alone (custom-only buckets, where no stock
    /// draw consumes the frame resources). Every slot the passes bind must be one the pipeline reads;
    /// before the reflection-driven binding this frame left 38 bindings unread per encoder and bound a
    /// base pipeline it replaced before drawing.
    func testLiveFramePathDrawsProceduralShaderMaterialsInEveryLayer() throws {
        let view = try makeHostedView(size: 128)
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        let driver = DrawDriver()
        view.delegate = driver
        let source = try ShaderMaterialABISource.header() + """
        fragment float4 f_procedural_flat(ShaderMaterialVertex in [[stage_in]],
                                          constant ShaderMaterialParameters& params [[buffer(5)]]) {
            return params.vector0;
        }
        """
        let library = try renderer.device.makeLibrary(source: source, options: nil)
        let shaderID = "atomic.test.procedural.flat"
        try renderer.registerShaderMaterial(MetalShaderMaterialDefinition(
            shaderID: shaderID, fragmentFunctionName: "f_procedural_flat", library: library))
        let scene = Scene()
        scene.addCamera(position: Vector3(0, 0, 6), lookAt: .zero)
        scene.addLight(type: .directional, intensity: 1)
        let stock = scene.addMesh(name: "stock", mesh: Primitives.cube(size: 1), material: BasicMaterial(),
                                  position: Vector3(-1.5, 0, 0), castsShadows: false)
        scene.addMesh(name: "opaqueShader", mesh: Primitives.cube(size: 1), material: ShaderMaterial(
            shaderID: shaderID, parameters: ShaderMaterialParameters([SIMD4<Float>(1, 0, 0, 1)])),
            position: Vector3(1.5, 0, 0), castsShadows: false)
        scene.addMesh(name: "blendShader", mesh: Primitives.sphere(radius: 0.6), material: ShaderMaterial(
            shaderID: shaderID, parameters: ShaderMaterialParameters([SIMD4<Float>(0, 1, 0, 0.5)]),
            fallbackSurface: SurfaceProperties(transmission: 0.5), rasterBlendMode: .alphaBlend),
            position: Vector3(0, 1, 0), castsShadows: false)
        scene.addMesh(name: "reducedShell", mesh: Primitives.sphere(radius: 1.2), material: ShaderMaterial(
            shaderID: shaderID, parameters: ShaderMaterialParameters([SIMD4<Float>(0, 0, 1, 0.5)]),
            fallbackSurface: SurfaceProperties(transmission: 0.5), rasterBlendMode: .alphaBlend,
            reducedResolution: RendererReducedResolutionSettings(scale: 0.5, upsample: .bilinear)),
            castsShadows: false)

        // Mixed buckets: main opaque = stock + shader, transparent = shader, reduced = shader, and
        // the reduced depth prepass re-draws both opaque items — 6 forward mesh draws.
        var stats = renderUntilShaderMaterialsAreReady(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertEqual(stats.frameStatus, .rendered)
        XCTAssertEqual(stats.forwardMeshDrawCallCount, 6)

        // Custom-only buckets: nothing stock consumes the frame resources in any encoder.
        stock.isVisible = false
        stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertEqual(stats.frameStatus, .rendered)
        XCTAssertEqual(stats.forwardMeshDrawCallCount, 4)
    }

    /// The same coverage for named inputs: an opaque, a blended and a reduced-resolution material read a texture
    /// through the struct at `buffer(6)`, and the debug layer checks that each is resident.
    func testLiveFramePathDrawsNamedShaderMaterialInputsInEveryLayer() throws {
        let view = try makeHostedView(size: 128)
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        let driver = DrawDriver()
        view.delegate = driver
        let source = try ShaderMaterialABISource.header() + """
        struct NamedInputs { texture2d<float> wear; float4 tint; };
        fragment float4 f_named_inputs(ShaderMaterialVertex in [[stage_in]],
                                       constant NamedInputs& inputs [[buffer(6)]]) {
            constexpr sampler s;
            return inputs.wear.sample(s, in.uv) * inputs.tint;
        }
        """
        let shaderID = "atomic.test.named.inputs"
        try renderer.registerShaderMaterial(MetalShaderMaterialDefinition(
            shaderID: shaderID, fragmentFunctionName: "f_named_inputs",
            library: renderer.device.makeLibrary(source: source, options: nil)))
        func makeMaterial(_ red: UInt8, _ blendMode: ShaderMaterialRasterBlendMode,
                          reduced: RendererReducedResolutionSettings? = nil) -> ShaderMaterial {
            var inputs = ShaderMaterialInputs()
            inputs[texture: "wear"] = .generated(TextureAsset(width: 1, height: 1, bytes: [red, 0, 0, 255]))
            inputs[value: "tint"] = SIMD4(1, 1, 1, 0.5)
            return ShaderMaterial(shaderID: shaderID, inputs: inputs,
                                  fallbackSurface: SurfaceProperties(transmission: blendMode == .opaque ? 0 : 0.5),
                                  rasterBlendMode: blendMode, reducedResolution: reduced)
        }

        let scene = Scene()
        scene.addCamera(position: Vector3(0, 0, 6), lookAt: .zero)
        scene.addMesh(name: "opaque", mesh: Primitives.cube(size: 1), material: makeMaterial(50, .opaque),
                      position: Vector3(1.5, 0, 0), castsShadows: false)
        scene.addMesh(name: "blend", mesh: Primitives.sphere(radius: 0.6), material: makeMaterial(100, .alphaBlend),
                      position: Vector3(0, 1, 0), castsShadows: false)
        scene.addMesh(name: "reduced", mesh: Primitives.sphere(radius: 1.2),
                      material: makeMaterial(150, .alphaBlend, reduced: RendererReducedResolutionSettings(
                        scale: 0.5, upsample: .bilinear)),
                      castsShadows: false)

        let stats = renderUntilShaderMaterialsAreReady(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertEqual(stats.frameStatus, .rendered)
        XCTAssertEqual(stats.forwardMeshDrawCallCount, 4, "three layers and the reduced depth prepass")
    }

    /// A shader material's pipeline takes up to half a second to compile on a cold Metal cache, and entering a
    /// view of twenty held the app for ten: the first live frame asks for it and keeps the renderer drawing.
    func testLiveFrameDoesNotBuildShaderMaterialPipelines() throws {
        let view = try makeHostedView(size: 128)
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        let driver = DrawDriver()
        view.delegate = driver
        // Source of its own each run, so Metal's cache has no pipeline for it.
        let source = try ShaderMaterialABISource.header() + """
        fragment float4 f_never_compiled(ShaderMaterialVertex in [[stage_in]],
                                         constant ShaderMaterialParameters& params [[buffer(5)]]) {
            return params.vector0 * \(Float.random(in: 0.1..<1));
        }
        """
        let shaderID = "atomic.test.live.pipeline"
        try renderer.registerShaderMaterial(MetalShaderMaterialDefinition(
            shaderID: shaderID, fragmentFunctionName: "f_never_compiled",
            library: renderer.device.makeLibrary(source: source, options: nil)))
        let scene = Scene()
        scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero)
        scene.addMesh(name: "shader", mesh: Primitives.cube(size: 1), material: ShaderMaterial(
            shaderID: shaderID, parameters: ShaderMaterialParameters([SIMD4<Float>(1, 0, 0, 1)])), castsShadows: false)

        let first = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertEqual(first.frameStatus, .rendered)
        XCTAssertEqual(first.forwardMeshDrawCallCount, 1, "the fallback surface draws meanwhile")
        XCTAssertTrue(renderer.hasPendingShaderMaterialPipelines)
        XCTAssertTrue(renderer.wantsContinuousRendering, "a resting view must draw the frame that takes them over")

        let last = renderUntilShaderMaterialsAreReady(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertEqual(last.forwardMeshDrawCallCount, 1)
    }

    func testOffscreenCPUOverflowCountsCurrentFrame() async throws {
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        let scene = Scene()
        let camera = scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero)
        scene.addMesh(name: "receiver", mesh: Primitives.cube(size: 1), material: BasicMaterial(), castsShadows: false)
        let lights = (0..<512).map { _ in scene.addLight(type: .directional, intensity: 0.01) }
        let image = await renderer.renderImage(scene: scene, camera: camera,
            size: CGSize(width: 128, height: 128), supersampleFactor: 1)
        XCTAssertNotNil(image)
        XCTAssertEqual(renderer.lastOffscreenRasterStats.forwardTileLightOverflowCount, 0)
        for light in lights.dropFirst() { light.isVisible = false }
        let sparse = await renderer.renderImage(scene: scene, camera: camera,
            size: CGSize(width: 128, height: 128), supersampleFactor: 1)
        XCTAssertNotNil(sparse)
        XCTAssertEqual(renderer.lastOffscreenRasterStats.forwardTileLightOverflowCount, 0)
    }

    func testLiveFramePublishesHonestCPUPhaseBreakdown() throws {
        let view = try makeHostedView(size: 256)
        let renderer = try MetalRenderer()
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        let driver = DrawDriver()
        view.delegate = driver
        let scene = makeStaticScene()

        _ = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        let stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)

        XCTAssertEqual(stats.frameStatus, .rendered)
        XCTAssertGreaterThan(stats.cpuMainPreparationTimeSeconds, 0)
        XCTAssertGreaterThan(stats.cpuWorkerEncodeTimeSeconds, 0)
        XCTAssertGreaterThan(stats.cpuMainCompletionTimeSeconds, 0)
        XCTAssertGreaterThanOrEqual(stats.cpuWorkerDrawableWaitTimeSeconds, 0)
        let activeSum = stats.cpuMainPreparationTimeSeconds
            + stats.cpuWorkerEncodeTimeSeconds
            + stats.cpuMainCompletionTimeSeconds
        XCTAssertEqual(stats.cpuActiveFrameTimeSeconds, activeSum, accuracy: 1e-12)
        XCTAssertEqual(stats.cpuEncodeTimeSeconds, activeSum, accuracy: 1e-12)
        XCTAssertLessThanOrEqual(activeSum, stats.cpuFrameTimeSeconds)
    }

    func testRasterReviewPointShadowInvalidatesActualSceneEdits() throws {
        let view = try makeHostedView(size: 128)
        var settings = RendererShadowSettings()
        settings.maxPointShadowLights = 1
        let renderer = try MetalRenderer(configuration: RenderConfiguration(rasterSampleCount: 1, shadowSettings: settings))
        defer { renderer.teardown() }
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        let driver = DrawDriver()
        view.delegate = driver
        let scene = Scene()
        scene.addCamera(position: Vector3(0, 1, 5), lookAt: .zero)
        let light = scene.addLight(type: .point, range: 10, position: Vector3(2, 2, 2))
        try XCTUnwrap(light.getComponent(LightComponent.self)).castsShadows = true
        let pixels = DynamicTextureAsset(width: 1, height: 1, mipmapped: false,
                                         initialBytes: [255, 255, 255, 255])
        let material = TextureMaterial(diffuse: .dynamic(pixels), opacityThreshold: 0.5)
        let node = scene.addMesh(name: "Caster", mesh: Primitives.cube(), material: material)
        let mesh = try XCTUnwrap(node.getComponent(MeshComponent.self))
        func frame() -> RendererStats {
            let stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
            XCTAssertEqual(stats.frameStatus, .rendered)
            return stats
        }
        XCTAssertEqual(frame().pointShadowRerenderCount, 1)
        XCTAssertEqual(frame().pointShadowRerenderCount, 0)
        func edit(_ name: String, _ change: () -> Void) {
            change()
            XCTAssertEqual(frame().pointShadowRerenderCount, 1, name)
            XCTAssertEqual(frame().pointShadowRerenderCount, 0, "warm after \(name)")
        }
        edit("clip") { scene.clipPlane = ClipPlane(normal: Vector3(1, 0, 0), distance: 0) }
        edit("participation") { mesh.ignoresClipPlane = true }
        edit("geometry") { mesh.mesh.mutateVertices { vertices in
            for i in vertices.indices { vertices[i].position.x *= 0.5 }
        } }
        edit("cutoff") { material.opacityThreshold = 0.8 }
        edit("UV") { material.uvTransform.offset.x = 0.25 }
        edit("pixels") { XCTAssertTrue(pixels.replaceSlice([255, 255, 255, 0])) }
    }

    func testLiveFramesDeformMeshesOnTheGPU() throws {
        let view = try makeHostedView()
        let renderer = try MetalRenderer()
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        renderer.collectsDetailedStats = true
        let driver = DrawDriver()
        view.delegate = driver
        let scene = makeStaticScene()

        let rest = Primitives.sphere(radius: 0.5)
        let kernel = MeshDeformationKernel(identifier: "test.live.lift", functionName: "lift") {
            try $0.makeLibrary(source: """
            #include <metal_stdlib>
            using namespace metal;
            \(MeshDeformationKernel.vertexDeclaration)
            kernel void lift(const device AtomicMeshVertex *rest [[buffer(0)]],
                             device AtomicMeshVertex *deformed [[buffer(1)]],
                             constant float4 *offset [[buffer(2)]],
                             uint index [[thread_position_in_grid]]) {
                AtomicMeshVertex v = rest[index];
                v.position = float3(v.position) + offset[0].xyz;
                deformed[index] = v;
            }
            """, options: nil)
        }
        let deformer = MeshDeformer(restVertices: rest.vertices, kernel: kernel) { vertices, parameters in
            vertices.map { vertex in
                var lifted = vertex
                lifted.position = lifted.position + Vector3(parameters[0].x, parameters[0].y, parameters[0].z)
                return lifted
            }
        }
        let node = scene.addMesh(name: "Deformed", mesh: rest, material: BasicMaterial(color: Vector3(0.8, 0.4, 0.2)))
        let component = try XCTUnwrap(node.getComponent(MeshComponent.self))
        func frame(lift: Float) -> RendererStats {
            component.mesh.deform(with: deformer, parameters: [SIMD4(0, lift, 0, 0)],
                                  bounds: AxisAlignedBoundingBox(min: Vector3(-1, -1, -1), max: Vector3(1, 2, 1)))
            return renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        }

        for step in 0..<4 { _ = frame(lift: Float(step) * 0.1) }
        renderer.waitForDeformationPipelinesForTesting()
        for step in 0..<6 {
            let stats = frame(lift: Float(step) * 0.1)
            XCTAssertEqual(stats.frameStatus, .rendered)
            XCTAssertEqual(stats.gpuDeformedMeshCount, 1)
            XCTAssertEqual(stats.cpuDeformedMeshCount, 0)
            XCTAssertEqual(stats.meshIndexUploadCount, 0)
        }
        let settled = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertEqual(settled.gpuDeformedMeshCount, 0, "an unchanged pose is not computed again")
        XCTAssertEqual(settled.meshUploadCount, 0)
    }

    func testLiveRasterFramePathSettlesOnStaticScene() throws {
        let view = try makeHostedView()
        let renderer = try MetalRenderer()
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        renderer.collectsDetailedStats = true
        let driver = DrawDriver()
        view.delegate = driver
        let scene = makeStaticScene()

        // Warm-up: resource uploads, pipeline/IBL fallbacks, Hi-Z gate settling.
        for _ in 0..<8 {
            renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        }

        let settledCacheCount = renderer.stats.meshBufferCacheCount
        XCTAssertGreaterThan(settledCacheCount, 0, "warm-up must have uploaded the scene meshes")

        for frame in 0..<8 {
            let stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
            XCTAssertEqual(stats.frameStatus, .rendered, "frame \(frame) status: \(stats.frameStatus)")
            XCTAssertTrue(stats.didRenderFrame)
            XCTAssertGreaterThan(stats.drawCallCount, 0)
            // PERFORMANCE_BASELINES.md regression triggers: no uploads and no cache growth
            // after warm-up on a static scene.
            XCTAssertEqual(stats.meshUploadCount, 0, "static scene re-uploaded meshes on frame \(frame)")
            XCTAssertEqual(stats.textureUploadCount, 0, "static scene re-uploaded textures on frame \(frame)")
            XCTAssertEqual(stats.meshBufferCacheCount, settledCacheCount, "mesh cache grew on a static scene")
        }

        if ProcessInfo.processInfo.environment["ATOMIC_PERF_REPORT"] == "1" {
            var cpuTimes: [Double] = []
            for _ in 0..<30 {
                cpuTimes.append(renderFrame(renderer: renderer, scene: scene, view: view, driver: driver).cpuFrameTimeSeconds)
            }
            let avgMs = cpuTimes.reduce(0, +) / Double(cpuTimes.count) * 1000
            let maxMs = (cpuTimes.max() ?? 0) * 1000
            print("PERF live raster 512x512 static scene: CPU avg \(String(format: "%.3f", avgMs)) ms, max \(String(format: "%.3f", maxMs)) ms over \(cpuTimes.count) frames")
        }
    }

    // MARK: - Offscreen still export with an attached MSAA viewport

    /// Regression: exporting an offscreen still from a renderer that already has an MSAA viewport
    /// attached must not assert in `drawLightVisualIfNeeded`. `configureView` rebuilds
    /// `lightVisualPipeline` at the view's MSAA sample count; the single-sample still path previously
    /// reused that pipeline and asserted on a sample-count mismatch at `setRenderPipelineState`
    /// (a crash on still export). Must succeed at every supersample factor.
    func testOffscreenStillWithLightVisualAndAttachedMSAAViewDoesNotCrash() async throws {
        let view = try makeHostedView()
        let renderer = try MetalRenderer()
        try XCTSkipUnless(renderer.rasterSampleCount > 1,
                          "device does not support MSAA; cannot reproduce the sample-count mismatch")
        try renderer.attachTo(view: view)

        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear),
            ambientLight: .none))
        let camera = scene.addCamera(position: .zero, lookAt: Vector3(0, 0, -1), fov: 55)
        // Directional light aimed toward -Z (toward the camera's forward), so the disc is on-screen and
        // the light-visual pass actually binds its pipeline rather than early-returning.
        let light = scene.addLight(name: "Key", type: .directional, color: Vector3(1, 1, 1), intensity: 1)
        light.lookAt(target: light.worldPosition + Vector3(0, 0, 1))
        renderer.lightVisual = RendererLightVisualSettings(
            isEnabled: true, angularDiameter: 0.05,
            discColor: Vector3(1, 1, 1), glareIntensity: 2, glareFalloff: 3)

        for factor in [1, 2] {
            let image = await renderer.renderImage(
                scene: scene,
                camera: camera,
                size: CGSize(width: 128, height: 96),
                options: RenderImageOptions(supersampleFactor: factor, includesPostProcessing: false))
            XCTAssertNotNil(image, "still export must succeed at supersample factor \(factor)")
        }
    }

    /// The same for the sky: `configureView` rebuilds `skyboxPipeline` at the view's MSAA count, and the
    /// single-sample still bound it under a procedural sky.
    func testOffscreenStillWithSkyAndAttachedMSAAViewDoesNotCrash() async throws {
        let view = try makeHostedView()
        let renderer = try MetalRenderer()
        try XCTSkipUnless(renderer.rasterSampleCount > 1,
                          "device does not support MSAA; cannot reproduce the sample-count mismatch")
        try renderer.attachTo(view: view)

        let scene = Scene(environment: SceneEnvironment(background: .proceduralSky(ProceduralSky()),
                                                        ambientLight: .none))
        let camera = scene.addCamera(position: .zero, lookAt: Vector3(0, 0.2, -1), fov: 55)

        for factor in [1, 2] {
            let image = await renderer.renderImage(
                scene: scene,
                camera: camera,
                size: CGSize(width: 128, height: 96),
                options: RenderImageOptions(supersampleFactor: factor, includesPostProcessing: false))
            XCTAssertNotNil(image, "still export must succeed at supersample factor \(factor)")
        }
    }

    // MARK: - Drawable-acquisition flag permutations

    /// The three drawable-acquisition modes the pacer supports, spanning *when* × *where*.
    private enum DrawableAcquisitionMode: CaseIterable {
        /// Late acquisition on the render worker via `CAMetalLayer.nextDrawable()` (the default).
        case lateWorker
        /// Late acquisition on the main actor (item-7 fallback: where-change disabled).
        case lateMain
        /// Eager acquisition on the main actor up front (the fallback).
        case eagerMain

        var lateAcquisition: Bool { self != .eagerMain }
        var workerAcquisition: Bool { self == .lateWorker }
    }

    private func configure(_ renderer: MetalRenderer, for mode: DrawableAcquisitionMode) {
        renderer.usesLateDrawableAcquisition = mode.lateAcquisition
        renderer.usesWorkerDrawableAcquisition = mode.workerAcquisition
    }

    /// The static-scene settle contract must hold under every drawable-acquisition mode: the default
    /// late worker-side acquisition, late main-actor acquisition (the fallback),
    /// and eager main-actor acquisition (the step-3 when-fallback). Each fallback exists precisely so a
    /// host can bisect/disable the pacing change, so each must stay a fully usable render path — and a
    /// drawable resize must survive in every mode (the worker path acquires the resized drawable on the
    /// worker after the snapshot; the main paths acquire it on main).
    func testLiveRasterFramePathSettlesUnderAllDrawableAcquisitionModes() throws {
        for mode in DrawableAcquisitionMode.allCases {
            let view = try makeHostedView()
            let renderer = try MetalRenderer()
            try renderer.attachTo(view: view)
            renderer.updateDrawableSize(to: view.drawableSize)
            configure(renderer, for: mode)
            renderer.collectsDetailedStats = true
            let driver = DrawDriver()
            view.delegate = driver
            let scene = makeStaticScene()

            for _ in 0..<8 {
                renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
            }
            let settledCacheCount = renderer.stats.meshBufferCacheCount
            XCTAssertGreaterThan(settledCacheCount, 0, "warm-up must have uploaded the scene meshes (\(mode))")

            for frame in 0..<6 {
                let stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
                XCTAssertEqual(stats.frameStatus, .rendered, "\(mode) frame \(frame) status: \(stats.frameStatus)")
                XCTAssertTrue(stats.didRenderFrame)
                XCTAssertGreaterThan(stats.drawCallCount, 0)
                XCTAssertEqual(stats.meshUploadCount, 0, "static scene re-uploaded meshes (\(mode), frame \(frame))")
                XCTAssertEqual(stats.textureUploadCount, 0, "static scene re-uploaded textures (\(mode), frame \(frame))")
                XCTAssertEqual(stats.meshBufferCacheCount, settledCacheCount, "mesh cache grew on a static scene (\(mode))")
            }

            // A drawable resize must survive in every mode.
            for size in [CGSize(width: 640, height: 480), CGSize(width: 512, height: 512)] {
                view.drawableSize = size
                renderer.updateDrawableSize(to: size)
                let stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
                XCTAssertEqual(stats.frameStatus, .rendered, "resize to \(size) broke \(mode)")
            }

            window?.contentView = nil
            window = nil
        }
    }

    /// A burst of un-awaited draws must not deadlock or leak frame slots in the default worker-side
    /// acquisition mode: the drawable is acquired on the worker via `nextDrawable()` inside the same
    /// serial job that coalescing gates, so a burst must still balance the frames-in-flight slots and
    /// eventually settle to a rendered frame.
    func testBurstSurvivesWorkerDrawableAcquisition() throws {
        let view = try makeHostedView(size: 256)
        let renderer = try MetalRenderer()
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        configure(renderer, for: .lateWorker)
        let driver = DrawDriver()
        view.delegate = driver
        let scene = makeStaticScene(meshCount: 2)

        let burst = 12
        let allDone = expectation(description: "burst completions (worker acquisition)")
        allDone.expectedFulfillmentCount = burst
        driver.onDraw = { [weak renderer] in
            renderer?.render(scene: scene, cameraOverride: nil) { _ in
                allDone.fulfill()
            }
        }
        for _ in 0..<burst {
            view.draw()
        }
        wait(for: [allDone], timeout: 30)

        let stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertEqual(stats.frameStatus, .rendered)
    }

    /// A burst of un-awaited draws must not deadlock or leak frame slots under the eager-acquisition
    /// fallback either (coalescing + frames-in-flight balance are pacer-owned; the flag must not change
    /// that guarantee).
    func testBurstSurvivesEagerDrawableAcquisitionFallback() throws {
        let view = try makeHostedView(size: 256)
        let renderer = try MetalRenderer()
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        configure(renderer, for: .eagerMain)
        let driver = DrawDriver()
        view.delegate = driver
        let scene = makeStaticScene(meshCount: 2)

        let burst = 12
        let allDone = expectation(description: "burst completions (eager)")
        allDone.expectedFulfillmentCount = burst
        driver.onDraw = { [weak renderer] in
            renderer?.render(scene: scene, cameraOverride: nil) { _ in
                allDone.fulfill()
            }
        }
        for _ in 0..<burst {
            view.draw()
        }
        wait(for: [allDone], timeout: 30)

        let stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertEqual(stats.frameStatus, .rendered)
    }

    // MARK: - Settings mutation during worker encode (decomposition Slice −1)

    /// Concurrency anchor for the MetalRenderer decomposition: hammers settings setters from the main
    /// actor while a burst of live frames encodes on the render worker. SSGI history invalidation is
    /// deferred to frame top, and path-tracer quality is immutable snapshot data applied by the preview
    /// driver on the render worker; neither public setter may synchronously mutate pass state.
    ///
    /// Today this asserts the functional invariant only — no crash, no deadlock, frames still render.
    /// Its data-race teeth need a ThreadSanitizer lane (`swift test --sanitize thread`); the next test adds
    /// a *deterministic* assertion (a setting mutation must not synchronously touch pass state) so the
    /// gate no longer depends on TSan timing.
    func testSettingsMutationDuringWorkerEncodeKeepsRendering() throws {
        let view = try makeHostedView(size: 256)
        let renderer = try MetalRenderer()
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        // Temporal AA so the worker actually encodes SSGI (which requires `.temporal`); that makes the
        // globalIllumination setter's `ssgiPass.invalidateHistory()` genuinely race the live encode.
        renderer.antiAliasing = RendererAntiAliasingSettings(mode: .temporal)
        var gi = renderer.globalIllumination
        gi.screenSpaceGI.isEnabled = true
        renderer.globalIllumination = gi
        let driver = DrawDriver()
        view.delegate = driver
        let scene = makeStaticScene(meshCount: 3)

        let burst = 16
        let allDone = expectation(description: "burst completions under concurrent setting mutation")
        allDone.expectedFulfillmentCount = burst
        driver.onDraw = { [weak renderer] in
            renderer?.render(scene: scene, cameraOverride: nil) { _ in allDone.fulfill() }
        }
        for index in 0..<burst {
            view.draw()
            // Main-actor mutations landing while a worker frame may be mid-encode: the exact race window.
            var toggled = renderer.globalIllumination
            toggled.screenSpaceGI.isEnabled = index.isMultiple(of: 2)
            renderer.globalIllumination = toggled                // → ssgiPass.invalidateHistory() (immediate)
            renderer.pathTracerSettings.maxBounces = 2 + index % 4  // applied from the next worker snapshot
        }
        wait(for: [allDone], timeout: 30)

        // Invariant: concurrent mutation never corrupted the pipeline into a non-rendering state.
        let stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertEqual(stats.frameStatus, .rendered)
    }

    /// Deterministic seam assertion for a fixed race: toggling `globalIllumination`'s
    /// SSGI enable must *defer* its history reset to the next frame top (a pending flag) instead of
    /// calling `ssgiPass.invalidateHistory()` synchronously from the setter — the synchronous call is
    /// what raced a worker frame encoding SSGI off-main. No threads, no GPU frame: this pins the
    /// setter's contract directly, so the gate no longer depends on ThreadSanitizer timing.
    func testGlobalIlluminationEnableToggleDefersSSGIHistoryReset() throws {
        let renderer = try MetalRenderer()
        renderer.antiAliasing = RendererAntiAliasingSettings(mode: .temporal)
        var gi = renderer.globalIllumination
        gi.screenSpaceGI.isEnabled = true
        renderer.globalIllumination = gi
        XCTAssertTrue(
            renderer.ssgiHistoryInvalidationIsPendingForTesting,
            "the SSGI enable toggle must defer its history reset to frame top, not touch ssgiPass in the setter")
    }

    // MARK: - Deferred volumetrics engage on the live path

    /// Reduced-resolution jittered volumetrics: a live frame with volumetrics
    /// enabled must route them through the deferred reduced-resolution graph pass (the whole point
    /// of the pass — the inline in-fragment march is the fallback, not the live default), and the
    /// frame must still render. Debug views bypass the deferred pass because the inline path never
    /// fogs them; disabled volumetrics never report the deferred path.
    func testLiveFramePathUsesDeferredVolumetricsWhenEnabled() throws {
        let view = try makeHostedView()
        let renderer = try MetalRenderer()
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        let driver = DrawDriver()
        view.delegate = driver
        let scene = makeStaticScene()

        var stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertEqual(stats.frameStatus, .rendered)
        XCTAssertFalse(stats.usedDeferredVolumetrics, "disabled volumetrics must not run the deferred pass")

        renderer.volumetric = RendererVolumetricSettings(
            isEnabled: true, scattering: 0.05, ambientIntensity: 0.2, maxDistance: 40, sampleCount: 8
        )
        stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertEqual(stats.frameStatus, .rendered)
        XCTAssertTrue(stats.usedDeferredVolumetrics,
                      "enabled volumetrics on the live path must evaluate in the deferred reduced-resolution pass")

        renderer.debugViewMode = .normals
        stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertEqual(stats.frameStatus, .rendered)
        XCTAssertFalse(stats.usedDeferredVolumetrics, "debug views must bypass the deferred volumetric pass")
        renderer.debugViewMode = .shaded

        stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertTrue(stats.usedDeferredVolumetrics)
    }

    // MARK: - Reduced-resolution SSAO engages on the live path

    /// Reduced-resolution SSAO: a live frame with AO enabled and
    /// `resolutionScale < 1` must route the estimator through the reduced-resolution graph pass (the
    /// point of the pass — the inline full-resolution estimate is the fallback). Full-resolution AO
    /// (`resolutionScale == 1`) and debug views keep the inline path; disabled AO never reports it.
    func testLiveFramePathUsesReducedResolutionAmbientOcclusionWhenScaled() throws {
        let view = try makeHostedView()
        let renderer = try MetalRenderer()
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        let driver = DrawDriver()
        view.delegate = driver
        let scene = makeStaticScene()

        var stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertEqual(stats.frameStatus, .rendered)
        XCTAssertFalse(stats.usedReducedResolutionAmbientOcclusion, "disabled AO must not run the reduced pass")

        // Enabled but full resolution → inline path, no reduced pass.
        renderer.ambientOcclusion = RendererAmbientOcclusionSettings(
            isEnabled: true, intensity: 1, radiusMode: .world, worldRadius: 0.5, resolutionScale: 1)
        stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertEqual(stats.frameStatus, .rendered)
        XCTAssertFalse(stats.usedReducedResolutionAmbientOcclusion,
                       "full-resolution AO must keep the inline estimate (byte-identical historical path)")

        // Half resolution → reduced pass engages.
        renderer.ambientOcclusion = RendererAmbientOcclusionSettings(
            isEnabled: true, intensity: 1, radiusMode: .world, worldRadius: 0.5, resolutionScale: 0.5)
        stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertEqual(stats.frameStatus, .rendered)
        XCTAssertTrue(stats.usedReducedResolutionAmbientOcclusion,
                      "half-resolution AO on the live path must evaluate in the reduced-resolution pass")

        renderer.debugViewMode = .normals
        stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertEqual(stats.frameStatus, .rendered)
        XCTAssertFalse(stats.usedReducedResolutionAmbientOcclusion, "debug views must bypass the reduced AO pass")
        renderer.debugViewMode = .shaded

        stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertTrue(stats.usedReducedResolutionAmbientOcclusion)
    }

    // MARK: - SSR + transparent items share scene color (render-graph RMW ordering)

    /// SSR enabled together with raster-transparent main items makes both the `transparent` and the
    /// `ssr` graph passes read-modify-write scene color. The render-graph compiler used to see that
    /// pair as a dependency cycle and fail the whole frame with `.failedRenderGraphCompile`; the
    /// combination must render like any other frame.
    func testSSRWithTransparentItemsRendersFrame() throws {
        let view = try makeHostedView(size: 256)
        let renderer = try MetalRenderer()
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        renderer.screenSpaceReflection.isEnabled = true
        let driver = DrawDriver()
        view.delegate = driver

        let scene = makeStaticScene(meshCount: 2)
        let glass = BasicMaterial(color: Vector3(0.8, 0.9, 1.0))
        glass.transmission = 0.9
        glass.roughness = 0.05
        scene.addMesh(
            name: "Glass",
            mesh: Primitives.sphere(radius: 0.5),
            material: glass,
            position: Vector3(0, 0.5, 1.5)
        )

        for frame in 0..<3 {
            let stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
            XCTAssertEqual(
                stats.frameStatus, .rendered,
                "SSR + transparent frame \(frame) status: \(stats.frameStatus)"
            )
            XCTAssertTrue(stats.didRenderFrame)
        }
    }

    // MARK: - Resize mid-run

    func testLiveFramePathSurvivesDrawableResize() throws {
        let view = try makeHostedView()
        let renderer = try MetalRenderer()
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        let driver = DrawDriver()
        view.delegate = driver
        let scene = makeStaticScene()

        for _ in 0..<3 {
            renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        }

        for size in [CGSize(width: 768, height: 384), CGSize(width: 256, height: 640), CGSize(width: 512, height: 512)] {
            view.drawableSize = size
            renderer.updateDrawableSize(to: size)
            for _ in 0..<2 {
                let stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
                XCTAssertEqual(stats.frameStatus, .rendered, "resize to \(size) broke the frame path")
            }
        }
    }

    /// A view resized after its frame was prepared, before the worker took a drawable, hands the worker a drawable of
    /// the new size. The frame is made for the old one: its attachments and the outline's scissor rect reach past a
    /// smaller drawable, which Metal's API validation stops the app for. Such a frame is not
    /// drawn, and the next one, of the new size, is.
    func testDrawableOfAnotherSizeSkipsTheFrame() throws {
        for adaptsResolution in [false, true] {
            for resized in [CGSize(width: 256, height: 300), CGSize(width: 800, height: 600)] {
                let view = try makeHostedView()
                let layer = try XCTUnwrap(view.layer as? CAMetalLayer)
                let renderer = try MetalRenderer()
                try renderer.attachTo(view: view)
                renderer.updateDrawableSize(to: view.drawableSize)
                renderer.adaptsRasterResolution = adaptsResolution
                let driver = DrawDriver()
                view.delegate = driver
                let scene = makeStaticScene()
                let selected = try XCTUnwrap(scene.root.children.last { $0.name == "Floor" })
                renderer.objectOutlines = RendererObjectOutlineSettings(targetIDs: [RendererObjectID(node: selected)])
                renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
                XCTAssertEqual(renderer.stats.frameStatus, .rendered)

                ResizingMetalLayer.resize(layer, to: resized)
                renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
                XCTAssertEqual(layer.drawableSize, resized, "the layer was resized as the worker asked for a drawable")
                XCTAssertEqual(renderer.stats.frameStatus, .skippedDrawableUnavailable)
                XCTAssertFalse(renderer.stats.didRenderFrame)

                view.drawableSize = resized
                renderer.updateDrawableSize(to: resized)
                renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
                XCTAssertEqual(renderer.stats.frameStatus, .rendered, "the next frame is of the new size")
            }
        }
    }

    /// A view drops the fraction of a size a host gives it; its drawables are of the frame's size all the same.
    func testDrawableOfAFractionalSizeIsDrawn() throws {
        let view = try makeHostedView()
        let size = CGSize(width: 511.5, height: 300.8)
        view.drawableSize = size
        let renderer = try MetalRenderer()
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: size)
        let driver = DrawDriver()
        view.delegate = driver

        let stats = renderFrame(renderer: renderer, scene: makeStaticScene(), view: view, driver: driver)
        XCTAssertEqual(stats.frameStatus, .rendered)
    }

    // MARK: - Burst submission (coalescing + frames-in-flight balance)

    func testBurstDrawsDoNotDeadlockOrLeakFrameSlots() throws {
        let view = try makeHostedView(size: 256)
        let renderer = try MetalRenderer()
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        let driver = DrawDriver()
        view.delegate = driver
        let scene = makeStaticScene(meshCount: 2)

        // Fire a burst of draws without waiting for completions: the async worker must coalesce
        // (not queue unboundedly), the frames-in-flight semaphore must not leak slots, and every
        // completion must still arrive. A hang here fails via the expectation timeout.
        let burst = 12
        let allDone = expectation(description: "burst completions")
        allDone.expectedFulfillmentCount = burst
        driver.onDraw = { [weak renderer] in
            renderer?.render(scene: scene, cameraOverride: nil) { _ in
                allDone.fulfill()
            }
        }
        for _ in 0..<burst {
            view.draw()
        }
        wait(for: [allDone], timeout: 30)

        // The path must still be healthy afterwards: a serialized frame renders normally.
        let stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertEqual(stats.frameStatus, .rendered)
    }

    // MARK: - Scene swap prunes renderer caches

    func testSceneSwapPrunesRendererCachesToNewScene() throws {
        let view = try makeHostedView(size: 256)
        let renderer = try MetalRenderer()
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        renderer.collectsDetailedStats = true
        let driver = DrawDriver()
        view.delegate = driver

        let bigScene = makeStaticScene(meshCount: 6)
        for _ in 0..<4 {
            renderFrame(renderer: renderer, scene: bigScene, view: view, driver: driver)
        }
        let bigCacheCount = renderer.stats.meshBufferCacheCount

        let smallScene = makeStaticScene(meshCount: 1)
        var smallCacheCount = Int.max
        for _ in 0..<4 {
            smallCacheCount = renderFrame(renderer: renderer, scene: smallScene, view: view, driver: driver).meshBufferCacheCount
        }
        XCTAssertLessThan(smallCacheCount, bigCacheCount, "renderer caches were not pruned after switching scenes")
    }

    // MARK: - Section-cut clip plane on the live MSAA path

    /// A live frame with an active section-cut clip plane must render through the MSAA forward path
    /// (distinct from the single-sample offscreen goldens): the cap pipeline builds for the live
    /// target and the shadow passes bind the plane. Toggling the plane off mid-run must also render,
    /// exercising the byte-identical no-clip branch on the same renderer instance.
    func testLiveFramePathRendersWithSectionCut() throws {
        let view = try makeHostedView(size: 256)
        let renderer = try MetalRenderer()
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        let driver = DrawDriver()
        view.delegate = driver
        let scene = makeStaticScene(meshCount: 3)

        // No cut first: baseline live frame.
        var stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertEqual(stats.frameStatus, .rendered)

        // Enable the cut (opting the floor out) and render — MSAA cap pipeline + shadow clip engage.
        scene.clipPlane = ClipPlane(point: Vector3(0, 0.4, 0), normal: Vector3(0, -1, 0))
        if let floor = scene.root.children.first(where: { $0.name == "Floor" }),
           let mesh = floor.getComponent(MeshComponent.self) {
            mesh.ignoresClipPlane = true
        }
        for frame in 0..<3 {
            stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
            XCTAssertEqual(stats.frameStatus, .rendered, "cut live frame \(frame) status: \(stats.frameStatus)")
            XCTAssertGreaterThan(stats.drawCallCount, 0)
        }

        // Live edit: move the plane (no scene rebuild) and confirm the frame still renders.
        scene.clipPlane = ClipPlane(point: Vector3(0, 0.1, 0), normal: Vector3(0, -1, 0))
        stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertEqual(stats.frameStatus, .rendered)

        // Disable the cut again on the same renderer: back on the no-clip branch.
        scene.clipPlane = nil
        stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertEqual(stats.frameStatus, .rendered)
    }

    // MARK: - Ray-traced shadows engage on the live path

    /// A live raster frame whose light set opts into `.rayTraced` must actually trace the RT shadow
    /// mask (`rayTracedShadowLightCount > 0`), not silently fall back to shadow maps. Regression: the
    /// live collect skipped `sceneItems` for every raster frame (they were treated as path-tracer-only),
    /// so the shared TLAS had no geometry, `encodeRayTracedShadowMask` returned nil every frame, and
    /// live RT shadows silently degraded to the shadow-map fallback. The offscreen still path always
    /// collected `sceneItems`, so the `rt_shadow_soft` golden never saw the gap — only the live path
    /// (this test) exercises it.
    func testLiveRasterFrameTracesRayTracedShadowMask() throws {
        let view = try makeHostedView(size: 256)
        let renderer = try MetalRenderer()
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        try XCTSkipUnless(renderer.device.supportsRaytracing, "No hardware ray tracing")
        let driver = DrawDriver()
        view.delegate = driver
        let scene = makeStaticScene()
        scene.addLight(
            name: "RTKey", type: .directional, intensity: 1,
            castsShadows: true, shadowTechnique: .rayTraced, angularRadius: 0.02,
            rotation: Vector3(-0.9, 0.6, 0)
        )

        // Warm-up: pipeline/library load creates `rtShadowPass`; the shared BLAS/TLAS builds inline
        // in the first traced frame's command buffer.
        for _ in 0..<3 {
            renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        }
        try XCTSkipUnless(renderer.rtShadowPass?.isSupported == true,
                          "RT shadow pass unsupported on this device")

        let stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertEqual(stats.frameStatus, .rendered)
        XCTAssertEqual(
            stats.rayTracedShadowLightCount, 1,
            "live raster frame with a .rayTraced light must trace the RT shadow mask, not silently fall back to shadow maps"
        )
    }

    /// Byte-identical-default control: a live scene with no `.rayTraced` light must never trace the
    /// mask (the RT plan stays inactive and the frame keeps the pure shadow-map path).
    func testLiveRasterFrameWithoutRayTracedLightsKeepsShadowMapPath() throws {
        let view = try makeHostedView(size: 256)
        let renderer = try MetalRenderer()
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        let driver = DrawDriver()
        view.delegate = driver
        let scene = makeStaticScene()

        for _ in 0..<2 {
            renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        }
        let stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertEqual(stats.frameStatus, .rendered)
        XCTAssertEqual(stats.rayTracedShadowLightCount, 0,
                       "no .rayTraced light in the scene: the mask must not be traced")
    }

    // MARK: - Path-tracer preview smoke

    func testPathTracerPreviewFramePathRenders() throws {
        let view = try makeHostedView(size: 256)
        let renderer = try MetalRenderer()
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        renderer.renderMode = .pathTracer
        let driver = DrawDriver()
        view.delegate = driver
        let scene = makeStaticScene(meshCount: 2)

        for frame in 0..<3 {
            let stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver, timeout: 30)
            XCTAssertEqual(stats.frameStatus, .rendered, "PT preview frame \(frame) status: \(stats.frameStatus)")
        }
    }
}
