import AppKit
import Metal
import MetalKit
import XCTest
@testable import AtomicBase

/// Cost attribution for the raster ray-traced shadow pass.
///
/// The host measured 7.3 → 134 ms GPU on enabling four `.rayTraced` lights over a 25.7k-triangle scene
/// at 1600×1000, and offered two hypotheses: a per-frame acceleration-structure rebuild, or the
/// mask/denoise chain. This probe sweeps one variable at a time on the live raster path.
///
/// **Read the timings as a gross effect only.** Measured run-to-run variance on the baseline
/// configuration is around ±100% on this harness (a live `MTKView` over a dozen frames, sharing the
/// machine), which is enough to see "RT shadows roughly triple the frame" and nowhere near enough to
/// apportion milliseconds between trace and denoise. The per-pass `rtShadows` bucket is worse than
/// noisy — it is *structurally* wrong for this pass: pass timing stamps encoder **stage boundaries**,
/// and an asynchronous compute dispatch retires inside whichever bucket is open when the GPU finishes,
/// so the trace's cost lands on a neighbouring pass (observed: `hizVisibility` jumping to 7 ms with
/// `post` collapsing to 0.003 ms when RT lights were enabled). Attribute with
/// ``RendererStats/rayTracedShadowRayCount`` against the frame-level GPU delta instead.
///
/// The deterministic claims are the two lifecycle tests below, which use counters rather than clocks.
///
/// Release only; a `-Onone` timing is not a signal:
///
///     DEVELOPER_DIR=/Applications/Xcode-beta.app/Contents/Developer \
///       swift test -c release --filter RayTracedShadowCostTests
@MainActor
final class RayTracedShadowCostTests: XCTestCase {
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

    /// How the fixture's mover changes between frames.
    enum MeshChurn {
        /// Transform only — the shape a "rotating pickup" actually has.
        case none
        /// Vertex content edited in place: same mesh id, bumped content version (deformation).
        case contentVersion
        /// A brand-new `Mesh` value each frame: a new id, so no cache can hold it.
        case meshIdentity
        /// Half the static world hidden and shown again on alternate frames — what camera-driven
        /// visibility culling does to the submitted item set.
        case visibility
    }

    private struct Measurement {
        var gpuMs: Double
        var rtShadowMs: Double
        var accelerationBuilds: Int
        var accelerationReuses: Int
        var topLevelRebuilds: Int
        var rayCount: Int = 0
        var traceMs: Double = 0
        var denoiseMs: Double = 0
        var passTimings: [RendererPassTiming] = []
    }

    // MARK: - Probe

    func testRTShadowCostSweep() throws {
        let device = try requireRaytracingDevice()
        print("[RT SHADOW COST] device \(device.name)")

        let baseline = try measure(
            device: device, rtLights: 0, samples: 2, denoise: true, moving: true)
        print(String(format: "[RT SHADOW COST] shadow maps only            gpu %7.2f ms", baseline.gpuMs))

        for lights in [1, 4] {
            let moving = try measure(
                device: device, rtLights: lights, samples: 2, denoise: true, moving: true)
            print(String(
                format: "[RT SHADOW COST] %d RT light(s), moving         gpu %7.2f ms  (rtShadows %6.2f ms)"
                    + "  accel build/reuse/tlas %d/%d/%d",
                lights, moving.gpuMs, moving.rtShadowMs,
                moving.accelerationBuilds, moving.accelerationReuses, moving.topLevelRebuilds))
        }

        let staticScene = try measure(
            device: device, rtLights: 4, samples: 2, denoise: true, moving: false)
        print(String(
            format: "[RT SHADOW COST] 4 RT lights, static scene    gpu %7.2f ms  (rtShadows %6.2f ms)"
                + "  accel build/reuse/tlas %d/%d/%d",
            staticScene.gpuMs, staticScene.rtShadowMs,
            staticScene.accelerationBuilds, staticScene.accelerationReuses, staticScene.topLevelRebuilds))

        for samples in [1, 4] {
            let swept = try measure(
                device: device, rtLights: 4, samples: samples, denoise: true, moving: true)
            print(String(
                format: "[RT SHADOW COST] 4 RT lights, %d sample(s)     gpu %7.2f ms  (rtShadows %6.2f ms)",
                samples, swept.gpuMs, swept.rtShadowMs))
        }

        let noDenoise = try measure(
            device: device, rtLights: 4, samples: 2, denoise: false, moving: true)
        print(String(
            format: "[RT SHADOW COST] 4 RT lights, denoise off     gpu %7.2f ms  (rtShadows %6.2f ms)",
            noDenoise.gpuMs, noDenoise.rtShadowMs))

        // Where the frame's GPU time is actually attributed, so a bucket that under-reports its own
        // pass is visible rather than inferred.
        for (label, lights) in [("maps only", 0), ("4 RT lights", 4)] {
            let breakdown = try measure(
                device: device, rtLights: lights, samples: 2, denoise: true, moving: true)
            print("[RT SHADOW COST] pass breakdown — \(label):")
            for timing in breakdown.passTimings {
                print(String(format: "[RT SHADOW COST]     %-16s %7.3f ms",
                             (timing.name as NSString).utf8String!, timing.gpuMilliseconds))
            }
            print(String(format: "[RT SHADOW COST]     %-16s %7.3f ms (sum) vs %7.3f ms (frame)",
                         ("TOTAL" as NSString).utf8String!,
                         breakdown.passTimings.reduce(0) { $0 + $1.gpuMilliseconds },
                         breakdown.gpuMs))
        }
    }

    /// Cost per shadow ray is flat to two lights and then rises sharply.
    /// The decisive split is denoise on/off at each light count — the trace and the denoise scale for
    /// different reasons, and the per-pass GPU bucket cannot attribute either (019). Frame-level delta
    /// over `rayTracedShadowRayCount` is the honest instrument, so that is what this prints.
    func testRTShadowPerRayCostAcrossLightCounts() throws {
        let device = try requireRaytracingDevice()
        print("[RT SHADOW CLIFF] device \(device.name)")

        var measurements: [Int: Measurement] = [:]
        for lights in [1, 2, 4] {
            let m = try measure(
                device: device, rtLights: lights, samples: 2, denoise: true, moving: true,
                capturingBreakdown: true)
            let mrays = Double(m.rayCount) / 1_000_000
            print(String(
                format: "[RT SHADOW CLIFF] %d light(s)  trace %6.2f ms (%5.3f ms/Mray)  denoise %6.2f ms"
                    + "  rays %9d  frame %6.2f ms",
                lights, m.traceMs, mrays > 0 ? m.traceMs / mrays : 0, m.denoiseMs, m.rayCount, m.gpuMs))
            measurements[lights] = m
        }

        // The denoise shares one depth neighbourhood across every mask layer, so its cost grows with
        // the *mask* reads only. Before that hoist it re-read 25 depth taps per layer and four layers
        // cost 8.5x one layer; the guard is deliberately loose (3x) so it fails on a return of the
        // per-layer depth re-read rather than on this harness's run-to-run variance.
        let oneLayer = try XCTUnwrap(measurements[1]).denoiseMs
        let fourLayers = try XCTUnwrap(measurements[4]).denoiseMs
        XCTAssertGreaterThan(oneLayer, 0, "denoise timing did not resolve; the guard would be vacuous")
        XCTAssertLessThan(
            fourLayers, oneLayer * 3,
            "denoise at 4 mask layers cost \(fourLayers) ms vs \(oneLayer) ms at 1 — the shared depth "
            + "neighbourhood is being re-read per layer again")
    }

    /// The host's updated profile shows `makeGeometryBuffers` + `encodeBottomLevelAccelerationStructure`
    /// on a scene whose only motion is "rotating pickups", which a rigid transform cannot cause. This
    /// isolates what *can*: a mover whose mesh **content version** bumps per frame (a deforming or
    /// keyframe-swapped model), and a mover whose mesh **identity** changes per frame (a rebuilt mesh).
    /// Identity churn is the pathological one — it also strands the previous BLAS in the cache.
    func testMeshChurnDrivesBottomLevelRebuilds() throws {
        let device = try requireRaytracingDevice()

        let rigid = try measure(
            device: device, rtLights: 4, samples: 2, denoise: true, moving: true, frames: 6)
        let deforming = try measure(
            device: device, rtLights: 4, samples: 2, denoise: true, moving: true, frames: 6,
            churn: .contentVersion)
        let reidentified = try measure(
            device: device, rtLights: 4, samples: 2, denoise: true, moving: true, frames: 6,
            churn: .meshIdentity)

        print(String(
            format: "[RT SHADOW COST] churn rigid/deform/reidentify — builds %d/%d/%d  gpu %.2f/%.2f/%.2f ms",
            rigid.accelerationBuilds, deforming.accelerationBuilds, reidentified.accelerationBuilds,
            rigid.gpuMs, deforming.gpuMs, reidentified.gpuMs))

        XCTAssertEqual(rigid.accelerationBuilds, 0, "a rigid mover rebuilds nothing")
        // Both churn modes miss the cache for the *same one* mesh, so both cost exactly one rebuild per
        // frame: a content bump invalidates the entry, a new identity never matches one. Neither touches
        // the rest of the world — which is why single-object animation cannot explain a scene-sized cost.
        XCTAssertEqual(
            deforming.accelerationBuilds, 6,
            "a per-frame content bump rebuilds exactly that one mesh's structure, once per frame")
        XCTAssertEqual(
            reidentified.accelerationBuilds, 6,
            "a fresh mesh identity per frame likewise rebuilds only that mesh")
        XCTAssertGreaterThan(
            deforming.accelerationReuses, 0,
            "every other mesh keeps its cached structure through the churn")
    }

    /// **The reported failure.** A host that culls its world (PVS, portals, streaming) submits a
    /// *different item set* every frame as the camera moves. The bottom-level cache was rebuilt from
    /// only the current frame's items, so a mesh that left the set for one frame lost its cached
    /// structure and was rebuilt from scratch when it came back — on scene-sized geometry, continuously,
    /// while the only *moving* thing was a rotating pickup. That is the `makeGeometryBuffers` +
    /// `encodeBottomLevelAccelerationStructure` the host's profile shows.
    func testCulledAndRestoredGeometryKeepsItsCachedStructure() throws {
        let device = try requireRaytracingDevice()
        let measured = try measure(
            device: device, rtLights: 4, samples: 2, denoise: true, moving: true, frames: 8,
            churn: .visibility)

        print(String(
            format: "[RT SHADOW COST] visibility churn — builds %d, reuses %d, gpu %.2f ms",
            measured.accelerationBuilds, measured.accelerationReuses, measured.gpuMs))

        XCTAssertEqual(
            measured.accelerationBuilds, 0,
            "geometry that leaves and re-enters the submitted set must keep its cached bottom-level "
                + "structure — rebuilding it is the reported per-frame cost")
    }

    /// The lifecycle claim, as a deterministic assertion rather than a timing: a moving instance over an
    /// unchanged mesh set must reuse every bottom-level structure and rebuild only the top level — the
    /// same partition the path tracer has. A per-frame BLAS rebuild is the failure this pins.
    func testMovingSceneReusesBottomLevelStructures() throws {
        let device = try requireRaytracingDevice()
        let measured = try measure(
            device: device, rtLights: 4, samples: 2, denoise: true, moving: true, frames: 6)

        XCTAssertEqual(
            measured.accelerationBuilds, 0,
            "a rigid mover must not rebuild any bottom-level structure once the cache is warm")
        XCTAssertGreaterThan(
            measured.accelerationReuses, 0,
            "the shared builder must be reusing cached bottom-level structures — and the raster path "
                + "must publish the counters, or a host cannot tell lifecycle cost from trace cost")
        XCTAssertGreaterThan(
            measured.rayCount, 0,
            "the frame must report the shadow rays it issued")
    }

    /// A fully static scene must reuse the whole acceleration frame — no top-level rebuild either.
    func testStaticSceneReusesTheWholeAccelerationFrame() throws {
        let device = try requireRaytracingDevice()
        let measured = try measure(
            device: device, rtLights: 4, samples: 2, denoise: true, moving: false, frames: 6)

        XCTAssertEqual(measured.accelerationBuilds, 0)
        XCTAssertEqual(
            measured.topLevelRebuilds, 0,
            "an unchanged scene must reuse the cached acceleration frame outright")
    }

    // MARK: - Harness

    private func requireRaytracingDevice() throws -> MTLDevice {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        guard device.supportsRaytracing else { throw XCTSkip("Device lacks hardware ray tracing") }
        return device
    }

    /// Drives live frames at the reported resolution and returns the settled GPU numbers plus the
    /// acceleration-lifecycle counters accumulated over the measured frames.
    private func measure(
        device: MTLDevice,
        rtLights: Int,
        samples: Int,
        denoise: Bool,
        moving: Bool,
        frames: Int = 12,
        capturingBreakdown: Bool = false,
        churn: MeshChurn = .none
    ) throws -> Measurement {
        let width = 1600
        let height = 1000
        let view = makeLiveView(device: device, width: width, height: height)
        let renderer = try MetalRenderer()
        renderer.shadowSettings = RendererShadowSettings(
            allowsRayTracedShadows: rtLights > 0,
            rayTracedShadowSamplesPerLight: samples,
            rayTracedShadowDenoise: denoise
        )
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        renderer.collectsPassTimings = true
        let driver = DrawDriver()
        view.delegate = driver

        let fixture = makeShadowScene(rayTracedLights: rtLights)

        // Warm-up: pipelines, caches, acceleration structures, and the pass-timing readback (published
        // one frame late).
        for _ in 0..<4 {
            if moving { fixture.mover.rotation = Vector3(0, 0.1, 0) }
            renderOneFrame(renderer: renderer, scene: fixture.scene, view: view, driver: driver)
        }

        var gpuTotal = 0.0
        var rtShadowTotal = 0.0
        var builds = 0
        var reuses = 0
        var topLevel = 0
        var lastTimings: [RendererPassTiming] = []
        var lastRayCount = 0
        var traceTotal = 0.0
        var denoiseTotal = 0.0
        for frame in 0..<frames {
            if moving { fixture.mover.rotation = Vector3(0, 0.2 + Float(frame) * 0.05, 0) }
            applyChurn(churn, to: fixture.mover, frame: frame)
            applyVisibilityChurn(churn, scene: fixture.scene, frame: frame)
            let stats = renderOneFrame(renderer: renderer, scene: fixture.scene, view: view, driver: driver)
            gpuTotal += stats.gpuFrameTimeSeconds * 1000
            rtShadowTotal += stats.passTimingsMilliseconds
                .first { $0.name == "rtShadows" }?.gpuMilliseconds ?? 0
            builds += stats.pathTracerBottomLevelBuildCount
            reuses += stats.pathTracerBottomLevelReuseCount
            topLevel += stats.pathTracerTopLevelOnlyRebuild ? 1 : 0
            lastTimings = stats.passTimingsMilliseconds
            lastRayCount = stats.rayTracedShadowRayCount
            traceTotal += stats.rayTracedShadowTraceMilliseconds
            denoiseTotal += stats.rayTracedShadowDenoiseMilliseconds
        }

        return Measurement(
            gpuMs: gpuTotal / Double(frames),
            rtShadowMs: rtShadowTotal / Double(frames),
            accelerationBuilds: builds,
            accelerationReuses: reuses,
            topLevelRebuilds: topLevel,
            rayCount: lastRayCount,
            traceMs: traceTotal / Double(frames),
            denoiseMs: denoiseTotal / Double(frames),
            passTimings: capturingBreakdown ? lastTimings : []
        )
    }

    /// Mutates the mover the way a host's model animation would, so the BLAS cache sees what it sees.
    private func applyChurn(_ churn: MeshChurn, to mover: Node, frame: Int) {
        guard churn != .none, let component = mover.getComponent(MeshComponent.self) else { return }
        switch churn {
        case .none:
            break
        case .contentVersion:
            // Same mesh id, edited vertices — bumps `contentVersion`, keeps topology.
            component.mesh.vertices[0].position.y += 0.001
        case .meshIdentity:
            // A fresh mesh value: new id, so `blasCache[meshID]` can never hit.
            component.mesh = Primitives.sphere(radius: 1 + Float(frame) * 0.0001)
        case .visibility:
            break
        }
    }

    /// Hides/shows half the static pillars on alternate frames, standing in for a host's visibility or
    /// PVS culling changing which geometry is submitted.
    private func applyVisibilityChurn(_ churn: MeshChurn, scene: Scene, frame: Int) {
        guard churn == .visibility else { return }
        let hidden = frame % 2 == 0
        for index in 0..<3 {
            scene.firstNode(named: "Pillar\(index)")?.isVisible = !hidden
        }
    }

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

    private struct Fixture {
        var scene: Scene
        var mover: Node
    }

    /// ~25k triangles of static world plus one continuously rotating instance, lit by shadow-casting
    /// point lights — the reported shape, without any host content.
    private func makeShadowScene(rayTracedLights: Int) -> Fixture {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.02, 0.02, 0.03), colorEncoding: .linear),
            ambientLight: .color(Vector3(0.05, 0.05, 0.06))
        ))
        scene.addCamera(position: Vector3(0, 6, 22), lookAt: Vector3(0, 2, 0), fov: 60, far: 300)

        let material = BasicMaterial(color: Vector3(0.6, 0.6, 0.62))
        scene.addMesh(
            name: "Floor", mesh: Primitives.cube(size: 1), material: material,
            position: Vector3(0, -0.5, 0), scale: Vector3(60, 1, 60), castsShadows: true)
        // Spheres are ~4k triangles each; six of them plus walls lands near the reported 25.7k.
        for index in 0..<6 {
            scene.addMesh(
                name: "Pillar\(index)", mesh: Primitives.sphere(radius: 1.2), material: material,
                position: Vector3(Float(index % 3) * 6 - 6, 1.5, Float(index / 3) * 8 - 4),
                castsShadows: true)
        }
        for index in 0..<4 {
            scene.addMesh(
                name: "Wall\(index)", mesh: Primitives.cube(size: 1), material: material,
                position: Vector3(index < 2 ? Float(index) * 40 - 20 : 0, 5, index < 2 ? 0 : Float(index - 2) * 40 - 20),
                scale: index < 2 ? Vector3(1, 12, 44) : Vector3(44, 12, 1),
                castsShadows: true)
        }
        let mover = scene.addMesh(
            name: "Mover", mesh: Primitives.sphere(radius: 1), material: material,
            position: Vector3(0, 2, 6), castsShadows: true)

        // Four shadow casters; the first `rayTracedLights` of them trace.
        for index in 0..<4 {
            let technique: LightShadowTechnique = index < rayTracedLights ? .rayTraced : .shadowMap
            scene.addLight(
                type: .point,
                color: Vector3(1, 0.95, 0.9),
                intensity: 12,
                range: 40,
                sourceRadius: 0.3,
                castsShadows: true,
                shadowTechnique: technique,
                position: Vector3(Float(index % 2) * 12 - 6, 8, Float(index / 2) * 12 - 6)
            )
        }
        return Fixture(scene: scene, mover: mover)
    }
}
