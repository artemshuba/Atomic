import AppKit
import MetalKit
import XCTest
@testable import AtomicBase

/// Measures what a *moving* object actually costs the live raster path, and where that cost lands.
///
/// The cost of dynamic scenes must be re-measured and
/// attributed with a same-session A/B before an implementation is chosen. The committed
/// `grid10kMovers` baseline cannot answer that on its own: it alternates the incremental index path
/// against a forced full rebuild every other frame, so its number is an upper bound, and it holds the
/// mover count fixed at 200, so it cannot separate "cost per mover" from "cost of the scene being
/// dirty at all".
///
/// Two experiments, both interleaved inside one renderer session (the methodology rule in
/// Only same-session deltas are trustworthy timing):
///   - ``testMoverCountScaling`` holds the scene at `grid10k` and sweeps the mover count
///     (0, 1, 10, 50, 200, 1000) round-robin across frames. A per-mover cost shows up as a slope; a
///     whole-scene invalidation shows up as a step between 0 and 1.
///   - ``testOneMoverCostVersusSceneSize`` holds the mover count at one and sweeps the scene size,
///     interleaving static and one-mover frames per size. This is the number that predicts a host's
///     steady-state budget: what one continuously moving object costs in an M-instance scene.
///
/// Under a plain `swift test` both run at CI scale and assert only that the fixtures render — never
/// wall-clock timing. `ATOMIC_PERF_REPORT=1` runs them full size at 1440² and prints the tables.
@MainActor
final class DynamicSceneAttributionTests: XCTestCase {
    private final class DrawDriver: NSObject, MTKViewDelegate {
        var onDraw: (() -> Void)?
        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}
        func draw(in view: MTKView) { onDraw?() }
    }

    private var window: NSWindow?

    private var perfReportEnabled: Bool {
        ProcessInfo.processInfo.environment["ATOMIC_PERF_REPORT"] == "1"
    }

    override func tearDown() async throws {
        window?.contentView = nil
        window = nil
        try await super.tearDown()
    }

    // MARK: - Harness

    private func makeHostedView(size: CGFloat) throws -> MTKView {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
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

    @discardableResult
    private func renderFrame(
        renderer: MetalRenderer,
        scene: Scene,
        view: MTKView,
        driver: DrawDriver,
        timeout: TimeInterval = 120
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

    /// One frame's measured CPU split, in milliseconds.
    private struct Sample {
        var active = 0.0
        var mainPrep = 0.0
        var workerEncode = 0.0
        var collect = 0.0
        var collectItems = 0.0
        var collectSort = 0.0
        var snapshot = 0.0
        var meshPrepare = 0.0
        var indexEntriesUpdated = 0
        var accelerationBuild = 0.0
        var bottomLevelBuilt = 0
        var bottomLevelReused = 0

        init(_ stats: RendererStats) {
            active = stats.cpuActiveFrameTimeSeconds * 1000
            mainPrep = stats.cpuMainPreparationTimeSeconds * 1000
            workerEncode = stats.cpuWorkerEncodeTimeSeconds * 1000
            collect = stats.cpuCollectTimeSeconds * 1000
            collectItems = stats.cpuCollectItemsTimeSeconds * 1000
            collectSort = stats.cpuCollectSortTimeSeconds * 1000
            snapshot = stats.cpuSnapshotCaptureTimeSeconds * 1000
            meshPrepare = stats.cpuMeshPrepareTimeSeconds * 1000
            indexEntriesUpdated = stats.indexEntriesUpdatedCount
            accelerationBuild = stats.pathTracerAccelerationBuildTimeSeconds * 1000
            bottomLevelBuilt = stats.pathTracerBottomLevelBuildCount
            bottomLevelReused = stats.pathTracerBottomLevelReuseCount
        }
    }

    private static func median(_ values: [Double]) -> Double {
        guard !values.isEmpty else { return 0 }
        let sorted = values.sorted()
        return sorted[sorted.count / 2]
    }

    private static func percentile95(_ values: [Double]) -> Double {
        guard !values.isEmpty else { return 0 }
        let sorted = values.sorted()
        return sorted[min(sorted.count - 1, Int((Double(sorted.count) * 0.95).rounded(.down)))]
    }

    private static func format(_ value: Double) -> String {
        String(format: "%6.3f", value)
    }

    /// Prints one row per measured level: the median of every stage plus the p95 of active CPU.
    private static func report(title: String, rows: [(label: String, samples: [Sample])]) {
        print("PERF \(title)")
        print("PERF   level          | activeP50 | activeP95 |  mainPrep |   collect | cItems | cSort |  snapshot | accel |  meshPrep |  worker | idxUpd")
        for row in rows {
            let s = row.samples
            let line = "PERF   \(row.label.padding(toLength: 14, withPad: " ", startingAt: 0)) |"
                + "    \(format(percentileInput(s, \.active, median: true))) |"
                + "    \(format(percentileInput(s, \.active, median: false))) |"
                + "    \(format(percentileInput(s, \.mainPrep, median: true))) |"
                + "    \(format(percentileInput(s, \.collect, median: true))) |"
                + " \(format(percentileInput(s, \.collectItems, median: true))) |"
                + " \(format(percentileInput(s, \.collectSort, median: true))) |"
                + "    \(format(percentileInput(s, \.snapshot, median: true))) |"
                + " \(format(percentileInput(s, \.accelerationBuild, median: true))) |"
                + "   \(format(percentileInput(s, \.meshPrepare, median: true))) |"
                + "  \(format(percentileInput(s, \.workerEncode, median: true))) |"
                + " \(s.map(\.indexEntriesUpdated).max() ?? 0)"
            print(line)
        }
    }

    private static func percentileInput(
        _ samples: [Sample],
        _ keyPath: KeyPath<Sample, Double>,
        median wantsMedian: Bool
    ) -> Double {
        let values = samples.map { $0[keyPath: keyPath] }
        return wantsMedian ? Self.median(values) : Self.percentile95(values)
    }

    // MARK: - Experiment 1: cost vs. mover count, fixed scene

    func testMoverCountScaling() throws {
        let scale: StressSceneFactory.Scale = perfReportEnabled ? .full : .ci
        let viewSize: CGFloat = perfReportEnabled ? 1440 : 256
        // Build one mover pool spread evenly across the grid, then sub-sample it per level so every
        // level keeps the same spatial spread (the worst case for the BVH refit's ancestor chains).
        let poolFraction = perfReportEnabled ? 0.1 : 1.0
        let fixture = StressSceneFactory.makeGrid10kMovers(scale: scale, movingFraction: poolFraction)
        let scene = fixture.fixture.scene
        let info = fixture.fixture.info
        let pool = fixture.movers

        let levels: [Int] = perfReportEnabled
            ? [0, 1, 10, 50, 200, 1000].filter { $0 <= pool.count }
            : [0, 1]
        let moverSets: [[Node]] = levels.map { level in
            guard level > 0 else { return [] }
            let stride = max(1, pool.count / level)
            var picked: [Node] = []
            var index = 0
            while index < pool.count && picked.count < level {
                picked.append(pool[index])
                index += stride
            }
            return picked
        }

        let view = try makeHostedView(size: viewSize)
        let renderer = try MetalRenderer()
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        renderer.collectsDetailedStats = true
        let driver = DrawDriver()
        view.delegate = driver

        var tick = 0
        func jitter(_ nodes: [Node]) {
            guard !nodes.isEmpty else { return }
            tick += 1
            // Bounded oscillation: a genuine transform delta every frame without drifting the scene
            // far enough to trip the index's refit-quality rebuild threshold.
            let dy = sin(Float(tick) * 0.37) * 0.004
            for node in nodes {
                var position = node.position
                position.y += dy
                node.position = position
            }
        }

        let warmupFrames = perfReportEnabled ? 24 : 4
        for _ in 0..<warmupFrames {
            jitter(moverSets.last ?? [])
            renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        }

        let stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertEqual(stats.frameStatus, .rendered)
        XCTAssertTrue(stats.didRenderFrame)

        guard perfReportEnabled else { return }

        // Round-robin across levels so thermal/background drift hits every level equally.
        let framesPerLevel = 40
        var samples: [[Sample]] = Array(repeating: [], count: levels.count)
        for round in 0..<(framesPerLevel * levels.count) {
            let levelIndex = round % levels.count
            jitter(moverSets[levelIndex])
            let frameStats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
            samples[levelIndex].append(Sample(frameStats))
        }

        print("PERF dynamic-attribution scene grid10k @\(Int(viewSize))² "
            + "[instances \(info.meshInstances), uniqueMeshes \(info.uniqueMeshes), triangles \(info.triangles)]")
        Self.report(
            title: "mover-count scaling (ms, same session, round-robin interleaved)",
            rows: zip(levels, samples).map { (label: "\($0) movers", samples: $1) }
        )
    }

    // MARK: - Experiment 5: ray-traced shadows over a moving crowd

    /// A consumer reports that ray-traced shadows cost ~+3 ms on a still scene but ~+15 ms once 300
    /// rigs are walking, and reads that as per-frame acceleration-structure rebuilds for skinned
    /// meshes. These rigs are *rigid* hierarchies, not skinned meshes, and the bottom-level cache is
    /// already keyed so that a moving rigid mesh reuses its structure — so this measures where the
    /// mover-scaled cost actually lands, by interleaving still and walking frames with the sun switched
    /// to `.rayTraced` in one session.
    func testRayTracedShadowCostUnderAMovingCrowd() throws {
        let scale: StressSceneFactory.Scale = perfReportEnabled ? .full : .ci
        let viewSize: CGFloat = perfReportEnabled ? 1440 : 256

        let crowd = StressSceneFactory.makeRiggedCrowd(scale: scale)
        let scene = crowd.fixture.scene
        let info = crowd.fixture.info
        let sunLight = try XCTUnwrap(crowd.sun.getComponent(LightComponent.self))
        sunLight.shadowTechnique = .rayTraced

        let view = try makeHostedView(size: viewSize)
        let renderer = try MetalRenderer()
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        renderer.collectsDetailedStats = true
        let driver = DrawDriver()
        view.delegate = driver

        var tick = 0
        func walk() {
            tick += 1
            let step = sin(Float(tick) * 0.31) * 0.02
            for root in crowd.rigRoots {
                var position = root.position
                position.x += step
                root.position = position
            }
        }

        let warmupFrames = perfReportEnabled ? 24 : 4
        for _ in 0..<warmupFrames {
            walk()
            renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        }

        let stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertEqual(stats.frameStatus, .rendered)
        guard renderer.device.supportsRaytracing else {
            throw XCTSkip("hardware ray tracing unavailable on this device")
        }

        guard perfReportEnabled else { return }

        var stillSamples: [Sample] = []
        var walkingSamples: [Sample] = []
        for index in 0..<60 {
            let movesThisFrame = index.isMultiple(of: 2)
            if movesThisFrame { walk() }
            let frameStats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
            if movesThisFrame {
                walkingSamples.append(Sample(frameStats))
            } else {
                stillSamples.append(Sample(frameStats))
            }
        }

        print("PERF rigged crowd + ray-traced sun @\(Int(viewSize))² "
            + "[meshInstances \(info.meshInstances), rigs \(crowd.rigRoots.count)]")
        Self.report(
            title: "ray-traced shadows: still vs walking (ms, same session, alternating frames)",
            rows: [
                (label: "still", samples: stillSamples),
                (label: "walking", samples: walkingSamples)
            ]
        )
        let stillBuild = Self.median(stillSamples.map(\.accelerationBuild))
        let walkingBuild = Self.median(walkingSamples.map(\.accelerationBuild))
        print("PERF   → acceleration build \(Self.format(stillBuild)) ms still vs "
            + "\(Self.format(walkingBuild)) ms walking; BLAS built/reused "
            + "\(walkingSamples.map(\.bottomLevelBuilt).max() ?? 0)/"
            + "\(walkingSamples.map(\.bottomLevelReused).max() ?? 0) on a walking frame")
    }

    // MARK: - Experiment 3: camera-only motion in a fully static scene

    /// The collect cache keys on the view/projection matrices as well as the scene revisions, so a
    /// moving camera invalidates it exactly like a moving object does. A game camera pans nearly every
    /// frame, which makes this — not the mover count — the common case. Interleaves "camera still" and
    /// "camera nudged" frames in one session over a scene where nothing else ever moves.
    func testCameraOnlyMotionCost() throws {
        let scale: StressSceneFactory.Scale = perfReportEnabled ? .full : .ci
        let viewSize: CGFloat = perfReportEnabled ? 1440 : 256

        let fixture = StressSceneFactory.make(.grid10k, scale: scale)
        let scene = fixture.scene
        let info = fixture.info
        let cameraNode = try XCTUnwrap(scene.activeCamera, "grid10k must ship an active camera")

        let view = try makeHostedView(size: viewSize)
        let renderer = try MetalRenderer()
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        renderer.collectsDetailedStats = true
        let driver = DrawDriver()
        view.delegate = driver

        var tick = 0
        func nudgeCamera() {
            tick += 1
            // A pan far smaller than one grid cell: enough to change the view matrix (and so the
            // collect cache key) without materially changing what is visible or the GPU workload.
            var position = cameraNode.position
            position.x += sin(Float(tick) * 0.37) * 0.002
            cameraNode.position = position
        }

        let warmupFrames = perfReportEnabled ? 24 : 4
        for _ in 0..<warmupFrames {
            nudgeCamera()
            renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        }

        let stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertEqual(stats.frameStatus, .rendered)
        XCTAssertEqual(stats.indexEntriesUpdatedCount, 0, "a camera-only frame must do no index work")

        guard perfReportEnabled else { return }

        var stillSamples: [Sample] = []
        var movingSamples: [Sample] = []
        for index in 0..<80 {
            let movesThisFrame = index.isMultiple(of: 2)
            if movesThisFrame { nudgeCamera() }
            let frameStats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
            if movesThisFrame {
                movingSamples.append(Sample(frameStats))
            } else {
                stillSamples.append(Sample(frameStats))
            }
        }

        Self.report(
            title: "camera-only motion, fully static scene — \(info.meshInstances) instances @\(Int(viewSize))² "
                + "(ms, same session, alternating frames)",
            rows: [
                (label: "camera still", samples: stillSamples),
                (label: "camera moved", samples: movingSamples)
            ]
        )
        let delta = Self.median(movingSamples.map(\.active)) - Self.median(stillSamples.map(\.active))
        print("PERF   → moving only the camera costs \(Self.format(delta)) ms active CPU in a "
            + "\(info.meshInstances)-instance scene with zero movers")
    }

    // MARK: - Experiment 3: an animated crowd of rigs under a casting sun

    /// `grid10k` is flat and unshadowed, so it cannot see either cost a real animated scene pays:
    /// propagating one transform down a hierarchy, and the shadow caster set / cascade fit / scalar
    /// shadow encoding that a casting sun turns on. This drives the rigged-crowd fixture three ways in
    /// one session — nothing moving, rig roots moving (one write each, whole chain inherits), and every
    /// joint moving — so the hierarchy and shadow terms are attributable.
    func testRiggedCrowdUnderCastingSun() throws {
        let scale: StressSceneFactory.Scale = perfReportEnabled ? .full : .ci
        let viewSize: CGFloat = perfReportEnabled ? 1440 : 256

        let crowd = StressSceneFactory.makeRiggedCrowd(scale: scale)
        let scene = crowd.fixture.scene
        let info = crowd.fixture.info

        let view = try makeHostedView(size: viewSize)
        let renderer = try MetalRenderer()
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        renderer.collectsDetailedStats = true
        let driver = DrawDriver()
        view.delegate = driver

        var tick = 0
        func walkRigRoots() {
            tick += 1
            let step = sin(Float(tick) * 0.31) * 0.02
            for root in crowd.rigRoots {
                var position = root.position
                position.x += step
                root.position = position
            }
        }
        func flexJoints() {
            tick += 1
            let angle = sin(Float(tick) * 0.23) * 0.01
            for joint in crowd.rigJoints {
                var rotation = joint.rotation
                rotation.z += angle
                joint.rotation = rotation
            }
        }

        let warmupFrames = perfReportEnabled ? 24 : 4
        for _ in 0..<warmupFrames {
            walkRigRoots()
            renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        }

        // The crowd keeps walking: a frame where nothing moves keeps the cascades it drew before
        // (`DirectionalShadowCache`) and submits no shadow draw at all.
        walkRigRoots()
        let stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertEqual(stats.frameStatus, .rendered)
        XCTAssertTrue(stats.didRenderFrame)
        let casterCount = renderer.shadowDiagnostics.shadowCasterMeshCount
        XCTAssertGreaterThan(
            casterCount, 0,
            "the sun must actually cast — otherwise this fixture measures the same shape as grid10k")
        // The rigs are one mesh and one material, so their casters must collapse into runs rather than
        // one draw each. Asserted as a ratio against the caster count so it holds at both scales, and
        // it fails loudly if shadow items stop being emitted in render-state order (which is what makes
        // compatible casters adjacent, and so batchable at all).
        let cascades = max(1, renderer.shadowDiagnostics.directionalCascadeCount)
        XCTAssertGreaterThan(stats.shadowDrawCallCount, 0, "the cascade must submit draws")
        XCTAssertLessThan(
            stats.shadowDrawCallCount, casterCount * cascades / 4,
            "shadow casters must batch: \(stats.shadowDrawCallCount) draws for "
                + "\(casterCount) casters across \(cascades) cascade(s)")
        XCTAssertGreaterThan(
            stats.shadowInstancedDrawCallCount, 0,
            "at least one caster run must submit as an instanced draw")

        guard perfReportEnabled else { return }

        let framesPerMode = 40
        var idle: [Sample] = []
        var rootsMoving: [Sample] = []
        var jointsMoving: [Sample] = []
        for round in 0..<(framesPerMode * 3) {
            switch round % 3 {
            case 1: walkRigRoots()
            case 2: flexJoints()
            default: break
            }
            let frameStats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
            switch round % 3 {
            case 1: rootsMoving.append(Sample(frameStats))
            case 2: jointsMoving.append(Sample(frameStats))
            default: idle.append(Sample(frameStats))
            }
        }

        // Instanced-vs-scalar shadow encoding, interleaved on the same running renderer so both sides
        // meet identical machine load — the only comparison the methodology rule treats as trustworthy.
        var instancedWorker: [Double] = []
        var scalarWorker: [Double] = []
        var instancedShadowDraws = 0
        var scalarShadowDraws = 0
        for round in 0..<80 {
            walkRigRoots()
            let usesInstancing = round.isMultiple(of: 2)
            renderer.usesInstancedShadowSubmission = usesInstancing
            let frameStats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
            if usesInstancing {
                instancedWorker.append(frameStats.cpuWorkerEncodeTimeSeconds * 1000)
                instancedShadowDraws = frameStats.shadowDrawCallCount
            } else {
                scalarWorker.append(frameStats.cpuWorkerEncodeTimeSeconds * 1000)
                scalarShadowDraws = frameStats.shadowDrawCallCount
            }
        }
        renderer.usesInstancedShadowSubmission = true
        print("PERF rigged crowd shadow encoding A/B (worker encode ms, same session, interleaved): "
            + "instanced \(Self.format(Self.median(instancedWorker))) "
            + "[\(instancedShadowDraws) shadow draws] vs "
            + "scalar \(Self.format(Self.median(scalarWorker))) "
            + "[\(scalarShadowDraws) shadow draws]")

        print("PERF rigged crowd @\(Int(viewSize))² [meshInstances \(info.meshInstances), "
            + "rigs \(crowd.rigRoots.count) x \(crowd.rigJoints.count / max(1, crowd.rigRoots.count)) joints, "
            + "animated nodes \(crowd.rigJoints.count), triangles \(info.triangles), casting sun]")
        Self.report(
            title: "rigged crowd — hierarchy + casting sun (ms, same session, round-robin)",
            rows: [
                (label: "idle", samples: idle),
                (label: "rig roots", samples: rootsMoving),
                (label: "all joints", samples: jointsMoving)
            ]
        )
    }

    // MARK: - Experiment 2: cost of a single mover vs. scene size

    func testOneMoverCostVersusSceneSize() throws {
        let viewSize: CGFloat = perfReportEnabled ? 1440 : 256
        let scales: [Double] = perfReportEnabled ? [1.0, 0.5, 0.2, 0.1] : [0.02]

        for scaleValue in scales {
            let scale = StressSceneFactory.Scale(scaleValue)
            let fixture = StressSceneFactory.makeGrid10kMovers(scale: scale, movingFraction: 0.0001)
            let scene = fixture.fixture.scene
            let info = fixture.fixture.info
            let mover = Array(fixture.movers.prefix(1))

            let view = try makeHostedView(size: viewSize)
            let renderer = try MetalRenderer()
            try renderer.attachTo(view: view)
            renderer.updateDrawableSize(to: view.drawableSize)
            renderer.collectsDetailedStats = true
            let driver = DrawDriver()
            view.delegate = driver

            var tick = 0
            func jitter() {
                tick += 1
                let dy = sin(Float(tick) * 0.37) * 0.004
                for node in mover {
                    var position = node.position
                    position.y += dy
                    node.position = position
                }
            }

            let warmupFrames = perfReportEnabled ? 24 : 4
            for _ in 0..<warmupFrames {
                jitter()
                renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
            }

            let stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
            XCTAssertEqual(stats.frameStatus, .rendered)

            guard perfReportEnabled else {
                window?.contentView = nil
                window = nil
                continue
            }

            var staticSamples: [Sample] = []
            var moverSamples: [Sample] = []
            for index in 0..<80 {
                let movesThisFrame = index.isMultiple(of: 2)
                if movesThisFrame { jitter() }
                let frameStats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
                if movesThisFrame {
                    moverSamples.append(Sample(frameStats))
                } else {
                    staticSamples.append(Sample(frameStats))
                }
            }

            Self.report(
                title: "one mover vs static — \(info.meshInstances) instances @\(Int(viewSize))² "
                    + "(ms, same session, alternating frames)",
                rows: [
                    (label: "static", samples: staticSamples),
                    (label: "1 mover", samples: moverSamples)
                ]
            )
            let delta = Self.median(moverSamples.map(\.active)) - Self.median(staticSamples.map(\.active))
            print("PERF   → one mover costs \(Self.format(delta)) ms active CPU in a "
                + "\(info.meshInstances)-instance scene")

            window?.contentView = nil
            window = nil
        }
    }
}
