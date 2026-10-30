import AppKit
import AtomicStreamGrid
import MetalKit
import XCTest
@testable import AtomicBase

/// Drives each ``StressSceneFactory`` fixture through the **live** frame path — the same real
/// `MTKView` / async-worker / present-commit shape as `LiveRenderPathSmokeTests` — and, under
/// `ATOMIC_PERF_REPORT=1`, prints per-fixture CPU frame time plus per-pass GPU milliseconds.
///
/// An objective referee for scalability work: the
/// stress fixtures wired to a measurement surface.
///
/// Two modes, selected by the `ATOMIC_PERF_REPORT` environment variable:
///   - **plain `swift test`** (no env var): fixtures are built at ``StressSceneFactory/Scale/ci``
///     (~2% of full size) and only functional correctness is asserted — the scene builds, renders,
///     `status == .rendered`, no crash. **No wall-clock timing is ever asserted** (I.1 acceptance).
///   - **`ATOMIC_PERF_REPORT=1`**: fixtures are built at full size, `collectsPassTimings` is enabled,
///     and average/max CPU frame time over settled frames plus `passTimingsMilliseconds` are printed
///     for transcription into the baselines doc. Per-pass GPU timing is device-guarded and is currently
///     unavailable in Metal; empty means unavailable, not zero work.
@MainActor
final class ScaleBaselineTests: XCTestCase {
    private final class DrawDriver: NSObject, MTKViewDelegate {
        var onDraw: (() -> Void)?
        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}
        func draw(in view: MTKView) { onDraw?() }
    }

    // Longer regression probes; these still do not replace native-cadence/p99 or overnight acceptance.
    private static let perfWarmupFrames = 300
    private static let perfMeasuredFrames = 600
    private var window: NSWindow?

    private var perfReportEnabled: Bool {
        ProcessInfo.processInfo.environment["ATOMIC_PERF_REPORT"] == "1"
    }

    // `async` so the override inherits the class's `@MainActor` isolation (matches
    // `LiveRenderPathSmokeTests`).
    override func tearDown() async throws {
        window?.contentView = nil
        window = nil
        try await super.tearDown()
    }

    // MARK: - Harness (mirrors LiveRenderPathSmokeTests)

    private func makeHostedView(size: CGSize = CGSize(width: 512, height: 512)) throws -> MTKView {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let rect = NSRect(x: 0, y: 0, width: size.width, height: size.height)
        let view = MTKView(frame: rect, device: device)
        view.isPaused = true
        view.enableSetNeedsDisplay = false
        view.autoResizeDrawable = false
        view.drawableSize = CGSize(width: size.width, height: size.height)
        let host = NSWindow(contentRect: rect, styleMask: [.borderless], backing: .buffered, defer: false)
        host.contentView = view
        window = host
        return view
    }

    /// Renders exactly one real frame (completion awaited) and returns the published stats.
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

    // MARK: - Per-fixture driver

    /// Builds `kind`, renders it through the live path, and — under `ATOMIC_PERF_REPORT` — reports
    /// CPU/GPU timing. Under a plain run, asserts only that it renders.
    private func runFixture(_ kind: StressSceneFactory.Kind) throws {
        // Perf runs use full-size fixtures at 2560x1440; CI uses reduced size at a small target so the
        // whole suite stays cheap. The perf resolution is picked per the T1 gate (1440p raster).
        let scale: StressSceneFactory.Scale = perfReportEnabled ? .full : .ci
        let viewSize = perfReportEnabled ? CGSize(width: 2560, height: 1440) : CGSize(width: 256, height: 256)

        let fixture = StressSceneFactory.make(kind, scale: scale)
        let scene = fixture.scene
        let info = fixture.info

        let view = try makeHostedView(size: viewSize)
        // Local shadow capacities are immutable after renderer construction.
        let shadowSettings = kind == .lights512
            ? RendererShadowSettings(maxPointShadowLights: 16) : RendererShadowSettings()
        let renderer = try MetalRenderer(configuration: RenderConfiguration(shadowSettings: shadowSettings))
        if kind == .lights512 { XCTAssertEqual(renderer.shadowSettings.maxPointShadowLights, 16) }
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        renderer.collectsDetailedStats = true
        if perfReportEnabled {
            renderer.collectsPassTimings = true
        }
        let driver = DrawDriver()
        view.delegate = driver

        // Warm-up: resource uploads, pipeline/IBL fallbacks, Hi-Z gate + shadow-cache settling. The
        // full T1 A/B gives each side the same number of interleaved warm-ups in the same renderer session.
        let isGrid10k = kind == .grid10k
        let warmupFrames = perfReportEnabled ? (isGrid10k ? Self.perfWarmupFrames * 2 : Self.perfWarmupFrames) : 4
        for index in 0..<warmupFrames {
            if perfReportEnabled && isGrid10k {
                renderer.usesInstancedMeshDrawing = index.isMultiple(of: 2)
            }
            renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        }

        // Functional correctness — asserted in both modes, but the *only* assertions in CI.
        renderer.usesInstancedMeshDrawing = true
        let stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertEqual(stats.frameStatus, .rendered, "\(kind.rawValue) did not render (status \(stats.frameStatus))")
        XCTAssertTrue(stats.didRenderFrame, "\(kind.rawValue) produced no frame")
        XCTAssertEqual(stats.indexEntriesUpdatedCount, 0, "a warm static fixture must publish no index updates")
        XCTAssertEqual(stats.indexRebuildCount, 0, "a warm static fixture must publish no index rebuild")
        XCTAssertEqual(stats.indexRefitCount, 0, "a warm static fixture must publish no index refit")
        XCTAssertEqual(
            stats.rasterSampleCount,
            renderer.device.supportsTextureSampleCount(4) ? 4 : renderer.rasterSampleCount,
            "live fixture must exercise the renderer's deterministic default MSAA contract"
        )
        if kind == .lights512 {
            XCTAssertEqual(stats.lightCount, info.lights, "The many-light load must reach the renderer")
            XCTAssertEqual(stats.droppedLightCount, 0)
            XCTAssertEqual(renderer.shadowDiagnostics.pointShadowActiveCount, max(1, scale.count(16)))
            XCTAssertEqual(renderer.shadowDiagnostics.spotShadowActiveCount, 0)
        }
        if isGrid10k {
            assertGrid10kFixtureContract(info, scale: scale)
            assertGrid10kInstancedStats(stats, info: info)
        }

        guard perfReportEnabled else { return }

        if isGrid10k {
            try runGrid10kInterleavedAB(
                renderer: renderer,
                scene: scene,
                view: view,
                driver: driver,
                info: info,
                viewSize: viewSize
            )
            return
        }

        // Settled-frame measurement.
        let measuredFrames = Self.perfMeasuredFrames
        var cpuTimes: [Double] = []
        var cpuActiveTimes: [Double] = []
        var cpuWorkerTimes: [Double] = []
        var gpuTimes: [Double] = []
        cpuTimes.reserveCapacity(measuredFrames)
        var lastPassTimings: [RendererPassTiming] = []
        var lastStats = stats
        for _ in 0..<measuredFrames {
            let frameStats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
            cpuTimes.append(frameStats.cpuFrameTimeSeconds)
            cpuActiveTimes.append(frameStats.cpuActiveFrameTimeSeconds)
            cpuWorkerTimes.append(frameStats.cpuWorkerEncodeTimeSeconds)
            if frameStats.gpuFrameTimeSeconds > 0 { gpuTimes.append(frameStats.gpuFrameTimeSeconds) }
            if !frameStats.passTimingsMilliseconds.isEmpty {
                lastPassTimings = frameStats.passTimingsMilliseconds
            }
            lastStats = frameStats
        }
        let avgMs = cpuTimes.reduce(0, +) / Double(cpuTimes.count) * 1000
        let maxMs = (cpuTimes.max() ?? 0) * 1000

        print("PERF fixture \(kind.rawValue) @\(Int(viewSize.width))x\(Int(viewSize.height)) "
            + "[instances \(info.meshInstances), uniqueMeshes \(info.uniqueMeshes), "
            + "uniqueMaterials \(info.uniqueMaterials > 0 ? String(info.uniqueMaterials) : "unrecorded"), "
            + "meshMaterialPairs \(info.meshMaterialCombinations > 0 ? String(info.meshMaterialCombinations) : "unrecorded"), "
            + "triangles \(info.triangles), lights \(info.lights), nodes \(info.nodes)]: "
            + "CPU avg \(String(format: "%.3f", avgMs)) ms, max \(String(format: "%.3f", maxMs)) ms "
            + "over \(cpuTimes.count) frames")
        if lastPassTimings.isEmpty {
            print("PERF fixture \(kind.rawValue) GPU per-pass: (unavailable: per-encoder attribution not implemented)")
        } else {
            let passes = lastPassTimings
                .map { "\($0.name) \(String(format: "%.3f", $0.gpuMilliseconds)) ms" }
                .joined(separator: ", ")
            print("PERF fixture \(kind.rawValue) GPU per-pass: \(passes)")
        }

        try PerfGateMetrics.writeIfEnabled(PerfGateMetrics.capture(
            fixture: kind.rawValue,
            stats: lastStats,
            cpuActiveMs: cpuActiveTimes.map { $0 * 1000 },
            cpuWorkerEncodeMs: cpuWorkerTimes.map { $0 * 1000 },
            cpuFrameMs: cpuTimes.map { $0 * 1000 },
            gpuMs: gpuTimes.map { $0 * 1000 },
            deviceAllocatedBytes: renderer.device.currentAllocatedSize,
                shadowMapLightCount: renderer.shadowDiagnostics.pointShadowActiveCount
                    + renderer.shadowDiagnostics.spotShadowActiveCount,
            viewportSize: view.drawableSize, rasterResolutionScale: renderer.rasterResolutionScale,
            warmupFrames: Self.perfWarmupFrames))
    }

    private struct GridPerfSample {
        let workerEncode: Double
        let activeCPU: Double
        let totalCPU: Double
    }

    /// `RendererStats.gpuFrameTimeSeconds` describes the previously completed frame. This helper
    /// assigns each reported value to the mode submitted on the prior measured iteration; the first
    /// report is discarded and one drain frame supplies the final measured iteration's GPU value.
    private struct OneFrameLateGPUAttributor {
        private var previousMeasuredMode: Bool?

        mutating func consume(
            reportedSeconds: Double,
            currentModeUsesInstancing: Bool
        ) -> (usesInstancing: Bool, seconds: Double)? {
            defer { previousMeasuredMode = currentModeUsesInstancing }
            guard let previousMeasuredMode, reportedSeconds > 0 else { return nil }
            return (previousMeasuredMode, reportedSeconds)
        }
    }

    private func runGrid10kInterleavedAB(
        renderer: MetalRenderer,
        scene: Scene,
        view: MTKView,
        driver: DrawDriver,
        info: StressSceneFactory.FixtureInfo,
        viewSize: CGSize
    ) throws {
        let measuredFramesPerSide = Self.perfMeasuredFrames
        var instanced: [GridPerfSample] = []
        var scalar: [GridPerfSample] = []
        var lastInstancedStats: RendererStats?
        var instancedGPUSeconds: [Double] = []
        var scalarGPUSeconds: [Double] = []
        var gpuAttributor = OneFrameLateGPUAttributor()
        instanced.reserveCapacity(measuredFramesPerSide)
        scalar.reserveCapacity(measuredFramesPerSide)

        for index in 0..<(measuredFramesPerSide * 2) {
            let usesInstancing = index.isMultiple(of: 2)
            renderer.usesInstancedMeshDrawing = usesInstancing
            let frameStats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
            if usesInstancing {
                assertGrid10kInstancedStats(frameStats, info: info)
            } else {
                assertGrid10kScalarStats(frameStats, info: info)
            }
            let sample = GridPerfSample(
                workerEncode: frameStats.cpuWorkerEncodeTimeSeconds,
                activeCPU: frameStats.cpuActiveFrameTimeSeconds,
                totalCPU: frameStats.cpuFrameTimeSeconds
            )
            if let gpu = gpuAttributor.consume(
                reportedSeconds: frameStats.gpuFrameTimeSeconds,
                currentModeUsesInstancing: usesInstancing
            ) {
                if gpu.usesInstancing {
                    instancedGPUSeconds.append(gpu.seconds)
                } else {
                    scalarGPUSeconds.append(gpu.seconds)
                }
            }
            if usesInstancing {
                instanced.append(sample)
                lastInstancedStats = frameStats
            } else {
                scalar.append(sample)
            }
        }
        // Drain the one-frame-late GPU diagnostic for the final measured frame. The drain frame's own CPU
        // values are intentionally excluded from both A/B samples.
        renderer.usesInstancedMeshDrawing = true
        let drainStats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        if let gpu = gpuAttributor.consume(
            reportedSeconds: drainStats.gpuFrameTimeSeconds,
            currentModeUsesInstancing: true
        ) {
            if gpu.usesInstancing {
                instancedGPUSeconds.append(gpu.seconds)
            } else {
                scalarGPUSeconds.append(gpu.seconds)
            }
        }
        func values(_ samples: [GridPerfSample], _ keyPath: KeyPath<GridPerfSample, Double>) -> [Double] {
            samples.map { $0[keyPath: keyPath] * 1000 }
        }
        func summary(_ values: [Double]) -> (average: Double, median: Double, p95: Double) {
            let sorted = values.sorted()
            let average = sorted.reduce(0, +) / Double(max(1, sorted.count))
            let median: Double
            if sorted.isEmpty {
                median = 0
            } else if sorted.count.isMultiple(of: 2) {
                median = (sorted[sorted.count / 2 - 1] + sorted[sorted.count / 2]) * 0.5
            } else {
                median = sorted[sorted.count / 2]
            }
            let p95Index = max(0, min(sorted.count - 1, Int(ceil(Double(sorted.count) * 0.95)) - 1))
            return (average, median, sorted.isEmpty ? 0 : sorted[p95Index])
        }
        func format(_ value: Double) -> String { String(format: "%.3f", value) }

        let instancedWorker = summary(values(instanced, \.workerEncode))
        let scalarWorker = summary(values(scalar, \.workerEncode))
        let instancedActive = summary(values(instanced, \.activeCPU))
        let scalarActive = summary(values(scalar, \.activeCPU))
        let instancedTotal = summary(values(instanced, \.totalCPU))
        let scalarTotal = summary(values(scalar, \.totalCPU))
        let instancedGPU = summary(instancedGPUSeconds.map { $0 * 1000 })
        let scalarGPU = summary(scalarGPUSeconds.map { $0 * 1000 })
        let workerSpeedup = instancedWorker.average > 0
            ? scalarWorker.average / instancedWorker.average
            : 0
        let gpuChangePercent = scalarGPU.average > 0
            ? (instancedGPU.average / scalarGPU.average - 1) * 100
            : 0

        print("PERF fixture grid10k @\(Int(viewSize.width))x\(Int(viewSize.height)) "
            + "[instances \(info.meshInstances), uniqueMeshes \(info.uniqueMeshes), "
            + "uniqueMaterials \(info.uniqueMaterials), meshMaterialPairs \(info.meshMaterialCombinations), "
            + "triangles \(info.triangles)]: interleaved A/B, \(Self.perfWarmupFrames) warmup + \(Self.perfMeasuredFrames) measured frames/side")
        print("PERF grid10k worker encode ms avg/median/p95: instanced "
            + "\(format(instancedWorker.average))/\(format(instancedWorker.median))/\(format(instancedWorker.p95)), "
            + "scalar \(format(scalarWorker.average))/\(format(scalarWorker.median))/\(format(scalarWorker.p95)), "
            + "speedup \(format(workerSpeedup))x")
        print("PERF grid10k active CPU ms avg/median/p95: instanced "
            + "\(format(instancedActive.average))/\(format(instancedActive.median))/\(format(instancedActive.p95)), "
            + "scalar \(format(scalarActive.average))/\(format(scalarActive.median))/\(format(scalarActive.p95))")
        print("PERF grid10k total CPU ms avg/median/p95: instanced "
            + "\(format(instancedTotal.average))/\(format(instancedTotal.median))/\(format(instancedTotal.p95)), "
            + "scalar \(format(scalarTotal.average))/\(format(scalarTotal.median))/\(format(scalarTotal.p95))")
        if instancedGPUSeconds.isEmpty && scalarGPUSeconds.isEmpty {
            print("PERF grid10k GPU: unavailable on this device")
        } else {
            print("PERF grid10k GPU ms avg/median/p95 (attributed to previous submitted mode): instanced "
                + "\(format(instancedGPU.average))/\(format(instancedGPU.median))/\(format(instancedGPU.p95)) "
                + "[\(instancedGPUSeconds.count)/\(measuredFramesPerSide)], scalar "
                + "\(format(scalarGPU.average))/\(format(scalarGPU.median))/\(format(scalarGPU.p95)) "
                + "[\(scalarGPUSeconds.count)/\(measuredFramesPerSide)], change \(format(gpuChangePercent))%")
        }
        print("PERF grid10k exact counters: instanced forward draws \(info.meshMaterialCombinations), "
            + "logical instances \(info.meshInstances), triangles \(info.triangles), "
            + "largest batch \(Int(ceil(Double(info.meshInstances) / Double(info.meshMaterialCombinations)))), "
            + "ring bytes \(info.meshInstances * 128); scalar forward draws \(info.meshInstances)")

        // Gate emission uses the instanced (production-default) samples: the perf/memory baseline is
        // for the path the engine actually ships, not the scalar control.
        if let lastInstancedStats {
            try PerfGateMetrics.writeIfEnabled(PerfGateMetrics.capture(
                fixture: "grid10k",
                stats: lastInstancedStats,
                cpuActiveMs: values(instanced, \.activeCPU),
                cpuWorkerEncodeMs: values(instanced, \.workerEncode),
                cpuFrameMs: values(instanced, \.totalCPU),
                gpuMs: instancedGPUSeconds.map { $0 * 1000 },
                deviceAllocatedBytes: renderer.device.currentAllocatedSize,
                shadowMapLightCount: renderer.shadowDiagnostics.pointShadowActiveCount
                    + renderer.shadowDiagnostics.spotShadowActiveCount,
                viewportSize: view.drawableSize, rasterResolutionScale: renderer.rasterResolutionScale,
                warmupFrames: Self.perfWarmupFrames,
                controlCpuFrameMs: values(scalar, \.totalCPU), controlGpuMs: scalarGPUSeconds.map { $0 * 1000 }))
        }
    }

    func testOneFrameLateGPUAttributionTracksPreviousModeExactly() {
        var attributor = OneFrameLateGPUAttributor()
        XCTAssertNil(attributor.consume(reportedSeconds: 0.010, currentModeUsesInstancing: true))
        let first = attributor.consume(reportedSeconds: 0.020, currentModeUsesInstancing: false)
        XCTAssertEqual(first?.usesInstancing, true)
        XCTAssertEqual(first?.seconds, 0.020)
        let second = attributor.consume(reportedSeconds: 0.030, currentModeUsesInstancing: true)
        XCTAssertEqual(second?.usesInstancing, false)
        XCTAssertEqual(second?.seconds, 0.030)
    }

    func testOneFrameLateGPUAttributionTreatsUnavailableSamplesAsMissingWithoutLosingMode() {
        var attributor = OneFrameLateGPUAttributor()
        XCTAssertNil(attributor.consume(reportedSeconds: 0, currentModeUsesInstancing: true))
        XCTAssertNil(attributor.consume(reportedSeconds: 0, currentModeUsesInstancing: false))

        let recovered = attributor.consume(reportedSeconds: 0.012, currentModeUsesInstancing: true)
        XCTAssertEqual(recovered?.usesInstancing, false)
        XCTAssertEqual(recovered?.seconds, 0.012)
    }

    private func assertGrid10kFixtureContract(
        _ info: StressSceneFactory.FixtureInfo,
        scale: StressSceneFactory.Scale,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        if scale == .full {
            XCTAssertEqual(info.meshInstances, 10_000, file: file, line: line)
            XCTAssertEqual(info.uniqueMeshes, 100, file: file, line: line)
            XCTAssertEqual(info.uniqueMaterials, 16, file: file, line: line)
            XCTAssertEqual(info.meshMaterialCombinations, 1_600, file: file, line: line)
            XCTAssertEqual(info.triangles, 516_000, file: file, line: line)
        } else {
            XCTAssertEqual(info.meshInstances, 200, file: file, line: line)
            XCTAssertEqual(info.uniqueMeshes, 4, file: file, line: line)
            XCTAssertEqual(info.uniqueMaterials, 16, file: file, line: line)
            XCTAssertEqual(info.meshMaterialCombinations, 64, file: file, line: line)
            XCTAssertEqual(info.triangles, 8_400, file: file, line: line)
        }
    }

    private func assertGrid10kInstancedStats(
        _ stats: RendererStats,
        info: StressSceneFactory.FixtureInfo,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        XCTAssertEqual(stats.drawnMeshInstanceCount, info.meshInstances, file: file, line: line)
        XCTAssertEqual(stats.drawnTriangleCount, info.triangles, file: file, line: line)
        XCTAssertEqual(stats.forwardMeshDrawCallCount, info.meshMaterialCombinations, file: file, line: line)
        XCTAssertEqual(stats.instancedDrawCallCount, info.meshMaterialCombinations, file: file, line: line)
        XCTAssertEqual(stats.largestInstanceBatch,
                       Int(ceil(Double(info.meshInstances) / Double(info.meshMaterialCombinations))),
                       file: file, line: line)
        XCTAssertEqual(stats.instanceBufferByteCount, info.meshInstances * 128, file: file, line: line)
        XCTAssertEqual(stats.instancingFallbackCount, 0, file: file, line: line)
    }

    private func assertGrid10kScalarStats(
        _ stats: RendererStats,
        info: StressSceneFactory.FixtureInfo,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        XCTAssertEqual(stats.drawnMeshInstanceCount, info.meshInstances, file: file, line: line)
        XCTAssertEqual(stats.drawnTriangleCount, info.triangles, file: file, line: line)
        XCTAssertEqual(stats.forwardMeshDrawCallCount, info.meshInstances, file: file, line: line)
        XCTAssertEqual(stats.instancedDrawCallCount, 0, file: file, line: line)
        XCTAssertEqual(stats.largestInstanceBatch, 1, file: file, line: line)
        XCTAssertEqual(stats.instanceBufferByteCount, 0, file: file, line: line)
        XCTAssertEqual(stats.instancingFallbackCount, info.meshInstances, file: file, line: line)
    }

    // MARK: - Movers fixture (incremental SceneRenderIndex)

    /// Drives `grid10kMovers` through the live path while re-positioning the mover subset each frame,
    /// so the incremental `SceneRenderIndex` update path (not a full rebuild) runs every frame. Asserts
    /// in both modes that per-frame index work is proportional to the mover count, not the
    /// total scene size — via `RendererStats.indexEntriesUpdatedCount` / `indexRebuildCount`; under
    /// `ATOMIC_PERF_REPORT` it also reports CPU frame time for the baselines doc.
    private func runMoverFixture() throws {
        let scale: StressSceneFactory.Scale = perfReportEnabled ? .full : .ci
        let viewSize = perfReportEnabled ? CGSize(width: 2560, height: 1440) : CGSize(width: 256, height: 256)

        let mover = StressSceneFactory.makeGrid10kMovers(scale: scale)
        let scene = mover.fixture.scene
        let info = mover.fixture.info
        let movers = mover.movers

        let view = try makeHostedView(size: viewSize)
        let renderer = try MetalRenderer()
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        renderer.collectsDetailedStats = true
        if perfReportEnabled { renderer.collectsPassTimings = true }
        let driver = DrawDriver()
        view.delegate = driver

        // Jitter every mover by a tiny per-frame offset so each frame is a genuine transform-only delta.
        var tick = 0
        func advanceMovers() {
            tick += 1
            let dy = sin(Float(tick) * 0.05) * 0.25
            for node in movers {
                var p = node.position
                p.y += dy * 0.01
                node.position = p
            }
        }

        let warmupFrames = perfReportEnabled ? Self.perfWarmupFrames : 4
        for _ in 0..<warmupFrames {
            advanceMovers()
            renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        }

        // Functional + acceptance-1 assertions (both modes). A warm index moving only the mover subset
        // must update ≈ movers.count entries and never fall back to a full rebuild.
        advanceMovers()
        let stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertEqual(stats.frameStatus, .rendered)
        XCTAssertTrue(stats.didRenderFrame)
        XCTAssertEqual(stats.indexRebuildCount, 0,
                       "moving objects must not rebuild the whole index (movers \(movers.count) of \(info.meshInstances))")
        XCTAssertEqual(stats.indexEntriesUpdatedCount, movers.count,
                       "per-frame index work must track the mover count, not scene size")
        XCTAssertLessThan(stats.indexEntriesUpdatedCount, info.meshInstances,
                          "movers must be a small fraction of the scene (N << M)")

        guard perfReportEnabled else { return }

        // Interleaved same-session A/B:
        // alternate the incremental update+refit path (A) against forced full-rebuild-per-frame (B, the
        // pre-optimization behavior) on the same running renderer, so the only difference is the index
        // update strategy under identical system load.
        let measuredFrames = Self.perfMeasuredFrames * 2
        var incrementalTimes: [Double] = []
        var incrementalActiveTimes: [Double] = []
        var incrementalWorkerTimes: [Double] = []
        var incrementalGPUTimes: [Double] = []
        var rebuildTimes: [Double] = []
        var lastIncrementalStats: RendererStats?
        for i in 0..<measuredFrames {
            advanceMovers()
            renderer.incrementalIndexUpdatesEnabled = (i % 2 == 0)
            let frameStats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
            if i % 2 == 0 {
                incrementalTimes.append(frameStats.cpuFrameTimeSeconds)
                incrementalActiveTimes.append(frameStats.cpuActiveFrameTimeSeconds)
                incrementalWorkerTimes.append(frameStats.cpuWorkerEncodeTimeSeconds)
                lastIncrementalStats = frameStats
            } else {
                rebuildTimes.append(frameStats.cpuFrameTimeSeconds)
                // GPU frame timing describes the previously completed frame, which is the
                // incremental side on every odd iteration of this alternating A/B.
                if frameStats.gpuFrameTimeSeconds > 0 {
                    incrementalGPUTimes.append(frameStats.gpuFrameTimeSeconds)
                }
            }
        }
        renderer.incrementalIndexUpdatesEnabled = true
        func avg(_ v: [Double]) -> Double { v.isEmpty ? 0 : v.reduce(0, +) / Double(v.count) * 1000 }
        print("PERF fixture grid10kMovers @\(Int(viewSize.width))x\(Int(viewSize.height)) "
            + "[instances \(info.meshInstances), movers \(movers.count), triangles \(info.triangles)]: "
            + "A/B interleaved CPU frame time — incremental \(String(format: "%.3f", avg(incrementalTimes))) ms "
            + "vs full-rebuild \(String(format: "%.3f", avg(rebuildTimes))) ms "
            + "(incremental index: updated \(stats.indexEntriesUpdatedCount)/frame, rebuilds \(stats.indexRebuildCount))")

        if let lastIncrementalStats {
            try PerfGateMetrics.writeIfEnabled(PerfGateMetrics.capture(
                fixture: "grid10kMovers",
                stats: lastIncrementalStats,
                cpuActiveMs: incrementalActiveTimes.map { $0 * 1000 },
                cpuWorkerEncodeMs: incrementalWorkerTimes.map { $0 * 1000 },
                cpuFrameMs: incrementalTimes.map { $0 * 1000 },
                gpuMs: incrementalGPUTimes.map { $0 * 1000 },
                deviceAllocatedBytes: renderer.device.currentAllocatedSize,
                shadowMapLightCount: renderer.shadowDiagnostics.pointShadowActiveCount
                    + renderer.shadowDiagnostics.spotShadowActiveCount,
                viewportSize: view.drawableSize, rasterResolutionScale: renderer.rasterResolutionScale,
                warmupFrames: Self.perfWarmupFrames,
                controlCpuFrameMs: rebuildTimes.map { $0 * 1000 }))
        }
    }

    // MARK: - streamGrid (world-streaming referee)

    /// Walks `streamGrid` with the naive driver through the live path: warm-up on the starting ring,
    /// then one measured pass of the path (`StreamGridConfiguration.perfGate`: the full grid paced to
    /// ``perfMeasuredFrames`` ticks). Unlike the static fixtures, the gate's frame-path, upload and index
    /// counters are run totals over the pass, so streaming work shows up as exact counter changes; draw and
    /// memory values come from the settled final frame after the teleport back. Exact per-frame
    /// assertions live in `StreamGridNaiveDriverTests`; this asserts the run-level identities.
    private func runStreamGridFixture() throws {
        let configuration: StreamGridConfiguration = perfReportEnabled ? .perfGate : .reduced
        let grid = StreamGrid(assets: try StreamGridAssets.prepare(configuration: configuration))
        let path = StreamGridCameraPath(configuration: configuration)
        let streaming = NaiveStreamingDriver(grid: grid)
        if perfReportEnabled { XCTAssertEqual(path.tickCount, Self.perfMeasuredFrames) }

        let viewSize = perfReportEnabled ? CGSize(width: 2560, height: 1440) : CGSize(width: 256, height: 144)
        let view = try makeHostedView(size: viewSize)
        let renderer = try MetalRenderer()
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        renderer.collectsDetailedStats = true
        if perfReportEnabled { renderer.collectsPassTimings = true }
        grid.camera.getComponent(CameraComponent.self)?.setAspect(
            width: Float(viewSize.width), height: Float(viewSize.height))
        let driver = DrawDriver()
        view.delegate = driver

        // Warm-up on the starting ring: pipelines, shadow targets and the first ring's resources.
        let start = path.sample(at: 0)
        path.apply(start, to: grid.camera)
        streaming.update(cameraPosition: start.focus)
        for _ in 0..<(perfReportEnabled ? Self.perfWarmupFrames : 4) {
            renderFrame(renderer: renderer, scene: grid.scene, view: view, driver: driver)
        }

        var totals = StreamingCounters()
        var meshUploads = 0
        var textureUploads = 0
        var cpuTimes: [Double] = []
        var cpuActiveTimes: [Double] = []
        var cpuWorkerTimes: [Double] = []
        var gpuTimes: [Double] = []
        var lastStats = RendererStats()
        for tick in 0..<path.tickCount {
            let sample = path.sample(at: tick)
            path.apply(sample, to: grid.camera)
            let update = streaming.update(cameraPosition: sample.focus)
            let stats = renderFrame(renderer: renderer, scene: grid.scene, view: view, driver: driver)
            XCTAssertEqual(stats.frameStatus, .rendered, "streamGrid tick \(tick)")
            totals.record(update)
            totals.record(stats)
            meshUploads += stats.meshUploadCount
            textureUploads += stats.textureUploadCount
            cpuTimes.append(stats.cpuFrameTimeSeconds)
            cpuActiveTimes.append(stats.cpuActiveFrameTimeSeconds)
            cpuWorkerTimes.append(stats.cpuWorkerEncodeTimeSeconds)
            if stats.gpuFrameTimeSeconds > 0 { gpuTimes.append(stats.gpuFrameTimeSeconds) }
            lastStats = stats
        }

        // Run-level identities of the naive driver (both modes).
        let texturesPerCell = StreamGridConfiguration.texturesPerCell
        XCTAssertGreaterThan(totals.reattachedCells, 0, "the pass returns to released cells")
        XCTAssertEqual(totals.indexRebuilds, totals.structuralTicks)
        XCTAssertEqual(totals.synchronousTextureLoads, texturesPerCell * totals.attachedCells)
        XCTAssertEqual(textureUploads, texturesPerCell * totals.attachedCells)
        XCTAssertEqual(meshUploads, configuration.meshesPerCell * totals.attachedCells)
        XCTAssertEqual(totals.textureRedecodes, texturesPerCell * totals.reattachedCells)
        XCTAssertEqual(totals.meshReuploads, configuration.meshesPerCell * totals.reattachedCells)
        XCTAssertEqual(lastStats.synchronousTextureLoadCount, 0, "the final hold is settled")

        guard perfReportEnabled else { return }
        print("PERF fixture streamGrid @\(Int(viewSize.width))x\(Int(viewSize.height)) "
            + "[cells \(configuration.cellCount), attaches \(totals.attachedCells), "
            + "returns \(totals.reattachedCells), structural ticks \(totals.structuralTicks)]: "
            + StreamingCounters.reportHeader + "\n" + totals.reportRow("pass"))
        try PerfGateMetrics.writeIfEnabled(PerfGateMetrics.capture(
            fixture: "streamGrid",
            stats: lastStats,
            cpuActiveMs: cpuActiveTimes.map { $0 * 1000 },
            cpuWorkerEncodeMs: cpuWorkerTimes.map { $0 * 1000 },
            cpuFrameMs: cpuTimes.map { $0 * 1000 },
            gpuMs: gpuTimes.map { $0 * 1000 },
            deviceAllocatedBytes: renderer.device.currentAllocatedSize,
            shadowMapLightCount: renderer.shadowDiagnostics.pointShadowActiveCount
                + renderer.shadowDiagnostics.spotShadowActiveCount,
            viewportSize: view.drawableSize, rasterResolutionScale: renderer.rasterResolutionScale,
            warmupFrames: Self.perfWarmupFrames,
            counterTotals: [
                "synchronousTextureLoadCount": totals.synchronousTextureLoads,
                "framePathUploadByteCount": totals.framePathUploadBytes,
                "textureRedecodeCount": totals.textureRedecodes,
                "meshBufferReuploadCount": totals.meshReuploads,
                "indexRebuildCount": totals.indexRebuilds,
                "meshUploadCount": meshUploads,
                "textureUploadCount": textureUploads,
            ]))
    }

    // MARK: - Fixtures (T1, T2, T3, T4, T6)

    func testGrid10k() throws { try runFixture(.grid10k) }
    func testGrid10kMovers() throws { try runMoverFixture() }
    func testTris5m() throws { try runFixture(.tris5m) }
    func testLights512() throws { try runFixture(.lights512) }
    func testFarfield10km() throws { try runFixture(.farfield10km) }
    func testDeepHierarchy50k() throws { try runFixture(.deepHierarchy50k) }
    func testStreamGrid() throws { try runStreamGridFixture() }
}
