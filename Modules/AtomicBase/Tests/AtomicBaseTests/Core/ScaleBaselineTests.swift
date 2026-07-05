import AppKit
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
///     for transcription into the baselines doc. Per-pass GPU timing is device-guarded and may
///     legitimately be empty (`MetalPassTimingSampler`) — handled without failing.
@MainActor
final class ScaleBaselineTests: XCTestCase {
    private final class DrawDriver: NSObject, MTKViewDelegate {
        var onDraw: (() -> Void)?
        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}
        func draw(in view: MTKView) { onDraw?() }
    }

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
            renderer?.render(scene: scene, cameraOverride: nil) {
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
        // Perf runs use full-size fixtures at 1440p-ish; CI uses reduced size at a small target so the
        // whole suite stays cheap. The perf resolution is picked per the T1 gate (1440p raster).
        let scale: StressSceneFactory.Scale = perfReportEnabled ? .full : .ci
        let viewSize: CGFloat = perfReportEnabled ? 1440 : 256

        let fixture = StressSceneFactory.make(kind, scale: scale)
        let scene = fixture.scene
        let info = fixture.info

        let view = try makeHostedView(size: viewSize)
        let renderer = try MetalRenderer()
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        renderer.collectsDetailedStats = true
        if perfReportEnabled {
            renderer.collectsPassTimings = true
        }
        let driver = DrawDriver()
        view.delegate = driver

        // Warm-up: resource uploads, pipeline/IBL fallbacks, Hi-Z gate + shadow-cache settling.
        let warmupFrames = perfReportEnabled ? 12 : 4
        for _ in 0..<warmupFrames {
            renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        }

        // Functional correctness — asserted in both modes, but the *only* assertions in CI.
        let stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertEqual(stats.frameStatus, .rendered, "\(kind.rawValue) did not render (status \(stats.frameStatus))")
        XCTAssertTrue(stats.didRenderFrame, "\(kind.rawValue) produced no frame")

        guard perfReportEnabled else { return }

        // Settled-frame measurement.
        let measuredFrames = 30
        var cpuTimes: [Double] = []
        cpuTimes.reserveCapacity(measuredFrames)
        var lastPassTimings: [RendererPassTiming] = []
        for _ in 0..<measuredFrames {
            let frameStats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
            cpuTimes.append(frameStats.cpuFrameTimeSeconds)
            if !frameStats.passTimingsMilliseconds.isEmpty {
                lastPassTimings = frameStats.passTimingsMilliseconds
            }
        }
        let avgMs = cpuTimes.reduce(0, +) / Double(cpuTimes.count) * 1000
        let maxMs = (cpuTimes.max() ?? 0) * 1000

        print("PERF fixture \(kind.rawValue) @\(Int(viewSize))x\(Int(viewSize)) "
            + "[instances \(info.meshInstances), uniqueMeshes \(info.uniqueMeshes), "
            + "triangles \(info.triangles), lights \(info.lights), nodes \(info.nodes)]: "
            + "CPU avg \(String(format: "%.3f", avgMs)) ms, max \(String(format: "%.3f", maxMs)) ms "
            + "over \(cpuTimes.count) frames")
        if lastPassTimings.isEmpty {
            print("PERF fixture \(kind.rawValue) GPU per-pass: (unavailable on this device)")
        } else {
            let passes = lastPassTimings
                .map { "\($0.name) \(String(format: "%.3f", $0.gpuMilliseconds)) ms" }
                .joined(separator: ", ")
            print("PERF fixture \(kind.rawValue) GPU per-pass: \(passes)")
        }
    }

    // MARK: - Fixtures (T1, T2, T3, T4, T6)

    func testGrid10k() throws { try runFixture(.grid10k) }
    func testTris5m() throws { try runFixture(.tris5m) }
    func testLights512() throws { try runFixture(.lights512) }
    func testFarfield10km() throws { try runFixture(.farfield10km) }
    func testDeepHierarchy50k() throws { try runFixture(.deepHierarchy50k) }
}
