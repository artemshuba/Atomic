import AppKit
import MetalKit
import XCTest
@testable import AtomicBase

/// Coverage for the documented per-frame particle-capacity contract (`MetalParticlePass`
/// `instanceBudgetPerFrame` / `sourceBudgetPerFrame`) and the `RendererStats` particle counters,
/// driven through the *live* raster frame path so the counters land in `renderer.stats` (the
/// offscreen `renderImage` uses a frame-local stats copy that is not published).
///
/// The fixtures are deterministic game-style ``ParticleSource``s: each returns a fixed instance
/// count per frame regardless of frame timing, so the counter/clamp assertions are exact.
@MainActor
final class ParticleCapacityTests: XCTestCase {
    /// A deterministic, timing-independent ``ParticleSource`` returning a fixed grid of instances at
    /// its node's world position — a stand-in for a game's simulated burst (explosion/blood/dust).
    private final class FixedBurstSource: Component, ParticleSource {
        weak var node: Node?
        let instanceCount: Int
        let shape: ParticleBillboardShape
        let color: Vector3

        init(instanceCount: Int, shape: ParticleBillboardShape = .square, color: Vector3 = Vector3(1, 0.5, 0.1)) {
            self.instanceCount = instanceCount
            self.shape = shape
            self.color = color
        }

        func captureParticleBatch() -> ParticleBatchSnapshot? {
            guard instanceCount > 0, let origin = node?.worldPosition else { return nil }
            // Spread the instances over a small deterministic grid around the origin so the burst
            // covers screen area (pixel-presence checks) without depending on any RNG.
            let side = max(1, Int(Double(instanceCount).squareRoot().rounded(.up)))
            var instances: [ParticleInstance] = []
            instances.reserveCapacity(instanceCount)
            for i in 0..<instanceCount {
                let row = Float(i / side) - Float(side) * 0.5
                let column = Float(i % side) - Float(side) * 0.5
                instances.append(ParticleInstance(
                    worldPosition: origin + Vector3(column * 0.05, row * 0.05, 0),
                    size: 0.08,
                    color: color,
                    alpha: 1
                ))
            }
            return ParticleBatchSnapshot(instances: instances, blendMode: .alpha, shape: shape)
        }
    }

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

    private func makeScene(sourceInstanceCounts: [Int]) -> Scene {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear)
        ))
        _ = scene.addCamera(position: Vector3(0, 0, 6), lookAt: .zero, fov: 60)
        for (index, count) in sourceInstanceCounts.enumerated() {
            let node = scene.addNode(name: "Burst\(index)", position: .zero)
            node.addComponent(FixedBurstSource(instanceCount: count))
        }
        return scene
    }

    func testFirstFrameReportsItsOwnLightUpload() throws {
        let view = try makeHostedView()
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        let driver = DrawDriver()
        view.delegate = driver
        let stats = renderFrame(renderer: renderer, scene: makeScene(sourceInstanceCounts: [1]),
                                view: view, driver: driver)
        XCTAssertEqual(stats.frameStatus, .rendered)
        XCTAssertEqual(stats.forwardLightRingWriteCount, 1,
                       "the first frame writes the empty-light placeholder; this is not last frame's counter")
        XCTAssertEqual(stats.particleBufferAllocationCount, 1)
    }

    /// A burst of ~2–4k instances across several sources renders fully within budget: the instance
    /// counter equals the sum, no instances are dropped, and one batch per source is drawn.
    func testWithinBudgetDrawsAllInstances() throws {
        let view = try makeHostedView()
        let renderer = try MetalRenderer()
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        renderer.collectsDetailedStats = true
        let driver = DrawDriver()
        view.delegate = driver

        // 5 sources, 3000 total instances — a mid-range combat burst, comfortably under the 8192 budget.
        let counts = [1024, 512, 512, 640, 312]
        let total = counts.reduce(0, +)
        let scene = makeScene(sourceInstanceCounts: counts)

        var stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)

        XCTAssertEqual(stats.particleInstanceCount, total, "all in-budget instances should draw")
        XCTAssertEqual(stats.particleDroppedInstanceCount, 0, "nothing should be dropped under budget")
        XCTAssertEqual(stats.particleBatchCount, counts.count, "one batch per source")
    }

    /// The documented 8k-instance / 16-source target renders correctly: exactly the budget draws and
    /// nothing is dropped when total instances equal the budget across the full source allowance.
    func testTargetCapacityRendersAtBudget() throws {
        let view = try makeHostedView()
        let renderer = try MetalRenderer()
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        renderer.collectsDetailedStats = true
        let driver = DrawDriver()
        view.delegate = driver

        // 16 sources × 512 = 8192 instances, exactly the target (≥8k across ≤16 sources).
        let counts = Array(repeating: 512, count: 16)
        let scene = makeScene(sourceInstanceCounts: counts)

        var stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)

        XCTAssertEqual(stats.particleInstanceCount, MetalParticlePass.instanceBudgetPerFrame)
        XCTAssertEqual(stats.particleInstanceCount, 8192)
        XCTAssertEqual(stats.particleDroppedInstanceCount, 0, "8192 instances fit exactly in the budget")
        XCTAssertEqual(stats.particleBatchCount, 16)
        XCTAssertEqual(stats.particleBufferAllocationCount, 1)
        XCTAssertEqual(stats.particleBufferUploadByteCount, 8192 * MemoryLayout<GPUParticleInstance>.stride)
    }

    /// Beyond the instance budget the clamp engages: exactly the budget draws, the overflow is
    /// reported as dropped, and the frame still renders (no corruption/crash).
    func testInstanceBudgetClampsOverflow() throws {
        let view = try makeHostedView()
        let renderer = try MetalRenderer()
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        renderer.collectsDetailedStats = true
        let driver = DrawDriver()
        view.delegate = driver

        // 12 sources × 1024 = 12288 instances, 4096 over the 8192 budget.
        let perSource = 1024
        let sourceCount = 12
        let total = perSource * sourceCount
        let counts = Array(repeating: perSource, count: sourceCount)
        let scene = makeScene(sourceInstanceCounts: counts)

        var stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)

        XCTAssertEqual(stats.frameStatus, .rendered, "over-budget frame must still render")
        XCTAssertEqual(stats.particleInstanceCount, MetalParticlePass.instanceBudgetPerFrame,
                       "instance count clamps to the budget")
        XCTAssertEqual(stats.particleDroppedInstanceCount, total - MetalParticlePass.instanceBudgetPerFrame,
                       "the overflow is reported as dropped")
    }

    /// The source-count clamp drops whole batches past the 16-source budget; their instances are not
    /// counted as dropped (they never enter the instance budget), per the documented policy.
    func testSourceBudgetClampsExtraBatches() throws {
        let view = try makeHostedView()
        let renderer = try MetalRenderer()
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        renderer.collectsDetailedStats = true
        let driver = DrawDriver()
        view.delegate = driver

        // 20 sources × 10 instances: tiny instance totals, but 4 sources over the 16-source budget.
        let counts = Array(repeating: 10, count: 20)
        let scene = makeScene(sourceInstanceCounts: counts)

        var stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)

        XCTAssertEqual(stats.particleBatchCount, MetalParticlePass.sourceBudgetPerFrame,
                       "batch count clamps to the source budget")
        XCTAssertEqual(stats.particleInstanceCount, MetalParticlePass.sourceBudgetPerFrame * 10,
                       "only the drawn sources' instances are counted")
        XCTAssertEqual(stats.particleDroppedInstanceCount, 0,
                       "whole-batch source drops are not counted as dropped instances")

        #if !DEBUG
        if ProcessInfo.processInfo.environment["ATOMIC_PERF_REPORT"] == "1" {
            // Perf probe: full-budget burst, per-frame CPU ms (no wall-clock assert).
            let stressScene = makeScene(sourceInstanceCounts: Array(repeating: 512, count: 16))
            var cpuTimes: [Double] = []
            for _ in 0..<30 {
                cpuTimes.append(renderFrame(renderer: renderer, scene: stressScene, view: view, driver: driver).cpuFrameTimeSeconds)
            }
            let avgMs = cpuTimes.reduce(0, +) / Double(cpuTimes.count) * 1000
            let maxMs = (cpuTimes.max() ?? 0) * 1000
            print("PERF live raster 256x256 8192-instance/16-source particle burst: CPU avg \(String(format: "%.3f", avgMs)) ms, max \(String(format: "%.3f", maxMs)) ms over \(cpuTimes.count) frames")
        }
        #endif
    }
}
