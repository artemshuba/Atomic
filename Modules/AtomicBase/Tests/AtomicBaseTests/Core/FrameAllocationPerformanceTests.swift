import AppKit
import MetalKit
import QuartzCore
import XCTest
@testable import AtomicBase

/// Hosted-view measurements include completion latency, not native presentation cadence.
@MainActor
final class FrameAllocationPerformanceTests: XCTestCase {
    private final class FrozenParticles: Component, ParticleSource {
        weak var node: Node?
        let batch: ParticleBatchSnapshot
        init(count: Int, index: Int) {
            batch = ParticleBatchSnapshot(instances: (0..<count).map { i in
                ParticleInstance(worldPosition: Vector3(Float(i % 64) * 0.06 - 2,
                    Float(i / 64) * 0.06 - 2, Float(index) * 0.01), size: 0.04,
                    color: Vector3(0.8, 0.4, 0.1), alpha: 0.5)
            }, blendMode: .alpha, shape: .square)
        }
        func captureParticleBatch() -> ParticleBatchSnapshot? { batch }
    }

    private final class Driver: NSObject, MTKViewDelegate {
        var draw: (() -> Void)?
        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}
        func draw(in view: MTKView) { draw?() }
    }

    func testLiveFrameMatrix() throws {
        try XCTSkipUnless(ProcessInfo.processInfo.environment["ATOMIC_FRAME_PERF"] == "1",
                          "Set ATOMIC_FRAME_PERF=1 for Release frame measurements")
        #if DEBUG
        throw XCTSkip("Frame performance requires Release")
        #else
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        var rows: [[String: Any]] = []
        let extended = ProcessInfo.processInfo.environment["ATOMIC_FRAME_EXTRA_FIXTURES"] == "1"
        let fixtures = extended
            ? ["moving-point-shadow", "moving-spot-shadow", "instances-unselected", "selected-instances",
               "particles-mixed", "rt-lights"]
            : ["particles-one", "particles-sixteen", "layers-lights", "layers-volume",
               "shadow-instanced", "shadow-scalar", "selected-instances"]
        for name in fixtures {
            let rect = NSRect(x: 0, y: 0, width: 512, height: 512)
            let view = MTKView(frame: rect, device: device)
            view.isPaused = true
            view.enableSetNeedsDisplay = false
            view.autoResizeDrawable = false
            view.drawableSize = rect.size
            let window = NSWindow(contentRect: rect, styleMask: [.borderless], backing: .buffered, defer: false)
            window.contentView = view
            let renderer = try MetalRenderer()
            try renderer.attachTo(view: view)
            renderer.updateDrawableSize(to: view.drawableSize)
            renderer.collectsDetailedStats = true
            renderer.rasterSampleCount = 1
            renderer.usesInstancedShadowSubmission = name != "shadow-scalar"
            renderer.volumetric = .init(isEnabled: name == "layers-volume", sampleCount: 4)
            let driver = Driver()
            view.delegate = driver
            let scene = Scene(environment: .init(background: .color(Vector3(0.01, 0.01, 0.01))))
            _ = scene.addCamera(position: Vector3(0, 0, 20), lookAt: .zero, far: 100)
            var movingNode: Node?
            if name.hasPrefix("particles") {
                let sourceCount = name == "particles-one" ? 1 : 16
                for i in 0..<sourceCount {
                    scene.addNode(name: "Particles \(i)").addComponent(
                        FrozenParticles(count: 8192 / sourceCount, index: i))
                }
            }
            if !name.hasPrefix("particles") || name == "particles-mixed" {
                let mesh = Primitives.cube(size: 0.3)
                let material = BasicMaterial()
                var targets: [RendererObjectID] = []
                for i in 0..<512 {
                    let layer: MeshRenderLayer = name.hasPrefix("layers")
                        ? (i < 16 ? .background : i >= 496 ? .foreground : .main) : .main
                    let node = scene.addMesh(name: "Cube \(i)", mesh: mesh, material: material,
                        position: Vector3(Float(i % 32) * 0.4 - 6.4, Float(i / 32) * 0.4 - 3.2, 0),
                        castsShadows: true, renderLayer: layer)
                    if i == 0 { movingNode = node }
                    if i < 128 { targets.append(RendererObjectID(node: node)) }
                }
                if name == "selected-instances" {
                    renderer.objectOutlines = .init(isEnabled: true, targetIDs: Set(targets), edgeStyle: nil)
                }
                if name.hasPrefix("moving-") {
                    _ = scene.addLight(type: name == "moving-point-shadow" ? .point : .spot,
                        intensity: 1, range: 30, castsShadows: true, innerConeAngle: 0.8,
                        outerConeAngle: 1.2, position: Vector3(0, 0, 5))
                } else {
                    _ = scene.addLight(type: .directional, intensity: 1, castsShadows: name.hasPrefix("shadow"),
                                       rotation: Vector3(-0.7, 0.4, 0))
                }
                if name.hasPrefix("layers") || name == "rt-lights" {
                    for i in 0..<511 {
                        _ = scene.addLight(type: .point, intensity: 0.01, range: 2,
                            castsShadows: name == "rt-lights" && i < 4,
                            shadowTechnique: name == "rt-lights" ? .rayTraced : .shadowMap,
                            position: Vector3(Float(i % 32) * 0.4 - 6.4, Float(i / 32) * 0.4 - 3.2, 1))
                    }
                }
            }
            for iteration in -10..<40 {
                if extended { movingNode?.position.z = iteration.isMultiple(of: 2) ? 0 : 0.01 }
                let completion = expectation(description: "\(name) frame \(iteration)")
                driver.draw = {
                    renderer.render(scene: scene, cameraOverride: nil) { outcome in
                        XCTAssertEqual(outcome, .presented)
                        completion.fulfill()
                    }
                }
                let start = CACurrentMediaTime()
                view.draw()
                wait(for: [completion], timeout: 30)
                let elapsed = CACurrentMediaTime() - start
                let s = renderer.stats
                XCTAssertEqual(s.frameStatus, .rendered)
                XCTAssertEqual(s.forwardLightRingWriteCount, 1)
                if name.hasPrefix("particles") {
                    XCTAssertEqual(s.particleInstanceCount, 8192)
                    XCTAssertEqual(s.particleBufferAllocationCount, 1)
                    XCTAssertEqual(s.particleBufferUploadByteCount, 8192 * MemoryLayout<GPUParticleInstance>.stride)
                }
                if name == "rt-lights", device.supportsRaytracing {
                    XCTAssertGreaterThan(s.rayTracedShadowLightCount, 0, "the RT fixture must actually trace")
                }
                if iteration >= 0 {
                    rows.append(["fixture": name, "iteration": iteration,
                        "callback_ms": elapsed * 1000, "cpu_active_ms": s.cpuActiveFrameTimeSeconds * 1000,
                        "main_preparation_ms": s.cpuMainPreparationTimeSeconds * 1000,
                        "worker_ms": s.cpuWorkerEncodeTimeSeconds * 1000,
                        "content_plan_ms": s.cpuRasterContentPlanTimeSeconds * 1000,
                        "graph_build_ms": s.cpuRasterGraphBuildTimeSeconds * 1000,
                        "gpu_ms": s.gpuFrameTimeSeconds * 1000,
                        "particle_allocations": s.particleBufferAllocationCount,
                        "particle_upload_bytes": s.particleBufferUploadByteCount,
                        "particle_instances": s.particleInstanceCount,
                        "light_writes": s.forwardLightRingWriteCount,
                        "draws": s.drawCallCount, "shadow_draws": s.shadowDrawCallCount,
                        "shadow_instanced_draws": s.shadowInstancedDrawCallCount,
                        "shadow_buffer_bytes": s.shadowInstanceBufferByteCount,
                        "point_shadow_rerenders": s.pointShadowRerenderCount,
                        "spot_shadow_rerenders": s.spotShadowRerenderCount,
                        "rt_shadow_lights": s.rayTracedShadowLightCount,
                        "rt_shadow_rays": s.rayTracedShadowRayCount])
                }
            }
            driver.draw = nil
            renderer.teardown()
            view.delegate = nil
            window.contentView = nil
        }
        let path = ProcessInfo.processInfo.environment["ATOMIC_FRAME_PERF_RESULT"]
            ?? "/tmp/atomic-frame-perf.json"
        try JSONSerialization.data(withJSONObject: ["schema": 1, "size": [512, 512], "extended": extended,
            "warmup": 10, "samples": rows], options: [.prettyPrinted, .sortedKeys])
            .write(to: URL(fileURLWithPath: path), options: .atomic)
        print("Frame performance report: \(path)")
        #endif
    }
}
