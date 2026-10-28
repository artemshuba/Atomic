import Metal
import QuartzCore
import XCTest
@testable import AtomicBase

@MainActor
final class FramePlanningPerformanceTests: XCTestCase {
    private func requirePerformanceRun() throws {
        try XCTSkipUnless(ProcessInfo.processInfo.environment["ATOMIC_FRAME_PERF"] == "1",
                          "Set ATOMIC_FRAME_PERF=1 for Release planning/completion measurements")
        #if DEBUG
        throw XCTSkip("Planning performance requires Release")
        #endif
    }

    func testRTLightPlanClockAndMemory() throws {
        try requirePerformanceRun()
        var lights = (0..<512).map { i in
            RenderLight(type: .point, position: Vector3(Float(i), 0, 0), direction: Vector3(0, -1, 0),
                color: Vector3(1, 1, 1), intensity: 1, range: 5,
                castsShadows: true, shadowTechnique: .rayTraced)
        }
        let options = XCTMeasureOptions()
        options.iterationCount = 5
        measure(metrics: [XCTClockMetric(), XCTMemoryMetric()], options: options) {
            var count = 0
            var positionChecksum: Float = 0
            for iteration in 0..<1000 {
                // Vary and consume packed values so optimization cannot hoist an invariant plan.
                // The metric includes this one scalar input edit as well as planning/allocation.
                lights[0].position.x = Float(iteration)
                let plan = RasterRTShadowPlan.make(lights: lights, settings: .init(), supportsRayTracing: true)
                count += plan.lights.count
                positionChecksum += plan.lights[0].positionOrDirectionAndType.x
            }
            XCTAssertEqual(count, 1000 * RendererShadowSettings.maxRayTracedShadowLights)
            XCTAssertEqual(positionChecksum, 499_500)
        }
    }

    func testCompletionGroupCostsForRealCommands() throws {
        try requirePerformanceRun()
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let buffer = try XCTUnwrap(device.makeBuffer(length: 4096, options: .storageModeShared))
        var rows: [[String: Any]] = []
        for count in [1, 2, 4] {
            for iteration in -10..<200 {
                let commands: [(MTLCommandBuffer, String)] = try (0..<count).map { i in
                    let command = try XCTUnwrap(queue.makeCommandBuffer())
                    let blit = try XCTUnwrap(command.makeBlitCommandEncoder())
                    blit.fill(buffer: buffer, range: (i * 256)..<((i + 1) * 256), value: UInt8(i + 1))
                    blit.endEncoding()
                    return (command, "command-\(i)")
                }
                let completion = expectation(description: "all real commands completed")
                let start = CACurrentMediaTime()
                let group = MetalCommandCompletionGroup(commands: commands, policy: .init())
                group.markEncodedFrame()
                group.notify { failure in
                    XCTAssertNil(failure)
                    completion.fulfill()
                }
                let setupEnd = CACurrentMediaTime()
                for (command, _) in commands { command.commit() }
                wait(for: [completion], timeout: 10)
                let finish = CACurrentMediaTime()
                for (i, entry) in commands.enumerated() {
                    XCTAssertEqual(entry.0.status, .completed)
                    XCTAssertEqual(buffer.contents().load(fromByteOffset: i * 256, as: UInt8.self), UInt8(i + 1))
                }
                if iteration >= 0 {
                    rows.append(["commands": count, "iteration": iteration,
                        "setup_us": (setupEnd - start) * 1_000_000,
                        "commit_to_callback_us": (finish - setupEnd) * 1_000_000])
                }
            }
        }
        let path = ProcessInfo.processInfo.environment["ATOMIC_COMPLETION_PERF_RESULT"]
            ?? "/tmp/atomic-completion-perf.json"
        try JSONSerialization.data(withJSONObject: ["schema": 1, "samples": rows],
            options: [.prettyPrinted, .sortedKeys]).write(to: URL(fileURLWithPath: path), options: .atomic)
        print("Completion group performance report: \(path)")
    }
}
