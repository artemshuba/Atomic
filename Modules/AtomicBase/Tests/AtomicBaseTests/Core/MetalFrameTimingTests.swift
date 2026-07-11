import XCTest
@testable import AtomicBase

final class MetalFrameTimingTests: XCTestCase {
    func testExplicitCPUPhasesExcludeAsyncSubmissionLatency() {
        let encoded = MetalFrameTiming.cpuEncodeTime(
            frameTime: 0.0175,
            mainDrawableWait: 0,
            frameThrottleWait: 0,
            mainPreparation: 0.00125,
            mainCompletion: 0.00025,
            workerEncode: 0.00275
        )

        XCTAssertEqual(encoded, 0.00425, accuracy: 1e-12)
    }

    func testLegacyCPUEncodeFallbackStillSubtractsKnownMainWaits() {
        let encoded = MetalFrameTiming.cpuEncodeTime(
            frameTime: 0.010,
            mainDrawableWait: 0.002,
            frameThrottleWait: 0.003,
            mainPreparation: 0,
            mainCompletion: 0,
            workerEncode: 0
        )

        XCTAssertEqual(encoded, 0.005, accuracy: 1e-12)
    }

    func testExplicitCPUPhasesClampInvalidNegativeDurations() {
        let encoded = MetalFrameTiming.cpuEncodeTime(
            frameTime: 0.020,
            mainDrawableWait: 0,
            frameThrottleWait: 0,
            mainPreparation: -1,
            mainCompletion: -1,
            workerEncode: 0.001
        )

        XCTAssertEqual(encoded, 0.001, accuracy: 1e-12)
    }

    func testLivePhaseBoundariesKeepResourcePreparationInsideWorkerEncodeSourceGuard() throws {
        let sourceRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/Metal")
        let pacer = try String(
            contentsOf: sourceRoot.appendingPathComponent("MetalFramePacer.swift"),
            encoding: .utf8
        )
        let renderer = try String(
            contentsOf: sourceRoot.appendingPathComponent("MetalRenderer.swift"),
            encoding: .utf8
        )

        let asyncStart = try XCTUnwrap(pacer.range(of: "let workerEncodeStart = CACurrentMediaTime()"))
        let asyncUpload = try XCTUnwrap(pacer.range(
            of: "request.uploadBuffers()",
            range: asyncStart.upperBound..<pacer.endIndex
        ))
        let asyncGraph = try XCTUnwrap(pacer.range(
            of: "request.runGraph()",
            range: asyncUpload.upperBound..<pacer.endIndex
        ))
        let asyncPresent = try XCTUnwrap(pacer.range(
            of: "cmd.present(presentable)",
            range: asyncGraph.upperBound..<pacer.endIndex
        ))
        let asyncFinish = try XCTUnwrap(pacer.range(
            of: "cpuWorkerEncodeTimeSeconds",
            range: asyncPresent.upperBound..<pacer.endIndex
        ))
        XCTAssertLessThan(asyncStart.lowerBound, asyncUpload.lowerBound)
        XCTAssertLessThan(asyncUpload.lowerBound, asyncGraph.lowerBound)
        XCTAssertLessThan(asyncGraph.lowerBound, asyncPresent.lowerBound)
        XCTAssertLessThan(asyncPresent.lowerBound, asyncFinish.lowerBound)
        XCTAssertTrue(pacer.contains("statsBox.stats.cpuWorkerDrawableWaitTimeSeconds += max("))
        XCTAssertTrue(pacer.contains("statsBox.stats.cpuMainCompletionTimeSeconds += max("))

        XCTAssertTrue(renderer.contains("self.resourceCache.uploadBuffers("))
        let mainFinish = try XCTUnwrap(renderer.range(
            of: "statsBox.stats.cpuMainPreparationTimeSeconds = max("
        ))
        let handoff = try XCTUnwrap(renderer.range(
            of: "framePacer.submit(submitRequest",
            range: mainFinish.upperBound..<renderer.endIndex
        ))
        XCTAssertLessThan(mainFinish.lowerBound, handoff.lowerBound)
    }
}
