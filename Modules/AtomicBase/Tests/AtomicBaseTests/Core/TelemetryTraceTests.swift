import XCTest
@testable import AtomicBase

final class TelemetryTraceTests: XCTestCase {
    private func context(frame: UInt64 = 0) -> SceneUpdateContext {
        SceneUpdateContext(deltaTime: 1.0 / 60.0, simulationTime: 0, frameIndex: frame)
    }

    // MARK: - DiagnosticValue

    func testIsFiniteDistinguishesNonFiniteNumericComponents() {
        XCTAssertTrue(DiagnosticValue.double(1.5).isFinite)
        XCTAssertFalse(DiagnosticValue.double(.nan).isFinite)
        XCTAssertFalse(DiagnosticValue.double(.infinity).isFinite)
        XCTAssertTrue(DiagnosticValue.vector([1, 2, 3]).isFinite)
        XCTAssertFalse(DiagnosticValue.vector([1, .nan, 3]).isFinite)
        // Non-numeric and absent values are not "non-finite".
        XCTAssertTrue(DiagnosticValue.bool(false).isFinite)
        XCTAssertTrue(DiagnosticValue.string("x").isFinite)
        XCTAssertTrue(DiagnosticValue.unavailable.isFinite)
    }

    func testStepDistanceScalarIsAbsoluteDifference() {
        XCTAssertEqual(DiagnosticValue.stepDistance(from: .double(2), to: .double(5)), 3)
        XCTAssertEqual(DiagnosticValue.stepDistance(from: .int(10), to: .int(4)), 6)
        // Mixed int/double compare as numbers.
        XCTAssertEqual(DiagnosticValue.stepDistance(from: .int(1), to: .double(1.5)), 0.5)
    }

    func testStepDistanceVectorIsEuclidean() {
        let d = DiagnosticValue.stepDistance(from: .vector([0, 0, 0]), to: .vector([3, 4, 0]))
        XCTAssertEqual(try XCTUnwrap(d), 5, accuracy: 1e-9)
        // Different lengths are not comparable.
        XCTAssertNil(DiagnosticValue.stepDistance(from: .vector([0, 0]), to: .vector([1, 1, 1])))
    }

    func testStepDistanceChangedIndicatorAndIncomparables() {
        XCTAssertEqual(DiagnosticValue.stepDistance(from: .bool(true), to: .bool(true)), 0)
        XCTAssertEqual(DiagnosticValue.stepDistance(from: .bool(true), to: .bool(false)), 1)
        XCTAssertEqual(DiagnosticValue.stepDistance(from: .string("a"), to: .string("b")), 1)
        // Unavailable operands and non-finite results are not deltas.
        XCTAssertNil(DiagnosticValue.stepDistance(from: .unavailable, to: .double(1)))
        XCTAssertNil(DiagnosticValue.stepDistance(from: .double(.nan), to: .double(1)))
        XCTAssertNil(DiagnosticValue.stepDistance(from: .bool(true), to: .double(1)))
    }

    // MARK: - Registry

    @MainActor
    func testRegistryRejectsDuplicateProbeIDAndKeepsOrder() {
        let registry = TelemetryProbeRegistry()
        XCTAssertTrue(registry.register(ClosureTelemetryProbe(id: "a") { _ in .int(1) }))
        XCTAssertTrue(registry.register(ClosureTelemetryProbe(id: "b") { _ in .int(2) }))
        XCTAssertFalse(registry.register(ClosureTelemetryProbe(id: "a") { _ in .int(99) }))
        XCTAssertEqual(registry.registeredIDs, ["a", "b"])
    }

    @MainActor
    func testSampleAllRecordsNilProbeAsUnavailable() {
        let registry = TelemetryProbeRegistry()
        registry.register(ClosureTelemetryProbe(id: "present") { _ in .double(4) })
        registry.register(ClosureTelemetryProbe(id: "absent") { _ in nil })

        let values = registry.sampleAll(context: context())

        XCTAssertEqual(values["present"], .double(4))
        XCTAssertEqual(values["absent"], .unavailable)
    }

    // MARK: - Trace summary

    @MainActor
    func testSummaryReportsMaxStepDeltaAndCounts() {
        let trace = TelemetryTrace()
        trace.record(tick: 0, values: ["p": .double(0)])
        trace.record(tick: 1, values: ["p": .double(1)])   // Δ 1
        trace.record(tick: 2, values: ["p": .double(9)])   // Δ 8  ← max
        trace.record(tick: 3, values: ["p": .double(10)])  // Δ 1

        let summary = trace.summary(for: "p")
        XCTAssertEqual(summary.sampleCount, 4)
        XCTAssertEqual(summary.availableCount, 4)
        XCTAssertEqual(summary.unavailableCount, 0)
        XCTAssertFalse(summary.hasNonFinite)
        XCTAssertEqual(try XCTUnwrap(summary.maxStepDelta), 8, accuracy: 1e-9)
    }

    @MainActor
    func testSummaryFlagsNonFiniteAndCountsUnavailable() {
        let trace = TelemetryTrace()
        trace.record(tick: 0, values: ["p": .double(1)])
        trace.record(tick: 1, values: ["p": .unavailable])
        trace.record(tick: 2, values: ["p": .vector([1, .nan, 0])])

        let summary = trace.summary(for: "p")
        XCTAssertEqual(summary.sampleCount, 3)
        XCTAssertEqual(summary.availableCount, 2)
        XCTAssertEqual(summary.unavailableCount, 1)
        XCTAssertTrue(summary.hasNonFinite)
    }

    @MainActor
    func testSummaryDoesNotBridgeAcrossUnavailableGap() {
        // A jump separated by an unavailable sample must not be reported as one per-tick step.
        let trace = TelemetryTrace()
        trace.record(tick: 0, values: ["p": .double(0)])
        trace.record(tick: 1, values: ["p": .unavailable])
        trace.record(tick: 2, values: ["p": .double(100)])

        let summary = trace.summary(for: "p")
        XCTAssertEqual(summary.availableCount, 2)
        XCTAssertNil(summary.maxStepDelta, "no adjacent available pair, so no delta")
    }

    @MainActor
    func testSummaryForUnknownProbeIsEmpty() {
        let trace = TelemetryTrace()
        trace.record(tick: 0, values: ["p": .double(1)])

        let summary = trace.summary(for: "missing")
        XCTAssertEqual(summary.sampleCount, 0)
        XCTAssertNil(summary.maxStepDelta)
    }
}
