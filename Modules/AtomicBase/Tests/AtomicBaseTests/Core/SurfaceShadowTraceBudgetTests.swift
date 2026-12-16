import XCTest
@testable import AtomicBase

/// How a live frame's share of the surface atlas follows the GPU's room.
final class SurfaceShadowTraceBudgetTests: XCTestCase {
    private static let display = 1000.0 / 120

    /// Runs `frames` frames, each as long as `milliseconds` says for the budget it runs at.
    private func run(_ budget: inout SurfaceShadowTraceBudget, frames: Int, milliseconds: (Int) -> Double) {
        for _ in 0..<frames {
            budget.record(tracedTexels: budget.texels, frameMilliseconds: milliseconds(budget.texels),
                          displayMilliseconds: Self.display)
        }
    }

    func testItGrowsToItsLimitWhileTheGPUHasRoom() {
        var budget = SurfaceShadowTraceBudget(initialTexels: 1000)
        XCTAssertEqual(budget.texels, 1000)
        run(&budget, frames: 20) { _ in 2 }
        XCTAssertEqual(budget.texels, 16_000)
    }

    func testItSettlesWhereTheFrameFitsTheDisplay() {
        var budget = SurfaceShadowTraceBudget(initialTexels: 1000)
        // Four milliseconds of drawing and one per thousand texels.
        func frame(_ texels: Int) -> Double { 4 + Double(texels) / 1000 }
        run(&budget, frames: 20, milliseconds: frame)
        XCTAssertGreaterThan(budget.texels, 2000)

        // It does not keep trying what did not fit.
        var late = 0
        for _ in 0..<120 {
            if frame(budget.texels) > Self.display { late += 1 }
            run(&budget, frames: 1, milliseconds: frame)
        }
        XCTAssertLessThanOrEqual(late, 2)
    }

    func testAGPUWithNoRoomKeepsTracingTheStart() {
        var budget = SurfaceShadowTraceBudget(initialTexels: 1000)
        run(&budget, frames: 20) { _ in 14 }
        XCTAssertEqual(budget.texels, 1000)

        run(&budget, frames: 4) { _ in 2 }
        XCTAssertGreaterThan(budget.texels, 4000)
        run(&budget, frames: 20) { _ in 14 }
        XCTAssertEqual(budget.texels, 1000)
    }

    func testItYieldsToTheCameraOnlyWhereTheStartDoesNotFit() {
        var budget = SurfaceShadowTraceBudget(initialTexels: 1000)
        XCTAssertFalse(budget.yieldsToCamera, "nothing measured yet")
        run(&budget, frames: 1) { _ in 10 }
        XCTAssertTrue(budget.yieldsToCamera)

        run(&budget, frames: 4) { _ in 2 }
        XCTAssertFalse(budget.yieldsToCamera)
        // Crowded, but a smaller trace is still to be tried.
        run(&budget, frames: 1) { _ in 10 }
        XCTAssertFalse(budget.yieldsToCamera)
    }

    func testTheCameraMovesUntilAMomentAfterItsLastStep() {
        var motion = CameraMotion()
        let first = Matrix4x4.translation(Vector3(0, 0, 0))
        let second = Matrix4x4.translation(Vector3(1, 0, 0))
        let size = CGSize(width: 480, height: 320)
        XCTAssertFalse(motion.isMoving(to: first, size: size, at: 0), "the first view is not a step")
        XCTAssertTrue(motion.isMoving(to: second, size: size, at: 1))
        XCTAssertTrue(motion.isMoving(to: second, size: size, at: 1 + CameraMotion.restDelay / 2))
        XCTAssertFalse(motion.isMoving(to: second, size: size, at: 1 + CameraMotion.restDelay * 2))

        let shown = CGSize(width: 3024, height: 1640)
        XCTAssertTrue(motion.isMoving(to: second, size: shown, at: 2), "a view of another size")
        XCTAssertTrue(motion.isMoving(to: second, size: shown, at: 2 + CameraMotion.restDelay * 2))
        XCTAssertFalse(motion.isMoving(to: second, size: shown, at: 2 + CameraMotion.resizeDelay * 2))
    }

    func testBudgetsStartOverInAFrameOfAnotherSize() {
        let meter = SurfaceShadowTraceMeter()
        let kind = SurfaceShadowTraceMeter.Kind(isSky: false, isListed: false)
        meter.beginFrame(size: SIMD2(480, 320))
        XCTAssertEqual(meter.texels(for: kind, initialTexels: 1000), 1000)
        XCTAssertFalse(meter.yieldsToCamera(kind))

        meter.beginFrame(size: SIMD2(3024, 1640))
        XCTAssertTrue(meter.yieldsToCamera(kind), "a trace that fitted the small frame may not fit this one")
        XCTAssertEqual(meter.texels(for: kind, initialTexels: 1000), 1000)
        XCTAssertTrue(meter.yieldsToCamera(kind))
    }

    func testFramesThatRanAtAnotherBudgetSayNothing() {
        var budget = SurfaceShadowTraceBudget(initialTexels: 1000)
        for _ in 0..<2 {
            budget.record(tracedTexels: 1000, frameMilliseconds: 2, displayMilliseconds: Self.display)
        }
        XCTAssertEqual(budget.texels, 1500)
    }

    func testANewLayerStartsNoHigherThanFourTimesTheStart() {
        var budget = SurfaceShadowTraceBudget(initialTexels: 1000)
        budget.beginLayer()
        XCTAssertEqual(budget.texels, 1000)
        run(&budget, frames: 20) { _ in 2 }
        budget.beginLayer()
        XCTAssertEqual(budget.texels, 4000)
    }
}
