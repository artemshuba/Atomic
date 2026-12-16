import XCTest
@testable import AtomicBase

/// When a moving view gives up resolution, and when it gets it back.
final class RasterResolutionGovernorTests: XCTestCase {
    private static let interval = 1.0 / 120

    private var governor = RasterResolutionGovernor()
    private var time: CFTimeInterval = 100

    override func setUp() {
        super.setUp()
        governor = RasterResolutionGovernor()
        time = 100
    }

    /// Shows `frames` frames of a moving view, each `intervals` refreshes after the one before.
    private func move(frames: Int, intervals: Double, gpu: Double) -> Float {
        var scale: Float = 0
        for _ in 0..<frames {
            scale = governor.scale(isMoving: true, at: time)
            time += intervals * Self.interval
            governor.recordPresentation(at: time, gpuSeconds: gpu * Self.interval, displayInterval: Self.interval)
        }
        return scale
    }

    private func rest(_ seconds: CFTimeInterval) {
        _ = governor.scale(isMoving: false, at: time)
        time += seconds
    }

    func testFramesInTimeAreDrawnInFullHoweverBusyTheGPULooks() {
        XCTAssertEqual(move(frames: 600, intervals: 1, gpu: 0.98), 1)
    }

    func testLateFramesOfABusyGPULowerTheScaleToItsLeast() {
        XCTAssertLessThan(move(frames: 40, intervals: 2, gpu: 1.4), 1)
        XCTAssertEqual(move(frames: 200, intervals: 2, gpu: 1.4), RasterResolutionGovernor.levels.last)
    }

    func testFramesHeldUpOnTheCPUKeepTheirResolution() {
        XCTAssertEqual(move(frames: 200, intervals: 2, gpu: 0.95), 1)
    }

    func testOneLateFrameLowersNothing() {
        _ = move(frames: 60, intervals: 1, gpu: 1)
        _ = move(frames: 1, intervals: 2, gpu: 1.4)
        XCTAssertEqual(move(frames: 60, intervals: 1, gpu: 1), 1)
    }

    func testOneVeryLateFrameIsEnough() {
        _ = move(frames: 60, intervals: 1, gpu: 1)
        _ = move(frames: 1, intervals: 20, gpu: 18)
        XCTAssertLessThan(move(frames: 1, intervals: 1, gpu: 1), 1)
    }

    func testAViewAtRestIsDrawnInFull() {
        _ = move(frames: 200, intervals: 2, gpu: 1.4)
        XCTAssertEqual(governor.scale(isMoving: false, at: time), 1)
        XCTAssertLessThan(governor.scale(isMoving: true, at: time + 0.2), 1, "the next movement goes on where it was")
    }

    func testTheScaleNeverRisesWithinAMovement() {
        let low = move(frames: 200, intervals: 2, gpu: 1.4)
        XCTAssertEqual(move(frames: 2000, intervals: 1, gpu: 0.5), low)
    }

    func testMovementsAfterAQuietSpellStepBackUp() {
        _ = move(frames: 200, intervals: 2, gpu: 1.4)
        for _ in RasterResolutionGovernor.levels {
            rest(RasterResolutionGovernor.recovery + 0.1)
            _ = move(frames: 10, intervals: 1, gpu: 0.5)
        }
        XCTAssertEqual(move(frames: 1, intervals: 1, gpu: 0.5), 1)
    }

    func testAStepUpThatFailsIsTriedLessOften() {
        _ = move(frames: 200, intervals: 2, gpu: 1.4)
        let lowest = governor.level
        rest(RasterResolutionGovernor.recovery + 0.1)
        _ = move(frames: 1, intervals: 1, gpu: 1)
        XCTAssertEqual(governor.level, lowest - 1)

        _ = move(frames: 40, intervals: 2, gpu: 1.4)
        XCTAssertEqual(governor.level, lowest)
        rest(RasterResolutionGovernor.recovery + 0.1)
        _ = move(frames: 1, intervals: 1, gpu: 1)
        XCTAssertEqual(governor.level, lowest, "too soon after the last try")

        rest(RasterResolutionGovernor.recovery * 2)
        _ = move(frames: 1, intervals: 1, gpu: 1)
        XCTAssertEqual(governor.level, lowest - 1)
    }
}
