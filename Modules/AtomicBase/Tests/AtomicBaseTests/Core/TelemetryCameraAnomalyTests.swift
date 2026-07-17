import XCTest
@testable import AtomicBase

/// End-to-end demonstration of automated testing: drive a scene with virtual input,
/// advance it deterministically, sample a position probe into a trace, and detect a camera anomaly
/// from the stream alone — no rendering, no screenshots.
final class TelemetryCameraAnomalyTests: XCTestCase {
    private func context(frame: UInt64) -> SceneUpdateContext {
        SceneUpdateContext(deltaTime: 1.0 / 60.0, simulationTime: Float(frame) / 60.0, frameIndex: frame)
    }

    /// Records `node.worldPosition` under `probeID` for `tickCount` fixed steps, calling `beforeStep`
    /// to stage input or inject a fault before each `scene.update`.
    @MainActor
    private func run(
        scene: Scene,
        node: Node,
        probeID: String,
        tickCount: UInt64,
        beforeStep: @MainActor (UInt64) -> Void
    ) -> TelemetryTrace {
        let registry = TelemetryProbeRegistry()
        registry.register(TelemetryProbes.nodeWorldPosition(probeID, node: node))
        let trace = TelemetryTrace()
        let step: Float = 1.0 / 60.0

        for tick in 0..<tickCount {
            beforeStep(tick)
            scene.update(step)
            trace.record(tick: tick, values: registry.sampleAll(context: context(frame: tick)))
        }
        return trace
    }

    @MainActor
    func testSmoothInputDrivenMotionHasSmallBoundedStepDelta() {
        VirtualInputSource().releaseAll()
        let scene = Scene()
        let mover = InputMoverComponent()
        mover.target = scene.root
        scene.root.addComponent(mover)
        let input = VirtualInputSource()

        // Each tick contributes 2 units of horizontal mouse motion; the mover consumes it.
        let trace = run(scene: scene, node: scene.root, probeID: "engine.camera.position", tickCount: 30) { _ in
            input.addMouseDelta(Vector2(2, 0))
        }

        let summary = trace.summary(for: "engine.camera.position")
        XCTAssertEqual(summary.availableCount, 30)
        XCTAssertFalse(summary.hasNonFinite)
        let maxStep = try? XCTUnwrap(summary.maxStepDelta)
        XCTAssertEqual(try XCTUnwrap(maxStep), 2, accuracy: 1e-4, "smooth motion advances ~2 units/tick")
    }

    @MainActor
    func testTeleportBugIsCaughtByStepDeltaSpike() {
        VirtualInputSource().releaseAll()
        let scene = Scene()
        let mover = InputMoverComponent()
        mover.target = scene.root
        scene.root.addComponent(mover)
        let input = VirtualInputSource()

        // Smooth motion, except tick 15 injects a large positional jump (the "camera bug").
        let trace = run(scene: scene, node: scene.root, probeID: "engine.camera.position", tickCount: 30) { tick in
            if tick == 15 {
                scene.root.position = Vector3(1000, 0, 0)
            } else {
                input.addMouseDelta(Vector2(2, 0))
            }
        }

        let summary = trace.summary(for: "engine.camera.position")
        XCTAssertFalse(summary.hasNonFinite)
        // A maxStepDelta bound of, say, 10 units/tick would flag this run; smooth runs stay ~2.
        XCTAssertGreaterThan(try XCTUnwrap(summary.maxStepDelta), 500)
    }

    @MainActor
    func testNonFinitePositionIsFlagged() {
        VirtualInputSource().releaseAll()
        let scene = Scene()

        // Tick 10 corrupts the position with NaN; the probe stream exposes it via hasNonFinite.
        let trace = run(scene: scene, node: scene.root, probeID: "engine.camera.position", tickCount: 20) { tick in
            if tick == 10 {
                scene.root.position = Vector3(.nan, 0, 0)
            }
        }

        let summary = trace.summary(for: "engine.camera.position")
        XCTAssertTrue(summary.hasNonFinite, "a NaN in the position stream must be detectable")
    }
}

/// Test-only component that moves its `target` along +X by the horizontal mouse motion consumed from
/// `Input.shared` each fixed step — the same pull-model path host controllers use.
@MainActor
private final class InputMoverComponent: Component {
    weak var node: Node?
    weak var target: Node?

    func update(deltaTime: Float) {
        guard let target else { return }
        let dx = Input.shared.getMouseDelta().x
        guard dx != 0 else { return }
        target.position = Vector3(target.position.x + dx, target.position.y, target.position.z)
    }
}
