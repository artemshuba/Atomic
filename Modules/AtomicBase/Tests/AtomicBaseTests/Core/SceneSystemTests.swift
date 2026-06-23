import XCTest
@testable import AtomicBase

final class SceneSystemTests: XCTestCase {
    @MainActor
    func testSceneSystemsRunByPhaseBeforeComponents() {
        let scene = Scene()
        var events: [String] = []
        let component = ComponentProbe { events.append("component") }
        scene.root.addComponent(component)

        scene.addSystem(SystemProbe(phase: .postSimulation) { context in
            events.append("post:\(context.frameIndex)")
        })
        scene.addSystem(SystemProbe(phase: .preSimulation) { context in
            events.append("pre:\(context.frameIndex)")
        })
        scene.addSystem(SystemProbe(phase: .simulation) { context in
            events.append("simulation:\(context.frameIndex)")
        })

        scene.update(1.0 / 60.0)

        XCTAssertEqual(events, ["pre:0", "simulation:0", "post:0", "component"])
    }

    @MainActor
    func testSceneSystemContextAdvancesAcrossFixedSteps() {
        let scene = Scene()
        var contexts: [SceneUpdateContext] = []
        scene.addSystem(SystemProbe(phase: .simulation) { contexts.append($0) })

        scene.update(0.25)
        scene.update(0.25)

        XCTAssertEqual(contexts, [
            SceneUpdateContext(deltaTime: 0.25, simulationTime: 0, frameIndex: 0),
            SceneUpdateContext(deltaTime: 0.25, simulationTime: 0.25, frameIndex: 1)
        ])
    }

    @MainActor
    func testAddingSameSystemTwiceDoesNotDuplicateUpdates() {
        let scene = Scene()
        var updateCount = 0
        let system = SystemProbe(phase: .simulation) { _ in updateCount += 1 }

        scene.addSystem(system)
        scene.addSystem(system)
        scene.update(1.0 / 60.0)

        XCTAssertEqual(updateCount, 1)
    }
}

@MainActor
private final class SystemProbe: SceneSystem {
    let phase: SceneSystemPhase
    private let onUpdate: (SceneUpdateContext) -> Void

    init(phase: SceneSystemPhase, onUpdate: @escaping (SceneUpdateContext) -> Void) {
        self.phase = phase
        self.onUpdate = onUpdate
    }

    func update(scene: Scene, context: SceneUpdateContext) {
        onUpdate(context)
    }
}

@MainActor
private final class ComponentProbe: Component {
    weak var node: Node?
    private let onUpdate: () -> Void

    init(onUpdate: @escaping () -> Void) {
        self.onUpdate = onUpdate
    }

    func update(deltaTime: Float) {
        onUpdate()
    }
}
