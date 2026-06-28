import XCTest
@testable import AtomicBase

final class SceneSystemTests: XCTestCase {
    @MainActor
    func testSceneRunsSystemsByPhaseBeforeComponents() {
        let scene = Scene()
        let events = EventRecorder()
        let post = SceneSystemProbe(phase: .postSimulation, label: "post", events: events)
        let simulation = SceneSystemProbe(phase: .simulation, label: "simulation", events: events)
        let pre = SceneSystemProbe(phase: .preSimulation, label: "pre", events: events)
        scene.addSystem(post)
        scene.addSystem(simulation)
        scene.addSystem(pre)
        scene.root.addComponent(ComponentUpdateProbe(events: events))

        scene.update(1.0 / 60.0)

        XCTAssertEqual(events.values, ["pre", "simulation", "post", "component"])
    }

    @MainActor
    func testSceneUpdateContextCarriesFixedStepTimeAndFrameIndex() {
        let scene = Scene()
        let probe = ContextCaptureSystem()
        scene.addSystem(probe)

        scene.update(1.0 / 60.0)
        scene.update(1.0 / 30.0)

        XCTAssertEqual(probe.contexts.map(\.deltaTime), [1.0 / 60.0, 1.0 / 30.0])
        XCTAssertEqual(probe.contexts.map(\.simulationTime), [0, 1.0 / 60.0])
        XCTAssertEqual(probe.contexts.map(\.frameIndex), [0, 1])
    }

    @MainActor
    func testContactEventsAreFrameScopedAndVisibleToLaterPhases() {
        let scene = Scene()
        let sourceNode = Node(name: "Source")
        let otherNode = Node(name: "Other")
        scene.root.addChild(sourceNode)
        scene.root.addChild(otherNode)
        let publisher = ContactPublishingSystem(sourceNode: sourceNode, otherNode: otherNode)
        let consumer = ContactConsumingSystem()
        scene.addSystem(publisher)
        scene.addSystem(consumer)

        scene.update(1.0 / 60.0)

        XCTAssertEqual(consumer.contactCounts, [1])
        XCTAssertTrue(consumer.capturedNodeA === sourceNode)
        XCTAssertTrue(consumer.capturedNodeB === otherNode)

        scene.removeSystem(publisher)
        scene.update(1.0 / 60.0)

        XCTAssertEqual(consumer.contactCounts, [1, 0])
    }

    @MainActor
    func testAddSystemDeduplicatesByIdentityAndRemoveSystemDetachesIt() {
        let scene = Scene()
        let system = ContextCaptureSystem()
        scene.addSystem(system)
        scene.addSystem(system)

        scene.update(1.0 / 60.0)
        XCTAssertEqual(system.contexts.count, 1)
        XCTAssertEqual(scene.systems.count, 1)

        scene.removeSystem(system)
        scene.update(1.0 / 60.0)

        XCTAssertEqual(system.contexts.count, 1)
        XCTAssertTrue(scene.systems.isEmpty)
    }
}

@MainActor
private final class EventRecorder {
    private(set) var values: [String] = []

    func append(_ value: String) {
        values.append(value)
    }
}

@MainActor
private final class SceneSystemProbe: SceneSystem {
    let phase: SceneSystemPhase
    private let label: String
    private let events: EventRecorder

    init(phase: SceneSystemPhase, label: String, events: EventRecorder) {
        self.phase = phase
        self.label = label
        self.events = events
    }

    func update(scene: Scene, context: SceneUpdateContext) {
        events.append(label)
    }
}

@MainActor
private final class ComponentUpdateProbe: Component {
    weak var node: Node?
    private let events: EventRecorder

    init(events: EventRecorder) {
        self.events = events
    }

    func update(deltaTime: Float) {
        events.append("component")
    }
}

@MainActor
private final class ContextCaptureSystem: SceneSystem {
    let phase: SceneSystemPhase = .simulation
    private(set) var contexts: [SceneUpdateContext] = []

    func update(scene: Scene, context: SceneUpdateContext) {
        contexts.append(context)
    }
}

@MainActor
private final class ContactPublishingSystem: SceneSystem {
    let phase: SceneSystemPhase = .simulation
    private weak var sourceNode: Node?
    private weak var otherNode: Node?

    init(sourceNode: Node, otherNode: Node) {
        self.sourceNode = sourceNode
        self.otherNode = otherNode
    }

    func update(scene: Scene, context: SceneUpdateContext) {
        scene.publishContact(ContactEvent(
            nodeA: sourceNode,
            nodeB: otherNode,
            point: Vector3(1, 2, 3),
            normal: Vector3(0, 1, 0),
            penetration: 0.25,
            impulse: 3
        ))
    }
}

@MainActor
private final class ContactConsumingSystem: SceneSystem {
    let phase: SceneSystemPhase = .postSimulation
    private(set) var contactCounts: [Int] = []
    private(set) weak var capturedNodeA: Node?
    private(set) weak var capturedNodeB: Node?

    func update(scene: Scene, context: SceneUpdateContext) {
        contactCounts.append(scene.contactEvents.count)
        capturedNodeA = scene.contactEvents.first?.nodeA
        capturedNodeB = scene.contactEvents.first?.nodeB
    }
}
