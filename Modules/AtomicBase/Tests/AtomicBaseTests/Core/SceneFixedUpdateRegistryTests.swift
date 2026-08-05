import XCTest
@testable import AtomicBase

/// `Scene.update` used to recurse through every node and call `update` on every component, whether
/// or not that component could do anything. These tests pin the replacement: the scene ticks a
/// gathered list of the components that answer `wantsFixedUpdate`, in the same order the walk used,
/// and keeps that list honest as the scene changes.
@MainActor
final class SceneFixedUpdateRegistryTests: XCTestCase {

    /// Records every tick it receives, so tests assert on *which* components ran, not just how many.
    private final class TickSpy: Component {
        weak var node: Node?
        let name: String
        private(set) var tickCount = 0
        /// Shared log across every spy in a scene, so tick order is observable.
        let log: Log

        final class Log { var names: [String] = [] }

        init(name: String, log: Log) {
            self.name = name
            self.log = log
        }

        func update(deltaTime: Float) {
            tickCount += 1
            log.names.append(name)
        }
    }

    /// A component that declares itself inert. Ticking it would be a bug, so it fails on tick.
    private final class InertSpy: Component {
        weak var node: Node?
        var wantsFixedUpdate: Bool { false }
        private(set) var tickCount = 0
        func update(deltaTime: Float) { tickCount += 1 }
    }

    // MARK: - Acceptance: cost tracks what behaves, not what exists

    /// The requirement: a scene of many static meshes and a few movers must
    /// spend update work proportional to the movers. Asserted as ticked-component count — a
    /// deterministic counter, not wall-clock timing, so it holds in debug and release alike.
    func testStaticMeshesCostNothingToUpdate() {
        let scene = Scene()
        let log = TickSpy.Log()

        for index in 0..<10_000 {
            scene.addMesh(
                name: "prop\(index)", mesh: Primitives.cube(), material: nil, position: .zero)
        }
        var movers: [TickSpy] = []
        for index in 0..<100 {
            let node = Node(name: "mover\(index)")
            let spy = TickSpy(name: "mover\(index)", log: log)
            node.addComponent(spy)
            movers.append(spy)
            scene.root.addChild(node)
        }

        scene.update(1.0 / 60.0)

        XCTAssertEqual(scene.lastFixedUpdateComponentCount, 100,
                       "update must touch the 100 behaving components, not the 10,100 nodes")
        XCTAssertTrue(movers.allSatisfy { $0.tickCount == 1 }, "every mover must still be ticked once")

        // Reported, never asserted (timing is not a gate). The request's acceptance is about the
        // *debug* build being playable, so this prints in whichever configuration it is run.
        guard ProcessInfo.processInfo.environment["ATOMIC_PERF_REPORT"] == "1" else { return }
        // Same-session A/B against the behavior this replaced: the recursive walk that visited every
        // node and ticked every component regardless of whether it could do anything.
        func fullRecursiveWalk(_ node: Node, _ deltaTime: Float) {
            for component in node.components {
                component.update(deltaTime: deltaTime)
            }
            for child in node.children {
                fullRecursiveWalk(child, deltaTime)
            }
        }

        let steps = 200
        var gathered = 0.0
        var walked = 0.0
        for index in 0..<steps {
            // Interleave so background load lands on both sides equally.
            if index.isMultiple(of: 2) {
                let start = CFAbsoluteTimeGetCurrent()
                scene.update(1.0 / 60.0)
                gathered += CFAbsoluteTimeGetCurrent() - start
            } else {
                let start = CFAbsoluteTimeGetCurrent()
                fullRecursiveWalk(scene.root, 1.0 / 60.0)
                walked += CFAbsoluteTimeGetCurrent() - start
            }
        }
        let half = Double(steps / 2)
        print("PERF Scene.update 10,000 static meshes + 100 movers "
            + "[\(ProcessInfo.processInfo.environment["CONFIGURATION"] ?? "debug-by-default")]: "
            + "gathered list " + String(format: "%.4f", gathered / half * 1000) + " ms/step vs "
            + "full recursive walk " + String(format: "%.4f", walked / half * 1000) + " ms/step "
            + "(\(scene.lastFixedUpdateComponentCount) of \(10_100) nodes' components ticked)")
    }

    /// A mesh, light, or camera declares itself inert, so a scene built only from them ticks nothing.
    func testDeclarativeComponentsAreNotTicked() {
        let scene = Scene()
        scene.addMesh(name: "prop", mesh: Primitives.cube(), material: nil, position: .zero)
        scene.addLight(name: "sun", type: .directional)
        scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero)

        scene.update(1.0 / 60.0)

        XCTAssertEqual(scene.lastFixedUpdateComponentCount, 0)
    }

    // MARK: - Behavior preservation

    /// Tick order is depth-first, a node's own components before its children's — the order the
    /// recursive walk produced. A component that depends on ordering must see no change.
    func testTickOrderMatchesDepthFirstWalk() {
        let scene = Scene()
        let log = TickSpy.Log()

        let parent = Node(name: "parent")
        parent.addComponent(TickSpy(name: "parent.a", log: log))
        parent.addComponent(TickSpy(name: "parent.b", log: log))
        let firstChild = Node(name: "first")
        firstChild.addComponent(TickSpy(name: "first", log: log))
        let secondChild = Node(name: "second")
        secondChild.addComponent(TickSpy(name: "second", log: log))
        let grandchild = Node(name: "grandchild")
        grandchild.addComponent(TickSpy(name: "grandchild", log: log))
        firstChild.addChild(grandchild)
        parent.addChild(firstChild)
        parent.addChild(secondChild)
        scene.root.addChild(parent)

        scene.update(1.0 / 60.0)

        XCTAssertEqual(log.names, ["parent.a", "parent.b", "first", "grandchild", "second"])
    }

    /// A component that says nothing about `wantsFixedUpdate` keeps being ticked — the default must
    /// preserve behavior for host components that predate the property.
    func testComponentsDefaultToBeingTicked() {
        let scene = Scene()
        let log = TickSpy.Log()
        let node = Node(name: "host")
        let spy = TickSpy(name: "host", log: log)
        node.addComponent(spy)
        scene.root.addChild(node)

        scene.update(1.0 / 60.0)

        XCTAssertEqual(spy.tickCount, 1)
    }

    /// A component that opted out must never be ticked.
    func testOptedOutComponentIsNeverTicked() {
        let scene = Scene()
        let node = Node(name: "inert")
        let inert = InertSpy()
        node.addComponent(inert)
        scene.root.addChild(node)

        for _ in 0..<5 { scene.update(1.0 / 60.0) }

        XCTAssertEqual(inert.tickCount, 0)
        XCTAssertEqual(scene.lastFixedUpdateComponentCount, 0)
    }

    // MARK: - The gathered list stays honest

    /// Every structural mutation that can change the tick set must be reflected on the next step.
    func testGatheredListTracksSceneMutations() {
        let scene = Scene()
        let log = TickSpy.Log()

        scene.update(1.0 / 60.0)
        XCTAssertEqual(scene.lastFixedUpdateComponentCount, 0)

        // Added node with a behaving component.
        let node = Node(name: "added")
        let spy = TickSpy(name: "added", log: log)
        node.addComponent(spy)
        scene.root.addChild(node)
        scene.update(1.0 / 60.0)
        XCTAssertEqual(scene.lastFixedUpdateComponentCount, 1)
        XCTAssertEqual(spy.tickCount, 1)

        // A component attached to a node already in the scene.
        let second = TickSpy(name: "second", log: log)
        node.addComponent(second)
        scene.update(1.0 / 60.0)
        XCTAssertEqual(scene.lastFixedUpdateComponentCount, 2)
        XCTAssertEqual(second.tickCount, 1)

        // Detaching a component drops it from the tick set.
        node.removeComponent(second)
        scene.update(1.0 / 60.0)
        XCTAssertEqual(scene.lastFixedUpdateComponentCount, 1)
        XCTAssertEqual(second.tickCount, 1, "a detached component must stop being ticked")

        // Removing the node drops the rest.
        node.removeFromParent()
        scene.update(1.0 / 60.0)
        XCTAssertEqual(scene.lastFixedUpdateComponentCount, 0)
        XCTAssertEqual(spy.tickCount, 3)

        // Re-adding brings it back.
        scene.root.addChild(node)
        scene.update(1.0 / 60.0)
        XCTAssertEqual(scene.lastFixedUpdateComponentCount, 1)
        XCTAssertEqual(spy.tickCount, 4)
    }

    /// Reparenting changes depth-first order, and the next step must reflect the new order.
    func testReparentingReordersTheTickList() {
        let scene = Scene()
        let log = TickSpy.Log()
        let first = Node(name: "first")
        first.addComponent(TickSpy(name: "first", log: log))
        let second = Node(name: "second")
        second.addComponent(TickSpy(name: "second", log: log))
        scene.root.addChild(first)
        scene.root.addChild(second)

        scene.update(1.0 / 60.0)
        XCTAssertEqual(log.names, ["first", "second"])

        // Make `second` a child of `first`: still second in DFS, but now nested.
        log.names.removeAll()
        second.removeFromParent()
        first.addChild(second)
        scene.update(1.0 / 60.0)
        XCTAssertEqual(log.names, ["first", "second"])

        // Now put `second` ahead of `first` at the root.
        log.names.removeAll()
        second.removeFromParent()
        scene.root.insertChild(second, at: 0)
        scene.update(1.0 / 60.0)
        XCTAssertEqual(log.names, ["second", "first"])
    }

    /// Swapping the whole root re-gathers against the new hierarchy.
    func testRootSwapRegathers() {
        let scene = Scene()
        let log = TickSpy.Log()
        let oldNode = Node(name: "old")
        let oldSpy = TickSpy(name: "old", log: log)
        oldNode.addComponent(oldSpy)
        scene.root.addChild(oldNode)
        scene.update(1.0 / 60.0)
        XCTAssertEqual(oldSpy.tickCount, 1)

        let newRoot = Node(name: "newRoot")
        let newNode = Node(name: "new")
        let newSpy = TickSpy(name: "new", log: log)
        newNode.addComponent(newSpy)
        newRoot.addChild(newNode)
        scene.root = newRoot

        scene.update(1.0 / 60.0)
        XCTAssertEqual(newSpy.tickCount, 1)
        XCTAssertEqual(oldSpy.tickCount, 1, "a node no longer in the scene must stop being ticked")
        XCTAssertEqual(scene.lastFixedUpdateComponentCount, 1)
    }

    /// Invisible nodes were ticked by the recursive walk and must still be: visibility is a render
    /// concern, not a simulation one.
    func testInvisibleNodesAreStillTicked() {
        let scene = Scene()
        let log = TickSpy.Log()
        let node = Node(name: "hidden")
        let spy = TickSpy(name: "hidden", log: log)
        node.addComponent(spy)
        node.isVisible = false
        scene.root.addChild(node)

        scene.update(1.0 / 60.0)

        XCTAssertEqual(spy.tickCount, 1)
    }

    /// A node outside any scene — an editor viewport camera rig — is ticked by its owner, and the
    /// same opt-out applies there.
    func testDetachedSubtreeTicksBehavingComponentsOnly() {
        let log = TickSpy.Log()
        let rig = Node(name: "rig")
        let behaving = TickSpy(name: "rig", log: log)
        let inert = InertSpy()
        rig.addComponent(behaving)
        rig.addComponent(inert)
        let child = Node(name: "child")
        let childSpy = TickSpy(name: "child", log: log)
        child.addComponent(childSpy)
        rig.addChild(child)

        rig.updateDetachedSubtree(deltaTime: 1.0 / 60.0)

        XCTAssertEqual(behaving.tickCount, 1)
        XCTAssertEqual(childSpy.tickCount, 1)
        XCTAssertEqual(inert.tickCount, 0)
        XCTAssertEqual(log.names, ["rig", "child"])
    }
}
