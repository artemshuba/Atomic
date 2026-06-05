import XCTest
@testable import HardcoreEngine

final class ComponentLifecycleTests: XCTestCase {
    @MainActor
    func testAddComponentCallsAttachAfterAssigningNode() {
        let node = Node(name: "Owner")
        let component = LifecycleProbe()

        node.addComponent(component)

        XCTAssertTrue(component.attached)
        XCTAssertTrue(component.nodeAtAttach === node)
        XCTAssertTrue(component.node === node)
    }

    @MainActor
    func testRemoveComponentCallsDetachBeforeClearingNode() {
        let node = Node(name: "Owner")
        let component = LifecycleProbe()
        node.addComponent(component)

        node.removeComponent(component)

        XCTAssertTrue(component.detached)
        XCTAssertTrue(component.nodeAtDetach === node)
        XCTAssertNil(component.node)
    }

    @MainActor
    func testComponentMovesBetweenNodesWithoutDuplicateOwnership() {
        let first = Node(name: "First")
        let second = Node(name: "Second")
        let component = LifecycleProbe()

        first.addComponent(component)
        second.addComponent(component)
        second.addComponent(component)

        XCTAssertNil(first.getComponent(LifecycleProbe.self))
        XCTAssertTrue(second.getComponent(LifecycleProbe.self) === component)
        XCTAssertEqual(second.components.count, 1)
        XCTAssertTrue(component.node === second)
        XCTAssertEqual(component.attachCount, 2)
        XCTAssertEqual(component.detachCount, 1)
    }
}

@MainActor
private final class LifecycleProbe: ComponentAttachable, ComponentDetachable {
    weak var node: Node?
    var attached = false
    var detached = false
    var attachCount = 0
    var detachCount = 0
    weak var nodeAtAttach: Node?
    weak var nodeAtDetach: Node?

    func onAttach() {
        attached = true
        attachCount += 1
        nodeAtAttach = node
    }

    func onDetach() {
        detached = true
        detachCount += 1
        nodeAtDetach = node
    }
}
