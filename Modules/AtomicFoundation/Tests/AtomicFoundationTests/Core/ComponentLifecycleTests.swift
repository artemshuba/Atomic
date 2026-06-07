import XCTest
@testable import AtomicFoundation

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

    @MainActor
    func testMeshComponentWorldBoundsRefreshAfterNodeTransformChanges() throws {
        let node = Node(name: "Mesh")
        let component = MeshComponent(mesh: makeBoundsTestMesh(min: Vector3(-1, -1, -1), max: Vector3(1, 1, 1)))
        node.addComponent(component)

        _ = component.worldBounds
        node.position = Vector3(3, 4, 5)

        let bounds = try XCTUnwrap(component.worldBounds)
        XCTAssertEqual(bounds.min, Vector3(2, 3, 4))
        XCTAssertEqual(bounds.max, Vector3(4, 5, 6))
    }

    @MainActor
    func testMeshComponentWorldBoundsRefreshAfterMeshReplacement() throws {
        let node = Node(name: "Mesh")
        let component = MeshComponent(mesh: makeBoundsTestMesh(min: Vector3(-1, -1, -1), max: Vector3(1, 1, 1)))
        node.addComponent(component)

        _ = component.worldBounds
        component.mesh = makeBoundsTestMesh(min: Vector3(2, 3, 4), max: Vector3(5, 6, 7))

        let bounds = try XCTUnwrap(component.worldBounds)
        XCTAssertEqual(bounds.min, Vector3(2, 3, 4))
        XCTAssertEqual(bounds.max, Vector3(5, 6, 7))
    }

    @MainActor
    func testMeshComponentWorldBoundsRefreshAfterComponentMovesBetweenNodes() throws {
        let first = Node(name: "First")
        first.position = Vector3(10, 0, 0)

        let second = Node(name: "Second")
        second.position = Vector3(0, 5, 0)

        let component = MeshComponent(mesh: makeBoundsTestMesh(min: Vector3(-1, -1, -1), max: Vector3(1, 1, 1)))
        first.addComponent(component)
        _ = component.worldBounds

        second.addComponent(component)

        let bounds = try XCTUnwrap(component.worldBounds)
        XCTAssertEqual(bounds.min, Vector3(-1, 4, -1))
        XCTAssertEqual(bounds.max, Vector3(1, 6, 1))
    }

    private func makeBoundsTestMesh(min: Vector3, max: Vector3) -> Mesh {
        Mesh(vertices: [
            Vertex(position: min, color: .zero),
            Vertex(position: max, color: .zero)
        ])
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
