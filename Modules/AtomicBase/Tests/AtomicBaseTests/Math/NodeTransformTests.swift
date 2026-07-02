import XCTest
@testable import AtomicBase
import simd

final class NodeTransformTests: XCTestCase {
    @MainActor
    func testWorldPositionUsesTranslationColumn() {
        let node = Node(name: "Node")
        node.position = Vector3(10, 20, 30)

        XCTAssertEqual(node.worldPosition.x, 10, accuracy: 0.001)
        XCTAssertEqual(node.worldPosition.y, 20, accuracy: 0.001)
        XCTAssertEqual(node.worldPosition.z, 30, accuracy: 0.001)
    }

    @MainActor
    func testParentChildWorldPositionComposition() {
        let parent = Node(name: "Parent")
        parent.position = Vector3(10, 0, 0)

        let child = Node(name: "Child")
        child.position = Vector3(0, 5, -2)
        parent.addChild(child)

        XCTAssertEqual(child.worldPosition.x, 10, accuracy: 0.001)
        XCTAssertEqual(child.worldPosition.y, 5, accuracy: 0.001)
        XCTAssertEqual(child.worldPosition.z, -2, accuracy: 0.001)
    }

    @MainActor
    func testChildWorldMatrixUpdatesWhenParentChangesAfterCacheRead() {
        let parent = Node(name: "Parent")
        parent.position = Vector3(10, 0, 0)

        let child = Node(name: "Child")
        child.position = Vector3(0, 5, -2)
        parent.addChild(child)

        _ = child.worldMatrix

        parent.position = Vector3(3, 0, 0)

        XCTAssertEqual(child.worldPosition.x, 3, accuracy: 0.001)
        XCTAssertEqual(child.worldPosition.y, 5, accuracy: 0.001)
        XCTAssertEqual(child.worldPosition.z, -2, accuracy: 0.001)
    }

    @MainActor
    func testChildWorldMatrixUpdatesWhenDetachedAfterCacheRead() {
        let parent = Node(name: "Parent")
        parent.position = Vector3(10, 0, 0)

        let child = Node(name: "Child")
        child.position = Vector3(0, 5, -2)
        parent.addChild(child)

        _ = child.worldMatrix
        child.removeFromParent()

        XCTAssertEqual(child.worldPosition.x, 0, accuracy: 0.001)
        XCTAssertEqual(child.worldPosition.y, 5, accuracy: 0.001)
        XCTAssertEqual(child.worldPosition.z, -2, accuracy: 0.001)
    }

    @MainActor
    func testWorldTransformVersionPropagatesToChildren() {
        let parent = Node(name: "Parent")
        let child = Node(name: "Child")
        parent.addChild(child)

        // Clean the subtree first: version propagation is only guaranteed for clean descendants
        // (an already-dirty subtree is intentionally not re-walked on repeated parent writes).
        _ = child.worldMatrix

        let initialParentVersion = parent.worldTransformVersion
        let initialChildVersion = child.worldTransformVersion

        parent.position = Vector3(1, 0, 0)

        XCTAssertGreaterThan(parent.worldTransformVersion, initialParentVersion)
        XCTAssertGreaterThan(child.worldTransformVersion, initialChildVersion)
    }

    @MainActor
    func testRepeatedParentWritesSkipDirtySubtreeButStayCorrect() {
        let parent = Node(name: "Parent")
        let child = Node(name: "Child")
        parent.addChild(child)
        _ = child.worldMatrix

        // First write dirties the subtree and bumps the child.
        parent.position = Vector3(1, 0, 0)
        let childVersionAfterFirstWrite = child.worldTransformVersion

        // Further writes while the subtree is still dirty must not re-walk it: the child's
        // version stays put until someone reads a matrix again.
        parent.position = Vector3(2, 0, 0)
        parent.rotation = Vector3(0, .pi / 2, 0)
        XCTAssertEqual(child.worldTransformVersion, childVersionAfterFirstWrite)

        // Correctness: reading the child's world position reflects the *latest* parent state.
        XCTAssertEqual(child.worldPosition.x, 2, accuracy: 0.001)

        // After the read cleaned the chain, the next write propagates (and bumps) again.
        let cleanChildVersion = child.worldTransformVersion
        parent.position = Vector3(3, 0, 0)
        XCTAssertGreaterThan(child.worldTransformVersion, cleanChildVersion)
        XCTAssertEqual(child.worldPosition.x, 3, accuracy: 0.001)
    }

    @MainActor
    func testWorldBoundsStayFreshAcrossCoalescedDirtyWrites() {
        let parent = Node(name: "Parent")
        let child = Node(name: "Child")
        parent.addChild(child)
        let meshComponent = MeshComponent(mesh: Primitives.cube(size: 1))
        child.addComponent(meshComponent)

        // Establish a cached bounds entry on a clean subtree.
        parent.position = Vector3(1, 0, 0)
        let firstBounds = meshComponent.worldBounds
        XCTAssertEqual(firstBounds?.center.x ?? -1, 1, accuracy: 0.001)

        // Two writes in a row: only the first re-walks the subtree, but cached bounds must
        // still refresh to the latest transform on the next read.
        parent.position = Vector3(4, 0, 0)
        parent.position = Vector3(5, 0, 0)
        let secondBounds = meshComponent.worldBounds
        XCTAssertEqual(secondBounds?.center.x ?? -1, 5, accuracy: 0.001)
    }

    @MainActor
    func testInsertChildReordersWithinSameParent() {
        let parent = Node(name: "Parent")
        let first = Node(name: "First")
        let second = Node(name: "Second")
        let third = Node(name: "Third")
        parent.addChild(first)
        parent.addChild(second)
        parent.addChild(third)

        parent.insertChild(third, at: 0)

        XCTAssertTrue(parent.children[0] === third)
        XCTAssertTrue(parent.children[1] === first)
        XCTAssertTrue(parent.children[2] === second)
        XCTAssertTrue(third.parent === parent)
    }

    @MainActor
    func testAddChildRejectsHierarchyCycles() {
        let parent = Node(name: "Parent")
        let child = Node(name: "Child")
        let grandchild = Node(name: "Grandchild")
        parent.addChild(child)
        child.addChild(grandchild)

        grandchild.addChild(parent)

        XCTAssertNil(parent.parent)
        XCTAssertTrue(child.parent === parent)
        XCTAssertTrue(grandchild.parent === child)
        XCTAssertTrue(parent.children.contains { $0 === child })
        XCTAssertFalse(grandchild.children.contains { $0 === parent })
    }

    @MainActor
    func testWorldNormalMatrixUpdatesWhenScaleChanges() {
        let node = Node(name: "Scaled")
        node.scale = Vector3(2, 1, 1)

        var normal = SIMD3<Float>(1, 0, 0)
        var transformed = node.worldNormalMatrix * normal
        XCTAssertEqual(transformed.x, 0.5, accuracy: 0.001)

        node.scale = Vector3(4, 1, 1)

        normal = SIMD3<Float>(1, 0, 0)
        transformed = node.worldNormalMatrix * normal
        XCTAssertEqual(transformed.x, 0.25, accuracy: 0.001)
    }

    @MainActor
    func testDirectionHelpersUseLocalMetalAxes() {
        let node = Node(name: "Camera")

        assertEqual(node.forward, Vector3(0, 0, -1))
        assertEqual(node.right, Vector3(1, 0, 0))
        assertEqual(node.up, Vector3(0, 1, 0))
    }

    @MainActor
    func testDirectionHelpersRespectYawAndPitch() {
        let node = Node(name: "Camera")
        node.rotation.y = .pi / 2

        assertEqual(node.forward, Vector3(-1, 0, 0))
        assertEqual(node.right, Vector3(0, 0, -1))

        node.rotation = Vector3(.pi / 2, 0, 0)
        assertEqual(node.forward, Vector3(0, 1, 0))
    }

    @MainActor
    func testLookAtAlignsForwardToTarget() {
        let node = Node(name: "Camera")
        node.position = Vector3(0, 0, 0)
        node.lookAt(target: Vector3(10, 0, 0))

        assertEqual(node.forward, Vector3(1, 0, 0))

        node.lookAt(target: Vector3(0, 10, 0))
        assertEqual(node.forward, Vector3(0, 1, 0))
    }

    private func assertEqual(_ actual: Vector3, _ expected: Vector3, accuracy: Float = 0.001, file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertEqual(actual.x, expected.x, accuracy: accuracy, file: file, line: line)
        XCTAssertEqual(actual.y, expected.y, accuracy: accuracy, file: file, line: line)
        XCTAssertEqual(actual.z, expected.z, accuracy: accuracy, file: file, line: line)
    }
}
