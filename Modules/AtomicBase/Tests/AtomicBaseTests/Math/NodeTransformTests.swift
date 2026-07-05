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

    @MainActor
    func testSetRotationMatchesSetEquivalentOrientation() {
        let euler = Vector3(0.3, -0.7, 1.1)

        let viaRotation = Node(name: "R")
        viaRotation.position = Vector3(1, 2, 3)
        viaRotation.scale = Vector3(2, 0.5, 1.5)
        viaRotation.rotation = euler

        let viaOrientation = Node(name: "O")
        viaOrientation.position = Vector3(1, 2, 3)
        viaOrientation.scale = Vector3(2, 0.5, 1.5)
        viaOrientation.orientation = Quaternion(eulerZYX: euler)

        let a = viaRotation.worldMatrix
        let b = viaOrientation.worldMatrix
        for i in 0..<16 {
            XCTAssertEqual(a[i], b[i], accuracy: 1e-5, "world matrix element \(i)")
        }
    }

    @MainActor
    func testRotationAccessorRoundTripsThroughOrientation() {
        let node = Node(name: "N")
        let euler = Vector3(0.2, 1.0, -0.5)
        node.rotation = euler
        let back = node.rotation
        assertEqual(back, euler, accuracy: 1e-4)
    }

    @MainActor
    func testRotationSetGetRoundTripsExactly() {
        // Exact (bit-level) equality, not accuracy-based: the editor inspector re-reads values it
        // just wrote, and scene save/load must not churn rotation floats (see
        // EditorSceneSerializerTests round-trip assertions).
        let node = Node(name: "N")
        let euler = Vector3(0.25, 0.5, 0.75)
        node.rotation = euler
        XCTAssertEqual(node.rotation, euler)

        // Component mutation is get-mutate-set and must round-trip exactly too.
        node.rotation.y = 1.5
        XCTAssertEqual(node.rotation, Vector3(0.25, 1.5, 0.75))

        // The cached readback must not short-circuit the transform: the world matrix reflects the
        // authored angles.
        let expected = Matrix4x4.rotationZ(0.75) * Matrix4x4.rotationY(1.5) * Matrix4x4.rotationX(0.25)
        let actual = node.worldMatrix
        for i in 0..<16 {
            XCTAssertEqual(actual[i], expected[i], accuracy: 1e-5, "world matrix element \(i)")
        }
    }

    @MainActor
    func testDirectOrientationWriteInvalidatesAuthoredEulerCache() {
        let node = Node(name: "N")
        node.rotation = Vector3(0.25, 0.5, 0.75)

        // Direct orientation write: `rotation` must return the fresh canonical extraction for the
        // new orientation, not the stale authored value.
        let q = Quaternion(axis: Vector3(0, 1, 0), angle: 1.2)
        node.orientation = q
        assertEqual(node.rotation, q.eulerZYX, accuracy: 1e-6)
    }

    @MainActor
    func testRotationWriteMarksTransformDirtyLikeOrientationWrite() {
        // The exact-readback cache must not alter dirty/version semantics: every rotation write
        // still bumps the world-transform version exactly like an orientation write.
        let node = Node(name: "N")
        _ = node.worldMatrix
        let before = node.worldTransformVersion

        node.rotation = Vector3(0.1, 0.2, 0.3)
        XCTAssertGreaterThan(node.worldTransformVersion, before)

        _ = node.worldMatrix
        let afterClean = node.worldTransformVersion
        node.rotation.y = 0.9
        XCTAssertGreaterThan(node.worldTransformVersion, afterClean)
    }

    @MainActor
    func testLookAtProducesSameMatrixAsLegacyEuler() {
        // The legacy implementation set rotation = (pitch, yaw, 0) via ZYX Euler matrices.
        let node = Node(name: "Camera")
        node.position = Vector3(1, 2, 3)
        let target = Vector3(5, 4, -2)

        node.lookAt(target: target)

        let toTarget = (target - node.position).normalized()
        let yaw = atan2(-toTarget.x, -toTarget.z)
        let pitch = asin(max(-1, min(1, toTarget.y)))
        let legacy = Matrix4x4.translation(node.position)
            * (Matrix4x4.rotationZ(0) * Matrix4x4.rotationY(yaw) * Matrix4x4.rotationX(pitch))

        let actual = node.worldMatrix
        for i in 0..<16 {
            XCTAssertEqual(actual[i], legacy[i], accuracy: 1e-5, "lookAt matrix element \(i)")
        }
    }

    @MainActor
    func testLookAtWithUpControlsRoll() {
        let node = Node(name: "Camera")
        node.position = .zero
        // Roll the reference up 90° about the view axis: local +X should follow it.
        node.lookAt(target: Vector3(0, 0, -1), up: Vector3(1, 0, 0))

        assertEqual(node.forward, Vector3(0, 0, -1))
        // With up = +X, the camera's right (+X) should point to -Y.
        assertEqual(node.right, Vector3(0, -1, 0))
    }

    private func assertEqual(_ actual: Vector3, _ expected: Vector3, accuracy: Float = 0.001, file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertEqual(actual.x, expected.x, accuracy: accuracy, file: file, line: line)
        XCTAssertEqual(actual.y, expected.y, accuracy: accuracy, file: file, line: line)
        XCTAssertEqual(actual.z, expected.z, accuracy: accuracy, file: file, line: line)
    }
}
