import XCTest
@testable import HardcoreEngine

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
