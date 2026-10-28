import XCTest
@testable import AtomicBase

final class CameraScreenProjectionTests: XCTestCase {
    /// Returns the camera node (not just the component): `Component.node` is weak, so the node must be
    /// retained by the caller or `viewMatrix` degrades to identity.
    @MainActor
    private func makeCameraNode() -> Node {
        let node = Node(name: "cam")
        let camera = CameraComponent()
        node.addComponent(camera)
        node.position = Vector3(0, 0, 5) // identity orientation looks toward -Z; the origin is in front
        camera.setAspect(width: 100, height: 100)
        return node
    }

    @MainActor
    private func camera(of node: Node) throws -> CameraComponent {
        try XCTUnwrap(node.getComponent(CameraComponent.self))
    }

    @MainActor
    func testProjectsWorldOriginToViewportCenter() throws {
        let node = makeCameraNode()
        let center = try XCTUnwrap(camera(of: node).projectToScreen(Vector3(0, 0, 0), viewportSize: Vector2(100, 100)))
        XCTAssertEqual(center.x, 50, accuracy: 0.5)
        XCTAssertEqual(center.y, 50, accuracy: 0.5)
    }

    @MainActor
    func testPointToTheRightProjectsRightOfCenter() throws {
        let node = makeCameraNode()
        let right = try XCTUnwrap(camera(of: node).projectToScreen(Vector3(1, 0, 0), viewportSize: Vector2(100, 100)))
        XCTAssertGreaterThan(right.x, 50)
        XCTAssertEqual(right.y, 50, accuracy: 0.5)
    }

    @MainActor
    func testPointAboveProjectsAboveCenter() throws {
        let node = makeCameraNode()
        // Higher world Y must map to a smaller screen Y (top-left origin).
        let above = try XCTUnwrap(camera(of: node).projectToScreen(Vector3(0, 1, 0), viewportSize: Vector2(100, 100)))
        XCTAssertLessThan(above.y, 50)
        XCTAssertEqual(above.x, 50, accuracy: 0.5)
    }

    @MainActor
    func testPointBehindCameraReturnsNil() throws {
        let node = makeCameraNode()
        // The camera sits at z=5 looking toward -Z; a point at z=10 is behind it.
        XCTAssertNil(try camera(of: node).projectToScreen(Vector3(0, 0, 10), viewportSize: Vector2(100, 100)))
    }

    @MainActor
    func testDegenerateViewportReturnsNil() throws {
        let node = makeCameraNode()
        XCTAssertNil(try camera(of: node).projectToScreen(Vector3(0, 0, 0), viewportSize: Vector2(0, 0)))
    }
}
