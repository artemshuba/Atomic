import XCTest
import AtomicBase
@testable import AtomicGravity

final class ConvexColliderTests: XCTestCase {

    /// A unit cube expressed as a convex hull must rest flat on a plane and sleep, exactly like a box
    /// collider — this exercises the convex-vs-plane manifold and stable-rest detection.
    @MainActor
    func testConvexCubeSettlesFlatOnPlaneAndSleeps() {
        let scene = Scene()
        let floor = Node(name: "Floor")
        floor.addComponent(ColliderComponent(
            shape: .plane(),
            material: PhysicsMaterial(friction: 0.8, restitution: 0)
        ))
        scene.root.addChild(floor)

        let box = Node(name: "ConvexCube")
        box.position = Vector3(0, 0.5, 0)
        box.rotation = Vector3(0, 0, 0.08)
        let body = RigidBodyComponent(linearDamping: 0.03, angularDamping: 0.02)
        box.addComponent(body)
        box.addComponent(ColliderComponent(
            shape: .convexHull(Self.unitCubeHull()),
            material: PhysicsMaterial(friction: 0.8, restitution: 0)
        ))
        scene.root.addChild(box)

        let world = PhysicsWorld(settings: PhysicsWorldSettings(sleepDelayFrames: 4))
        step(world, scene: scene, frames: 360)

        XCTAssertTrue(body.isSleeping, "convex cube should settle and sleep")
        XCTAssertGreaterThan(verticalAxisAlignment(for: box), 0.9999, "convex cube should rest flat")
        XCTAssertEqual(box.position.y, 0.5, accuracy: 0.01, "bottom face should rest on the plane")
    }

    /// A downward-moving convex cube must be stopped by the plane and pushed out to rest, like a box.
    @MainActor
    func testConvexCubeStopsOnPlane() {
        let scene = Scene()
        let floor = Node(name: "Floor")
        floor.addComponent(ColliderComponent(shape: .plane(), material: PhysicsMaterial(restitution: 0)))
        scene.root.addChild(floor)

        let box = Node(name: "ConvexCube")
        box.position = Vector3(0, 0.2, 0)
        let body = RigidBodyComponent(linearVelocity: Vector3(0, -1, 0), linearDamping: 0)
        box.addComponent(body)
        box.addComponent(ColliderComponent(
            shape: .convexHull(Self.unitCubeHull()),
            material: PhysicsMaterial(restitution: 0)
        ))
        scene.root.addChild(box)

        let world = PhysicsWorld(gravity: .zero)
        world.step(scene: scene, context: SceneUpdateContext(deltaTime: 0.25, simulationTime: 0, frameIndex: 0))

        XCTAssertEqual(box.position.y, 0.5, accuracy: 0.001)
        XCTAssertEqual(body.linearVelocity.y, 0, accuracy: 0.001)
        XCTAssertEqual(world.contactEvents.count, 1)
        XCTAssertEqual(world.contactEvents.first?.normal, Vector3(0, 1, 0))
    }

    // MARK: - Helpers

    /// A 1×1×1 convex hull centered at the origin, with outward face normals.
    static func unitCubeHull() -> ConvexHull {
        let h: Float = 0.5
        let vertices = [
            Vector3(-h, -h, -h), Vector3(h, -h, -h), Vector3(h, h, -h), Vector3(-h, h, -h),
            Vector3(-h, -h, h), Vector3(h, -h, h), Vector3(h, h, h), Vector3(-h, h, h)
        ]
        let faces = [
            ConvexHull.Face(normal: Vector3(0, 0, -1), indices: [0, 3, 2, 1]),
            ConvexHull.Face(normal: Vector3(0, 0, 1), indices: [4, 5, 6, 7]),
            ConvexHull.Face(normal: Vector3(-1, 0, 0), indices: [0, 4, 7, 3]),
            ConvexHull.Face(normal: Vector3(1, 0, 0), indices: [1, 2, 6, 5]),
            ConvexHull.Face(normal: Vector3(0, -1, 0), indices: [0, 1, 5, 4]),
            ConvexHull.Face(normal: Vector3(0, 1, 0), indices: [3, 7, 6, 2])
        ]
        return ConvexHull(vertices: vertices, faces: faces)
    }

    @MainActor
    private func step(_ world: PhysicsWorld, scene: Scene, frames: Int, deltaTime: Float = 1.0 / 60.0) {
        for frameIndex in 0..<frames {
            world.step(scene: scene, context: SceneUpdateContext(
                deltaTime: deltaTime, simulationTime: Float(frameIndex) * deltaTime, frameIndex: UInt64(frameIndex)))
        }
    }

    @MainActor
    private func verticalAxisAlignment(for node: Node) -> Float {
        let worldUp = Vector3(0, 1, 0)
        return [
            abs(Vector3.dot(node.worldDirection(local: Vector3(1, 0, 0)), worldUp)),
            abs(Vector3.dot(node.worldDirection(local: Vector3(0, 1, 0)), worldUp)),
            abs(Vector3.dot(node.worldDirection(local: Vector3(0, 0, 1)), worldUp))
        ].max() ?? 0
    }
}
