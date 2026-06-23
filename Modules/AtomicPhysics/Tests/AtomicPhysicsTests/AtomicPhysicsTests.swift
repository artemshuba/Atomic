import XCTest
import AtomicBase
@testable import AtomicPhysics

final class AtomicPhysicsTests: XCTestCase {
    @MainActor
    func testDynamicBodyIntegratesGravity() {
        let scene = Scene()
        let node = Node(name: "Body")
        let body = RigidBodyComponent(mass: 2, linearDamping: 0)
        node.addComponent(body)
        node.addComponent(ColliderComponent(shape: .sphere(radius: 0.5)))
        scene.root.addChild(node)

        let world = PhysicsWorld()
        world.step(scene: scene, context: SceneUpdateContext(deltaTime: 1, simulationTime: 0, frameIndex: 0))

        XCTAssertEqual(body.linearVelocity.y, -9.81, accuracy: 0.001)
        XCTAssertEqual(node.position.y, -9.81, accuracy: 0.001)
    }

    @MainActor
    func testDynamicBoxStopsOnStaticPlane() {
        let scene = Scene()
        let floor = Node(name: "Floor")
        floor.addComponent(ColliderComponent(shape: .plane(), material: PhysicsMaterial(restitution: 0)))
        scene.root.addChild(floor)

        let box = Node(name: "Box")
        box.position = Vector3(0, 0.2, 0)
        let body = RigidBodyComponent(linearVelocity: Vector3(0, -1, 0), linearDamping: 0)
        box.addComponent(body)
        box.addComponent(ColliderComponent(
            shape: .box(size: Vector3(1, 1, 1)),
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

    @MainActor
    func testManualTransformOverridePreventsSolverFromMovingBody() {
        let scene = Scene()
        let node = Node(name: "Body")
        node.position = Vector3(0, 5, 0)
        let body = RigidBodyComponent(linearVelocity: Vector3(0, -10, 0), linearDamping: 0)
        node.addComponent(body)
        node.addComponent(ColliderComponent(shape: .sphere(radius: 0.5)))
        scene.root.addChild(node)

        body.beginManualTransform()
        node.position = Vector3(0, 3, 0)

        let world = PhysicsWorld()
        world.step(scene: scene, context: SceneUpdateContext(deltaTime: 1, simulationTime: 0, frameIndex: 0))

        XCTAssertEqual(node.position, Vector3(0, 3, 0))
        XCTAssertEqual(body.linearVelocity, .zero)

        body.endManualTransform()
        world.step(scene: scene, context: SceneUpdateContext(deltaTime: 1, simulationTime: 1, frameIndex: 1))

        XCTAssertLessThan(node.position.y, 3)
    }

    @MainActor
    func testRenderMeshWithoutColliderDoesNotCollide() {
        let scene = Scene()
        let floor = scene.addMesh(name: "Visual Floor", mesh: Primitives.plane(width: 4, depth: 4))
        XCTAssertNotNil(floor.getComponent(MeshComponent.self))

        let sphere = Node(name: "Sphere")
        sphere.position = Vector3(0, 0.2, 0)
        let body = RigidBodyComponent(linearVelocity: Vector3(0, -1, 0), linearDamping: 0)
        sphere.addComponent(body)
        sphere.addComponent(ColliderComponent(shape: .sphere(radius: 0.25)))
        scene.root.addChild(sphere)

        let world = PhysicsWorld(gravity: .zero)
        world.step(scene: scene, context: SceneUpdateContext(deltaTime: 0.5, simulationTime: 0, frameIndex: 0))

        XCTAssertEqual(sphere.position.y, -0.3, accuracy: 0.001)
        XCTAssertTrue(world.contactEvents.isEmpty)
    }

    @MainActor
    func testSandboxSceneInstallsPhysicsSystemAndBodies() {
        let scene = PhysicsSandboxSceneBuilder.makeScene()

        XCTAssertTrue(scene.systems.contains { $0 is PhysicsSystem })
        XCTAssertGreaterThan(countComponents(RigidBodyComponent.self, in: scene.root), 0)
        XCTAssertGreaterThan(countComponents(ColliderComponent.self, in: scene.root), 0)
    }

    @MainActor
    private func countComponents<T: Component>(_ type: T.Type, in node: Node) -> Int {
        let selfCount = node.getComponent(type) == nil ? 0 : 1
        return node.children.reduce(selfCount) { total, child in
            total + countComponents(type, in: child)
        }
    }
}
