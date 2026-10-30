import XCTest
import AtomicBase
@testable import AtomicGravity

/// The capsule and static triangle-mesh colliders in the reference solver and
/// the scene codec. Queries are covered by `PhysicsQueryTests`.
@MainActor
final class CapsuleAndMeshColliderTests: XCTestCase {

    func testBoxRestsFlatOnTriangleMeshFloor() throws {
        let scene = Scene()
        let floor = addNode("Floor", .triangleMesh(try floorMesh(halfSize: 5)), at: .zero, to: scene)
        let box = addNode("Box", .box(size: Vector3(1, 1, 1)), at: Vector3(0.3, 1.5, 0.2), to: scene)
        let body = RigidBodyComponent()
        box.addComponent(body)

        let world = PhysicsWorld()
        var floorNormals: [Vector3] = []
        simulate(world, scene, steps: 180) {
            floorNormals += world.contactEvents.filter { $0.otherNodeID == ObjectIdentifier(floor) }.map(\.normal)
        }

        XCTAssertEqual(box.position.y, 0.5, accuracy: 0.02, "rests on the mesh instead of falling through")
        XCTAssertEqual(box.position.x, 0.3, accuracy: 0.01)
        XCTAssertEqual(box.position.z, 0.2, accuracy: 0.01)
        XCTAssertGreaterThan(rotated(box.orientation, Vector3(0, 1, 0)).y, 0.999, "stays flat")
        XCTAssertLessThan(body.linearVelocity.length(), 0.05)
        XCTAssertFalse(floorNormals.isEmpty)
        XCTAssertTrue(floorNormals.allSatisfy { $0.y > 0.9999 }, "only the face normal: no internal-edge pushes")
    }

    func testSphereAndUprightCapsuleRestOnTriangleMeshFloor() throws {
        let scene = Scene()
        addNode("Floor", .triangleMesh(try floorMesh(halfSize: 5)), at: .zero, to: scene)
        let ball = addNode("Ball", .sphere(radius: 0.5), at: Vector3(2, 2, 1), to: scene)
        ball.addComponent(RigidBodyComponent())
        let pill = addNode("Pill", .capsule(radius: 0.3, height: 1.6), at: Vector3(-2, 2, -1), to: scene)
        pill.addComponent(RigidBodyComponent())

        simulate(PhysicsWorld(), scene, steps: 180)

        XCTAssertEqual(ball.position.y, 0.5, accuracy: 0.02)
        XCTAssertEqual(pill.position.y, 0.8, accuracy: 0.02, "an upright capsule rests on its cap")
        XCTAssertEqual(pill.position.x, -2, accuracy: 0.01)
    }

    func testLyingCapsuleSettlesOnPlaneAlongItsLength() {
        let scene = Scene()
        addNode("Ground", .plane(normal: Vector3(0, 1, 0), offset: 0), at: .zero, to: scene)
        let pill = addNode(
            "Pill", .capsule(radius: 0.3, height: 2), at: Vector3(0, 1, 0),
            orientation: Quaternion(axis: Vector3(0, 0, 1), angle: .pi / 2), to: scene
        )
        pill.addComponent(RigidBodyComponent())

        simulate(PhysicsWorld(), scene, steps: 180)

        XCTAssertEqual(pill.position.y, 0.3, accuracy: 0.02)
        XCTAssertLessThan(abs(rotated(pill.orientation, Vector3(0, 1, 0)).y), 0.02, "the axis stays horizontal")
        XCTAssertEqual(pill.position.x, 0, accuracy: 0.01, "two cap contacts: no rocking drift")
    }

    func testDynamicBoxIsStoppedByKinematicCapsule() {
        let scene = Scene()
        let character = addNode("Character", .capsule(radius: 0.5, height: 2), at: Vector3(2, 0, 0), to: scene)
        character.addComponent(RigidBodyComponent(bodyType: .kinematic))
        let crate = addNode("Crate", .box(size: Vector3(1, 1, 1)), at: .zero, to: scene)
        let body = RigidBodyComponent(linearVelocity: Vector3(4, 0, 0), linearDamping: 0)
        crate.addComponent(body)

        simulate(PhysicsWorld(gravity: .zero), scene, steps: 60)

        XCTAssertLessThan(crate.position.x, 1.05, "the crate stays on its side of the capsule surface at x = 1.5")
        XCTAssertLessThanOrEqual(body.linearVelocity.x, 0.1)
        XCTAssertEqual(character.position.x, 2, "a kinematic capsule is never pushed by the solver")
    }

    func testDynamicCapsuleIsStoppedBySideOfStaticBox() {
        let scene = Scene()
        addNode("Wall", .box(size: Vector3(1, 4, 4)), at: Vector3(3, 0, 0), to: scene)
        let pill = addNode(
            "Pill", .capsule(radius: 0.4, height: 2), at: .zero,
            orientation: Quaternion(axis: Vector3(1, 0, 0), angle: .pi / 2), to: scene
        )
        let body = RigidBodyComponent(linearVelocity: Vector3(5, 0, 0), linearDamping: 0)
        pill.addComponent(body)

        simulate(PhysicsWorld(gravity: .zero), scene, steps: 60)

        XCTAssertLessThan(pill.position.x, 2.5 - 0.4 + 0.02, "the capsule surface stops at the wall face x = 2.5")
        XCTAssertLessThanOrEqual(body.linearVelocity.x, 0.1)
    }

    func testTriangleMeshOnDynamicBodyStaysImmovable() throws {
        let scene = Scene()
        let platform = addNode("Platform", .triangleMesh(try floorMesh(halfSize: 3)), at: Vector3(0, 1, 0), to: scene)
        platform.addComponent(RigidBodyComponent(bodyType: .dynamic))
        let ball = addNode("Ball", .sphere(radius: 0.5), at: Vector3(0, 3, 0), to: scene)
        ball.addComponent(RigidBodyComponent())

        simulate(PhysicsWorld(), scene, steps: 120)

        XCTAssertEqual(platform.position, Vector3(0, 1, 0), "a mesh never integrates")
        XCTAssertEqual(ball.position.y, 1.5, accuracy: 0.02)
        let hit = try XCTUnwrap(PhysicsQuery(scene: scene).rayCast(
            from: Vector3(2, 5, 0), direction: Vector3(0, -1, 0), maximumDistance: 10
        ))
        XCTAssertTrue(hit.node === platform)
        XCTAssertEqual(hit.bodyType, .dynamic, "queries still report the authored body type")
    }

    func testCodecRoundTripsCapsuleAndTriangleMesh() throws {
        let mesh = try TriangleMeshShape(
            positions: [Vector3(0, 0, 0), Vector3(1, 0, 0), Vector3(0, 0.5, 1), Vector3(-2, 0.25, 3)],
            indices: [0, 1, 2, 0, 2, 3]
        )
        for shape in [CollisionShape.capsule(radius: 0.35, height: 1.75), .triangleMesh(mesh)] {
            let source = Node(name: "Source")
            source.addComponent(ColliderComponent(shape: shape, center: Vector3(0, 0.5, 0)))
            let entries = PhysicsSceneComponentCodec.componentEntries(for: source, preserving: [:])
            let payload = try XCTUnwrap(entries[PhysicsSceneComponentCodec.colliderNamespace])
            let reencoded = try JSONDecoder().decode(JSONValue.self, from: try JSONEncoder().encode(payload))

            let target = Node(name: "Target")
            let builder = try XCTUnwrap(
                PhysicsSceneComponentCodec.makeBuilderRegistry().builder(for: PhysicsSceneComponentCodec.colliderNamespace)
            )
            try builder(reencoded, target)
            let collider = try XCTUnwrap(target.getComponent(ColliderComponent.self))
            XCTAssertEqual(collider.shape, shape)
            XCTAssertEqual(collider.center, Vector3(0, 0.5, 0))
        }

        let node = Node()
        node.addComponent(ColliderComponent(shape: .triangleMesh(mesh)))
        guard case let .object(fields)? = PhysicsSceneComponentCodec.componentEntries(for: node, preserving: [:])[
            PhysicsSceneComponentCodec.colliderNamespace
        ], case let .object(shapeFields)? = fields["shape"] else {
            return XCTFail("expected an object payload with a shape")
        }
        XCTAssertEqual(shapeFields["type"], .string("triangleMesh"))
        XCTAssertEqual(shapeFields["indices"], .array([0, 1, 2, 0, 2, 3].map { .number(Double($0)) }))
        XCTAssertEqual(
            shapeFields["positions"],
            .array([0, 0, 0, 1, 0, 0, 0, 0.5, 1, -2, 0.25, 3].map { .number($0) }),
            "flat x, y, z triples in vertex order"
        )
    }

    func testTriangleMeshValidationAndRenderMeshConversion() throws {
        XCTAssertThrowsError(try TriangleMeshShape(positions: [.zero, Vector3(1, 0, 0), Vector3(0, 1, 0)], indices: [0, 1]))
        XCTAssertThrowsError(try TriangleMeshShape(positions: [.zero, Vector3(1, 0, 0), Vector3(0, 1, 0)], indices: [0, 1, 1]))
        XCTAssertThrowsError(try TriangleMeshShape(positions: [.zero, Vector3(.nan, 0, 0), Vector3(0, 1, 0)], indices: [0, 1, 2]))

        let box = Mesh.generateBox(width: 2, height: 2, depth: 2)
        let shape = try TriangleMeshShape(mesh: box)
        XCTAssertEqual(shape.triangleCount, box.indices.count / 3)
        XCTAssertEqual(shape.bounds, AxisAlignedBoundingBox(min: Vector3(-1, -1, -1), max: Vector3(1, 1, 1)))
        let copy = shape
        XCTAssertEqual(copy, shape)
        XCTAssertEqual(try TriangleMeshShape(mesh: box), shape, "equal geometry compares equal across builds")
    }

    // MARK: - Fixtures

    @discardableResult
    private func addNode(
        _ name: String,
        _ shape: CollisionShape,
        at position: Vector3,
        orientation: Quaternion = .identity,
        to scene: Scene
    ) -> Node {
        let node = Node(name: name)
        node.position = position
        node.orientation = orientation
        node.addComponent(ColliderComponent(shape: shape))
        scene.root.addChild(node)
        return node
    }

    private func simulate(_ world: PhysicsWorld, _ scene: Scene, steps: Int, afterStep: () -> Void = {}) {
        for frame in 0..<steps {
            world.step(scene: scene, context: SceneUpdateContext(
                deltaTime: 1.0 / 60.0, simulationTime: Float(frame) / 60, frameIndex: UInt64(frame)
            ))
            afterStep()
        }
    }

    private func rotated(_ orientation: Quaternion, _ vector: Vector3) -> Vector3 {
        let matrix = orientation.matrix
        let result = matrix * Vector4(vector.x, vector.y, vector.z, 0)
        return Vector3(result.x, result.y, result.z)
    }
}
