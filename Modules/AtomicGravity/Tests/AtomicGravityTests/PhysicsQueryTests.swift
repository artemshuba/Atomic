import XCTest
import AtomicBase
@testable import AtomicGravity

/// `PhysicsQuery` ray casts, capsule casts, and overlaps.
///
/// Every expectation is a hand-computed value (distance, fraction, normal, point, identity, order),
/// not "something was hit".
@MainActor
final class PhysicsQueryTests: XCTestCase {

    // MARK: - Ray casts

    func testRayHitsBoxFaceWithExactDistanceNormalAndPoint() throws {
        let scene = Scene()
        let box = addCollider("Box", .box(size: Vector3(2, 2, 2)), at: Vector3(5, 0, 0), to: scene)
        let query = PhysicsQuery(scene: scene)

        let hit = try XCTUnwrap(query.rayCast(from: .zero, direction: Vector3(2, 0, 0), maximumDistance: 10))
        XCTAssertTrue(hit.node === box)
        XCTAssertEqual(hit.distance, 4, accuracy: 1e-5)
        XCTAssertEqual(hit.fraction, 0.4, accuracy: 1e-6)
        assertVector(hit.normal, Vector3(-1, 0, 0))
        assertVector(hit.point, Vector3(4, 0, 0))
        XCTAssertFalse(hit.isStartPenetrating)
        XCTAssertEqual(hit.bodyType, .static)
        XCTAssertNil(hit.triangleIndex)

        XCTAssertNil(query.rayCast(from: .zero, direction: Vector3(1, 0, 0), maximumDistance: 3.9), "too short")
        XCTAssertNil(query.rayCast(from: Vector3(0, 1.1, 0), direction: Vector3(1, 0, 0), maximumDistance: 10), "passes above")
        XCTAssertNil(query.rayCast(from: .zero, direction: Vector3(-1, 0, 0), maximumDistance: 10), "points away")
        XCTAssertNil(query.rayCast(from: .zero, direction: .zero, maximumDistance: 10), "zero direction")
        XCTAssertNil(query.rayCast(from: .zero, direction: Vector3(1, 0, 0), maximumDistance: .infinity))
    }

    func testRayHitsSphereAndCapsuleBodyAndCapWithClosestFeatureNormals() throws {
        let scene = Scene()
        addCollider("Sphere", .sphere(radius: 1), at: Vector3(0, 0, 10), to: scene)
        // Height 3, radius 0.5: axis from y = -1 to 1, turned onto the x axis.
        let capsule = addCollider(
            "Capsule", .capsule(radius: 0.5, height: 3), at: Vector3(0, 0, 5),
            orientation: Quaternion(axis: Vector3(0, 0, 1), angle: .pi / 2), to: scene
        )
        let query = PhysicsQuery(scene: scene)

        let body = try XCTUnwrap(query.rayCast(from: Vector3(0.3, 0, 0), direction: Vector3(0, 0, 1), maximumDistance: 20))
        XCTAssertTrue(body.node === capsule)
        XCTAssertEqual(body.distance, 4.5, accuracy: 1e-5)
        assertVector(body.normal, Vector3(0, 0, -1))

        // Beyond the cylinder (x = 1.2 > 1): the cap sphere at (1, 0, 5) is hit at z = 5 - √(0.25 - 0.04).
        let cap = try XCTUnwrap(query.rayCast(from: Vector3(1.2, 0, 0), direction: Vector3(0, 0, 1), maximumDistance: 20))
        XCTAssertTrue(cap.node === capsule)
        XCTAssertEqual(cap.distance, 5 - Float(0.21).squareRoot(), accuracy: 1e-5)
        assertVector(cap.normal, Vector3(0.4, 0, -Float(0.21).squareRoot() / 0.5))

        // Past the capsule's cap entirely, the ray reaches the sphere's front.
        let sphere = try XCTUnwrap(query.rayCast(from: Vector3(0, 0.6, 0), direction: Vector3(0, 0, 1), maximumDistance: 20))
        XCTAssertEqual(sphere.node.name, "Sphere")
        XCTAssertEqual(sphere.distance, 10 - Float(0.64).squareRoot(), accuracy: 1e-5)
        assertVector(sphere.normal, Vector3(0, 0.6, -0.8))
    }

    func testRayHitsPlaneAndReportsStartInsideSolids() throws {
        let scene = Scene()
        addCollider("Ground", .plane(normal: Vector3(0, 1, 0), offset: 0), at: Vector3(0, -1, 0), to: scene)
        addCollider("Box", .box(size: Vector3(2, 2, 2)), at: Vector3(10, 0, 0), to: scene)
        let query = PhysicsQuery(scene: scene)

        let ground = try XCTUnwrap(query.rayCast(from: Vector3(0, 4, 0), direction: Vector3(0, -1, 0), maximumDistance: 10))
        XCTAssertEqual(ground.node.name, "Ground")
        XCTAssertEqual(ground.distance, 5, accuracy: 1e-5)
        assertVector(ground.normal, Vector3(0, 1, 0))
        XCTAssertNil(query.rayCast(from: Vector3(0, 4, 0), direction: Vector3(1, 0.1, 0), maximumDistance: 5))

        let below = try XCTUnwrap(query.rayCast(from: Vector3(0, -2, 0), direction: Vector3(0, 1, 0), maximumDistance: 10))
        XCTAssertTrue(below.isStartPenetrating)
        XCTAssertEqual(below.fraction, 0)
        assertVector(below.normal, Vector3(0, -1, 0))
        XCTAssertEqual(below.penetrationDepth, 0)

        let inside = try XCTUnwrap(query.rayCast(from: Vector3(10, 0.5, 0), direction: Vector3(1, 0, 0), maximumDistance: 10))
        XCTAssertEqual(inside.node.name, "Box")
        XCTAssertTrue(inside.isStartPenetrating)
        XCTAssertEqual(inside.distance, 0)
        assertVector(inside.normal, Vector3(-1, 0, 0))
    }

    func testRayHitsTriangleMeshFromEitherSideWithTriangleIndex() throws {
        let scene = Scene()
        let floor = addCollider("Floor", .triangleMesh(try floorMesh(halfSize: 4)), at: Vector3(0, 1, 0), to: scene)
        let query = PhysicsQuery(scene: scene)

        // Point (x 0.3, z 0.2) has z < x: the second triangle.
        let above = try XCTUnwrap(query.rayCast(from: Vector3(0.3, 6, 0.2), direction: Vector3(0, -1, 0), maximumDistance: 10))
        XCTAssertTrue(above.node === floor)
        XCTAssertEqual(above.distance, 5, accuracy: 1e-5)
        assertVector(above.normal, Vector3(0, 1, 0))
        assertVector(above.point, Vector3(0.3, 1, 0.2))
        XCTAssertEqual(above.triangleIndex, 1)
        XCTAssertFalse(above.isStartPenetrating)

        let under = try XCTUnwrap(query.rayCast(from: Vector3(-0.5, -2, 0.7), direction: Vector3(0, 1, 0), maximumDistance: 10))
        XCTAssertEqual(under.distance, 3, accuracy: 1e-5)
        assertVector(under.normal, Vector3(0, -1, 0), "a mesh has no inside: the face turns toward the ray")
        XCTAssertEqual(under.triangleIndex, 0)

        XCTAssertNil(query.rayCast(from: Vector3(4.5, 6, 0), direction: Vector3(0, -1, 0), maximumDistance: 10), "off the edge")

        // Exactly on the shared diagonal both triangles are hit at the same distance: the lower index wins.
        let diagonal = try XCTUnwrap(query.rayCast(from: Vector3(0.5, 6, 0.5), direction: Vector3(0, -1, 0), maximumDistance: 10))
        XCTAssertEqual(diagonal.triangleIndex, 0)
    }

    func testRotatedMeshAndNestedNodesUseWorldPoses() throws {
        let scene = Scene()
        let slope = addCollider(
            "Slope", .triangleMesh(try floorMesh(halfSize: 10)), at: .zero,
            orientation: Quaternion(axis: Vector3(0, 0, 1), angle: .pi / 6), to: scene
        )
        let parent = Node(name: "Parent")
        parent.position = Vector3(0, 0, 10)
        parent.orientation = Quaternion(axis: Vector3(0, 1, 0), angle: .pi / 2)
        scene.root.addChild(parent)
        let child = Node(name: "Child")
        child.position = Vector3(5, 0, 0)
        child.addComponent(ColliderComponent(shape: .box(size: Vector3(2, 2, 2))))
        parent.addChild(child)
        let query = PhysicsQuery(scene: scene)

        let slopeHit = try XCTUnwrap(query.rayCast(from: Vector3(0, 5, 0), direction: Vector3(0, -1, 0), maximumDistance: 10))
        XCTAssertTrue(slopeHit.node === slope)
        XCTAssertEqual(slopeHit.distance, 5, accuracy: 1e-5)
        assertVector(slopeHit.normal, Vector3(-0.5, Float(0.75).squareRoot(), 0))

        // The child sits at parent + R_y(90°)·(5, 0, 0) = (0, 0, 5): its near face is z = 4.
        let childHit = try XCTUnwrap(query.rayCast(
            from: Vector3(0, 0, -1), direction: Vector3(0, 0, 1), maximumDistance: 20,
            filter: PhysicsQueryFilter(excluding: [slope])
        ))
        XCTAssertTrue(childHit.node === child)
        XCTAssertEqual(childHit.distance, 5, accuracy: 1e-4)
        assertVector(childHit.normal, Vector3(0, 0, -1))
    }

    func testCompoundRayHitReportsChildIndex() throws {
        let scene = Scene()
        addCollider("Compound", .compound(children: [
            CompoundChild(shape: .box(size: Vector3(1, 1, 1)), center: Vector3(-2, 0, 0)),
            CompoundChild(shape: .sphere(radius: 0.5), center: Vector3(2, 0, 0))
        ]), at: .zero, to: scene)
        let query = PhysicsQuery(scene: scene)

        let hit = try XCTUnwrap(query.rayCast(from: Vector3(2, 5, 0), direction: Vector3(0, -1, 0), maximumDistance: 10))
        XCTAssertEqual(hit.childIndex, 1)
        XCTAssertEqual(hit.distance, 4.5, accuracy: 1e-5)
        assertVector(hit.point, Vector3(2, 0.5, 0))
        XCTAssertNil(query.rayCast(from: Vector3(0, 5, 0), direction: Vector3(0, -1, 0), maximumDistance: 10), "gap between children")
    }

    // MARK: - Capsule casts

    func testCapsuleCastStopsAtBoxFaceAndRoundsOverTheEdge() throws {
        let scene = Scene()
        let box = addCollider("Box", .box(size: Vector3(2, 2, 2)), at: Vector3(5, 0, 0), to: scene)
        let query = PhysicsQuery(scene: scene)

        let capsule = PhysicsQueryCapsule(center: .zero, radius: 0.5, height: 2)
        let face = try XCTUnwrap(query.capsuleCast(capsule, translation: Vector3(10, 0, 0)))
        XCTAssertTrue(face.node === box)
        XCTAssertEqual(face.distance, 3.5, accuracy: 2e-4)
        XCTAssertLessThanOrEqual(face.distance, 3.5 + 1e-5, "time of impact never passes the surface")
        assertVector(face.normal, Vector3(-1, 0, 0))
        XCTAssertEqual(face.point.x, 4, accuracy: 1e-4)
        XCTAssertFalse(face.isStartPenetrating)

        // A sphere 0.3 above the top edge (4, 1, z) first touches it at dx = √(0.25 − 0.09) = 0.4.
        let edge = try XCTUnwrap(query.capsuleCast(.sphere(center: Vector3(0, 1.3, 0), radius: 0.5), translation: Vector3(10, 0, 0)))
        XCTAssertEqual(edge.distance, 3.6, accuracy: 2e-4)
        assertVector(edge.normal, Vector3(-0.8, 0.6, 0), accuracy: 1e-3)
        assertVector(edge.point, Vector3(4, 1, 0), accuracy: 1e-3)

        XCTAssertNil(query.capsuleCast(capsule, translation: Vector3(3.4, 0, 0)), "stops short")
        XCTAssertNil(query.capsuleCast(.sphere(center: Vector3(0, 1.6, 0), radius: 0.5), translation: Vector3(10, 0, 0)), "clears the top")
        XCTAssertNil(query.capsuleCast(capsule, translation: Vector3(-10, 0, 0)), "moves away")
    }

    func testCapsuleCastAgainstRoundedTargetsAndPlane() throws {
        let scene = Scene()
        addCollider("Sphere", .sphere(radius: 1), at: Vector3(5, 0.9, 0), to: scene)
        addCollider("Pole", .capsule(radius: 0.25, height: 4), at: Vector3(0, 0, 6), to: scene)
        addCollider("Ground", .plane(normal: Vector3(0, 1, 0), offset: 0), at: Vector3(0, -3, 0), to: scene)
        let query = PhysicsQuery(scene: scene)

        // Sphere r 0.5 vs sphere r 1 offset 0.9: contact at center distance 1.5 → dx = 1.2.
        let sphere = try XCTUnwrap(query.capsuleCast(.sphere(center: .zero, radius: 0.5), translation: Vector3(10, 0, 0)))
        XCTAssertEqual(sphere.node.name, "Sphere")
        XCTAssertEqual(sphere.fraction, 0.38, accuracy: 2e-5)
        assertVector(sphere.normal, Vector3(-0.8, -0.6, 0), accuracy: 1e-3)
        assertVector(sphere.point, Vector3(4.2, 0.3, 0), accuracy: 1e-3)

        // Two parallel vertical capsules: axes 6 apart along z, radii 0.5 + 0.25.
        let pole = try XCTUnwrap(query.capsuleCast(PhysicsQueryCapsule(center: .zero, radius: 0.5, height: 2), translation: Vector3(0, 0, 10)))
        XCTAssertEqual(pole.node.name, "Pole")
        XCTAssertEqual(pole.distance, 5.25, accuracy: 2e-4)
        assertVector(pole.normal, Vector3(0, 0, -1), accuracy: 1e-4)

        // Capsule bottom at y = -1 above the ground at -3: lands after 2.
        let ground = try XCTUnwrap(query.capsuleCast(PhysicsQueryCapsule(center: .zero, radius: 0.5, height: 2), translation: Vector3(0, -5, 0)))
        XCTAssertEqual(ground.node.name, "Ground")
        XCTAssertEqual(ground.fraction, 0.4, accuracy: 1e-6)
        assertVector(ground.normal, Vector3(0, 1, 0))
        assertVector(ground.point, Vector3(0, -3, 0))
    }

    func testCapsuleCastLandsOnFlatAndSlopedTriangleMeshes() throws {
        let scene = Scene()
        let floor = addCollider("Floor", .triangleMesh(try floorMesh(halfSize: 4)), at: .zero, to: scene)
        let query = PhysicsQuery(scene: scene)
        let capsule = PhysicsQueryCapsule(center: Vector3(0.3, 3, 0.2), radius: 0.5, height: 2)

        let landing = try XCTUnwrap(query.capsuleCast(capsule, translation: Vector3(0, -5, 0)))
        XCTAssertTrue(landing.node === floor)
        XCTAssertEqual(landing.fraction, 0.4, accuracy: 3e-5)
        XCTAssertLessThanOrEqual(landing.distance, 2 + 1e-5)
        assertVector(landing.normal, Vector3(0, 1, 0), accuracy: 1e-4)
        assertVector(landing.point, Vector3(0.3, 0, 0.2), accuracy: 1e-3)
        XCTAssertEqual(landing.triangleIndex, 1)

        let slopeScene = Scene()
        addCollider(
            "Slope", .triangleMesh(try floorMesh(halfSize: 10)), at: .zero,
            orientation: Quaternion(axis: Vector3(0, 0, 1), angle: .pi / 6), to: slopeScene
        )
        // A sphere r 0.5 above the origin meets the 30° slope when cos30 · y = 0.5.
        let slope = try XCTUnwrap(PhysicsQuery(scene: slopeScene).capsuleCast(
            .sphere(center: Vector3(0, 5, 0), radius: 0.5), translation: Vector3(0, -10, 0)
        ))
        XCTAssertEqual(slope.distance, 5 - 0.5 / Float(0.75).squareRoot(), accuracy: 2e-4)
        assertVector(slope.normal, Vector3(-0.5, Float(0.75).squareRoot(), 0), accuracy: 1e-4)
    }

    func testCapsuleCastStartPenetrationReportsSeparation() throws {
        let scene = Scene()
        addCollider("Box", .box(size: Vector3(2, 2, 2)), at: Vector3(5, 0, 0), to: scene)
        let query = PhysicsQuery(scene: scene)

        // Shallow: the capsule surface reaches 0.2 past the face at x = 4.
        let shallow = try XCTUnwrap(query.capsuleCast(PhysicsQueryCapsule(center: Vector3(3.7, 0, 0), radius: 0.5, height: 2), translation: Vector3(1, 0, 0)))
        XCTAssertTrue(shallow.isStartPenetrating)
        XCTAssertEqual(shallow.fraction, 0)
        XCTAssertEqual(shallow.penetrationDepth, 0.2, accuracy: 1e-5)
        assertVector(shallow.normal, Vector3(-1, 0, 0))

        // Deep: the core is inside the box; the cheapest exit is back through the -x face (1.0).
        let deep = try XCTUnwrap(query.capsuleCast(PhysicsQueryCapsule(center: Vector3(4.5, 0, 0), radius: 0.5, height: 2), translation: .zero))
        XCTAssertTrue(deep.isStartPenetrating)
        XCTAssertEqual(deep.penetrationDepth, 1, accuracy: 1e-5)
        assertVector(deep.normal, Vector3(-1, 0, 0))
    }

    func testTouchingAtStartHitsOnlyWhenMovingIntoTheSurface() throws {
        let scene = Scene()
        addCollider("Ground", .plane(normal: Vector3(0, 1, 0), offset: 0), at: .zero, to: scene)
        addCollider("Floor", .triangleMesh(try floorMesh(halfSize: 4)), at: Vector3(20, 0, 0), to: scene)
        let query = PhysicsQuery(scene: scene)

        for center in [Vector3(0, 1, 0), Vector3(20, 1, 0)] {
            let resting = PhysicsQueryCapsule(center: center, radius: 0.5, height: 2)
            XCTAssertNil(query.capsuleCast(resting, translation: Vector3(0, 0, 1)), "sliding along is free")
            XCTAssertNil(query.capsuleCast(resting, translation: Vector3(0, 1, 0)), "leaving is free")
            let pressing = try XCTUnwrap(query.capsuleCast(resting, translation: Vector3(0, -1, 0)))
            XCTAssertEqual(pressing.fraction, 0)
            XCTAssertFalse(pressing.isStartPenetrating)
            assertVector(pressing.normal, Vector3(0, 1, 0), accuracy: 1e-4)
            XCTAssertTrue(query.overlaps(resting).isEmpty, "touching is not overlap")
        }
    }

    // MARK: - Overlaps

    func testOverlapReportsDepthNormalAndDeepestMeshTriangle() throws {
        let scene = Scene()
        addCollider("Box", .box(size: Vector3(2, 2, 2)), at: Vector3(10, 0, 0), to: scene)
        // Floor at y = 0 and a wall at x = -3 facing +x, in one mesh.
        let room = try TriangleMeshShape(
            positions: [
                Vector3(-4, 0, -4), Vector3(4, 0, -4), Vector3(4, 0, 4), Vector3(-4, 0, 4),
                Vector3(-3, -4, -4), Vector3(-3, 4, -4), Vector3(-3, 4, 4), Vector3(-3, -4, 4)
            ],
            indices: [0, 3, 2, 0, 2, 1, 4, 5, 6, 4, 6, 7]
        )
        let mesh = addCollider("Room", .triangleMesh(room), at: .zero, to: scene)
        let query = PhysicsQuery(scene: scene)

        let intoBox = query.overlaps(PhysicsQueryCapsule(center: Vector3(8.6, 0, 0), radius: 0.5, height: 2))
        XCTAssertEqual(intoBox.count, 1)
        XCTAssertEqual(intoBox.first?.node.name, "Box")
        XCTAssertEqual(intoBox.first?.penetrationDepth ?? 0, 0.1, accuracy: 1e-5)
        assertVector(intoBox.first?.normal ?? .zero, Vector3(1, 0, 0) * -1)

        // 0.1 into the floor, 0.2 into the wall: the wall triangle is the deepest.
        let corner = query.overlaps(PhysicsQueryCapsule(center: Vector3(-2.7, 0.9, 0), radius: 0.5, height: 2))
        XCTAssertEqual(corner.count, 1)
        let deepest = try XCTUnwrap(corner.first)
        XCTAssertTrue(deepest.node === mesh)
        XCTAssertEqual(deepest.penetrationDepth, 0.2, accuracy: 1e-5)
        assertVector(deepest.normal, Vector3(1, 0, 0))
        XCTAssertTrue(deepest.triangleIndex == 2 || deepest.triangleIndex == 3)

        XCTAssertTrue(query.overlaps(PhysicsQueryCapsule(center: Vector3(0, 3, 0), radius: 0.5, height: 2)).isEmpty)
        XCTAssertTrue(query.overlaps(PhysicsQueryCapsule(center: .zero, radius: -1, height: 2)).isEmpty, "invalid capsule")
    }

    // MARK: - Ordering, determinism, filtering

    func testAllVariantsSortByDistanceThenSceneOrder() throws {
        let scene = Scene()
        let far = addCollider("Far", .box(size: Vector3(1, 1, 1)), at: Vector3(9, 0, 0), to: scene)
        let near = addCollider("Near", .box(size: Vector3(1, 1, 1)), at: Vector3(3, 0, 0), to: scene)
        let first = addCollider("TwinA", .box(size: Vector3(1, 1, 1)), at: Vector3(6, 0, 0), to: scene)
        let second = addCollider("TwinB", .box(size: Vector3(1, 1, 1)), at: Vector3(6, 0, 0), to: scene)
        let query = PhysicsQuery(scene: scene)

        let rays = query.rayCastAll(from: .zero, direction: Vector3(1, 0, 0), maximumDistance: 20)
        XCTAssertEqual(rays.map(\.node.name), ["Near", "TwinA", "TwinB", "Far"])
        for (hit, expected) in zip(rays, [Float(2.5), 5.5, 5.5, 8.5]) {
            XCTAssertEqual(hit.distance, expected, accuracy: 1e-5)
        }
        XCTAssertTrue(rays[0].node === near && rays[3].node === far)

        let casts = query.capsuleCastAll(.sphere(center: .zero, radius: 0.25), translation: Vector3(20, 0, 0))
        XCTAssertEqual(casts.map(\.node.name), ["Near", "TwinA", "TwinB", "Far"])

        // Equal distance: the earlier collider in scene order wins the closest-hit query.
        let ahead = try XCTUnwrap(query.rayCast(from: Vector3(6, 0, -5), direction: Vector3(0, 0, 1), maximumDistance: 10))
        XCTAssertTrue(ahead.node === first)
        second.removeFromParent()
        scene.root.insertChild(second, at: 0)
        let reordered = try XCTUnwrap(PhysicsQuery(scene: scene).rayCast(from: Vector3(6, 0, -5), direction: Vector3(0, 0, 1), maximumDistance: 10))
        XCTAssertTrue(reordered.node === second)

        let overlaps = query.overlaps(PhysicsQueryCapsule(pointA: Vector3(2.8, 0, 0), pointB: Vector3(9.2, 0, 0), radius: 0.1))
        XCTAssertEqual(overlaps.map(\.node.name), ["Far", "Near", "TwinA", "TwinB"], "overlaps follow scene order")
    }

    func testRepeatedSnapshotsGiveBitIdenticalResults() throws {
        func run() throws -> [Float] {
            let scene = Scene()
            addCollider("Floor", .triangleMesh(try floorMesh(halfSize: 6)), at: Vector3(0, 0.1, 0),
                        orientation: Quaternion(axis: Vector3(1, 0, 1).normalized(), angle: 0.2), to: scene)
            addCollider("Box", .box(size: Vector3(1, 2, 1)), at: Vector3(2, 1, 1),
                        orientation: Quaternion(axis: Vector3(0, 1, 0), angle: 0.7), to: scene)
            addCollider("Pill", .capsule(radius: 0.3, height: 1.5), at: Vector3(-1, 1, 2), to: scene)
            let query = PhysicsQuery(scene: scene)
            var values: [Float] = []
            for index in 0..<16 {
                let angle = Float(index) * 0.4
                let direction = Vector3(cos(angle), -0.5, sin(angle))
                let capsule = PhysicsQueryCapsule(center: Vector3(0, 2, 0), radius: 0.4, height: 1.6)
                if let hit = query.capsuleCast(capsule, translation: direction * 6) {
                    values += [hit.fraction, hit.normal.x, hit.normal.y, hit.normal.z, hit.point.x, Float(hit.triangleIndex ?? -1)]
                }
                if let hit = query.rayCast(from: Vector3(0, 2, 0), direction: direction, maximumDistance: 10) {
                    values += [hit.distance, hit.normal.x, hit.normal.y, hit.normal.z]
                }
            }
            return values
        }
        let first = try run()
        XCTAssertGreaterThan(first.count, 40, "the sweep pattern hits")
        XCTAssertEqual(first.map(\.bitPattern), try run().map(\.bitPattern))
    }

    func testFilterSelectsStaticKinematicDynamicTriggersAndExclusions() throws {
        let scene = Scene()
        addCollider("Ground", .plane(normal: Vector3(0, 1, 0), offset: 0), at: .zero, to: scene)
        let crate = addCollider("Crate", .box(size: Vector3(1, 1, 1)), at: Vector3(0, 2, 0), to: scene)
        crate.addComponent(RigidBodyComponent(bodyType: .dynamic))
        let lift = addCollider("Lift", .box(size: Vector3(1, 0.2, 1)), at: Vector3(0, 4, 0), to: scene)
        lift.addComponent(RigidBodyComponent(bodyType: .kinematic))
        addCollider("Sensor", .box(size: Vector3(1, 1, 1)), at: Vector3(0, 6, 0), trigger: true, to: scene)
        let query = PhysicsQuery(scene: scene)
        let origin = Vector3(0, 10, 0)
        let down = Vector3(0, -1, 0)

        let nearest = try XCTUnwrap(query.rayCast(from: origin, direction: down, maximumDistance: 20))
        XCTAssertEqual(nearest.node.name, "Lift", "triggers are skipped by default")
        XCTAssertEqual(nearest.bodyType, .kinematic)

        let sensor = try XCTUnwrap(query.rayCast(from: origin, direction: down, maximumDistance: 20, filter: PhysicsQueryFilter(includesTriggers: true)))
        XCTAssertEqual(sensor.node.name, "Sensor")
        XCTAssertTrue(sensor.isTrigger)
        XCTAssertEqual(sensor.distance, 3.5, accuracy: 1e-5)

        let dynamic = try XCTUnwrap(query.rayCast(from: origin, direction: down, maximumDistance: 20, filter: PhysicsQueryFilter(bodyTypes: .dynamic)))
        XCTAssertTrue(dynamic.node === crate)
        XCTAssertEqual(dynamic.bodyType, .dynamic)
        XCTAssertEqual(dynamic.distance, 7.5, accuracy: 1e-5)

        let staticOnly = try XCTUnwrap(query.rayCast(from: origin, direction: down, maximumDistance: 20, filter: PhysicsQueryFilter(bodyTypes: .static)))
        XCTAssertEqual(staticOnly.node.name, "Ground")
        XCTAssertEqual(staticOnly.bodyType, .static)

        let skipping = try XCTUnwrap(query.rayCast(from: origin, direction: down, maximumDistance: 20, filter: PhysicsQueryFilter(excluding: [lift])))
        XCTAssertTrue(skipping.node === crate)

        XCTAssertEqual(query.rayCastAll(from: origin, direction: down, maximumDistance: 20).map(\.node.name), ["Lift", "Crate", "Ground"])
        XCTAssertEqual(query.colliderCount, 4)
    }

    func testSnapshotFollowsDynamicBodiesAfterAStep() throws {
        let scene = Scene()
        addCollider("Ground", .plane(normal: Vector3(0, 1, 0), offset: 0), at: .zero, to: scene)
        let ball = addCollider("Ball", .sphere(radius: 0.5), at: Vector3(0, 5, 0), to: scene)
        ball.addComponent(RigidBodyComponent(bodyType: .dynamic, linearDamping: 0))
        let before = try XCTUnwrap(PhysicsQuery(scene: scene).rayCast(from: Vector3(0, 10, 0), direction: Vector3(0, -1, 0), maximumDistance: 20))
        XCTAssertEqual(before.distance, 4.5, accuracy: 1e-5)

        let world = PhysicsWorld()
        for frame in 0..<30 {
            world.step(scene: scene, context: SceneUpdateContext(deltaTime: 1.0 / 60.0, simulationTime: Float(frame) / 60, frameIndex: UInt64(frame)))
        }
        let after = try XCTUnwrap(PhysicsQuery(scene: scene).rayCast(from: Vector3(0, 10, 0), direction: Vector3(0, -1, 0), maximumDistance: 20))
        XCTAssertTrue(after.node === ball)
        XCTAssertEqual(after.distance, 10 - (ball.position.y + 0.5), accuracy: 1e-4, "the new snapshot reads the stepped pose")
        XCTAssertGreaterThan(after.distance, before.distance + 1, "the ball fell")
    }

    // MARK: - Fixtures

    @discardableResult
    private func addCollider(
        _ name: String,
        _ shape: CollisionShape,
        at position: Vector3,
        orientation: Quaternion = .identity,
        trigger: Bool = false,
        to scene: Scene
    ) -> Node {
        let node = Node(name: name)
        node.position = position
        node.orientation = orientation
        node.addComponent(ColliderComponent(shape: shape, isTrigger: trigger))
        scene.root.addChild(node)
        return node
    }

    private func assertVector(
        _ actual: Vector3,
        _ expected: Vector3,
        accuracy: Float = 1e-5,
        _ message: String = "",
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        XCTAssertEqual(actual.x, expected.x, accuracy: accuracy, "x \(message)", file: file, line: line)
        XCTAssertEqual(actual.y, expected.y, accuracy: accuracy, "y \(message)", file: file, line: line)
        XCTAssertEqual(actual.z, expected.z, accuracy: accuracy, "z \(message)", file: file, line: line)
    }
}

/// A square floor at y = 0: triangle 0 covers z ≥ x, triangle 1 covers z ≤ x.
func floorMesh(halfSize: Float) throws -> TriangleMeshShape {
    try TriangleMeshShape(
        positions: [
            Vector3(-halfSize, 0, -halfSize), Vector3(halfSize, 0, -halfSize),
            Vector3(halfSize, 0, halfSize), Vector3(-halfSize, 0, halfSize)
        ],
        indices: [0, 3, 2, 0, 2, 1]
    )
}
