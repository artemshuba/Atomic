import XCTest
import AtomicBase
@testable import AtomicGravity

/// Unified static narrowphase.
///
/// Static box and convex-hull colliders now route through the same general SAT path as dynamic
/// pairs (treated as infinite-mass bodies), so they collide from ANY direction rather than only
/// offering a hardcoded top face. Static spheres route through the AABB fallback instead of being
/// skipped. These tests assert direction / value / identity, not just "something moved".
final class StaticNarrowphaseTests: XCTestCase {

    // MARK: - Side hits (the behavior this slice adds)

    /// A box thrown horizontally at the SIDE of a static box wall must be stopped and pushed back —
    /// its +x velocity flips sign and it never crosses to the far side of the wall. This is the case
    /// the old top-face-only static path could not handle (the body passed straight through).
    @MainActor
    func testBoxThrownAtStaticWallSideBouncesBack() {
        let scene = Scene()

        // Static wall centered at x = 1 (right face at 0.5 ... no: half 0.5, so spans [0.5, 1.5]).
        let wall = Node(name: "Wall")
        wall.position = Vector3(1.2, 0, 0)
        wall.addComponent(ColliderComponent(
            shape: .box(size: Vector3(1, 1, 1)),
            material: PhysicsMaterial(friction: 0, restitution: 1)
        ))
        scene.root.addChild(wall)

        // Dynamic box approaching the wall's -x face from the left.
        let box = Node(name: "Box")
        box.position = Vector3(0, 0, 0)
        let body = RigidBodyComponent(linearVelocity: Vector3(4, 0, 0), linearDamping: 0)
        box.addComponent(body)
        box.addComponent(ColliderComponent(
            shape: .box(size: Vector3(1, 1, 1)),
            material: PhysicsMaterial(friction: 0, restitution: 1)
        ))
        scene.root.addChild(box)

        let world = PhysicsWorld(gravity: .zero)
        step(world, scene: scene, frames: 60)

        XCTAssertLessThan(body.linearVelocity.x, 0, "velocity x-component flips sign off the wall side")
        // Near side of the wall: the box must stay left of where its right face would touch the wall's
        // left face (wall left face at 1.2 - 0.5 = 0.7; box half is 0.5, so its center stays below 0.2).
        XCTAssertLessThan(box.position.x, 0.25, "box stays on the near side of the wall")
    }

    /// Sign-convention check: a body approaching a wall from -X must be pushed back toward -X. The
    /// published contact normal points toward the dynamic body (push-A-out), so for a wall on the
    /// body's +x side the normal must point in -x.
    @MainActor
    func testStaticWallContactNormalPushesBodyAwayFromWall() {
        let scene = Scene()

        let wall = Node(name: "Wall")
        wall.position = Vector3(0.9, 0, 0)
        wall.addComponent(ColliderComponent(shape: .box(size: Vector3(1, 1, 1)), material: PhysicsMaterial(restitution: 0)))
        scene.root.addChild(wall)

        let box = Node(name: "Box")
        box.position = Vector3(0, 0, 0)
        let body = RigidBodyComponent(linearVelocity: Vector3(2, 0, 0), linearDamping: 0)
        box.addComponent(body)
        box.addComponent(ColliderComponent(shape: .box(size: Vector3(1, 1, 1)), material: PhysicsMaterial(restitution: 0)))
        scene.root.addChild(box)

        let world = PhysicsWorld(gravity: .zero)
        world.step(scene: scene, context: SceneUpdateContext(deltaTime: 1.0 / 60.0, simulationTime: 0, frameIndex: 0))

        let normal = try? XCTUnwrap(world.contactEvents.first?.normal)
        XCTAssertEqual(normal?.x ?? 0, -1, accuracy: 0.001, "normal pushes the body back toward -X")
        XCTAssertEqual(normal?.y ?? 1, 0, accuracy: 0.001)
        XCTAssertEqual(normal?.z ?? 1, 0, accuracy: 0.001)

        // The soft solver pushes the overlapping box back out toward −X over frames.
        for frame in 1..<60 {
            world.step(scene: scene, context: SceneUpdateContext(
                deltaTime: 1.0 / 60.0, simulationTime: Float(frame) / 60.0, frameIndex: UInt64(frame)))
        }
        XCTAssertLessThan(box.position.x, 0, "body is pushed out toward -X")
    }

    /// A dynamic box hitting the SIDE of a static box rotated 45° about Y must resolve along the
    /// rotated face normal, not an axis-aligned one. Assert the contact normal direction.
    @MainActor
    func testRotatedStaticBoxSideHitResolvesAlongRotatedFaceNormal() {
        let scene = Scene()

        let wall = Node(name: "RotatedWall")
        wall.position = Vector3(0, 0, 0)
        wall.rotation = Vector3(0, .pi / 4, 0)
        wall.addComponent(ColliderComponent(shape: .box(size: Vector3(1, 1, 1)), material: PhysicsMaterial(restitution: 0)))
        scene.root.addChild(wall)

        // Face normal of the rotated wall's +x local face, in world space.
        let faceNormal = wall.worldDirection(local: Vector3(1, 0, 0))

        // Place the dynamic box just outside that face and push it into the face.
        let box = Node(name: "Box")
        box.position = faceNormal * 0.85
        let body = RigidBodyComponent(linearVelocity: faceNormal * -2, linearDamping: 0)
        box.addComponent(body)
        box.addComponent(ColliderComponent(shape: .box(size: Vector3(1, 1, 1)), material: PhysicsMaterial(restitution: 0)))
        scene.root.addChild(box)

        let world = PhysicsWorld(gravity: .zero)
        world.step(scene: scene, context: SceneUpdateContext(deltaTime: 0, simulationTime: 0, frameIndex: 0))

        let normal = try? XCTUnwrap(world.contactEvents.first?.normal)
        // Push-A-out normal points back along the rotated face normal (toward the dynamic box).
        let alignment = Vector3.dot(normal ?? .zero, faceNormal)
        XCTAssertEqual(alignment, 1, accuracy: 0.01, "resolves along the rotated face normal, not an axis")
        XCTAssertGreaterThan(Vector3.dot(box.position, faceNormal), 0.85 - 0.05, "box stays outside the rotated face")
    }

    // MARK: - Convex hull statics (previously skipped)

    /// A dynamic body falling onto a static convex-hull collider must NOT fall through it (the old
    /// path skipped static hulls entirely).
    @MainActor
    func testDynamicBodyRestsOnStaticConvexHull() {
        let scene = Scene()

        let platform = Node(name: "ConvexPlatform")
        platform.position = Vector3(0, 0, 0)
        platform.addComponent(ColliderComponent(
            shape: .convexHull(ConvexColliderTests.unitCubeHull()),
            material: PhysicsMaterial(friction: 0.8, restitution: 0)
        ))
        scene.root.addChild(platform)

        let box = Node(name: "Box")
        box.position = Vector3(0, 1.4, 0)
        let body = RigidBodyComponent(linearDamping: 0.02, angularDamping: 0.02)
        box.addComponent(body)
        box.addComponent(ColliderComponent(
            shape: .box(size: Vector3(1, 1, 1)),
            material: PhysicsMaterial(friction: 0.8, restitution: 0)
        ))
        scene.root.addChild(box)

        let world = PhysicsWorld(settings: PhysicsWorldSettings(sleepDelayFrames: 6))
        step(world, scene: scene, frames: 240)

        // Static hull spans [-0.5, 0.5] in y (top at 0.5); a unit box resting on it settles at y ≈ 1.
        XCTAssertGreaterThan(box.position.y, 0.9, "box rests on the static hull, not falling through")
        XCTAssertEqual(box.position.y, 1, accuracy: 0.06)
    }

    /// A dynamic box thrown at the SIDE of a static convex-hull wall is stopped by it.
    @MainActor
    func testDynamicBodyBlockedBySideOfStaticConvexHull() {
        let scene = Scene()

        let wall = Node(name: "ConvexWall")
        wall.position = Vector3(1.2, 0, 0)
        wall.addComponent(ColliderComponent(
            shape: .convexHull(ConvexColliderTests.unitCubeHull()),
            material: PhysicsMaterial(friction: 0, restitution: 0)
        ))
        scene.root.addChild(wall)

        let box = Node(name: "Box")
        box.position = Vector3(0, 0, 0)
        let body = RigidBodyComponent(linearVelocity: Vector3(4, 0, 0), linearDamping: 0)
        box.addComponent(body)
        box.addComponent(ColliderComponent(shape: .box(size: Vector3(1, 1, 1)), material: PhysicsMaterial(friction: 0, restitution: 0)))
        scene.root.addChild(box)

        let world = PhysicsWorld(gravity: .zero)
        step(world, scene: scene, frames: 60)

        XCTAssertLessThan(box.position.x, 0.25, "box is blocked by the side of the static convex hull")
    }

    // MARK: - Static sphere (previously skipped; AABB approximation)

    /// A static sphere is no longer penetrable: a dynamic box driven into it is pushed out. Static
    /// spheres use the AABB fallback in `dynamicPairContact` (the same pre-existing approximation
    /// dynamic sphere pairs use), so this is an AABB-level assertion by design.
    @MainActor
    func testStaticSphereNoLongerPenetrable() {
        let scene = Scene()

        let sphere = Node(name: "StaticSphere")
        sphere.position = Vector3(1.2, 0, 0)
        sphere.addComponent(ColliderComponent(shape: .sphere(radius: 0.5), material: PhysicsMaterial(restitution: 0)))
        scene.root.addChild(sphere)

        let box = Node(name: "Box")
        box.position = Vector3(0, 0, 0)
        let body = RigidBodyComponent(linearVelocity: Vector3(4, 0, 0), linearDamping: 0)
        box.addComponent(body)
        box.addComponent(ColliderComponent(shape: .box(size: Vector3(1, 1, 1)), material: PhysicsMaterial(restitution: 0)))
        scene.root.addChild(box)

        let world = PhysicsWorld(gravity: .zero)
        step(world, scene: scene, frames: 60)

        // AABB fallback treats the sphere as a [0.7, 1.7] box in x; the dynamic box (half 0.5) must not
        // interpenetrate it — its center stays left of 0.7 - 0.5 = 0.2.
        XCTAssertLessThan(box.position.x, 0.25, "box does not tunnel through the static sphere")
    }

    // MARK: - Resting / sleeping parity (must not regress)

    /// A box resting on top of a static box platform must still settle and sleep — the unified path
    /// marks a stable rest only for support-like contacts, and this one qualifies.
    @MainActor
    func testBoxRestingOnStaticBoxSettlesAndSleeps() {
        let scene = Scene()

        let platform = Node(name: "Platform")
        platform.position = Vector3(0, 0, 0)
        platform.addComponent(ColliderComponent(
            shape: .box(size: Vector3(4, 1, 4)),
            material: PhysicsMaterial(friction: 0.8, restitution: 0)
        ))
        scene.root.addChild(platform)

        let box = Node(name: "Box")
        box.position = Vector3(0, 1.2, 0)
        let body = RigidBodyComponent(linearDamping: 0.03, angularDamping: 0.03)
        box.addComponent(body)
        box.addComponent(ColliderComponent(
            shape: .box(size: Vector3(1, 1, 1)),
            material: PhysicsMaterial(friction: 0.8, restitution: 0)
        ))
        scene.root.addChild(box)

        let world = PhysicsWorld(settings: PhysicsWorldSettings(sleepDelayFrames: 6))
        step(world, scene: scene, frames: 120)

        XCTAssertTrue(body.isSleeping, "box resting on a static box platform must fall asleep")
        XCTAssertEqual(box.position.y, 1, accuracy: 0.03, "box rests on the platform top (y = 1)")
    }

    /// A box scraping the SIDE of a wall (support normal ≈ horizontal) must NOT be parked as a stable
    /// rest: gravity keeps it moving down along the wall, so it stays awake.
    @MainActor
    func testBoxScrapingStaticWallSideDoesNotSleep() {
        let scene = Scene()

        // Ground plane so the box does not free-fall forever.
        let floor = Node(name: "Floor")
        floor.addComponent(ColliderComponent(shape: .plane(), material: PhysicsMaterial(friction: 0, restitution: 0)))
        scene.root.addChild(floor)

        // Tall static wall on the box's +x side; contact normal is horizontal (no support).
        let wall = Node(name: "Wall")
        wall.position = Vector3(1.4, 3, 0)
        wall.addComponent(ColliderComponent(shape: .box(size: Vector3(1, 8, 1)), material: PhysicsMaterial(friction: 0, restitution: 0)))
        scene.root.addChild(wall)

        let box = Node(name: "Box")
        box.position = Vector3(0.5, 5, 0)
        let body = RigidBodyComponent(linearVelocity: Vector3(1, 0, 0), linearDamping: 0, angularDamping: 0)
        box.addComponent(body)
        box.addComponent(ColliderComponent(shape: .box(size: Vector3(1, 1, 1)), material: PhysicsMaterial(friction: 0, restitution: 0)))
        scene.root.addChild(box)

        let world = PhysicsWorld(settings: PhysicsWorldSettings(sleepDelayFrames: 6))
        // Only a few frames: the box is pushed against the wall side but is still falling.
        step(world, scene: scene, frames: 10)

        XCTAssertFalse(body.isSleeping, "a body scraping a wall (horizontal normal) must not be parked as stable rest")
    }

    /// Infinite plane colliders are authored in node-local space. Rotating the floor node must rotate the
    /// contact normal too, so a dynamic box lands on the slope and slides down it instead of colliding with
    /// an always-horizontal world plane.
    @MainActor
    func testPlaneColliderFollowsNodeRotationAndActsAsSlope() {
        let scene = Scene()

        let floor = Node(name: "Slope")
        floor.rotation = Vector3(0, 0, Float.pi / 12)
        floor.addComponent(ColliderComponent(shape: .plane(), material: PhysicsMaterial(friction: 0, restitution: 0)))
        scene.root.addChild(floor)

        let box = Node(name: "Box")
        box.position = Vector3(0, 3, 0)
        box.addComponent(RigidBodyComponent(linearDamping: 0, angularDamping: 0))
        box.addComponent(ColliderComponent(shape: .box(size: Vector3(1, 1, 1)), material: PhysicsMaterial(friction: 0, restitution: 0)))
        scene.root.addChild(box)

        let world = PhysicsWorld()
        step(world, scene: scene, frames: 180)

        XCTAssertLessThan(box.position.x, -0.2, "box should slide down the rotated plane, not rest on a horizontal one")
        XCTAssertGreaterThan(box.position.y, -5, "rotated infinite plane should constrain the box, not let it free-fall through")
    }

    // MARK: - Helpers

    @MainActor
    private func step(_ world: PhysicsWorld, scene: Scene, frames: Int, deltaTime: Float = 1.0 / 60.0) {
        for frameIndex in 0..<frames {
            world.step(
                scene: scene,
                context: SceneUpdateContext(
                    deltaTime: deltaTime,
                    simulationTime: Float(frameIndex) * deltaTime,
                    frameIndex: UInt64(frameIndex)
                )
            )
        }
    }
}
