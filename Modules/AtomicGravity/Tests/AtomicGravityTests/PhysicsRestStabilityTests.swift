import XCTest
import AtomicBase
@testable import AtomicGravity

/// Guards two formerly *architectural* limitations of the reference solver, now fixed:
///
///  1. Resting box contacts used to collapse to a single centroid point, so contact friction acted on
///     a lever below the centre of mass with nothing to balance it — a flat box shoved horizontally
///     would spin up and tip even below the geometric tipping ratio. The accumulated-impulse manifold
///     solve keeps every contact point, letting the normal impulses redistribute toward the leading
///     edge and cancel the friction torque, so the box just slides.
///  2. Angular velocity used to be added straight into the node's Euler angles; it is now integrated as
///     a quaternion about the world angular-velocity axis.
///
/// These tests assert the physically correct behaviour and should stay green.
final class PhysicsRestStabilityTests: XCTestCase {

    /// A flat unit cube resting on a floor (`friction = 0.8`) is given a 2 m/s horizontal shove.
    ///
    /// For a unit cube the centre of mass sits one half-extent above the contact face, so the box
    /// only tips once `friction > halfWidth / halfHeight = 1.0`. With `friction = 0.8 < 1.0` the
    /// physically correct outcome is a pure slide: the box decelerates under friction while staying
    /// flat, with negligible angular velocity.
    @MainActor
    func testRestingCubeShovedBelowTippingRatioShouldNotSpinUp() {
        let scene = Scene()
        let floor = Node(name: "Floor")
        floor.addComponent(ColliderComponent(
            shape: .plane(),
            material: PhysicsMaterial(friction: 0.8, restitution: 0)
        ))
        scene.root.addChild(floor)

        let box = Node(name: "Box")
        box.position = Vector3(0, 0.5, 0)
        let body = RigidBodyComponent(linearDamping: 0.03, angularDamping: 0.02)
        box.addComponent(body)
        box.addComponent(ColliderComponent(
            shape: .box(size: Vector3(1, 1, 1)),
            material: PhysicsMaterial(friction: 0.8, restitution: 0)
        ))
        scene.root.addChild(box)

        let world = PhysicsWorld(settings: PhysicsWorldSettings(sleepDelayFrames: 4))
        step(world, scene: scene, frames: 60)

        // Sanity: the box must actually be resting flat before we disturb it.
        XCTAssertEqual(verticalAxisAlignment(for: box), 1, accuracy: 0.0005)

        body.applyImpulse(Vector3(2, 0, 0)) // ~2 m/s; applyImpulse also wakes the body

        var peakAngularSpeed: Float = 0
        for frameIndex in 0..<240 {
            step(world, scene: scene, frames: 1)
            peakAngularSpeed = max(peakAngularSpeed, body.angularVelocity.length())
            _ = frameIndex
        }

        XCTAssertLessThan(
            peakAngularSpeed,
            0.05,
            "A flat cube shoved below its tipping ratio (friction 0.8 < 1.0) should slide, not spin "
            + "up. Peak angular speed was \(peakAngularSpeed) rad/s."
        )
    }

    /// A torque-free body whose angular velocity points along world X must rotate about world X.
    ///
    /// Rotation about world X can never change the X component of any direction, so the body's local
    /// up axis must keep `x ≈ 0` for the whole spin. (Adding angular velocity straight into the Euler
    /// angles instead would sweep a pre-yawed body's up axis out to `sin(yaw) ≈ 0.56`.)
    @MainActor
    func testFreeBodySpinsAboutWorldAxisNotEulerComponents() {
        let scene = Scene()
        let node = Node(name: "Spinner")
        node.rotation = Vector3(0, 0.6, 0) // pre-yaw about Y; leaves the local up axis at (0,1,0)
        let body = RigidBodyComponent(
            angularVelocity: Vector3(3, 0, 0), // spin about world X
            linearDamping: 0,
            angularDamping: 0
        )
        node.addComponent(body)
        node.addComponent(ColliderComponent(shape: .box(size: Vector3(1, 1, 1))))
        scene.root.addChild(node)

        let world = PhysicsWorld(gravity: .zero)

        var maxLocalUpX: Float = 0
        for frameIndex in 0..<120 {
            world.step(scene: scene, context: SceneUpdateContext(
                deltaTime: 1.0 / 60.0,
                simulationTime: Float(frameIndex) / 60.0,
                frameIndex: UInt64(frameIndex)
            ))
            let localUp = node.worldDirection(local: Vector3(0, 1, 0))
            maxLocalUpX = max(maxLocalUpX, abs(localUp.x))
        }

        XCTAssertLessThan(
            maxLocalUpX,
            0.02,
            "Spinning about world X must not move the up axis off the Y-Z plane, but |localUp.x| "
            + "reached \(maxLocalUpX)."
        )
    }

    /// A stack of two dynamic boxes (upper dropped tilted) must settle flush and both sleep, rather
    /// than freezing at a small tilt. Regression for box-box rest: the supported body used to be
    /// parked while still slightly tilted, so `updateSleepState` zeroed the angular velocity that
    /// would have settled it flat. The settled tilt is bounded by `stableRestingAxisAlignment`.
    @MainActor
    func testDynamicBoxStackSettlesFlatAndSleeps() {
        let scene = Scene()
        let floor = Node(name: "Floor")
        floor.addComponent(ColliderComponent(
            shape: .plane(),
            material: PhysicsMaterial(friction: 0.8, restitution: 0)
        ))
        scene.root.addChild(floor)

        func makeBox(_ name: String, y: Float, tilt: Float) -> (Node, RigidBodyComponent) {
            let node = Node(name: name)
            node.position = Vector3(0, y, 0)
            node.rotation = Vector3(0, 0, tilt)
            let body = RigidBodyComponent(mass: 1, linearDamping: 0.03, angularDamping: 0.02)
            node.addComponent(body)
            node.addComponent(ColliderComponent(
                shape: .box(size: Vector3(1, 1, 1)),
                material: PhysicsMaterial(friction: 0.8, restitution: 0)
            ))
            scene.root.addChild(node)
            return (node, body)
        }

        let (lowerNode, lowerBody) = makeBox("Lower", y: 0.5, tilt: 0)
        let (upperNode, upperBody) = makeBox("Upper", y: 1.5, tilt: 0.08)

        let world = PhysicsWorld()
        step(world, scene: scene, frames: 600)

        XCTAssertTrue(lowerBody.isSleeping, "lower box should settle and sleep")
        XCTAssertTrue(upperBody.isSleeping, "upper box should settle and sleep")
        XCTAssertGreaterThan(
            verticalAxisAlignment(for: lowerNode), 0.99995,
            "lower box should rest flat (alignment \(verticalAxisAlignment(for: lowerNode)))"
        )
        XCTAssertGreaterThan(
            verticalAxisAlignment(for: upperNode), 0.99995,
            "upper box should rest flat, not freeze at a tilt (alignment \(verticalAxisAlignment(for: upperNode)))"
        )
        XCTAssertGreaterThan(upperNode.position.y, lowerNode.position.y, "stack should stay stacked")
    }

    /// A box placed offset, yawed, and slightly tilted on another (as when dropped onto a pile in the
    /// editor) must settle, sleep, and then not slide. Regression for the slow box-on-box creep:
    /// before the accumulated-impulse solver the supported body kept a small residual velocity and
    /// crept along the contact instead of converging to rest.
    @MainActor
    func testPlacedBoxSettlesAndDoesNotSlide() {
        let scene = Scene()
        let floor = Node(name: "Floor")
        floor.addComponent(ColliderComponent(
            shape: .plane(),
            material: PhysicsMaterial(friction: 0.8, restitution: 0)
        ))
        scene.root.addChild(floor)

        func makeBox(_ name: String, position: Vector3, rotation: Vector3) -> (Node, RigidBodyComponent) {
            let node = Node(name: name)
            node.position = position
            node.rotation = rotation
            let body = RigidBodyComponent(mass: 1.2, linearDamping: 0.03, angularDamping: 0.02)
            node.addComponent(body)
            node.addComponent(ColliderComponent(
                shape: .box(size: Vector3(1, 1, 1)),
                material: PhysicsMaterial(friction: 0.7, restitution: 0)
            ))
            scene.root.addChild(node)
            return (node, body)
        }

        _ = makeBox("Lower", position: Vector3(0, 0.5, 0), rotation: .zero)
        let (upperNode, upperBody) = makeBox(
            "Upper", position: Vector3(0.25, 1.5, 0), rotation: Vector3(0.0025, 0.035, 0.0018)
        )

        let world = PhysicsWorld()
        step(world, scene: scene, frames: 300)
        XCTAssertTrue(upperBody.isSleeping, "placed box should settle and sleep")

        let settledPosition = upperNode.position
        step(world, scene: scene, frames: 600)
        let slide = (upperNode.position - settledPosition).length()
        XCTAssertEqual(slide, 0, accuracy: 1e-4, "a settled box must not slide, but moved \(slide)")
    }

    /// Physics must publish contacts to the scene's decoupled contact bus, carrying impact strength
    /// and the participating nodes, so a destructibility system can react without touching physics.
    @MainActor
    func testPhysicsPublishesContactsToSceneBus() {
        let scene = Scene()
        let floor = Node(name: "Floor")
        floor.addComponent(ColliderComponent(shape: .plane(), material: PhysicsMaterial(restitution: 0)))
        scene.root.addChild(floor)

        let box = Node(name: "Box")
        box.position = Vector3(0, 0.4, 0)
        let body = RigidBodyComponent(linearVelocity: Vector3(0, -2, 0), linearDamping: 0)
        box.addComponent(body)
        box.addComponent(ColliderComponent(shape: .box(size: Vector3(1, 1, 1)), material: PhysicsMaterial(restitution: 0)))
        scene.root.addChild(box)

        let world = PhysicsWorld(gravity: .zero)
        world.step(scene: scene, context: SceneUpdateContext(deltaTime: 1.0 / 60.0, simulationTime: 0, frameIndex: 0))

        guard let contact = scene.contactEvents.first else {
            XCTFail("expected a published contact event")
            return
        }
        XCTAssertGreaterThan(contact.impulse, 0, "impact strength should be the accumulated normal impulse")
        XCTAssertEqual(contact.normal, Vector3(0, 1, 0))
        XCTAssertTrue(contact.nodeA === box)
        XCTAssertTrue(contact.nodeB === floor)
    }

    // MARK: - Helpers

    @MainActor
    private func step(_ world: PhysicsWorld, scene: Scene, frames: Int, deltaTime: Float = 1.0 / 60.0) {
        for frameIndex in 0..<frames {
            world.step(scene: scene, context: SceneUpdateContext(
                deltaTime: deltaTime,
                simulationTime: Float(frameIndex) * deltaTime,
                frameIndex: UInt64(frameIndex)
            ))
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
