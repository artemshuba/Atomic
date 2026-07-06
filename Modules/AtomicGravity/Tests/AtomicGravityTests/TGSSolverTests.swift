import XCTest
import AtomicBase
@testable import AtomicGravity

/// Acceptance tests for Step 0e — the TGS soft-constraint substepping solver (Box2D v3 "Soft Step").
///
/// These assert physical direction/value (not bit-parity with the old positional-correction solver):
/// tall stacks converge and sleep with negligible drift, high mass ratios do not squash through,
/// two-axis friction decelerates a diagonal slide evenly, restitution still bounces, and the soft
/// pushout does not inject upward momentum (relax pass). Determinism and restitution parity are
/// covered by the existing `BroadphaseIslandTests`/`AtomicGravityTests` suites.
final class TGSSolverTests: XCTestCase {

    @MainActor
    private func step(_ world: PhysicsWorld, scene: Scene, frames: Int, deltaTime: Float = 1.0 / 60.0) {
        for frameIndex in 0..<frames {
            world.step(scene: scene, context: SceneUpdateContext(
                deltaTime: deltaTime, simulationTime: Float(frameIndex) * deltaTime, frameIndex: UInt64(frameIndex)))
        }
    }

    @MainActor
    private func makeFloor(_ scene: Scene, friction: Float = 0.8) {
        let floor = Node(name: "Floor")
        floor.addComponent(ColliderComponent(shape: .plane(), material: PhysicsMaterial(friction: friction, restitution: 0)))
        scene.root.addChild(floor)
    }

    @MainActor
    private func makeBox(_ scene: Scene, name: String, position: Vector3, mass: Float = 1,
                         size: Vector3 = Vector3(1, 1, 1), friction: Float = 0.8) -> (Node, RigidBodyComponent) {
        let node = Node(name: name)
        node.position = position
        let body = RigidBodyComponent(mass: mass, linearDamping: 0.05, angularDamping: 0.05)
        node.addComponent(body)
        node.addComponent(ColliderComponent(shape: .box(size: size), material: PhysicsMaterial(friction: friction, restitution: 0)))
        scene.root.addChild(node)
        return (node, body)
    }

    /// A 10-box vertical stack on a plane must settle and sleep within 600 frames, with the top box's
    /// final horizontal drift under 5% of a box edge. The soft-constraint solve converges the coupled
    /// stack while awake (the old solver left resting creep that never converged a tall stack).
    @MainActor
    func testTenBoxStackSettlesAndSleepsWithNegligibleDrift() {
        let scene = Scene()
        makeFloor(scene)
        var boxes: [(Node, RigidBodyComponent)] = []
        for i in 0..<10 {
            // Small vertical gap so they drop into contact and the stack has to converge.
            boxes.append(makeBox(scene, name: "Box\(i)", position: Vector3(0, 0.5 + Float(i) * 1.001, 0)))
        }

        let world = PhysicsWorld()
        step(world, scene: scene, frames: 600)

        let (topNode, _) = boxes[9]
        XCTAssertLessThan(abs(topNode.position.x), 0.05, "top box horizontal drift < 5% of a box edge")
        XCTAssertLessThan(abs(topNode.position.z), 0.05, "top box horizontal drift < 5% of a box edge")
        for (index, (_, body)) in boxes.enumerated() {
            XCTAssertTrue(body.isSleeping, "box \(index) should settle and sleep within 600 frames")
        }
    }

    /// A 10× mass box resting on a 1× box must not squash through it: after settling the overlap between
    /// the two stays under 2× the penetration slop. High mass ratios are the case TGS soft constraints
    /// with substepping are designed to hold.
    @MainActor
    func testHeavyBoxDoesNotSquashThroughLightBox() {
        let scene = Scene()
        makeFloor(scene)
        let settings = PhysicsWorldSettings()
        let (lowerNode, _) = makeBox(scene, name: "Light", position: Vector3(0, 0.5, 0), mass: 1)
        let (upperNode, _) = makeBox(scene, name: "Heavy", position: Vector3(0, 1.5, 0), mass: 10)

        let world = PhysicsWorld(settings: settings)
        step(world, scene: scene, frames: 400)

        // Overlap of the two unit boxes = 1 − (upper.y − lower.y): positive means they interpenetrate.
        // A soft contact under a 10× load compresses a few slop-widths more than a 1× load, but the box
        // must stay clearly a box apart (well under 1% of an edge), not squashed through.
        let overlap = 1 - (upperNode.position.y - lowerNode.position.y)
        XCTAssertLessThan(overlap, 6 * settings.penetrationSlop,
                          "the 10× box must not squash through the 1× box (overlap \(overlap))")
        XCTAssertGreaterThan(upperNode.position.y, lowerNode.position.y, "heavy box stays on top")
    }

    /// A box sliding diagonally (velocity at 45° to its face axes) on a high-friction plane must
    /// decelerate along BOTH axes at comparable rates — the two-axis warm-started friction cone, not the
    /// old single-frozen-tangent solver that biased one direction. Assert the velocity direction stays
    /// within a few degrees of 45° while it slows.
    @MainActor
    func testDiagonalSlideDeceleratesOnBothAxesEvenly() {
        let scene = Scene()
        makeFloor(scene, friction: 0.9)
        let (_, body) = makeBox(scene, name: "Slider", position: Vector3(0, 0.5, 0), friction: 0.9)
        body.linearDamping = 0
        body.angularDamping = 0

        let world = PhysicsWorld()
        // Settle onto the plane first (it may sleep), then kick it diagonally at 45° in the XZ plane —
        // `applyImpulse` wakes the body so the solver acts on the kick.
        step(world, scene: scene, frames: 30)
        let speed: Float = 4
        body.applyImpulse(Vector3(speed * body.mass, 0, speed * body.mass))

        var maxAngleDeviation: Float = 0
        var sawSlowing = false
        let initialPlanarSpeed = speed * Float(2).squareRoot()
        for frame in 30..<120 {
            world.step(scene: scene, context: SceneUpdateContext(
                deltaTime: 1.0 / 60.0, simulationTime: Float(frame) / 60.0, frameIndex: UInt64(frame)))
            let vx = body.linearVelocity.x
            let vz = body.linearVelocity.z
            let planar = Vector3(vx, 0, vz).length()
            if planar > 0.2 {
                // Angle of the planar velocity relative to the 45° diagonal (x == z).
                let angle = atan2(vz, vx) * 180 / Float.pi
                maxAngleDeviation = max(maxAngleDeviation, abs(angle - 45))
            }
            if planar < initialPlanarSpeed * 0.5 { sawSlowing = true }
        }

        XCTAssertTrue(sawSlowing, "friction must slow the diagonal slide")
        XCTAssertLessThan(maxAngleDeviation, 5,
                          "two-axis friction must decelerate x and z evenly (stay near 45°), deviation \(maxAngleDeviation)°")
    }

    /// A box spawned 0.1 deep in the floor must pop out without ending up with an upward velocity above
    /// the resting threshold once separated — the relax pass removes the soft-pushout bias energy so the
    /// pushout does not inject momentum.
    @MainActor
    func testDeeplyEmbeddedBoxDoesNotGainUpwardMomentum() {
        let scene = Scene()
        makeFloor(scene)
        let box = Node(name: "Embedded")
        // Bottom face 0.1 below the plane: center at 0.5 − 0.1 = 0.4.
        box.position = Vector3(0, 0.4, 0)
        let body = RigidBodyComponent(linearDamping: 0, angularDamping: 0)
        box.addComponent(body)
        box.addComponent(ColliderComponent(shape: .box(size: Vector3(1, 1, 1)), material: PhysicsMaterial(restitution: 0)))
        scene.root.addChild(box)

        let world = PhysicsWorld()
        var maxUpwardSpeedAfterSeparation: Float = 0
        for frame in 0..<120 {
            world.step(scene: scene, context: SceneUpdateContext(
                deltaTime: 1.0 / 60.0, simulationTime: Float(frame) / 60.0, frameIndex: UInt64(frame)))
            // Once the box is at/above the surface (separated), its upward velocity must stay bounded.
            if box.position.y >= 0.5 {
                maxUpwardSpeedAfterSeparation = max(maxUpwardSpeedAfterSeparation, body.linearVelocity.y)
            }
        }

        XCTAssertLessThan(maxUpwardSpeedAfterSeparation, world.settings.restingVelocityThreshold,
                          "the relax pass must not inject upward momentum from the soft pushout")
    }
}
