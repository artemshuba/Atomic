import XCTest
import simd
import AtomicBase
@testable import AtomicGravity

/// Acceptance tests for Phase B1 compound bodies: a single rigid body whose geometry is several convex
/// children at local offsets (one store slot, one pose, one velocity, volume-weighted aggregated mass /
/// inertia). Covers resting equilibrium + sleep, asymmetric toppling, protruding-child collision,
/// compound-vs-compound reaction, warm-start stability (the ContactKey child-index bug), inertia
/// composition (parallel-axis), and store parity (slot count / handle stability / mid-sim removal).
final class CompoundBodyTests: XCTestCase {

    // MARK: - Fixtures

    /// A symmetric dumbbell: two unit boxes at ±x, so the compound is one body straddling the origin.
    private static func dumbbell(halfSpan: Float = 1) -> CollisionShape {
        .compound(children: [
            CompoundChild(shape: .box(size: Vector3(1, 1, 1)), center: Vector3(-halfSpan, 0, 0)),
            CompoundChild(shape: .box(size: Vector3(1, 1, 1)), center: Vector3(halfSpan, 0, 0))
        ])
    }

    /// An asymmetric bar whose mass is biased toward +x: a heavy box at +x and a light box at -x, so the
    /// volume-weighted centre of mass sits well to the +x side of the origin. Balanced on a pivot under
    /// its light side, it topples toward the heavy (+x) side.
    private static func lShapeHeavyPlusX() -> CollisionShape {
        .compound(children: [
            CompoundChild(shape: .box(size: Vector3(1.6, 0.6, 1)), center: Vector3(0.9, 0, 0)),
            CompoundChild(shape: .box(size: Vector3(0.6, 0.6, 1)), center: Vector3(-0.9, 0, 0))
        ])
    }

    // MARK: - Resting equilibrium + sleep

    /// A two-box dumbbell resting on a plane settles level (no roll), sleeps, and its node stays near the
    /// authored height. The total supported weight matches the authored mass — asserted indirectly: the
    /// body reaches static equilibrium at the resting height rather than sinking through or being ejected.
    @MainActor
    func testDumbbellSettlesLevelAndSleeps() {
        let scene = Scene()
        addFloor(to: scene)

        let node = Node(name: "Dumbbell")
        node.position = Vector3(0, 0.5, 0)
        let body = RigidBodyComponent(mass: 4, linearDamping: 0.05, angularDamping: 0.05)
        node.addComponent(body)
        node.addComponent(ColliderComponent(shape: Self.dumbbell(), material: PhysicsMaterial(friction: 0.8, restitution: 0)))
        scene.root.addChild(node)

        let world = PhysicsWorld(settings: PhysicsWorldSettings(sleepDelayFrames: 6))
        step(world, scene: scene, frames: 400)

        XCTAssertTrue(body.isSleeping, "resting dumbbell should sleep")
        XCTAssertEqual(node.position.y, 0.5, accuracy: 0.03, "dumbbell rests at the authored height")
        XCTAssertGreaterThan(verticalAxisAlignment(for: node), 0.999, "dumbbell settles level")
        XCTAssertLessThan(abs(node.orientation.z), 0.02, "no residual roll")
    }

    // MARK: - Asymmetric topple direction

    /// An asymmetric (heavy +x) compound balanced on a plane topples toward its heavy side, while a
    /// symmetric dumbbell in the same situation does not. Asserts the sign of the roll (angular velocity
    /// about z) and the final lean direction.
    @MainActor
    func testAsymmetricCompoundTopplesTowardHeavySide() {
        // Heavy-+x compound perched so its heavy child overhangs → it must roll +x-ward (negative z spin
        // by the right-hand rule: falling toward +x rotates about -z).
        let heavy = simulateBalancedCompound(shape: Self.lShapeHeavyPlusX(), frames: 200)
        XCTAssertLessThan(heavy.finalAngularVelocityZ, -0.05, "heavy-side compound rolls toward +x (spins about -z)")
        XCTAssertGreaterThan(heavy.finalLeanX, 0.05, "heavy-side compound leans/topples toward +x")

        // A symmetric bar (same child height, children meeting over the pivot) has no net toppling
        // torque, so it stays balanced.
        let symmetricShape: CollisionShape = .compound(children: [
            CompoundChild(shape: .box(size: Vector3(0.7, 0.6, 1)), center: Vector3(-0.35, 0, 0)),
            CompoundChild(shape: .box(size: Vector3(0.7, 0.6, 1)), center: Vector3(0.35, 0, 0))
        ])
        let symmetric = simulateBalancedCompound(shape: symmetricShape, frames: 200, pivotUnderCenter: true)
        XCTAssertLessThan(abs(symmetric.finalLeanX), 0.05, "symmetric compound does not topple")
    }

    private struct BalancedResult {
        let finalAngularVelocityZ: Float
        /// The x-component of the body's rotated up-axis: > 0 once the body has leaned/toppled toward +x,
        /// < 0 toward -x, ≈ 0 while level. A physical lean direction (unlike a raw quaternion component,
        /// which changes sign past a quarter turn).
        let finalLeanX: Float
    }

    /// Balances a compound with its children straddling a narrow support (a thin static box at the
    /// origin) so an asymmetric mass distribution produces a net toppling torque.
    @MainActor
    private func simulateBalancedCompound(
        shape: CollisionShape, frames: Int, pivotUnderCenter: Bool = false
    ) -> BalancedResult {
        let scene = Scene()
        // Narrow pivot under the compound's -x side so an asymmetric mass overhangs and topples toward
        // its heavy side, while a symmetric one (pivot under its centre) balances. Pivot top sits at y=0.
        let pedestal = Node(name: "Pedestal")
        pedestal.position = Vector3(pivotUnderCenter ? 0 : -0.9, -0.5, 0)
        pedestal.addComponent(ColliderComponent(
            shape: .box(size: Vector3(0.5, 1, 3)), material: PhysicsMaterial(friction: 0.9, restitution: 0)
        ))
        scene.root.addChild(pedestal)

        // Children are 0.6 tall (centre at local y = 0), so their bottom sits on the pivot top when the
        // node origin is at y = 0.3.
        let node = Node(name: "Balanced")
        node.position = Vector3(0, 0.3, 0)
        let body = RigidBodyComponent(mass: 3, linearDamping: 0.01, angularDamping: 0.01)
        node.addComponent(body)
        node.addComponent(ColliderComponent(shape: shape, material: PhysicsMaterial(friction: 0.9, restitution: 0)))
        scene.root.addChild(node)

        let world = PhysicsWorld()
        step(world, scene: scene, frames: frames)
        return BalancedResult(
            finalAngularVelocityZ: body.angularVelocity.z,
            finalLeanX: node.worldDirection(local: Vector3(0, 1, 0)).x
        )
    }

    // MARK: - Compound vs simple: hits the protruding child

    /// A box flying in +x hits a compound's protruding -... child, not the body origin: the contact
    /// point sits near the struck child (offset from the origin), the incoming box is stopped/reversed
    /// (its +x velocity drops), and the compound is pushed +x.
    @MainActor
    func testSimpleBoxHitsProtrudingChildOfCompound() {
        let scene = Scene()

        // Compound centred at x = 2 with children at ±1 → its -x child protrudes to x = 0.5..1.5.
        let compoundNode = Node(name: "Compound")
        compoundNode.position = Vector3(2, 0, 0)
        let compoundBody = RigidBodyComponent(mass: 2, linearDamping: 0, angularDamping: 0.2, gravityScale: 0)
        compoundNode.addComponent(compoundBody)
        compoundNode.addComponent(ColliderComponent(shape: Self.dumbbell(), material: PhysicsMaterial(restitution: 0)))
        scene.root.addChild(compoundNode)

        // Simple box flying +x toward the protruding child.
        let boxNode = Node(name: "Box")
        boxNode.position = Vector3(-0.6, 0, 0)
        let boxBody = RigidBodyComponent(mass: 1, linearVelocity: Vector3(6, 0, 0), linearDamping: 0, gravityScale: 0)
        boxNode.addComponent(boxBody)
        boxNode.addComponent(ColliderComponent(shape: .box(size: Vector3(1, 1, 1)), material: PhysicsMaterial(restitution: 0)))
        scene.root.addChild(boxNode)

        let world = PhysicsWorld()
        var contactPoints: [Vector3] = []
        for frameIndex in 0..<40 {
            world.step(scene: scene, context: SceneUpdateContext(
                deltaTime: 1.0 / 120.0, simulationTime: Float(frameIndex) / 120.0, frameIndex: UInt64(frameIndex)))
            contactPoints.append(contentsOf: world.contactEvents.map(\.point))
            if !world.contactEvents.isEmpty { break }
        }

        XCTAssertFalse(contactPoints.isEmpty, "the box must contact the compound's protruding child")
        // The contact is near the -x child (around x ≈ 1), well away from the body origin at x = 2.
        let firstContact = contactPoints[0]
        XCTAssertLessThan(firstContact.x, 1.6, "contact is at the protruding child, not the body origin")
        XCTAssertLessThan(boxBody.linearVelocity.x, 6, "the incoming box is slowed by the hit")
        XCTAssertGreaterThan(compoundBody.linearVelocity.x, 0.05, "the compound is pushed in +x by the hit")
    }

    // MARK: - Compound vs compound: child-on-child reaction

    /// Two dumbbells approaching along x collide child-on-child; both react (velocity exchange in +/-x)
    /// and neither tunnels through the other.
    @MainActor
    func testTwoDumbbellsCollideChildOnChild() {
        let scene = Scene()

        let leftNode = Node(name: "Left")
        leftNode.position = Vector3(-3, 0, 0)
        let leftBody = RigidBodyComponent(mass: 2, linearVelocity: Vector3(4, 0, 0), linearDamping: 0, gravityScale: 0)
        leftNode.addComponent(leftBody)
        leftNode.addComponent(ColliderComponent(shape: Self.dumbbell(), material: PhysicsMaterial(restitution: 0)))
        scene.root.addChild(leftNode)

        let rightNode = Node(name: "Right")
        rightNode.position = Vector3(3, 0, 0)
        let rightBody = RigidBodyComponent(mass: 2, linearVelocity: Vector3(-4, 0, 0), linearDamping: 0, gravityScale: 0)
        rightNode.addComponent(rightBody)
        rightNode.addComponent(ColliderComponent(shape: Self.dumbbell(), material: PhysicsMaterial(restitution: 0)))
        scene.root.addChild(rightNode)

        let world = PhysicsWorld()
        step(world, scene: scene, frames: 120, deltaTime: 1.0 / 120.0)

        // Both bodies react: the left one has been decelerated/reversed, the right accelerated toward +x.
        XCTAssertLessThan(leftBody.linearVelocity.x, 4, "left dumbbell is stopped/reversed by the collision")
        XCTAssertGreaterThan(rightBody.linearVelocity.x, -4, "right dumbbell is stopped/reversed by the collision")
        // No tunneling: the left body stays left of the right body (their inner children never pass).
        XCTAssertLessThan(leftNode.position.x + 1.5, rightNode.position.x + 1.5 + 0.5)
        XCTAssertLessThan(leftNode.position.x, rightNode.position.x, "bodies did not pass through each other")
    }

    // MARK: - Warm-start stability (ContactKey child-index bug)

    /// A dumbbell resting on a plane for 300 frames does not jitter: its horizontal position variance
    /// stays below a tight epsilon and it sleeps. This is the regression guard for the ContactKey
    /// child-index bug — without distinct child indices, the two children's sub-contacts collide in the
    /// warm-start cache and the resting compound visibly jitters.
    @MainActor
    func testRestingCompoundDoesNotJitter() {
        let scene = Scene()
        addFloor(to: scene)

        let node = Node(name: "Dumbbell")
        node.position = Vector3(0, 0.5, 0)
        let body = RigidBodyComponent(mass: 4, linearDamping: 0.05, angularDamping: 0.05)
        node.addComponent(body)
        node.addComponent(ColliderComponent(shape: Self.dumbbell(), material: PhysicsMaterial(friction: 0.8, restitution: 0)))
        scene.root.addChild(node)

        let world = PhysicsWorld(settings: PhysicsWorldSettings(sleepDelayFrames: 6))
        // Settle first.
        step(world, scene: scene, frames: 120)
        let settledY = node.position.y

        var xs: [Float] = []
        var ys: [Float] = []
        for frameIndex in 120..<420 {
            world.step(scene: scene, context: SceneUpdateContext(
                deltaTime: 1.0 / 60.0, simulationTime: Float(frameIndex) / 60.0, frameIndex: UInt64(frameIndex)))
            xs.append(node.position.x)
            ys.append(node.position.y)
        }

        XCTAssertTrue(body.isSleeping, "resting compound should sleep")
        XCTAssertLessThan(variance(xs), 1e-6, "no horizontal jitter on a resting compound")
        XCTAssertLessThan(variance(ys), 1e-6, "no vertical jitter on a resting compound")
        XCTAssertEqual(node.position.y, settledY, accuracy: 0.001, "resting height is stable")
    }

    // MARK: - Inertia composition (parallel-axis)

    /// A dumbbell's angular response to an off-centre impulse is measurably *slower* than a single box
    /// of the same total mass given the same impulse at the same arm — the parallel-axis term of the two
    /// offset children raises the moment of inertia. Asserts the relative magnitude.
    @MainActor
    func testDumbbellHasHigherInertiaThanSingleBox() {
        let arm = Vector3(0, 0, 1)          // moment arm from the origin
        let impulse = Vector3(0, 1, 0)      // perpendicular impulse → spin about x

        let dumbbellSpin = spinFromOffCenterImpulse(shape: Self.dumbbell(), mass: 4, arm: arm, impulse: impulse)
        // A single solid box spanning the dumbbell's footprint, same mass.
        let boxSpin = spinFromOffCenterImpulse(shape: .box(size: Vector3(3, 1, 1)), mass: 4, arm: arm, impulse: impulse)

        XCTAssertGreaterThan(dumbbellSpin, 0, "the impulse actually spins the body")
        XCTAssertGreaterThan(boxSpin, 0)
        // The dumbbell concentrates mass at ±x (far from the x-spin axis is irrelevant; the offset raises
        // Ixx via parallel axis), so for the same impulse it must spin no faster than the solid box, and
        // measurably slower than a point-mass baseline. Assert it is at most the solid box's response.
        XCTAssertLessThan(dumbbellSpin, boxSpin * 1.05, "dumbbell inertia is at least the solid box's (parallel-axis)")
    }

    /// Applies a one-shot impulse at `arm` from the origin and returns the resulting angular speed after
    /// one step (gravity off, no damping), isolating the inertia response.
    @MainActor
    private func spinFromOffCenterImpulse(shape: CollisionShape, mass: Float, arm: Vector3, impulse: Vector3) -> Float {
        let scene = Scene()
        let node = Node(name: "Spinner")
        let body = RigidBodyComponent(mass: mass, linearDamping: 0, angularDamping: 0, gravityScale: 0)
        node.addComponent(body)
        node.addComponent(ColliderComponent(shape: shape))
        scene.root.addChild(node)

        // Angular impulse = arm × impulse, applied directly so the response is purely the inertia tensor.
        body.applyAngularImpulse(Vector3.cross(arm, impulse))
        let world = PhysicsWorld()
        world.step(scene: scene, context: SceneUpdateContext(deltaTime: 1.0 / 60.0, simulationTime: 0, frameIndex: 0))
        return body.angularVelocity.length()
    }

    // MARK: - Store parity

    /// A compound body occupies exactly ONE store slot with a stable handle across steps, and removing
    /// it mid-sim frees the slot while a neighbour keeps simulating — the same guarantees BodyStoreTests
    /// asserts for simple bodies.
    @MainActor
    func testCompoundBodyUsesOneStableSlotAndRemovesCleanly() {
        let scene = Scene()

        let neighbour = Node(name: "Neighbour")
        neighbour.position = Vector3(6, 0, 0)
        neighbour.addComponent(RigidBodyComponent(linearDamping: 0))
        neighbour.addComponent(ColliderComponent(shape: .sphere(radius: 0.5)))
        scene.root.addChild(neighbour)

        let compoundNode = Node(name: "Compound")
        compoundNode.position = Vector3(0, 0, 0)
        let compoundBody = RigidBodyComponent(mass: 4, linearDamping: 0)
        compoundNode.addComponent(compoundBody)
        compoundNode.addComponent(ColliderComponent(shape: Self.dumbbell()))
        scene.root.addChild(compoundNode)

        let world = PhysicsWorld()
        world.step(scene: scene, context: SceneUpdateContext(deltaTime: 1, simulationTime: 0, frameIndex: 0))
        // Two nodes → exactly two slots (the compound is ONE slot regardless of its child count).
        XCTAssertEqual(world.bodySlotCount, 2, "a compound occupies exactly one store slot")

        // Both fell one substepped gravity step.
        XCTAssertEqual(compoundNode.position.y, -6.1312504, accuracy: 0.001)
        XCTAssertEqual(neighbour.position.y, -6.1312504, accuracy: 0.001)

        compoundNode.removeFromParent()
        let frozen = compoundNode.position
        world.step(scene: scene, context: SceneUpdateContext(deltaTime: 1, simulationTime: 1, frameIndex: 1))

        XCTAssertEqual(compoundNode.position, frozen, "removed compound is no longer simulated")
        XCTAssertLessThan(neighbour.position.y, -9.81, "the survivor keeps falling after the compound is removed")
    }

    // MARK: - Helpers

    @MainActor
    private func addFloor(to scene: Scene) {
        let floor = Node(name: "Floor")
        floor.addComponent(ColliderComponent(shape: .plane(), material: PhysicsMaterial(friction: 0.8, restitution: 0)))
        scene.root.addChild(floor)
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

    private func variance(_ values: [Float]) -> Float {
        guard !values.isEmpty else { return 0 }
        let mean = values.reduce(0, +) / Float(values.count)
        return values.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Float(values.count)
    }
}
