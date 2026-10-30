import XCTest
import AtomicBase
@testable import AtomicGravity

/// `CharacterMover`, `CharacterControllerComponent` and
/// `CharacterControllerSystem` behavior fixtures.
///
/// The default mover is a 0.3 m × 1.8 m capsule with a 0.3 m step, a 45° slope limit and a 1 cm
/// contact offset, so a character resting on flat ground has its feet 1 cm above it. Expectations
/// are hand-computed positions, heights and speeds, not "it moved".
@MainActor
final class CharacterControllerTests: XCTestCase {
    private let east = CharacterMovementIntent(direction: Vector3(1, 0, 0))

    // MARK: - Ground

    func testFallsLandsAndRestsAtTheContactOffset() {
        let world = CharacterWorld(at: Vector3(0, 1, 0))
        let ground = world.addPlane()

        var previousHeight: Float = 1
        world.step(60) {
            XCTAssertLessThanOrEqual(world.feet.y, previousHeight, "falling never rises")
            previousHeight = world.feet.y
        }

        XCTAssertTrue(world.controller.isGrounded)
        XCTAssertTrue(world.controller.ground?.node === ground)
        assertPosition(world.feet, Vector3(0, 0.01, 0), accuracy: 1e-4)
        assertPosition(world.controller.velocity, .zero, accuracy: 0)
        assertPosition(world.controller.ground?.normal ?? .zero, Vector3(0, 1, 0))
    }

    func testWalkingOnFlatGroundCoversSpeedTimesTime() {
        let world = CharacterWorld(controller: instantController(), at: Vector3(0, 0.01, 0))
        world.addPlane()
        world.step()

        world.walk(east, for: 60) { XCTAssertTrue(world.controller.isGrounded) }
        assertPosition(world.feet, Vector3(4, 0.01, 0), accuracy: 1e-4)

        world.walk(CharacterMovementIntent(direction: Vector3(0, 0, -0.5), isSprinting: true), for: 30)
        assertPosition(world.feet, Vector3(4, 0.01, -1.75), accuracy: 1e-4, "half intent at sprint speed 7 for 0.5 s")
    }

    func testAccelerationRampsUpAndBrakesAtTheConfiguredRate() {
        // 40 m/s² at 60 Hz changes the speed by 2/3 m/s per step: 6 steps to reach 4 m/s.
        let world = CharacterWorld(at: Vector3(0, 0.01, 0))
        world.addPlane()
        world.step()

        world.walk(east, for: 60)
        XCTAssertEqual(world.controller.velocity.x, 4, accuracy: 1e-5)
        // (2/3 + 4/3 + ... + 10/3) + 55 × 4, all over 60.
        XCTAssertEqual(world.feet.x, 230.0 / 60.0, accuracy: 1e-4)

        world.walk(.idle, for: 10)
        XCTAssertEqual(world.controller.velocity.x, 0, accuracy: 1e-5)
        XCTAssertEqual(world.feet.x, 240.0 / 60.0, accuracy: 1e-4, "braking adds (10/3 + ... + 2/3) / 60")
    }

    func testCharacterMovesBeforeComponentsSoTheyReadTheFinalPose() {
        let world = CharacterWorld(controller: instantController(), at: Vector3(0, 0.01, 0))
        world.addPlane()
        let recorder = PoseRecorder(watching: world.body)
        let observer = Node(name: "Observer")
        observer.addComponent(recorder)
        world.scene.root.addChild(observer)
        world.step()

        world.walk(east, for: 5) {
            XCTAssertEqual(recorder.positions.last, world.feet, "a component sees the pose of the same step")
        }
        XCTAssertEqual(recorder.positions.count, 6)
    }

    // MARK: - Slopes

    func testWalksUpAWalkableSlopeAtUnchangedHorizontalSpeed() throws {
        let angle: Float = .pi / 6
        let world = CharacterWorld(controller: instantController(), at: Vector3(0, 0.01, 0))
        world.addPlane()
        let ramp = try world.addRamp("Ramp", startX: 1, angle: angle, height: 1.5, halfWidth: 2)
        world.step()

        world.walk(east, for: 45) { XCTAssertTrue(world.controller.isGrounded) }

        // The bottom sphere rests 1 cm off the slope: (r + offset + sin30·(x - 1)) / cos30 - r.
        let expectedHeight = (0.31 + sin(angle) * 2) / cos(angle) - 0.3
        assertPosition(world.feet, Vector3(3, expectedHeight, 0), accuracy: 2e-3)
        XCTAssertTrue(world.controller.ground?.node === ramp)
        assertPosition(world.controller.ground?.normal ?? .zero, Vector3(-sin(angle), cos(angle), 0), accuracy: 1e-4)
    }

    func testAnUnwalkableSlopeStopsAWalkerAtItsFoot() throws {
        let angle: Float = .pi / 3
        let world = CharacterWorld(controller: instantController(), at: Vector3(0, 0.01, 0))
        world.addPlane()
        try world.addRamp("Steep", startX: 1, angle: angle, height: 2, halfWidth: 2)
        world.step()

        world.walk(east, for: 60) {
            XCTAssertTrue(world.controller.isGrounded, "the floor keeps carrying the walker")
            XCTAssertLessThan(world.feet.y, 0.0101, "never lifted onto the slope")
        }
        // Stopped with the bottom sphere 1 cm off the slope: -sin60·(x - 1) + cos60·0.31 = 0.31.
        let expectedX = 1 + (cos(angle) * 0.31 - 0.31) / sin(angle)
        assertPosition(world.feet, Vector3(expectedX, 0.01, 0), accuracy: 1e-3)
        let settled = world.trajectory.suffix(30)
        XCTAssertEqual(settled.map(\.x).max()! - settled.map(\.x).min()!, 0, accuracy: 1e-5, "no creeping or jitter")
    }

    func testACharacterOnAnUnwalkableSlopeSlidesOffIt() throws {
        // Dropped onto the middle of a 60° face, far from the wedge's ridge at x = 3.31.
        let world = CharacterWorld(at: Vector3(2, 2.5, 0))
        world.addPlane()
        let steep = try world.addRamp("Steep", startX: 1, angle: .pi / 3, height: 4, halfWidth: 2)
        var touchedSlope = false
        var previousHeight = world.feet.y

        world.step(180) {
            if world.controller.ground?.node === steep {
                touchedSlope = true
                XCTAssertFalse(world.controller.isGrounded, "a 60° slope never holds the character")
            }
            XCTAssertLessThanOrEqual(world.feet.y, previousHeight + 1e-6)
            previousHeight = world.feet.y
        }

        XCTAssertTrue(touchedSlope)
        XCTAssertTrue(world.controller.isGrounded)
        XCTAssertEqual(world.feet.y, 0.01, accuracy: 1e-3, "slid down to the floor")
        XCTAssertLessThan(world.feet.x, 0.83, "left the slope toward -x")
        XCTAssertEqual(world.controller.velocity.x, 0, "and braked to a stop")
    }

    // MARK: - Steps

    func testClimbsAStepAtTheStepHeight() {
        let world = CharacterWorld(controller: instantController(), at: Vector3(0, 0.01, 0))
        world.addPlane()
        let step = world.addBox("Step", from: Vector3(1, 0, -1), to: Vector3(6, 0.3, 1))
        world.step()

        world.walk(east, for: 45)

        XCTAssertTrue(world.controller.isGrounded)
        XCTAssertTrue(world.controller.ground?.node === step)
        XCTAssertEqual(world.feet.y, 0.31, accuracy: 1e-3, "standing on the step's top")
        XCTAssertGreaterThan(world.feet.x, 2.9, "climbing cost at most a few centimeters of the 3 m walked")
        XCTAssertLessThanOrEqual(world.feet.x, 3 + 1e-4)
        let rises = zip(world.trajectory, world.trajectory.dropFirst()).map { $1.y - $0.y }
        XCTAssertLessThanOrEqual(rises.max()!, 0.3 + 1e-3, "no single step lifts more than the step height")
    }

    func testIsBlockedByALedgeAboveTheStepHeight() {
        let world = CharacterWorld(controller: instantController(), at: Vector3(0, 0.01, 0))
        world.addPlane()
        world.addBox("Ledge", from: Vector3(1, 0, -1), to: Vector3(6, 0.32, 1))
        world.step()

        world.walk(east, for: 45) { XCTAssertTrue(world.controller.isGrounded) }

        assertPosition(world.feet, Vector3(0.69, 0.01, 0), accuracy: 1e-3)
        XCTAssertEqual(world.controller.velocity.x, 0, "the ledge cancels the velocity into it")
    }

    func testClimbsAFlightOfStairs() {
        let world = CharacterWorld(controller: instantController(), at: Vector3(0, 0.01, 0))
        world.addPlane()
        for index in 0..<5 {
            world.addBox(
                "Stair\(index)",
                from: Vector3(1 + 0.4 * Float(index), 0, -1),
                to: Vector3(6, 0.2 * Float(index + 1), 1)
            )
        }
        world.step()

        world.walk(east, for: 60)

        XCTAssertTrue(world.controller.isGrounded)
        XCTAssertEqual(world.controller.ground?.node.name, "Stair4")
        XCTAssertEqual(world.feet.y, 1.01, accuracy: 1e-3)
        XCTAssertGreaterThan(world.feet.x, 3.8)
    }

    func testStaysGroundedWalkingDownAWalkableSlope() throws {
        let angle: Float = .pi / 6
        let world = CharacterWorld(controller: instantController(), at: Vector3(3, 1.5, 0))
        world.addPlane()
        try world.addRamp("Ramp", startX: 1, angle: angle, height: 1.5, halfWidth: 2)
        world.step(30)
        XCTAssertTrue(world.controller.isGrounded)
        XCTAssertEqual(world.feet.y, (0.31 + sin(angle) * 2) / cos(angle) - 0.3, accuracy: 2e-3)

        // Without the ground snap, 4 m/s of horizontal motion would leave the slope and fall.
        world.walk(CharacterMovementIntent(direction: Vector3(-1, 0, 0)), for: 40) {
            XCTAssertTrue(world.controller.isGrounded)
        }
        assertPosition(world.feet, Vector3(3 - 40 * 4 / 60, 0.01, 0), accuracy: 2e-3)
        XCTAssertEqual(world.controller.ground?.node.name, "Ground")
    }

    func testWalksOffALowLedgeOntoTheFloorBelow() {
        let world = CharacterWorld(controller: instantController(), at: Vector3(0, 0.31, 0))
        world.addPlane()
        world.addBox("Upper", from: Vector3(-2, 0, -1), to: Vector3(1, 0.3, 1))
        world.step()
        XCTAssertTrue(world.controller.isGrounded)

        // The rounded bottom rolls over the edge, then the capsule drops the rest of the way.
        var airborneSteps = 0
        world.walk(east, for: 30) {
            if !world.controller.isGrounded { airborneSteps += 1 }
            XCTAssertLessThanOrEqual(world.penetrationDepth(), 0)
        }
        XCTAssertLessThanOrEqual(airborneSteps, 15)
        XCTAssertTrue(world.controller.isGrounded)
        XCTAssertEqual(world.controller.ground?.node.name, "Ground")
        assertPosition(world.feet, Vector3(2, 0.01, 0), accuracy: 2e-2)
    }

    func testFallsOffALedgeHigherThanTheStepHeight() {
        let world = CharacterWorld(controller: instantController(), at: Vector3(4, 0.61, 0))
        world.addPlane()
        world.addBox("Ledge", from: Vector3(3, 0, -1), to: Vector3(6, 0.6, 1))
        world.step()
        XCTAssertTrue(world.controller.isGrounded)

        // Off the edge at x = 6 after 0.5 s, then about 0.3 s of free fall.
        var wasAirborne = false
        world.walk(east, for: 60) { if !world.controller.isGrounded { wasAirborne = true } }
        XCTAssertTrue(wasAirborne, "a 0.6 m drop is a fall, not a snap")
        XCTAssertTrue(world.controller.isGrounded)
        XCTAssertEqual(world.feet.y, 0.01, accuracy: 1e-3)
    }

    // MARK: - Jumping

    func testJumpReachesTheJumpHeightAndLandsAgain() {
        let world = CharacterWorld(at: Vector3(0, 0.01, 0))
        world.addPlane()
        world.step()

        world.controller.movementIntent = CharacterMovementIntent(jumpRequested: true)
        var apex: Float = 0
        var airborneSteps = 0
        world.step(90) {
            apex = max(apex, world.feet.y)
            if !world.controller.isGrounded { airborneSteps += 1 }
        }

        // Semi-implicit Euler at 60 Hz lands within one step's rise of the 1 m apex.
        XCTAssertEqual(apex - 0.01, 1, accuracy: 0.08)
        XCTAssertLessThanOrEqual(apex - 0.01, 1)
        // Flight time 2·√(2h/g) = 0.903 s ≈ 54 steps.
        XCTAssertEqual(Float(airborneSteps), 54, accuracy: 2)
        XCTAssertTrue(world.controller.isGrounded)
        XCTAssertFalse(world.controller.movementIntent.jumpRequested, "the step consumed the request")
        XCTAssertEqual(world.feet.y, 0.01, accuracy: 1e-3)
    }

    func testCeilingStopsAJumpAndTheCharacterFallsBack() {
        let world = CharacterWorld(at: Vector3(0, 0.01, 0))
        world.addPlane()
        let ceiling = world.addBox("Ceiling", from: Vector3(-2, 2.3, -2), to: Vector3(2, 3, 2))
        world.step()

        world.controller.movementIntent = CharacterMovementIntent(jumpRequested: true)
        var apex: Float = 0
        var airborneSteps = 0
        var hitCeiling = false
        world.step(90) {
            apex = max(apex, world.feet.y)
            if !world.controller.isGrounded { airborneSteps += 1 }
            if let contact = world.controller.lastMove?.contacts.first(where: { $0.node === ceiling }) {
                hitCeiling = true
                assertPosition(contact.normal, Vector3(0, -1, 0))
                XCTAssertLessThanOrEqual(world.controller.velocity.y, 0, "the ceiling cancels the rise")
            }
            XCTAssertLessThanOrEqual(world.penetrationDepth(), 0)
        }

        XCTAssertTrue(hitCeiling)
        // The head stops 1 cm under the ceiling at 2.3 m: feet at 2.3 - 1.8 - 0.01.
        XCTAssertEqual(apex, 0.49, accuracy: 1e-3)
        // Falling back from 0.49 m takes √(2·0.48/g) ≈ 0.31 s; well under the free 54 steps.
        XCTAssertLessThan(airborneSteps, 40)
        XCTAssertTrue(world.controller.isGrounded)
        XCTAssertEqual(world.feet.y, 0.01, accuracy: 1e-3)
    }

    func testAnUpwardVelocityLaunchesAGroundedCharacter() {
        let world = CharacterWorld(at: Vector3(0, 0.01, 0))
        world.addPlane()
        world.step()

        world.controller.velocity = Vector3(0, 5, 0)
        world.step()
        XCTAssertFalse(world.controller.isGrounded)
        XCTAssertEqual(world.feet.y, 0.01 + (5 - 9.81 / 60) / 60, accuracy: 1e-5)
    }

    // MARK: - Walls

    func testSlidesAlongAWallAtAShallowAngle() {
        let angle: Float = 10 * .pi / 180
        let world = CharacterWorld(controller: instantController(), at: Vector3(0, 0.01, 0.31))
        world.addPlane()
        let wall = world.addBox("Wall", from: Vector3(-10, 0, -1), to: Vector3(10, 3, 0))
        world.step()

        let intoWall = CharacterMovementIntent(direction: Vector3(cos(angle), 0, -sin(angle)))
        world.walk(intoWall, for: 60) {
            XCTAssertGreaterThanOrEqual(world.feet.z, 0.3, "never inside the wall")
            XCTAssertTrue(world.controller.lastMove?.contacts.contains { $0.node === wall } ?? false)
        }

        // The into-wall part is removed; the along-wall part, 4·cos10°, carries on for 1 s.
        assertPosition(world.feet, Vector3(4 * cos(angle), 0.01, 0.31), accuracy: 1e-3)
        XCTAssertEqual(world.controller.velocity.x, 4 * cos(angle), accuracy: 1e-4)
        XCTAssertEqual(world.controller.velocity.z, 0, accuracy: 1e-4)
    }

    func testRestsInAnInsideCornerWithoutJitter() {
        let world = CharacterWorld(controller: instantController(), at: Vector3(1, 0.01, 1))
        world.addPlane()
        world.addBox("WallX", from: Vector3(-1, 0, -5), to: Vector3(0, 3, 5))
        world.addBox("WallZ", from: Vector3(-5, 0, -1), to: Vector3(5, 3, 0))
        world.step()

        let intoCorner = CharacterMovementIntent(direction: Vector3(-1, 0, -1))
        world.walk(intoCorner, for: 120)

        assertPosition(world.feet, Vector3(0.31, 0.01, 0.31), accuracy: 2e-3)
        let settled = Array(world.trajectory.suffix(60))
        for (previous, next) in zip(settled, settled.dropFirst()) {
            XCTAssertEqual((next - previous).length(), 0, accuracy: 1e-6, "held still in the corner")
        }
        XCTAssertEqual(world.penetrationDepth(), 0)
    }

    func testDoesNotTunnelThroughAThinWallAtSprintSpeed() {
        // 60 m/s is 1 m per step: farther than the 0.1 m wall plus the 0.6 m capsule.
        let world = CharacterWorld(controller: instantController(walkSpeed: 60, sprintSpeed: 60), at: Vector3(0, 0.01, 0))
        world.addPlane()
        world.addBox("Wall", from: Vector3(5, 0, -5), to: Vector3(5.1, 3, 5))
        world.step()

        world.walk(CharacterMovementIntent(direction: Vector3(1, 0, 0), isSprinting: true), for: 30) {
            XCTAssertLessThanOrEqual(world.feet.x, 4.7 + 1e-4)
        }
        assertPosition(world.feet, Vector3(4.69, 0.01, 0), accuracy: 1e-3)
    }

    // MARK: - Depenetration

    func testStartingInsideABoxPushesOutAlongTheShortestWay() throws {
        let world = CharacterWorld(at: Vector3(-0.2, 0.01, 0))
        world.addPlane()
        world.addBox("Box", from: Vector3(0, 0, -1), to: Vector3(1, 2, 1))
        XCTAssertEqual(world.penetrationDepth(), 0.1, accuracy: 1e-5)

        world.step()

        let move = try XCTUnwrap(world.controller.lastMove)
        assertPosition(move.depenetration, Vector3(-0.11, 0, 0), accuracy: 1e-4)
        XCTAssertFalse(move.isPenetrating)
        XCTAssertEqual(world.feet.x, -0.31, accuracy: 1e-4)
        XCTAssertEqual(world.penetrationDepth(), 0)
    }

    func testStartingBelowTheGroundRisesOntoIt() {
        let world = CharacterWorld(at: Vector3(0, -0.25, 0))
        world.addPlane()

        world.step()

        XCTAssertTrue(world.controller.isGrounded)
        XCTAssertEqual(world.controller.lastMove?.depenetration.y ?? 0, 0.26, accuracy: 1e-4)
        XCTAssertEqual(world.feet.y, 0.01, accuracy: 3e-3)
        XCTAssertGreaterThanOrEqual(world.feet.y, 0)
    }

    // MARK: - Dynamic bodies

    func testPushesADynamicBodyItWalksInto() {
        let (world, crate) = pushWorld(maximumPushForce: 100)

        world.walk(east, for: 120) {
            XCTAssertLessThanOrEqual(world.penetrationDepth(), 0)
            XCTAssertGreaterThanOrEqual(crate.position.x - 0.25 - world.feet.x, 0.3 - 1e-3, "the crate stays ahead")
        }

        // Contact after (1.75 - 0.31) / 2 = 0.72 s. Floor friction slows the crate between pushes,
        // so for the remaining 1.28 s the walker moves at the crate's pace, a little under 2 m/s.
        XCTAssertGreaterThan(crate.position.x - 2, 2)
        XCTAssertEqual(crate.position.z, 0, accuracy: 0.02)
        XCTAssertGreaterThan(world.feet.x, 1.44 + 0.8 * 2 * 1.28)
        XCTAssertLessThan(world.feet.x, 4)
        XCTAssertEqual(crate.position.x - world.feet.x, 0.56, accuracy: 0.1, "walker and crate stay together")
    }

    func testDoesNotPushWhenPushingIsOff() {
        let (world, crate) = pushWorld(maximumPushForce: 0)

        world.walk(east, for: 120)

        XCTAssertEqual(crate.position.x, 2, accuracy: 1e-3)
        XCTAssertEqual(world.feet.x, 1.75 - 0.31, accuracy: 1e-3, "blocked by the crate")
    }

    // MARK: - Intent, state and system

    func testIntentIsLatchedAndAJumpRequestIsConsumedOnce() {
        let world = CharacterWorld(controller: instantController(), at: Vector3(0, 0.01, 0))
        world.addPlane()
        world.step()

        world.controller.movementIntent = CharacterMovementIntent(direction: Vector3(1, 0, 0), jumpRequested: true)
        var takeOffs = 0
        var wasGrounded = true
        world.step(150) {
            if wasGrounded, !world.controller.isGrounded { takeOffs += 1 }
            wasGrounded = world.controller.isGrounded
        }

        XCTAssertEqual(takeOffs, 1, "one request, one jump")
        XCTAssertEqual(world.feet.x, 10, accuracy: 1e-3, "the latched direction kept walking for 2.5 s")
    }

    func testDisabledControllerAndTeleport() {
        let world = CharacterWorld(controller: instantController(), at: Vector3(0, 0.01, 0))
        world.addPlane()
        world.step()

        let rest = world.feet
        world.controller.isEnabled = false
        world.walk(east, for: 10)
        assertPosition(world.feet, rest, accuracy: 0)

        world.controller.isEnabled = true
        world.controller.movementIntent = .idle
        world.controller.teleport(to: Vector3(5, 2, 5))
        XCTAssertFalse(world.controller.isGrounded)
        assertPosition(world.controller.velocity, .zero, accuracy: 0)
        world.step(60)
        assertPosition(world.feet, Vector3(5, 0.01, 5), accuracy: 1e-3)
    }

    func testSystemMovesControllersAddedAfterTheFirstStep() {
        let world = CharacterWorld(controller: instantController(), at: Vector3(0, 0.01, 0))
        world.addPlane()
        world.step()

        let second = Node(name: "Second")
        second.position = Vector3(3, 1, 0)
        second.addComponent(CharacterControllerComponent())
        world.scene.root.addChild(second)
        world.step(60)

        XCTAssertEqual(second.position.y, 0.01, accuracy: 1e-3, "the new character fell and landed")
    }

    func testOwnColliderIsIgnoredAndMatchesTheMover() throws {
        let world = CharacterWorld(controller: instantController(), at: Vector3(0, 0.01, 0))
        world.addPlane()
        let collider = world.controller.makeCollider()
        world.body.addComponent(collider)
        world.step()

        world.walk(east, for: 30)

        XCTAssertEqual(world.feet.x, 2, accuracy: 1e-4, "the character's own capsule never blocks it")
        XCTAssertEqual(collider.shape, .capsule(radius: 0.3, height: 1.8))
        assertPosition(collider.center, Vector3(0, 0.9, 0), accuracy: 0)
    }

    func testMoverRejectsNonFiniteInput() {
        let world = CharacterWorld(at: Vector3(0, 0.01, 0))
        world.addPlane()
        let query = PhysicsQuery(scene: world.scene)
        let mover = CharacterMover()

        let result = mover.move(from: Vector3(0, 0.01, 0), by: Vector3(.nan, 0, 0), ground: nil, in: query)
        assertPosition(result.position, Vector3(0, 0.01, 0), accuracy: 0)
        XCTAssertTrue(result.contacts.isEmpty)
        XCTAssertNil(mover.probeGround(at: Vector3(0, 0.01, 0), distance: .infinity, in: query))
    }

    // MARK: - Fixtures

    /// A 2 kg, 0.5 m crate resting at x = 2 on a solver floor, and a 2 m/s walker with a collider
    /// on a kinematic body at the origin.
    private func pushWorld(maximumPushForce: Float) -> (CharacterWorld, Node) {
        let controller = CharacterControllerComponent(
            walkSpeed: 2, acceleration: .infinity, maximumPushForce: maximumPushForce
        )
        let world = CharacterWorld(controller: controller, at: Vector3(0, 0.01, 0))
        world.body.addComponent(controller.makeCollider())
        world.body.addComponent(RigidBodyComponent(bodyType: .kinematic))
        world.addPlane()
        world.scene.addSystem(PhysicsSystem())
        let crate = world.add("Crate", .box(size: Vector3(0.5, 0.5, 0.5)), at: Vector3(2, 0.25, 0))
        crate.addComponent(RigidBodyComponent(bodyType: .dynamic, mass: 2))
        world.step()
        return (world, crate)
    }
}

/// Records a watched node's world position whenever components update.
@MainActor
private final class PoseRecorder: Component {
    weak var node: Node?
    private weak var watched: Node?
    private(set) var positions: [Vector3] = []

    init(watching node: Node) {
        watched = node
    }

    func update(deltaTime: Float) {
        if let watched { positions.append(watched.worldPosition) }
    }
}
