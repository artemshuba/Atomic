import XCTest
import AtomicBase
@testable import AtomicGravity

/// Seeded random walks over mixed static geometry never leave the
/// capsule penetrating beyond tolerance or below the floor, and identical inputs replay
/// bit-identically under a fixed step.
@MainActor
final class CharacterControllerPropertyTests: XCTestCase {
    /// Deepest overlap allowed after any step.
    private let penetrationTolerance: Float = 1e-3

    func testSeededWalksOverMixedGeometryNeverPenetrateOrFallThrough() throws {
        var touchedBySomeSeed: Set<String> = []
        var obstacles: Set<String> = []
        for seed: UInt64 in [1, 7, 42, 1_234, 2_026, 31_337] {
            let run = try ArenaRun(seed: seed)
            var deepest: Float = 0
            var lowest = Float.greatestFiniteMagnitude
            var highest: Float = 0
            var groundedSteps = 0
            var touched: Set<String> = []

            for _ in 0..<3_000 {
                run.step()
                let feet = run.world.feet
                XCTAssertTrue(feet.x.isFinite && feet.y.isFinite && feet.z.isFinite, "seed \(seed)")
                deepest = max(deepest, run.world.penetrationDepth())
                lowest = min(lowest, feet.y)
                highest = max(highest, feet.y)
                if run.world.controller.isGrounded { groundedSteps += 1 }
                for contact in run.world.controller.lastMove?.contacts ?? [] { touched.insert(contact.node.name) }
                if let ground = run.world.controller.ground { touched.insert(ground.node.name) }
                // The walls' inner faces are at ±12, so the 0.3 m capsule's feet stay within ±11.7.
                XCTAssertLessThanOrEqual(abs(feet.x), 11.7 + penetrationTolerance, "seed \(seed): inside the walls")
                XCTAssertLessThanOrEqual(abs(feet.z), 11.7 + penetrationTolerance, "seed \(seed): inside the walls")
            }

            XCTAssertLessThanOrEqual(deepest, penetrationTolerance, "seed \(seed)")
            XCTAssertGreaterThanOrEqual(lowest, -1e-3, "seed \(seed): never below the mesh floor")
            XCTAssertGreaterThan(highest, 0.5, "seed \(seed): climbed or jumped onto something")
            XCTAssertGreaterThan(groundedSteps, 2_000, "seed \(seed): mostly walking, not stuck in the air")
            XCTAssertGreaterThanOrEqual(touched.subtracting(["MeshFloor"]).count, 3, "seed \(seed): met obstacles \(touched.sorted())")
            touchedBySomeSeed.formUnion(touched)
            obstacles = Set(run.world.scene.root.children.map(\.name)).subtracting(["Character", "Ground"])
        }
        XCTAssertEqual(touchedBySomeSeed.sorted(), obstacles.sorted(), "the seeds together touch every piece of geometry")
    }

    func testIdenticalInputsReplayBitIdentically() throws {
        func record() throws -> [UInt32] {
            let run = try ArenaRun(seed: 99)
            var bits: [UInt32] = []
            for _ in 0..<1_500 {
                run.step()
                let feet = run.world.feet
                let velocity = run.world.controller.velocity
                bits += [feet.x, feet.y, feet.z, velocity.x, velocity.y, velocity.z].map(\.bitPattern)
            }
            return bits
        }

        let first = try record()
        let second = try record()
        XCTAssertEqual(first.count, 9_000)
        XCTAssertEqual(first, second)
    }
}

/// A walled 23 m arena on a triangle-mesh floor with stairs, walkable and steep ramps, boxes above
/// and below the step height, a low ceiling, a sphere, a lying capsule and a pillar, crossed by a
/// character under seeded random intents. A plane 5 m below catches a fall through the floor.
@MainActor
private final class ArenaRun {
    let world: CharacterWorld
    private var generator: SeededGenerator
    private var heading = CharacterMovementIntent.idle
    private var stepsUntilChange = 0

    init(seed: UInt64) throws {
        generator = SeededGenerator(seed: seed)
        world = CharacterWorld(at: Vector3(0, 0.5, 0))
        world.addPlane(height: -5)
        try world.addMeshFloor(halfSize: 12, cells: 6)
        world.addBox("WallEast", from: Vector3(12, 0, -12.5), to: Vector3(12.5, 3, 12.5))
        world.addBox("WallWest", from: Vector3(-12.5, 0, -12.5), to: Vector3(-12, 3, 12.5))
        world.addBox("WallNorth", from: Vector3(-12, 0, -12.5), to: Vector3(12, 3, -12))
        world.addBox("WallSouth", from: Vector3(-12, 0, 12), to: Vector3(12, 3, 12.5))
        for index in 0..<4 {
            world.addBox(
                "Stair\(index)",
                from: Vector3(3 + 0.5 * Float(index), 0, -2),
                to: Vector3(5.5, 0.2 * Float(index + 1), 2)
            )
        }
        try world.addRamp("Ramp", startX: -8, angle: 25 * .pi / 180, height: 1.2, halfWidth: 1.5, centerZ: 6)
        try world.addRamp("SteepRamp", startX: -3, angle: .pi / 3, height: 1.5, halfWidth: 1.5, centerZ: -6)
        world.addBox("Kerb", from: Vector3(1, 0, -1), to: Vector3(2, 0.15, 1))
        world.addBox("Block", from: Vector3(-2, 0, 2), to: Vector3(-1, 0.5, 3))
        world.addBox("Pillar", from: Vector3(6, 0, 6), to: Vector3(7, 3, 7))
        world.addBox("Ceiling", from: Vector3(6, 2.2, -10), to: Vector3(10, 2.5, -6))
        world.add("Boulder", .sphere(radius: 0.7), at: Vector3(0, 0.4, -3))
        world.add(
            "Log", .capsule(radius: 0.4, height: 3), at: Vector3(0, 0.3, 8),
            orientation: Quaternion(axis: Vector3(0, 0, 1), angle: .pi / 2)
        )
    }

    /// One fixed step under the current random intent; a new heading, speed and sprint state every
    /// 10–59 steps, and a jump request on about one step in 200.
    func step() {
        if stepsUntilChange == 0 {
            let angle = generator.unit() * 2 * .pi
            let magnitude: Float = generator.unit() < 0.15 ? 0 : 0.5 + 0.5 * generator.unit()
            heading = CharacterMovementIntent(
                direction: Vector3(cos(angle), 0, sin(angle)) * magnitude,
                isSprinting: generator.unit() < 0.3
            )
            stepsUntilChange = 10 + Int(generator.next() % 50)
        }
        stepsUntilChange -= 1
        var intent = heading
        intent.jumpRequested = generator.unit() < 0.005
        intent.isJumpHeld = intent.jumpRequested
        world.controller.movementIntent = intent
        world.step()
    }
}
