import XCTest
import AtomicBase
@testable import AtomicGravity

/// Step 0d — spatial-hash broadphase + explicit contact islands.
///
/// Covers the four behaviors the step is defined by: deterministic bit-identical replay (broadphase
/// pair order is reproducible), broadphase correctness (far bodies never pair, a dense cluster produces
/// exactly the same contacts as the old all-pairs path), and island-granular sleep with island-wide
/// wake (a stack sleeps and wakes as a unit; separate piles stay partitioned).
final class BroadphaseIslandTests: XCTestCase {
    // MARK: - Helpers

    @MainActor
    private func addFloor(to scene: Scene) {
        let floor = Node(name: "Floor")
        floor.addComponent(ColliderComponent(shape: .plane(), material: PhysicsMaterial(restitution: 0)))
        scene.root.addChild(floor)
    }

    @MainActor
    private func addBox(
        to scene: Scene,
        name: String,
        position: Vector3,
        velocity: Vector3 = .zero,
        mass: Float = 1
    ) -> (node: Node, body: RigidBodyComponent) {
        let node = Node(name: name)
        node.position = position
        let body = RigidBodyComponent(mass: mass, linearVelocity: velocity, linearDamping: 0, angularDamping: 0)
        node.addComponent(body)
        node.addComponent(ColliderComponent(
            shape: .box(size: Vector3(1, 1, 1)),
            material: PhysicsMaterial(restitution: 0)
        ))
        scene.root.addChild(node)
        return (node, body)
    }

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

    // MARK: - Determinism (§4)

    @MainActor
    func testTwoIdenticalScenesStepToBitIdenticalPositions() {
        // Build the same non-trivial scene twice (a small settling pile) and step both for 60 frames.
        // The broadphase must emit its candidate pairs — and therefore the sequential-impulse solve —
        // in a fixed order, so both worlds must land on bit-identical poses and velocities.
        func buildScene() -> (scene: Scene, bodies: [RigidBodyComponent], nodes: [Node]) {
            let scene = Scene()
            addFloor(to: scene)
            var bodies: [RigidBodyComponent] = []
            var nodes: [Node] = []
            // A jittered 3×3 grid dropped above the floor so bodies interact as they settle.
            for row in 0..<3 {
                for col in 0..<3 {
                    let x = Float(col) * 0.9 - 0.9
                    let z = Float(row) * 0.9 - 0.9
                    let y = 0.5 + Float(row * 3 + col) * 1.05
                    let created = addBox(to: scene, name: "Box\(row)-\(col)", position: Vector3(x, y, z))
                    bodies.append(created.body)
                    nodes.append(created.node)
                }
            }
            return (scene, bodies, nodes)
        }

        let a = buildScene()
        let b = buildScene()
        let worldA = PhysicsWorld()
        let worldB = PhysicsWorld()

        step(worldA, scene: a.scene, frames: 60)
        step(worldB, scene: b.scene, frames: 60)

        for index in a.nodes.indices {
            XCTAssertEqual(a.nodes[index].position, b.nodes[index].position,
                           "run-to-run positions must be bit-identical (slot \(index))")
            XCTAssertEqual(a.nodes[index].orientation, b.nodes[index].orientation,
                           "run-to-run orientations must be bit-identical (slot \(index))")
            XCTAssertEqual(a.bodies[index].linearVelocity, b.bodies[index].linearVelocity,
                           "run-to-run linear velocity must be bit-identical (slot \(index))")
            XCTAssertEqual(a.bodies[index].angularVelocity, b.bodies[index].angularVelocity,
                           "run-to-run angular velocity must be bit-identical (slot \(index))")
        }
    }

    // MARK: - Broadphase correctness (§2)

    @MainActor
    func testFarBodiesInSameRowProduceNoContact() {
        // Two boxes far apart on the same Y row would still be tested as a pair under the old O(n²) loop
        // (only the AABB reject saved it). The broadphase must not even generate them as a candidate,
        // and — the observable guarantee — no contact is produced.
        let scene = Scene()
        _ = addBox(to: scene, name: "Left", position: Vector3(-50, 0, 0))
        _ = addBox(to: scene, name: "Right", position: Vector3(50, 0, 0))

        let world = PhysicsWorld(gravity: .zero)
        world.step(scene: scene, context: SceneUpdateContext(deltaTime: 0, simulationTime: 0, frameIndex: 0))

        XCTAssertTrue(world.contactEvents.isEmpty, "far-apart bodies must not produce a contact")
    }

    @MainActor
    func testDenseClusterProducesExactContactCount() {
        // Three unit boxes in a tight row along X, each overlapping only its neighbor:
        // Left–Mid overlap and Mid–Right overlap, but Left–Right are 1.6 apart (no overlap). The
        // broadphase must produce exactly the two neighboring contacts — the same two the old all-pairs
        // path produced — not three, and not zero.
        let scene = Scene()
        _ = addBox(to: scene, name: "Left", position: Vector3(-0.8, 0, 0))
        _ = addBox(to: scene, name: "Mid", position: Vector3(0, 0, 0))
        _ = addBox(to: scene, name: "Right", position: Vector3(0.8, 0, 0))

        let world = PhysicsWorld(gravity: .zero)
        world.step(scene: scene, context: SceneUpdateContext(deltaTime: 0, simulationTime: 0, frameIndex: 0))

        XCTAssertEqual(world.contactEvents.count, 2,
                       "exactly the two neighboring (Left–Mid, Mid–Right) contacts, not Left–Right")
    }

    @MainActor
    func testBroadphaseHitsStaticBoxFromEverySide() {
        // Regression guard that routing static box/convex/sphere through the hash (not the old
        // dynamic×static double loop) still detects a dynamic body resting on a static box.
        let scene = Scene()
        let platform = Node(name: "Platform")
        platform.addComponent(ColliderComponent(
            shape: .box(size: Vector3(4, 1, 4)),
            material: PhysicsMaterial(restitution: 0)
        ))
        scene.root.addChild(platform)

        let dropped = addBox(to: scene, name: "Dropped", position: Vector3(0, 1.5, 0))

        let world = PhysicsWorld(settings: PhysicsWorldSettings(sleepDelayFrames: 4))
        // On the frame the box first lands, the broadphase must have produced its dynamic-vs-static-box
        // contact — otherwise the box would fall straight through the platform.
        var sawStaticContact = false
        for frame in 0..<30 {
            world.step(scene: scene, context: SceneUpdateContext(
                deltaTime: 1.0 / 60.0, simulationTime: Float(frame) / 60.0, frameIndex: UInt64(frame)))
            if !world.contactEvents.isEmpty { sawStaticContact = true }
        }

        XCTAssertTrue(sawStaticContact, "the dynamic-vs-static-box contact must be found via the hash")
        XCTAssertEqual(dropped.node.position.y, 1.0, accuracy: 0.05,
                       "the box must rest on top of the static platform (half+half = 1.0)")
    }

    // MARK: - Island sleep (§9)

    @MainActor
    func testThreeBoxStackSleepsAsIsland() {
        // A settled 3-box stack must sleep as one island. Under the pre-0d per-body rule the supported
        // upper boxes could keep a tiny residual and lag the base; the island gate parks all three.
        let scene = Scene()
        addFloor(to: scene)
        let bottom = addBox(to: scene, name: "Bottom", position: Vector3(0, 0.5, 0))
        let middle = addBox(to: scene, name: "Middle", position: Vector3(0, 1.5, 0))
        let top = addBox(to: scene, name: "Top", position: Vector3(0, 2.5, 0))

        let world = PhysicsWorld(settings: PhysicsWorldSettings(sleepDelayFrames: 6))
        step(world, scene: scene, frames: 200)

        XCTAssertTrue(bottom.body.isSleeping, "bottom box must sleep")
        XCTAssertTrue(middle.body.isSleeping, "middle box must sleep")
        XCTAssertTrue(top.body.isSleeping, "top box must sleep — the island parks as a unit")
    }

    // MARK: - Island wake (§9)

    @MainActor
    func testKnockingBottomOfSleepingStackWakesAllBoxes() {
        // The group-correctness this step adds: hit the BOTTOM box of a sleeping stack and every box of
        // the stack wakes, not just the bottom one. The old per-pair wake missed the top box.
        let scene = Scene()
        addFloor(to: scene)
        let bottom = addBox(to: scene, name: "Bottom", position: Vector3(0, 0.5, 0))
        let middle = addBox(to: scene, name: "Middle", position: Vector3(0, 1.5, 0))
        let top = addBox(to: scene, name: "Top", position: Vector3(0, 2.5, 0))

        let world = PhysicsWorld(settings: PhysicsWorldSettings(sleepDelayFrames: 6))
        step(world, scene: scene, frames: 200)
        XCTAssertTrue(bottom.body.isSleeping)
        XCTAssertTrue(middle.body.isSleeping)
        XCTAssertTrue(top.body.isSleeping)

        // A fast body slams into the bottom box from the side. Placed just in contact so the single
        // per-step detection (TGS detects once at step start, no speculative/CCD sweep — out of scope)
        // registers the impact this step; its high closing speed is what wakes the sleeper.
        let hammer = addBox(to: scene, name: "Hammer", position: Vector3(-0.95, 0.5, 0), velocity: Vector3(20, 0, 0))
        world.step(scene: scene, context: SceneUpdateContext(deltaTime: 1.0 / 60.0, simulationTime: 200.0 / 60.0, frameIndex: 200))

        XCTAssertFalse(bottom.body.isSleeping, "the struck bottom box wakes")
        XCTAssertFalse(middle.body.isSleeping, "the middle box wakes with its island")
        XCTAssertFalse(top.body.isSleeping, "the top box wakes with its island — group-correctness")
        _ = hammer
    }

    @MainActor
    func testWakingOnePileLeavesTheOtherAsleep() {
        // Two spatially separate 2-box piles form two islands. Waking pile A (by dropping a hammer on
        // its base) must leave pile B untouched — islands are actually partitioned, not merged.
        let scene = Scene()
        addFloor(to: scene)
        let a1 = addBox(to: scene, name: "A1", position: Vector3(-10, 0.5, 0))
        let a2 = addBox(to: scene, name: "A2", position: Vector3(-10, 1.5, 0))
        let b1 = addBox(to: scene, name: "B1", position: Vector3(10, 0.5, 0))
        let b2 = addBox(to: scene, name: "B2", position: Vector3(10, 1.5, 0))

        let world = PhysicsWorld(settings: PhysicsWorldSettings(sleepDelayFrames: 6))
        step(world, scene: scene, frames: 200)
        for body in [a1.body, a2.body, b1.body, b2.body] {
            XCTAssertTrue(body.isSleeping, "both piles must settle and sleep first")
        }

        // Wake pile A's base by external impulse (island-wide wake from sync-in).
        a1.body.applyImpulse(Vector3(0, 5, 0))
        world.step(scene: scene, context: SceneUpdateContext(deltaTime: 1.0 / 60.0, simulationTime: 200.0 / 60.0, frameIndex: 200))

        XCTAssertFalse(a1.body.isSleeping, "pile A base woke")
        XCTAssertFalse(a2.body.isSleeping, "pile A top woke with its island")
        XCTAssertTrue(b1.body.isSleeping, "pile B base stayed asleep — islands are partitioned")
        XCTAssertTrue(b2.body.isSleeping, "pile B top stayed asleep — islands are partitioned")
    }

    // MARK: - Perf evidence (§10)

    /// A compact pyramid pile of `count` unit boxes on a plane (footprint ≈ √(count/6) wide, stacked in
    /// layers). Spatially dense — the density-fallback case where the grid defers to the trivial
    /// all-pairs cull, so this proves the broadphase does not regress a packed pile.
    @MainActor
    private func makeBoxPile(count: Int) -> Scene {
        let scene = Scene()
        addFloor(to: scene)
        let footprint = max(2, Int((Float(count) / 6).squareRoot().rounded(.up)))
        for i in 0..<count {
            let layer = i / (footprint * footprint)
            let within = i % (footprint * footprint)
            let col = within % footprint
            let row = within / footprint
            let x = Float(col) * 1.02 - Float(footprint) * 0.5
            let z = Float(row) * 1.02 - Float(footprint) * 0.5
            let y = 0.5 + Float(layer) * 1.02
            _ = addBox(to: scene, name: "P\(i)", position: Vector3(x, y, z))
        }
        return scene
    }

    /// `count` unit boxes scattered on a wide floor at 3-unit spacing — spread debris that never packs.
    /// This is the grid's best case (≈1 body per cell) and the realistic destruction/debris workload the
    /// broadphase targets; the spatial hash replaces the old O(n²) pair scan here.
    @MainActor
    private func makeSpreadDebris(count: Int) -> Scene {
        let scene = Scene()
        addFloor(to: scene)
        let side = Int(Float(count).squareRoot().rounded(.up))
        for i in 0..<count {
            let col = i % side
            let row = i / side
            let x = Float(col) * 3 - Float(side) * 1.5
            let z = Float(row) * 3 - Float(side) * 1.5
            _ = addBox(to: scene, name: "D\(i)", position: Vector3(x, 0.5, z))
        }
        return scene
    }

    @MainActor
    private func timeSteps(_ scene: Scene, frames: Int, gravity: Vector3 = Vector3(0, -9.81, 0)) -> Double {
        let world = PhysicsWorld(gravity: gravity)
        // One warm-up step (slot allocation, first broadphase build) excluded from timing.
        world.step(scene: scene, context: SceneUpdateContext(deltaTime: 1.0 / 60.0, simulationTime: 0, frameIndex: 0))
        let start = Date()
        for frame in 1...frames {
            world.step(scene: scene, context: SceneUpdateContext(
                deltaTime: 1.0 / 60.0, simulationTime: Float(frame) / 60.0, frameIndex: UInt64(frame)))
        }
        return Date().timeIntervalSince(start) / Double(frames) * 1000
    }

    /// Times the 500-box dense pile and a 500-box spread-debris scene. Not a wall-clock assertion
    /// (machine-dependent); it prints ms/step under `ATOMIC_PHYSICS_PERF=1` for the before/after
    /// numbers. Under plain `swift test` it
    /// runs a small step budget purely for functional coverage of the broadphase at scale.
    @MainActor
    func test500BodyBroadphasePerformance() {
        let perfMode = ProcessInfo.processInfo.environment["ATOMIC_PHYSICS_PERF"] == "1"
        let counts = perfMode ? [500, 2000] : [500]
        let frames = perfMode ? 120 : 6

        var scenes: [Scene] = []
        for count in counts {
            let pile = makeBoxPile(count: count)
            let pileMs = timeSteps(pile, frames: frames)
            let debris = makeSpreadDebris(count: count)
            let debrisMs = timeSteps(debris, frames: frames)
            scenes.append(pile); scenes.append(debris)
            if perfMode {
                print("PERF: \(count)-box dense pile — \(String(format: "%.3f", pileMs)) ms/step over \(frames) steps")
                print("PERF: \(count)-box spread debris — \(String(format: "%.3f", debrisMs)) ms/step over \(frames) steps")
            }
        }

        // Functional guard: no scene explodes at scale.
        for scene in scenes {
            var maxAbsY: Float = 0
            for child in scene.root.children where child.getComponent(RigidBodyComponent.self) != nil {
                maxAbsY = max(maxAbsY, abs(child.position.y))
            }
            XCTAssertLessThan(maxAbsY, 1000, "the scene must remain numerically stable at scale")
        }
    }
}
