import XCTest
import AtomicBase
@testable import AtomicGravity

/// Tests for the SoA ``BodyStore`` substrate (Step 0a) and the node↔store sync boundaries in
/// ``PhysicsWorld``: generational slot reuse, mid-simulation node removal, and the sync-out rules for
/// sleeping and manual-transform bodies.
final class BodyStoreTests: XCTestCase {

    // MARK: - BodyStore slot reuse / generation invalidation

    @MainActor
    func testFreedSlotIsReusedWithBumpedGeneration() {
        var store = BodyStore()
        let first = store.allocate()
        XCTAssertEqual(first.index, 0)
        XCTAssertEqual(first.generation, 0)
        XCTAssertTrue(store.isValid(first))

        store.free(Int(first.index))
        // The freed handle must no longer validate — a stale reference is caught, not silently reused.
        XCTAssertFalse(store.isValid(first))

        let reused = store.allocate()
        // The same dense slot is recycled, but at a bumped generation so the old handle stays invalid.
        XCTAssertEqual(reused.index, first.index, "the freed dense slot should be recycled")
        XCTAssertEqual(reused.generation, first.generation + 1, "generation must bump on reuse")
        XCTAssertTrue(store.isValid(reused))
        XCTAssertFalse(store.isValid(first), "old-generation handle stays invalid after reuse")
        XCTAssertEqual(store.count, 1, "reuse must not grow the arrays")
    }

    @MainActor
    func testDistinctSlotsGetDistinctIndices() {
        var store = BodyStore()
        let a = store.allocate()
        let b = store.allocate()
        XCTAssertNotEqual(a.index, b.index)
        XCTAssertEqual(a.index, 0)
        XCTAssertEqual(b.index, 1)
        XCTAssertTrue(store.isValid(a))
        XCTAssertTrue(store.isValid(b))
    }

    // MARK: - Node removed mid-simulation

    /// A body removed from the scene between steps must free its slot (generation bump) and stop being
    /// simulated, while a surviving body keeps falling — proving the persistent node→handle map drops
    /// exactly the vanished node and nothing else.
    @MainActor
    func testRemovedNodeStopsSimulatingAndSurvivorContinues() {
        let scene = Scene()

        let stays = Node(name: "Stays")
        stays.position = Vector3(0, 0, 0)
        let staysBody = RigidBodyComponent(linearDamping: 0)
        stays.addComponent(staysBody)
        stays.addComponent(ColliderComponent(shape: .sphere(radius: 0.5)))
        scene.root.addChild(stays)

        let goes = Node(name: "Goes")
        goes.position = Vector3(5, 0, 0)
        let goesBody = RigidBodyComponent(linearDamping: 0)
        goes.addComponent(goesBody)
        goes.addComponent(ColliderComponent(shape: .sphere(radius: 0.5)))
        scene.root.addChild(goes)

        let world = PhysicsWorld()
        world.step(scene: scene, context: SceneUpdateContext(deltaTime: 1, simulationTime: 0, frameIndex: 0))

        // Both fell one step under gravity. With the TGS substepping solver the single-step position is
        // the symplectic-Euler sum over substeps (Σ h·vᵢ = h²·g·Σi), not `v_final·dt`, so a dt=1 step of
        // 4 substeps lands at -6.13 rather than -9.81; the end-of-step velocity is still -9.81.
        XCTAssertEqual(stays.position.y, -6.1312504, accuracy: 0.001)
        XCTAssertEqual(goes.position.y, -6.1312504, accuracy: 0.001)

        // Remove one node, capture the other's pose, then step again.
        goes.removeFromParent()
        let goesPositionAfterRemoval = goes.position

        world.step(scene: scene, context: SceneUpdateContext(deltaTime: 1, simulationTime: 1, frameIndex: 1))

        // The survivor keeps accelerating downward (value + direction), while the removed node is no
        // longer touched by the world at all (identity: its pose is frozen at removal).
        XCTAssertLessThan(stays.position.y, -9.81, "survivor keeps falling")
        XCTAssertEqual(goes.position, goesPositionAfterRemoval, "removed node is no longer simulated")
    }

    /// Re-adding a node after removal must allocate a fresh slot and simulate it normally — the
    /// recycled slot carries no stale velocity or sleep state from the previous occupant.
    @MainActor
    func testReAddedNodeGetsFreshSlotAndSimulates() {
        let scene = Scene()
        let node = Node(name: "Body")
        let body = RigidBodyComponent(linearDamping: 0)
        node.addComponent(body)
        node.addComponent(ColliderComponent(shape: .sphere(radius: 0.5)))
        scene.root.addChild(node)

        let world = PhysicsWorld()
        world.step(scene: scene, context: SceneUpdateContext(deltaTime: 1, simulationTime: 0, frameIndex: 0))
        node.removeFromParent()
        // A step with the node gone frees its slot.
        world.step(scene: scene, context: SceneUpdateContext(deltaTime: 1, simulationTime: 1, frameIndex: 1))

        // Re-add with a known pose/velocity; the world must treat it as a live body again.
        node.position = .zero
        body.linearVelocity = .zero
        scene.root.addChild(node)
        world.step(scene: scene, context: SceneUpdateContext(deltaTime: 1, simulationTime: 2, frameIndex: 2))

        XCTAssertEqual(body.linearVelocity.y, -9.81, accuracy: 0.001)
        // Substepped single-step free-fall position (see testRemovedNodeStopsSimulatingAndSurvivorContinues).
        XCTAssertEqual(node.position.y, -6.1312504, accuracy: 0.001)
    }

    // MARK: - Sleeping body skips sync-out

    /// A sleeping body must not have its node pose rewritten by the solver: sync-out is skipped for
    /// sleeping slots. We settle a box to sleep, then displace its node while asleep and confirm the
    /// next step leaves that displacement intact (the solver never wrote store→node).
    @MainActor
    func testSleepingBodySkipsSyncOut() {
        let scene = Scene()
        let floor = Node(name: "Floor")
        floor.addComponent(ColliderComponent(shape: .plane(), material: PhysicsMaterial(restitution: 0)))
        scene.root.addChild(floor)

        let node = Node(name: "Box")
        node.position = Vector3(0, 0.5, 0)
        let body = RigidBodyComponent(linearDamping: 0.2, angularDamping: 0.2)
        node.addComponent(body)
        node.addComponent(ColliderComponent(shape: .box(size: Vector3(1, 1, 1)), material: PhysicsMaterial(restitution: 0)))
        scene.root.addChild(node)

        let world = PhysicsWorld()
        for frameIndex in 0..<240 {
            world.step(scene: scene, context: SceneUpdateContext(
                deltaTime: 1.0 / 60.0, simulationTime: Float(frameIndex) / 60.0, frameIndex: UInt64(frameIndex)
            ))
            if body.isSleeping { break }
        }
        XCTAssertTrue(body.isSleeping, "box should settle and sleep")

        // While asleep, teleport the node sideways. A sleeping body is skipped at sync-out, so the
        // solver must not snap it back.
        let displaced = Vector3(3, node.position.y, 0)
        node.position = displaced
        world.step(scene: scene, context: SceneUpdateContext(deltaTime: 1.0 / 60.0, simulationTime: 5, frameIndex: 999))

        XCTAssertTrue(body.isSleeping, "body stays asleep")
        XCTAssertEqual(node.position, displaced, "sleeping body's node pose is not overwritten by sync-out")
    }

    // MARK: - Manual-transform body not overwritten

    /// A manual-transform body owns its own pose: the solver must leave `node.position` exactly where
    /// the host set it, even while gravity would otherwise pull it down, and keep its velocity zeroed.
    @MainActor
    func testManualTransformBodyNotOverwrittenBySolver() {
        let scene = Scene()
        let node = Node(name: "Body")
        node.position = Vector3(0, 5, 0)
        let body = RigidBodyComponent(linearVelocity: Vector3(0, -10, 0), linearDamping: 0)
        node.addComponent(body)
        node.addComponent(ColliderComponent(shape: .sphere(radius: 0.5)))
        scene.root.addChild(node)

        body.beginManualTransform()
        let held = Vector3(0, 3, 0)
        node.position = held

        let world = PhysicsWorld()
        for frameIndex in 0..<5 {
            world.step(scene: scene, context: SceneUpdateContext(
                deltaTime: 1, simulationTime: Float(frameIndex), frameIndex: UInt64(frameIndex)
            ))
            // Every step: the manual pose is held exactly, and the solver leaves velocity at zero.
            XCTAssertEqual(node.position, held, "manual-transform pose must be held exactly")
            XCTAssertEqual(body.linearVelocity, .zero, "manual-transform body keeps zero velocity")
        }

        // Releasing manual control returns the body to the solver: it now falls (direction + value).
        body.endManualTransform()
        world.step(scene: scene, context: SceneUpdateContext(deltaTime: 1, simulationTime: 5, frameIndex: 5))
        // Substepped single-step free-fall drop (see testRemovedNodeStopsSimulatingAndSurvivorContinues):
        // a dt=1 step from rest lands 6.13 below, not 9.81.
        XCTAssertEqual(node.position.y, held.y - 6.1312504, accuracy: 0.001, "released body falls one gravity step")
    }
}
