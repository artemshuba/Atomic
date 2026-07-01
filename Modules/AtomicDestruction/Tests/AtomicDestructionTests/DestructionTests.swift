import XCTest
import AtomicBase
import AtomicGravity
@testable import AtomicDestruction

final class DestructionTests: XCTestCase {

    /// Voronoi cells partition the source cube, so the chunk volumes should sum to the cube volume,
    /// and each chunk must be a usable convex piece (≥4 vertices/faces, non-empty mesh).
    @MainActor
    func testFractureCubeConservesVolumeAndProducesConvexChunks() {
        let chunks = VoronoiFracture.fractureCube(size: 1, chunkCount: 16, color: Vector3(1, 1, 1), seed: 42)

        XCTAssertGreaterThan(chunks.count, 4, "should produce several chunks")
        let totalVolume = chunks.reduce(Float(0)) { $0 + $1.volume }
        XCTAssertEqual(totalVolume, 1.0, accuracy: 0.08, "cells should partition the unit cube")

        for chunk in chunks {
            XCTAssertGreaterThanOrEqual(chunk.hull.vertices.count, 4)
            XCTAssertGreaterThanOrEqual(chunk.hull.faces.count, 4)
            XCTAssertFalse(chunk.mesh.indices.isEmpty)
            XCTAssertGreaterThan(chunk.volume, 0)
        }
    }

    /// A glass cube thrown hard at the floor must shatter: the intact body is removed and replaced by
    /// convex-hull shard bodies that physics then owns.
    @MainActor
    func testHardImpactShattersGlassCube() {
        let scene = makeSceneWithFloor()
        let cube = makeGlassCube(position: Vector3(0, 1, 0), velocity: Vector3(0, -8, 0))
        scene.root.addChild(cube)
        let expectedShards = cube.getComponent(FractureComponent.self)!.chunks.count

        for _ in 0..<120 { scene.update(1.0 / 60.0) }

        XCTAssertNil(cube.parent, "the intact cube should be removed after shattering")
        let shards = convexShards(in: scene)
        XCTAssertEqual(shards.count, expectedShards, "each chunk should become a shard body")
        XCTAssertTrue(shards.allSatisfy { $0.getComponent(RigidBodyComponent.self) != nil })
    }

    /// A glass cube merely resting on the floor (impact below threshold) must stay intact.
    @MainActor
    func testGentleRestingContactDoesNotShatter() {
        let scene = makeSceneWithFloor()
        let cube = makeGlassCube(position: Vector3(0, 0.4, 0), velocity: .zero)
        scene.root.addChild(cube)
        let fracture = cube.getComponent(FractureComponent.self)!

        for _ in 0..<120 { scene.update(1.0 / 60.0) }

        XCTAssertNotNil(cube.parent, "a gently resting cube should not shatter")
        XCTAssertFalse(fracture.hasFractured)
        XCTAssertTrue(convexShards(in: scene).isEmpty)
    }

    /// Shattering more cubes than the shard budget allows must recycle the oldest debris so the live
    /// shard count stays capped.
    @MainActor
    func testShardBudgetRecyclesOldestDebris() {
        let scene = Scene()
        scene.addSystem(PhysicsSystem())
        scene.addSystem(DestructionSystem(maxLiveShards: 10))
        let floor = Node(name: "Floor")
        floor.addComponent(ColliderComponent(shape: .plane(), material: PhysicsMaterial(friction: 0.8, restitution: 0)))
        scene.root.addChild(floor)

        scene.root.addChild(makeGlassCube(position: Vector3(-1, 1, 0), velocity: Vector3(0, -8, 0)))
        scene.root.addChild(makeGlassCube(position: Vector3(1, 1, 0), velocity: Vector3(0, -8, 0)))

        for _ in 0..<180 { scene.update(1.0 / 60.0) }

        let shards = convexShards(in: scene)
        XCTAssertGreaterThan(shards.count, 0, "the cubes should have shattered")
        XCTAssertLessThanOrEqual(shards.count, 10, "live shards must stay within the budget")
    }

    /// Shards of a spinning body must start with the tangential velocity of their own center
    /// (`v + ω × r`), so a spinning object's debris flies off along its tangents instead of
    /// shattering like a static one. The fracture is triggered by a synthetic over-threshold
    /// contact so shard velocities can be checked before any solver step touches them.
    @MainActor
    func testSpinningBodyShardsInheritTangentialVelocity() {
        let scene = Scene()
        let system = DestructionSystem()
        scene.addSystem(system)
        let cube = makeGlassCube(position: .zero, velocity: .zero)
        let angular = Vector3(0, 0, 10)
        cube.getComponent(RigidBodyComponent.self)!.angularVelocity = angular
        scene.root.addChild(cube)

        scene.publishContact(ContactEvent(
            nodeA: cube, nodeB: nil,
            point: .zero, normal: Vector3(0, 1, 0), penetration: 0, impulse: 100
        ))
        system.update(scene: scene, context: SceneUpdateContext(
            deltaTime: 1.0 / 60.0, simulationTime: 0, frameIndex: 0
        ))

        let shards = convexShards(in: scene)
        XCTAssertFalse(shards.isEmpty, "the synthetic impact should have shattered the cube")
        for shard in shards {
            let expected = Vector3.cross(angular, shard.position)
            let velocity = shard.getComponent(RigidBodyComponent.self)!.linearVelocity
            XCTAssertEqual(velocity.x, expected.x, accuracy: 1e-4)
            XCTAssertEqual(velocity.y, expected.y, accuracy: 1e-4)
            XCTAssertEqual(velocity.z, expected.z, accuracy: 1e-4)
        }
        let hasMovingShard = shards.contains {
            $0.getComponent(RigidBodyComponent.self)!.linearVelocity.length() > 0.5
        }
        XCTAssertTrue(hasMovingShard, "off-axis shards of a fast-spinning body must be moving")
    }

    // MARK: - Helpers

    @MainActor
    private func makeSceneWithFloor() -> Scene {
        let scene = Scene()
        scene.addSystem(PhysicsSystem())
        scene.addSystem(DestructionSystem())
        let floor = Node(name: "Floor")
        floor.addComponent(ColliderComponent(shape: .plane(), material: PhysicsMaterial(friction: 0.8, restitution: 0)))
        scene.root.addChild(floor)
        return scene
    }

    @MainActor
    private func makeGlassCube(position: Vector3, velocity: Vector3) -> Node {
        let cube = Node(name: "Glass")
        cube.position = position
        let body = RigidBodyComponent(mass: 1, linearVelocity: velocity, linearDamping: 0)
        cube.addComponent(body)
        cube.addComponent(ColliderComponent(
            shape: .box(size: Vector3(0.8, 0.8, 0.8)),
            material: PhysicsMaterial(friction: 0.6, restitution: 0)
        ))
        cube.addComponent(FractureComponent.glassCube(size: 0.8))
        return cube
    }

    @MainActor
    private func convexShards(in scene: Scene) -> [Node] {
        scene.root.children.filter { $0.name.contains("Shard") }
    }
}
