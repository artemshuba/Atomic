import XCTest
@testable import AtomicBase

final class SceneObservationTests: XCTestCase {
    private func context() -> SceneUpdateContext {
        SceneUpdateContext(deltaTime: 1.0 / 60.0, simulationTime: 0, frameIndex: 0)
    }

    // MARK: - Node lookup

    @MainActor
    func testFindsNodeByNameAndPath() {
        let scene = Scene()
        let enemies = Node(name: "Enemies")
        let ogre = Node(name: "ogre_3")
        scene.root.addChild(enemies)
        enemies.addChild(ogre)

        XCTAssertTrue(scene.firstNode(named: "ogre_3") === ogre)
        XCTAssertTrue(scene.node(atPath: "Enemies/ogre_3") === ogre)
        XCTAssertNil(scene.node(atPath: "Enemies/missing"))
        XCTAssertNil(scene.firstNode(named: "nobody"))
    }

    @MainActor
    func testFindsAllNodesSharingAName() {
        let scene = Scene()
        let a = Node(name: "spawn")
        let b = Node(name: "spawn")
        scene.root.addChild(a)
        scene.root.addChild(b)

        XCTAssertEqual(scene.nodes(named: "spawn").count, 2)
    }

    // MARK: - Lazy scene-graph probe

    @MainActor
    func testNodePositionProbeResolvesLazilyAcrossSpawnAndDespawn() {
        let scene = Scene()
        let registry = TelemetryProbeRegistry()
        registry.register(TelemetryProbes.nodeWorldPosition("enemy", in: scene, named: "ogre"))

        // Before spawn: no such node → unavailable, never a fake zero.
        XCTAssertEqual(registry.sampleAll(context: context())["enemy"], .unavailable)

        let ogre = Node(name: "ogre")
        ogre.position = Vector3(5, 0, -2)
        scene.root.addChild(ogre)
        XCTAssertEqual(registry.sampleAll(context: context())["enemy"], .vector([5, 0, -2]))

        // After despawn: unavailable again.
        scene.root.removeChild(ogre)
        XCTAssertEqual(registry.sampleAll(context: context())["enemy"], .unavailable)
    }
}
