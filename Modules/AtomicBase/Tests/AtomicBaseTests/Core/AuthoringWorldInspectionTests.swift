import XCTest
@testable import AtomicBase

final class AuthoringWorldInspectionTests: XCTestCase {
    @MainActor
    private func makeScene() -> Scene {
        let scene = Scene()
        let player = Node(name: "Player")
        player.addComponent(CameraComponent())
        scene.root.addChild(player)
        let enemies = Node(name: "Enemies")
        scene.root.addChild(enemies)
        let ogre1 = Node(name: "ogre")
        ogre1.position = Vector3(5, 0, -2)
        enemies.addChild(ogre1)
        let ogre2 = Node(name: "ogre")
        enemies.addChild(ogre2)
        return scene
    }

    @MainActor
    func testEmitsEnvelopeWorldAndEntities() throws {
        let payload = AuthoringWorldInspector.inspect(scene: makeScene(), sourcePath: "Test.ascene")

        XCTAssertEqual(payload["schema"] as? String, "atomic.world-inspection")
        let version = try XCTUnwrap(payload["schemaVersion"] as? [String: Any])
        XCTAssertEqual(version["major"] as? Int, 1)
        let world = try XCTUnwrap(payload["world"] as? [String: Any])
        XCTAssertEqual(world["kind"] as? String, "authoring")
        XCTAssertEqual(world["model"] as? String, "sceneGraph")
        let capture = try XCTUnwrap((payload["capture"] as? [String: Any]))
        XCTAssertEqual(capture["source"] as? String, "offline")
        XCTAssertEqual(capture["correlationId"] as? String, "Test.ascene")

        let summary = try XCTUnwrap(payload["summary"] as? [String: Any])
        XCTAssertEqual(summary["totalEntityCount"] as? Int, 5) // root + Player + Enemies + 2 ogres
        let entities = try XCTUnwrap(payload["entities"] as? [[String: Any]])
        XCTAssertEqual(entities.count, 5)
        XCTAssertEqual(entities[0]["id"] as? String, "entity:0")

        let player = try XCTUnwrap(entities.first { $0["name"] as? String == "Player" })
        let components = try XCTUnwrap(player["components"] as? [[String: Any]])
        XCTAssertTrue(components.contains { $0["type"] as? String == "camera" })
    }

    @MainActor
    func testNameFilterMatchesAndReportsCounts() throws {
        let payload = AuthoringWorldInspector.inspect(scene: makeScene(), filter: AuthoringWorldFilter(nameGlobs: ["ogre"]))
        let summary = try XCTUnwrap(payload["summary"] as? [String: Any])
        XCTAssertEqual(summary["matchedEntityCount"] as? Int, 2)
        let entities = try XCTUnwrap(payload["entities"] as? [[String: Any]])
        XCTAssertTrue(entities.allSatisfy { $0["name"] as? String == "ogre" })
    }

    @MainActor
    func testComponentFilterSelectsOnlyMatchingEntities() throws {
        let payload = AuthoringWorldInspector.inspect(scene: makeScene(), filter: AuthoringWorldFilter(requiredComponents: ["camera"]))
        let entities = try XCTUnwrap(payload["entities"] as? [[String: Any]])
        XCTAssertEqual(entities.count, 1)
        XCTAssertEqual(entities.first?["name"] as? String, "Player")
    }

    @MainActor
    func testLimitTruncatesAndFlags() throws {
        let payload = AuthoringWorldInspector.inspect(scene: makeScene(), filter: AuthoringWorldFilter(limit: 2))
        let summary = try XCTUnwrap(payload["summary"] as? [String: Any])
        XCTAssertEqual(summary["returnedEntityCount"] as? Int, 2)
        XCTAssertEqual(summary["truncated"] as? Bool, true)
    }

    @MainActor
    func testDetailLevelsGateFields() throws {
        let ids = AuthoringWorldInspector.inspect(scene: makeScene(), detail: .ids)
        let idsEntity = try XCTUnwrap((ids["entities"] as? [[String: Any]])?.first)
        XCTAssertNil(idsEntity["components"], "ids detail omits components")

        let full = AuthoringWorldInspector.inspect(scene: makeScene(), detail: .full)
        let fullPlayer = try XCTUnwrap((full["entities"] as? [[String: Any]])?.first { $0["name"] as? String == "ogre" })
        XCTAssertNotNil(fullPlayer["localTransform"], "full detail includes local transform")
    }

    @MainActor
    func testDeterministicByteIdenticalOutput() throws {
        let scene = makeScene()
        let a = try AuthoringWorldInspector.inspectJSON(scene: scene, sourcePath: "S.ascene")
        let b = try AuthoringWorldInspector.inspectJSON(scene: scene, sourcePath: "S.ascene")
        XCTAssertEqual(a, b, "sorted-key canonical JSON is byte-identical for unchanged input")
    }
}
