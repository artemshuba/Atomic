import XCTest
@testable import AtomicBase

final class OfflineSceneLoaderTests: XCTestCase {
    private func writeTemp(_ contents: String, ext: String) throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("atomic-loader-\(ProcessInfo.processInfo.globallyUniqueString).\(ext)")
        try Data(contents.utf8).write(to: url)
        return url
    }

    @MainActor
    func testLoadsMinimalSceneHierarchy() async throws {
        let url = try writeTemp(
            """
            { "version": 1, "nodes": [
                { "name": "Player", "position": [1, 2, 3] },
                { "name": "Crate", "children": [ { "name": "Lid" } ] }
            ] }
            """,
            ext: "ascene"
        )
        defer { try? FileManager.default.removeItem(at: url) }

        let loaded = try await OfflineSceneLoader.load(path: url.path)
        XCTAssertTrue(loaded.scene.firstNode(named: "Player") != nil)
        XCTAssertTrue(loaded.scene.node(atPath: "Crate/Lid") != nil)
        XCTAssertEqual(loaded.sceneURL.lastPathComponent, url.lastPathComponent)

        // The loaded scene feeds the inspector end to end.
        let payload = AuthoringWorldInspector.inspect(scene: loaded.scene, sourcePath: loaded.sceneURL.lastPathComponent)
        let summary = try XCTUnwrap(payload["summary"] as? [String: Any])
        XCTAssertEqual(summary["totalEntityCount"] as? Int, 4) // root + Player + Crate + Lid
    }

    @MainActor
    func testMissingFileThrowsLoadError() async {
        do {
            _ = try await OfflineSceneLoader.load(path: "/nope/does-not-exist.ascene")
            XCTFail("expected a LoadError")
        } catch let error as OfflineSceneLoader.LoadError {
            XCTAssertTrue(error.message.contains("not found"))
        } catch {
            XCTFail("expected OfflineSceneLoader.LoadError, got \(error)")
        }
    }
}
