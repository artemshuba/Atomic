import XCTest
@testable import AtomicBase

/// A neutral test-only component built from an opaque namespaced payload. Kept domain-free on
/// purpose: the engine channel must not embed any specific host's semantics.
@MainActor
private final class TestWidgetComponent: Component {
    weak var node: Node?
    var label: String
    var count: Int

    init(label: String, count: Int) {
        self.label = label
        self.count = count
    }
}

private struct TestWidgetPayload: Codable {
    var label: String
    var count: Int
}

@MainActor
final class SceneNodeComponentBagTests: XCTestCase {

    // MARK: - Loader parsing

    func testAbsentComponentsFieldYieldsEmptyBag() async throws {
        let asset = try await loadSceneAsset(Self.nodeWithoutComponentsJSON)
        let node = try XCTUnwrap(asset.nodes.first)
        XCTAssertTrue(node.components.isEmpty)
    }

    func testUnknownNamespaceEntriesAreParsedAndRetained() async throws {
        let asset = try await loadSceneAsset(Self.nodeWithComponentsJSON)
        let node = try XCTUnwrap(asset.nodes.first)
        XCTAssertEqual(Set(node.components.namespaces), ["test.widget", "test.other"])

        let widget = try XCTUnwrap(node.components.payload(for: "test.widget"))
        guard case .object(let fields) = widget else {
            return XCTFail("Expected object payload")
        }
        XCTAssertEqual(fields["label"], .string("hello"))
        XCTAssertEqual(fields["count"], .number(3))
    }

    func testMalformedComponentsBagIsIgnoredWithoutFailingLoad() async throws {
        // `components` is an array, not an object: the whole bag degrades to empty, load succeeds.
        let asset = try await loadSceneAsset(Self.nodeWithArrayComponentsJSON)
        let node = try XCTUnwrap(asset.nodes.first)
        XCTAssertTrue(node.components.isEmpty)
        XCTAssertEqual(node.name, "Widget Host")
    }

    // MARK: - Assembly hook

    func testRegisteredBuilderReceivesPayloadAndAttachesComponent() async throws {
        let asset = try await loadSceneAsset(Self.nodeWithComponentsJSON)
        let scene = Scene()

        let builders = SceneComponentBuilderRegistry()
        builders.register(namespace: "test.widget") { payload, node in
            let data = try JSONEncoder().encode(payload)
            let decoded = try JSONDecoder().decode(TestWidgetPayload.self, from: data)
            node.addComponent(TestWidgetComponent(label: decoded.label, count: decoded.count))
        }

        let nodes = await scene.addSceneAssetYielding(asset, componentBuilders: builders)
        let node = try XCTUnwrap(nodes.first)

        let widget = try XCTUnwrap(node.getComponent(TestWidgetComponent.self))
        XCTAssertEqual(widget.label, "hello")
        XCTAssertEqual(widget.count, 3)
    }

    func testDecodePayloadConvenienceMatchesManualDecoding() async throws {
        let asset = try await loadSceneAsset(Self.nodeWithComponentsJSON)
        let node = try XCTUnwrap(asset.nodes.first)
        let decoded = try XCTUnwrap(node.components.decodePayload(TestWidgetPayload.self, for: "test.widget"))
        XCTAssertEqual(decoded.label, "hello")
        XCTAssertEqual(decoded.count, 3)
        XCTAssertNil(try node.components.decodePayload(TestWidgetPayload.self, for: "missing.namespace"))
    }

    func testUnregisteredNamespacesArePreservedOnLiveNode() async throws {
        let asset = try await loadSceneAsset(Self.nodeWithComponentsJSON)
        let scene = Scene()

        // Register only one of the two namespaces.
        let builders = SceneComponentBuilderRegistry()
        builders.register(namespace: "test.widget") { _, node in
            node.addComponent(TestWidgetComponent(label: "built", count: 0))
        }

        let nodes = await scene.addSceneAssetYielding(asset, componentBuilders: builders)
        let node = try XCTUnwrap(nodes.first)

        // The unregistered namespace still round-trips on the live node.
        let bag = node.sceneComponentBag
        XCTAssertEqual(Set(bag.namespaces), ["test.widget", "test.other"])
        XCTAssertNotNil(bag.payload(for: "test.other"))
    }

    func testEmptyBagLeavesNoCarrierComponent() async throws {
        let asset = try await loadSceneAsset(Self.nodeWithoutComponentsJSON)
        let scene = Scene()
        let nodes = await scene.addSceneAssetYielding(asset)
        let node = try XCTUnwrap(nodes.first)
        XCTAssertNil(node.getComponent(SceneNodeComponentsComponent.self))
        XCTAssertTrue(node.sceneComponentBag.isEmpty)
    }

    func testBuilderErrorPreservesPayloadAndSkipsComponent() async throws {
        struct BuilderFailure: Error {}
        let asset = try await loadSceneAsset(Self.nodeWithComponentsJSON)
        let scene = Scene()

        let builders = SceneComponentBuilderRegistry()
        builders.register(namespace: "test.widget") { _, _ in
            throw BuilderFailure()
        }

        let nodes = await scene.addSceneAssetYielding(asset, componentBuilders: builders)
        let node = try XCTUnwrap(nodes.first)
        XCTAssertNil(node.getComponent(TestWidgetComponent.self))
        // Payload still preserved for round-trip despite the failed build.
        XCTAssertNotNil(node.sceneComponentBag.payload(for: "test.widget"))
    }

    // MARK: - Bag value semantics

    func testSetSceneComponentBagRoundTrips() {
        let node = Node(name: "n")
        var bag = SceneNodeComponentBag()
        bag.setPayload(.object(["k": .string("v")]), for: "test.widget")
        node.setSceneComponentBag(bag)
        XCTAssertEqual(node.sceneComponentBag.payload(for: "test.widget"), .object(["k": .string("v")]))

        node.setSceneComponentBag(SceneNodeComponentBag())
        XCTAssertNil(node.getComponent(SceneNodeComponentsComponent.self))
    }

    // MARK: - Fixtures

    private func loadSceneAsset(_ sceneJSON: String) async throws -> SceneAsset {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let sceneURL = directory.appendingPathComponent("bag.ascene")
        try Data(sceneJSON.utf8).write(to: sceneURL)

        let loader = AtomicSceneBuildProductLoader()
        let request = SceneBuildProductLoadRequest(url: sceneURL)
        let job = SceneBuildWorker().build { reporter in
            try await loader.loadSceneBuildProduct(request, reporter: reporter)
        }
        return try await job.value().sceneAsset
    }

    private static let nodeWithoutComponentsJSON = """
    {
      "version": 1,
      "nodes": [
        { "name": "Plain", "procedural": { "type": "cube" } }
      ]
    }
    """

    private static let nodeWithComponentsJSON = """
    {
      "version": 1,
      "nodes": [
        {
          "name": "Widget Host",
          "procedural": { "type": "cube" },
          "components": {
            "test.widget": { "label": "hello", "count": 3 },
            "test.other": { "flag": true, "values": [1, 2, 3] }
          }
        }
      ]
    }
    """

    private static let nodeWithArrayComponentsJSON = """
    {
      "version": 1,
      "nodes": [
        {
          "name": "Widget Host",
          "procedural": { "type": "cube" },
          "components": ["not", "an", "object"]
        }
      ]
    }
    """
}
