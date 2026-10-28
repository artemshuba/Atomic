import XCTest
@testable import AtomicBase

@MainActor
final class RuntimeHierarchyLimitTests: XCTestCase {
    func testDepth256LifecycleAndLeafTransform() throws {
        try exercise(depth: 256)
    }

    /// Run each depth in a fresh XCTest process: a stack overflow must not take out ordinary tests.
    func testIsolatedDeepHierarchyProbe() throws {
        let env = ProcessInfo.processInfo.environment
        let depth = try XCTUnwrap(Int(env["ATOMIC_HIERARCHY_DEPTH"] ?? "0"))
        try XCTSkipIf(depth == 0, "Set ATOMIC_HIERARCHY_DEPTH for an isolated depth probe.")
        try exercise(depth: depth)
    }

    private func exercise(depth: Int) throws {
        let scene = Scene()
        var nodes = (0..<depth).map { index in
            let node = Node(name: "Level_\(index)")
            node.position = Vector3(1, 0, 0)
            return node
        }
        let recorder = HierarchyTickRecorder()
        // Retain every node until explicit teardown so failures identify traversal, not ARC recursion.
        for index in nodes.indices {
            nodes[index].addComponent(HierarchyTickComponent(index: index, recorder: recorder))
            if index > 0 { nodes[index - 1].addChild(nodes[index]) }
        }
        let leaf = try XCTUnwrap(nodes.last)
        XCTAssertEqual(leaf.worldPosition.x, Float(depth))
        scene.root.addChild(nodes[0])
        XCTAssertTrue(leaf.revisionClock === scene.revisions)
        scene.update(1 / 60)
        XCTAssertEqual(recorder.indices, Array(0..<depth))
        XCTAssertEqual(scene.lastFixedUpdateComponentCount, depth)
        XCTAssertEqual(leaf.worldPosition.x, Float(depth))
        let version = leaf.worldTransformVersion
        scene.root.position = Vector3(2, 0, 0)
        XCTAssertEqual(leaf.worldPosition.x, Float(depth + 2))
        XCTAssertGreaterThan(leaf.worldTransformVersion, version)
        let second = Scene()
        second.root.addChild(nodes[0])
        XCTAssertTrue(leaf.revisionClock === second.revisions)
        XCTAssertEqual(leaf.worldPosition.x, Float(depth))
        recorder.indices.removeAll(keepingCapacity: true)
        nodes[0].removeFromParent()
        nodes[0].updateDetachedSubtree(deltaTime: 1 / 60)
        XCTAssertEqual(recorder.indices, Array(0..<depth))
        for node in nodes.reversed() { node.removeFromParent() }
        nodes.removeAll()
    }

    func testNativeHierarchyLoadAndMaterialization() async throws {
        let depth = Int(ProcessInfo.processInfo.environment["ATOMIC_NATIVE_DEPTH"] ?? "31") ?? 31
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("atomic-native-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        var node = "{\"name\":\"leaf\",\"position\":[1,0,0]}"
        for _ in 1..<depth {
            node = "{\"name\":\"parent\",\"position\":[1,0,0],\"children\":[\(node)]}"
        }
        let url = directory.appendingPathComponent("deep.ascene")
        try Data("{\"version\":1,\"nodes\":[\(node)]}".utf8).write(to: url)
        let registry = AssetRegistry(loaders: [AtomicSceneAssetLoader()])
        let loaded = try await registry.load(.init(url: url), context: .init(registry: registry))
        guard case .scene(let asset) = loaded else { return XCTFail("Expected scene") }
        let scene = Scene()
        scene.addSceneAsset(asset)
        var leaf = scene.root
        var count = 0
        while let child = leaf.children.first { count += 1; leaf = child }
        XCTAssertEqual(count, depth)
        XCTAssertEqual(leaf.name, "leaf")
        XCTAssertEqual(leaf.worldPosition.x, Float(depth))
        scene.update(1 / 60)
        let job = SceneBuildWorker().build { reporter in
            try await AtomicSceneBuildProductLoader().loadSceneBuildProduct(.init(url: url), reporter: reporter)
        }
        let product = try await job.value()
        var productNodes = product.sceneAsset.nodes
        var productDepth = 0
        while let node = productNodes.first { productDepth += 1; productNodes = node.children }
        XCTAssertEqual(productDepth, depth)
    }

    func testIsolatedImplicitReleaseProbe() throws {
        let depth = Int(ProcessInfo.processInfo.environment["ATOMIC_HIERARCHY_DEPTH"] ?? "0") ?? 0
        try XCTSkipIf(depth == 0, "Set ATOMIC_HIERARCHY_DEPTH for an isolated ARC release probe.")
        checkImplicitRelease(depth: depth)
    }

    func testDepth256ImplicitRelease() { checkImplicitRelease(depth: 256) }

    private func checkImplicitRelease(depth: Int) {
        weak var rootWitness: Node?
        weak var leafWitness: Node?
        autoreleasepool {
            let root = Node()
            rootWitness = root
            var leaf = root
            for _ in 1..<depth {
                let child = Node()
                leaf.addChild(child)
                leaf = child
            }
            leafWitness = leaf
        }
        XCTAssertNil(rootWitness)
        XCTAssertNil(leafWitness)
    }
}

@MainActor
private final class HierarchyTickRecorder { var indices: [Int] = [] }

@MainActor
private final class HierarchyTickComponent: Component {
    weak var node: Node?
    let index: Int
    let recorder: HierarchyTickRecorder
    init(index: Int, recorder: HierarchyTickRecorder) {
        self.index = index
        self.recorder = recorder
    }
    func update(deltaTime: Float) { recorder.indices.append(index) }
}
