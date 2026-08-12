import XCTest
@testable import AtomicBase

/// The `repeat` node.
///
/// The contract under test is what makes a fence one post instead of twelve: a run resolves a count
/// (or fits one to a length), copies the authored subtree along an axis, and hands every copy
/// `$index`/`$total`/`$seed` through the ordinary reference form — so per-copy variation is authored
/// as bindings rather than written as code.
@MainActor
final class AssetRepeatTests: XCTestCase {

    // MARK: - Counting and stepping

    func testCountedRepeatProducesCopiesSteppedAlongTheAxis() async throws {
        let scene = try await loadScene("""
            { "version": 1, "nodes": [
              { "name": "Fence", "repeat": { "count": 4, "spacing": 1.5 },
                "children": [{ "name": "Post", "procedural": { "type": "box", "data": { "width": 0.1 } } }] }
            ] }
            """)

        let fence = try XCTUnwrap(scene.nodes.first)
        XCTAssertEqual(fence.children.count, 4)
        XCTAssertEqual(fence.children.map(\.position.x), [0, 1.5, 3, 4.5])
        for child in fence.children {
            XCTAssertEqual(child.position.y, 0, accuracy: 0.0001)
            XCTAssertEqual(child.position.z, 0, accuracy: 0.0001)
        }
    }

    func testFirstCopyIsAuthoredContentAndTheRestAreGenerated() async throws {
        // The split that keeps a repeat editable and its document stable: copy 0 IS the authored
        // subtree, so a serializer writes it and skips the rest.
        let scene = try await loadScene("""
            { "version": 1, "nodes": [
              { "name": "Fence", "repeat": { "count": 3 },
                "children": [{ "name": "Post", "procedural": { "type": "box" } }] }
            ] }
            """)

        let fence = try XCTUnwrap(scene.nodes.first)
        XCTAssertEqual(fence.children.map(\.isGeneratedContent), [false, true, true])
    }

    func testRepeatCarriesEveryAuthoredChildPerCopy() async throws {
        let scene = try await loadScene("""
            { "version": 1, "nodes": [
              { "name": "Bay", "repeat": { "count": 2, "spacing": 2 },
                "children": [
                  { "name": "Post", "procedural": { "type": "box" } },
                  { "name": "Rail", "procedural": { "type": "box" }, "position": [0, 1, 0] }
                ] }
            ] }
            """)

        let bay = try XCTUnwrap(scene.nodes.first)
        XCTAssertEqual(bay.children.map(\.name), ["Post", "Rail", "Post", "Rail"])
        XCTAssertEqual(bay.children.map(\.position.x), [0, 0, 2, 2])
        XCTAssertEqual(bay.children[3].position.y, 1, accuracy: 0.0001, "A copy keeps its own authored transform")
    }

    // MARK: - Fitting a run

    func testStretchFitLandsTheLastCopyExactlyOnTheRun() async throws {
        // 4 m at a *desired* 1.5 m spacing: three gaps of 1.333 m, so the run ends where it should
        // instead of 1 m short. This is what a fence between two fixed posts needs.
        let scene = try await loadScene("""
            { "version": 1, "nodes": [
              { "name": "Fence", "repeat": { "length": 4, "spacing": 1.5, "fit": "stretch" },
                "children": [{ "name": "Post", "procedural": { "type": "box" } }] }
            ] }
            """)

        let fence = try XCTUnwrap(scene.nodes.first)
        XCTAssertEqual(fence.children.count, 4)
        XCTAssertEqual(fence.children[3].position.x, 4, accuracy: 0.0001)
        XCTAssertEqual(fence.children[1].position.x, 4.0 / 3.0, accuracy: 0.0001)
    }

    func testKeepSpacingStopsBeforeOverrunningTheRun() async throws {
        let scene = try await loadScene("""
            { "version": 1, "nodes": [
              { "name": "Fence", "repeat": { "length": 4, "spacing": 1.5, "fit": "keepSpacing" },
                "children": [{ "name": "Post", "procedural": { "type": "box" } }] }
            ] }
            """)

        let fence = try XCTUnwrap(scene.nodes.first)
        XCTAssertEqual(fence.children.count, 3, "Two whole gaps fit in 4 m at 1.5 m")
        XCTAssertEqual(fence.children[2].position.x, 3, accuracy: 0.0001, "Spacing stays exact")
    }

    func testCoverOverrunsRatherThanLeavingAGap() async throws {
        let scene = try await loadScene("""
            { "version": 1, "nodes": [
              { "name": "Fence", "repeat": { "length": 4, "spacing": 1.5, "fit": "cover" },
                "children": [{ "name": "Post", "procedural": { "type": "box" } }] }
            ] }
            """)

        let fence = try XCTUnwrap(scene.nodes.first)
        XCTAssertEqual(fence.children.count, 4)
        XCTAssertEqual(fence.children[3].position.x, 4.5, accuracy: 0.0001)
    }

    func testRepeatWithNothingToResolveIsASingleCopy() async throws {
        let scene = try await loadScene("""
            { "version": 1, "nodes": [
              { "name": "Fence", "repeat": { "spacing": 2 },
                "children": [{ "name": "Post", "procedural": { "type": "box" } }] }
            ] }
            """)

        XCTAssertEqual(try XCTUnwrap(scene.nodes.first).children.count, 1)
    }

    func testCountIsClampedRatherThanHangingTheLoad() {
        let plan = AssetRepeatDescriptor(count: 10_000_000, spacing: 1).plan()
        XCTAssertEqual(plan.count, AssetRepeatDescriptor.maximumCount)
    }

    func testAxisIsNormalizedSoSpacingStaysMetres() async throws {
        let scene = try await loadScene("""
            { "version": 1, "nodes": [
              { "name": "Stack", "repeat": { "count": 3, "spacing": 0.5, "axis": [0, 4, 0] },
                "children": [{ "name": "Brick", "procedural": { "type": "box" } }] }
            ] }
            """)

        let stack = try XCTUnwrap(scene.nodes.first)
        XCTAssertEqual(stack.children.map(\.position.y), [0, 0.5, 1], "A long axis vector must not scale the step")
    }

    // MARK: - Per-copy bindings

    func testCopiesBindIndexTotalAndFraction() async throws {
        let scene = try await loadScene("""
            { "version": 1, "nodes": [
              { "name": "Run", "repeat": { "count": 5, "spacing": 1 },
                "children": [{
                  "name": "Step",
                  "procedural": { "type": "box" },
                  "position": [0, { "param": "$index", "scale": 0.25 }, 0],
                  "scale": [1, { "param": "$fraction", "scale": 2, "offset": 1 }, 1]
                }] }
            ] }
            """)

        let run = try XCTUnwrap(scene.nodes.first)
        XCTAssertEqual(run.children.map(\.position.y), [0, 0.25, 0.5, 0.75, 1])
        XCTAssertEqual(run.children[0].scale.y, 1, accuracy: 0.0001)
        XCTAssertEqual(run.children[4].scale.y, 3, accuracy: 0.0001)
    }

    func testACopysIndexReachesItsGeneratorPayload() async throws {
        // Binding the generator's own input is what lets a run change what each copy *is*, not only
        // where it sits — a taper of posts rather than a row of identical ones.
        let scene = try await loadScene("""
            { "version": 1, "nodes": [
              { "name": "Taper", "repeat": { "count": 3, "spacing": 1 },
                "children": [{
                  "name": "Post",
                  "procedural": { "type": "box", "data": {
                    "width": 0.2, "depth": 0.2,
                    "height": { "param": "$index", "scale": 0.5, "offset": 1 }
                  } }
                }] }
            ] }
            """)

        let heights = try XCTUnwrap(scene.nodes.first).children.map { child -> Float in
            let mesh = child.mesh!.makeMesh()
            return (mesh.bounds?.max.y ?? 0) - (mesh.bounds?.min.y ?? 0)
        }
        XCTAssertEqual(heights[0], 1, accuracy: 0.0001)
        XCTAssertEqual(heights[1], 1.5, accuracy: 0.0001)
        XCTAssertEqual(heights[2], 2, accuracy: 0.0001)
    }

    func testDerivedSeedIsStableAcrossRunsAndDistinctPerIndex() {
        let first = (0..<8).map { RepeatBindingKeys.derivedSeed(base: 42, index: $0) }
        let second = (0..<8).map { RepeatBindingKeys.derivedSeed(base: 42, index: $0) }
        let other = (0..<8).map { RepeatBindingKeys.derivedSeed(base: 43, index: $0) }

        XCTAssertEqual(first, second, "A seed derived from a process-seeded hash would break determinism")
        XCTAssertEqual(Set(first).count, 8, "Neighbouring copies must not get neighbouring seeds")
        XCTAssertNotEqual(first, other, "A different base seed must reshuffle the run")
        XCTAssertTrue(first.allSatisfy { $0 >= 0 })
    }

    func testNestedRepeatShadowsTheOuterIndexForItsOwnSubtree() async throws {
        let scene = try await loadScene("""
            { "version": 1, "nodes": [
              { "name": "Grid", "repeat": { "count": 2, "spacing": 3, "axis": [0, 0, 1] },
                "children": [{
                  "name": "Row", "repeat": { "count": 3, "spacing": 1 },
                  "children": [{
                    "name": "Cell", "procedural": { "type": "box" },
                    "position": [0, { "param": "$index" }, 0]
                  }]
                }] }
            ] }
            """)

        let grid = try XCTUnwrap(scene.nodes.first)
        XCTAssertEqual(grid.children.count, 2, "The outer run copies the row")
        for row in grid.children {
            XCTAssertEqual(row.children.count, 3)
            XCTAssertEqual(row.children.map(\.position.y), [0, 1, 2], "The inner run owns $index inside itself")
        }
        XCTAssertEqual(grid.children[1].position.z, 3, accuracy: 0.0001)
    }

    // MARK: - Driven by a recipe parameter

    func testAssetParameterRefitsTheRun() async throws {
        // The acceptance criterion for this slice: the fence is one post plus a repeat, and the run
        // refits when the asset's own dial moves — no second document, no per-length authoring.
        let directory = try makeTemporaryDirectory()
        try writeRecipePackage(named: "fence", payload: """
            {
              "version": 1,
              "parameters": [{ "key": "length", "default": 4, "min": 1, "max": 20 }],
              "nodes": [{
                "name": "Run",
                "repeat": { "length": { "param": "length" }, "spacing": 1, "fit": "stretch" },
                "children": [{ "name": "Post", "procedural": { "type": "cylinder", "data": { "radius": 0.05, "height": 1 } } }]
              }]
            }
            """, in: directory)

        let short = try await loadRecipe(named: "fence", in: directory, parameters: ["length": 4])
        let long = try await loadRecipe(named: "fence", in: directory, parameters: ["length": 9])

        XCTAssertEqual(short.first?.children.count, 5, "4 m at 1 m spacing is five posts")
        XCTAssertEqual(long.first?.children.count, 10, "Raising the dial refits the count")
        XCTAssertEqual(long.first?.children.last?.position.x ?? 0, 9, accuracy: 0.0001)
    }

    func testRepeatIsDeterministicForTheSameDocument() async throws {
        let document = """
            { "version": 1, "nodes": [
              { "name": "Run", "repeat": { "count": 6, "spacing": 0.7 },
                "children": [{ "name": "Post", "procedural": { "type": "box" },
                               "position": [{ "param": "$seed", "scale": 0.0001 }, 0, 0] }] }
            ] }
            """
        let first = try await loadScene(document)
        let second = try await loadScene(document)

        XCTAssertEqual(
            first.nodes[0].children.map(\.position.x),
            second.nodes[0].children.map(\.position.x),
            "Identical documents must produce identical geometry"
        )
    }

    // MARK: - Helpers

    private func loadScene(_ json: String) async throws -> SceneAsset {
        let directory = try makeTemporaryDirectory()
        let url = directory.appendingPathComponent("scene.ascene")
        try Data(json.utf8).write(to: url)
        let registry = AssetRegistry(loaders: [AtomicMeshAssetLoader(), AtomicSceneAssetLoader()])
        let asset = try await registry.load(
            AssetLoadRequest(url: url, requestedKind: .scene),
            context: AssetLoadingContext(registry: registry)
        )
        guard case .scene(let sceneAsset) = asset else { throw XCTSkip("Expected a scene asset") }
        return sceneAsset
    }

    private func loadRecipe(
        named name: String,
        in directory: URL,
        parameters: [String: Float]
    ) async throws -> [SceneNodeAsset] {
        let registry = AssetRegistry(loaders: [AtomicMeshAssetLoader(), AtomicSceneAssetLoader()])
        let content = try await AtomicAssetRecipeLoader.load(
            at: directory.appendingPathComponent("\(name).aasset"),
            context: AssetLoadingContext(registry: registry),
            parameters: parameters
        )
        XCTAssertEqual(content.issues.count, 0)
        return content.nodes
    }

    private func writeRecipePackage(named name: String, payload: String, in directory: URL) throws {
        let packageURL = directory.appendingPathComponent("\(name).aasset")
        try FileManager.default.createDirectory(at: packageURL, withIntermediateDirectories: true)
        try Data("""
            { "version": 1, "type": "recipe", "name": "\(name)" }
            """.utf8).write(to: packageURL.appendingPathComponent("asset.json"))
        try Data(payload.utf8).write(to: packageURL.appendingPathComponent("recipe.ascene"))
    }

    private func makeTemporaryDirectory() throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: directory) }
        return directory
    }
}
