import XCTest
@testable import AtomicBase

/// Recipe variation: `choice`, `scatter`, and per-node seed derivation.
///
/// The contract is what makes a seeded recipe worth shipping instead of a baked mesh: the same seed
/// reproduces an instance exactly, a different seed produces a visibly different one, and — the part
/// that decides whether the tool stays usable — editing one node does not reshuffle the others.
@MainActor
final class AssetVariationTests: XCTestCase {

    // MARK: - Choice

    func testChoicePlacesOneOptionAndMarksItGenerated() async throws {
        let scene = try await loadScene("""
            { "version": 1, "nodes": [
              { "name": "Trim", "choice": { "options": [
                  { "weight": 1, "nodes": [{ "name": "Shutters", "procedural": { "type": "box" } }] },
                  { "weight": 1, "nodes": [{ "name": "Bare", "procedural": { "type": "box" } }] }
              ] } }
            ] }
            """)

        let trim = try XCTUnwrap(scene.nodes.first)
        XCTAssertEqual(trim.children.count, 1, "A choice places exactly one option")
        XCTAssertTrue(["Shutters", "Bare"].contains(trim.children[0].name))
        XCTAssertTrue(trim.children[0].isGeneratedContent, "The pick is reproduced from the seed, not authored")
    }

    func testAnOptionWithNoNodesPlacesNothing() async throws {
        // "Half the windows have shutters" is one choice with an empty option, not a probability
        // field bolted onto every node.
        let scene = try await loadScene("""
            { "version": 1, "nodes": [
              { "name": "Trim", "choice": { "options": [
                  { "weight": 0, "nodes": [{ "name": "Shutters", "procedural": { "type": "box" } }] },
                  { "weight": 1 }
              ] } }
            ] }
            """)

        XCTAssertEqual(try XCTUnwrap(scene.nodes.first).children.count, 0)
    }

    func testZeroWeightIsNeverPicked() async throws {
        // An author auditions a variant by weighting it 0 rather than deleting it, so 0 has to mean
        // never — not "rarely".
        for seed in 0..<12 {
            let scene = try await loadRecipeScene(seed: seed, payload: """
                { "version": 1, "nodes": [
                  { "name": "Trim", "choice": { "options": [
                      { "weight": 0, "nodes": [{ "name": "Off", "procedural": { "type": "box" } }] },
                      { "weight": 1, "nodes": [{ "name": "On", "procedural": { "type": "box" } }] }
                  ] } }
                ] }
                """)
            XCTAssertEqual(scene.first?.children.first?.name, "On", "seed \(seed) picked a disabled option")
        }
    }

    func testWeightsShiftTheDistribution() async throws {
        var heavy = 0
        for seed in 0..<40 {
            let scene = try await loadRecipeScene(seed: seed, payload: """
                { "version": 1, "nodes": [
                  { "name": "Trim", "choice": { "options": [
                      { "weight": 9, "nodes": [{ "name": "Common", "procedural": { "type": "box" } }] },
                      { "weight": 1, "nodes": [{ "name": "Rare", "procedural": { "type": "box" } }] }
                  ] } }
                ] }
                """)
            if scene.first?.children.first?.name == "Common" { heavy += 1 }
        }
        // 9:1 over 40 draws: anything below 26 would mean the weights are not being honoured.
        XCTAssertGreaterThan(heavy, 26, "A 9:1 weighting must dominate")
        XCTAssertLessThan(heavy, 40, "…without being the only outcome")
    }

    // MARK: - Scatter

    func testScatterPlacesInstancesInsideTheRegion() async throws {
        let scene = try await loadScene("""
            { "version": 1, "nodes": [
              { "name": "Rubble", "scatter": { "count": 12, "area": [6, 4] },
                "children": [{ "name": "Rock", "procedural": { "type": "box", "data": { "width": 0.2 } } }] }
            ] }
            """)

        let rubble = try XCTUnwrap(scene.nodes.first)
        XCTAssertEqual(rubble.children.count, 12)
        XCTAssertFalse(rubble.children[0].isGeneratedContent, "Instance 0 is the authored subtree")
        XCTAssertTrue(rubble.children.dropFirst().allSatisfy(\.isGeneratedContent))
        for instance in rubble.children.dropFirst() {
            XCTAssertLessThanOrEqual(abs(instance.position.x), 3.0001)
            XCTAssertLessThanOrEqual(abs(instance.position.z), 2.0001)
            XCTAssertEqual(instance.position.y, 0, accuracy: 0.0001, "Scatter is a ground-plane operation")
        }
    }

    func testScatterRespectsMinimumDistanceWhereItCan() async throws {
        let scene = try await loadScene("""
            { "version": 1, "nodes": [
              { "name": "Trees", "scatter": { "count": 8, "area": [20, 20], "minimumDistance": 2 },
                "children": [{ "name": "Tree", "procedural": { "type": "box" } }] }
            ] }
            """)

        let positions = try XCTUnwrap(scene.nodes.first).children.map(\.position)
        for (index, first) in positions.enumerated() {
            for second in positions[(index + 1)...] {
                XCTAssertGreaterThan((first - second).length(), 1.9,
                                     "Instances must keep the spacing the author asked for")
            }
        }
    }

    func testCrowdedScatterFinishesInsteadOfHanging() async throws {
        // A region too small for the count must end up denser than asked — which is visible — rather
        // than searching forever, which is not.
        let scene = try await loadScene("""
            { "version": 1, "nodes": [
              { "name": "Dense", "scatter": { "count": 40, "area": [1, 1], "minimumDistance": 5 },
                "children": [{ "name": "Grain", "procedural": { "type": "box" } }] }
            ] }
            """)

        XCTAssertEqual(try XCTUnwrap(scene.nodes.first).children.count, 40)
    }

    func testScatterJittersRotationAndScale() async throws {
        let scene = try await loadScene("""
            { "version": 1, "nodes": [
              { "name": "Tufts", "scatter": { "count": 10, "area": [4, 4],
                                              "rotationJitter": 180, "scaleJitter": [0.5, 1.5] },
                "children": [{ "name": "Tuft", "procedural": { "type": "box" } }] }
            ] }
            """)

        let instances = try XCTUnwrap(scene.nodes.first).children.dropFirst()
        XCTAssertGreaterThan(Set(instances.map { $0.rotation.y }).count, 5, "Rotations must actually vary")
        for instance in instances {
            XCTAssertGreaterThanOrEqual(instance.scale.x, 0.5)
            XCTAssertLessThanOrEqual(instance.scale.x, 1.5)
            XCTAssertEqual(instance.scale.x, instance.scale.y, accuracy: 0.0001, "Scale jitter is uniform")
            XCTAssertLessThanOrEqual(abs(instance.rotation.y), Float.pi + 0.0001)
        }
    }

    // MARK: - Seeding

    func testTheSameSeedReproducesTheInstanceExactly() async throws {
        let payload = Self.variedRecipe
        let first = try await loadRecipeScene(seed: 7, payload: payload)
        let second = try await loadRecipeScene(seed: 7, payload: payload)

        XCTAssertEqual(describe(first), describe(second),
                       "A seed that did not reproduce its instance would make a recipe unshippable")
    }

    func testADifferentSeedProducesADifferentInstance() async throws {
        let payload = Self.variedRecipe
        let first = try await loadRecipeScene(seed: 7, payload: payload)
        let second = try await loadRecipeScene(seed: 8, payload: payload)

        XCTAssertNotEqual(describe(first), describe(second))
    }

    func testEditingOneNodeDoesNotReshuffleItsNamedNeighbours() async throws {
        // The property that decides whether a seeded asset is usable: an author who tunes one slot
        // must not have the rest of the asset rearrange itself around the edit.
        let before = try await loadRecipeScene(seed: 3, payload: """
            { "version": 1, "nodes": [
              { "name": "Left", "scatter": { "count": 6, "area": [4, 4] },
                "children": [{ "name": "Rock", "procedural": { "type": "box" } }] },
              { "name": "Middle", "choice": { "options": [
                  { "weight": 1, "nodes": [{ "name": "A", "procedural": { "type": "box" } }] },
                  { "weight": 1, "nodes": [{ "name": "B", "procedural": { "type": "box" } }] }
              ] } },
              { "name": "Right", "scatter": { "count": 5, "area": [4, 4] },
                "children": [{ "name": "Rock", "procedural": { "type": "box" } }] }
            ] }
            """)
        // The edit: Middle's own content changes, and a node is inserted before Right.
        let after = try await loadRecipeScene(seed: 3, payload: """
            { "version": 1, "nodes": [
              { "name": "Left", "scatter": { "count": 6, "area": [4, 4] },
                "children": [{ "name": "Rock", "procedural": { "type": "box" } }] },
              { "name": "Middle", "choice": { "options": [
                  { "weight": 1, "nodes": [{ "name": "A", "procedural": { "type": "cylinder" } }] },
                  { "weight": 1, "nodes": [{ "name": "B", "procedural": { "type": "cylinder" } }] }
              ] } },
              { "name": "Inserted", "procedural": { "type": "box" } },
              { "name": "Right", "scatter": { "count": 5, "area": [4, 4] },
                "children": [{ "name": "Rock", "procedural": { "type": "box" } }] }
            ] }
            """)

        let leftBefore = try XCTUnwrap(before.first { $0.name == "Left" })
        let leftAfter = try XCTUnwrap(after.first { $0.name == "Left" })
        XCTAssertEqual(describe([leftBefore]), describe([leftAfter]), "An untouched neighbour must not move")

        let rightBefore = try XCTUnwrap(before.first { $0.name == "Right" })
        let rightAfter = try XCTUnwrap(after.first { $0.name == "Right" })
        XCTAssertEqual(describe([rightBefore]), describe([rightAfter]),
                       "Naming a node is what pins it: inserting a sibling above must not reshuffle it")

        let middleBefore = try XCTUnwrap(before.first { $0.name == "Middle" })
        let middleAfter = try XCTUnwrap(after.first { $0.name == "Middle" })
        XCTAssertEqual(middleBefore.children.first?.name, middleAfter.children.first?.name,
                       "…and the edited node keeps its own pick, since its identity did not change")
    }

    func testARecipeWithNoResolutionNodesIsUnaffectedByTheSeed() async throws {
        let payload = """
            { "version": 1, "nodes": [
              { "name": "Post", "procedural": { "type": "cylinder" }, "position": [1, 0, 0] }
            ] }
            """
        let first = try await loadRecipeScene(seed: 1, payload: payload)
        let second = try await loadRecipeScene(seed: 999, payload: payload)

        XCTAssertEqual(describe(first), describe(second),
                       "A seed must do nothing at all to an asset that declares no variation")
    }

    func testSeedsAreStableAcrossProcessesByConstruction() {
        // Fixed constants, not `Hasher`: the value below is a regression pin, so a change to the
        // mixing is a deliberate act rather than an accident that silently reshuffles every asset.
        XCTAssertEqual(AssetSeedMixing.mix(rootSeed: 7, path: "Fence/Post", salt: 0), 315_902_345)
        XCTAssertNotEqual(
            AssetSeedMixing.mix(rootSeed: 7, path: "Fence/Post", salt: 0),
            AssetSeedMixing.mix(rootSeed: 7, path: "Fence/Post", salt: 1)
        )
    }

    func testRepeatedSubtreesVaryPerCopy() async throws {
        // A scatter inside a repeated bay must differ per bay; without a per-copy seed branch every
        // bay would get the same "random" arrangement, which reads as an obvious tile.
        let scene = try await loadScene("""
            { "version": 1, "nodes": [
              { "name": "Bays", "repeat": { "count": 3, "spacing": 5 },
                "children": [{ "name": "Bay", "scatter": { "count": 4, "area": [3, 3] },
                               "children": [{ "name": "Crate", "procedural": { "type": "box" } }] }] }
            ] }
            """)

        let bays = try XCTUnwrap(scene.nodes.first).children
        XCTAssertEqual(bays.count, 3)
        let arrangements = bays.map { bay in
            bay.children.dropFirst().map { "\(round($0.position.x * 1000))" }.joined(separator: ",")
        }
        XCTAssertEqual(Set(arrangements).count, 3, "Each copy of a subtree gets its own variation")
    }

    // MARK: - Helpers

    /// A stable string for a subtree: names, positions, rotations and scales, rounded so float noise
    /// does not make an equal instance look different.
    private func describe(_ nodes: [SceneNodeAsset], depth: Int = 0) -> String {
        nodes.map { node in
            let position = "\(round(node.position.x * 1000)),\(round(node.position.y * 1000)),\(round(node.position.z * 1000))"
            let rotation = "\(round(node.rotation.y * 1000))"
            let scale = "\(round(node.scale.x * 1000))"
            let children = describe(node.children, depth: depth + 1)
            return "\(String(repeating: " ", count: depth))\(node.name)|\(position)|\(rotation)|\(scale)\n\(children)"
        }.joined()
    }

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

    /// Loads a recipe at a given placement seed — the only input an author varies to get another
    /// instance.
    private func loadRecipeScene(seed: Int, payload: String) async throws -> [SceneNodeAsset] {
        let directory = try makeTemporaryDirectory()
        let packageURL = directory.appendingPathComponent("asset.aasset")
        try FileManager.default.createDirectory(at: packageURL, withIntermediateDirectories: true)
        try Data("""
            { "version": 1, "type": "recipe", "name": "asset" }
            """.utf8).write(to: packageURL.appendingPathComponent("asset.json"))
        try Data(payload.utf8).write(to: packageURL.appendingPathComponent("recipe.ascene"))

        let registry = AssetRegistry(loaders: [AtomicMeshAssetLoader(), AtomicSceneAssetLoader()])
        let content = try await AtomicAssetRecipeLoader.load(
            at: packageURL,
            context: AssetLoadingContext(registry: registry),
            seed: seed
        )
        XCTAssertEqual(content.issues.count, 0)
        return content.nodes
    }

    private static let variedRecipe = """
        { "version": 1, "nodes": [
          { "name": "Field", "scatter": { "count": 8, "area": [5, 5], "rotationJitter": 90 },
            "children": [{ "name": "Rock", "procedural": { "type": "box" } }] },
          { "name": "Trim", "choice": { "options": [
              { "weight": 1, "nodes": [{ "name": "A", "procedural": { "type": "box" } }] },
              { "weight": 1, "nodes": [{ "name": "B", "procedural": { "type": "box" } }] },
              { "weight": 1, "nodes": [{ "name": "C", "procedural": { "type": "box" } }] }
          ] } }
        ] }
        """

    private func makeTemporaryDirectory() throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: directory) }
        return directory
    }
}
