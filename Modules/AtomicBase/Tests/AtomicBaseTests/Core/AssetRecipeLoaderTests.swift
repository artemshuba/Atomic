import XCTest
@testable import AtomicBase

/// A scene node carrying a `recipe` source expands
/// that `.aasset` package's recipe payload in place. These tests pin the expansion contract — content,
/// ordering, provenance, transitive nesting — and the two ways a reference can go wrong (missing
/// file, reference cycle), both of which must degrade to a single reported node rather than a
/// failed or hung load.
@MainActor
final class AssetRecipeLoaderTests: XCTestCase {
    func testRecipeNodeExpandsRecipeContentAsChildren() async throws {
        let directory = try makeTemporaryDirectory()
        try write(Self.tentRecipe, to: directory, named: "tent.aasset")
        try write(
            """
            {
              "version": 1,
              "nodes": [
                { "name": "Camp", "recipe": { "asset": "tent.aasset" }, "position": [2, 0, 0] }
              ]
            }
            """,
            to: directory,
            named: "camp.ascene"
        )

        let scene = try await loadScene(at: directory.appendingPathComponent("camp.ascene"))

        XCTAssertEqual(scene.issues.count, 0, "A resolvable recipe must load without issues")
        XCTAssertEqual(scene.nodes.count, 1)
        let camp = scene.nodes[0]
        XCTAssertEqual(camp.name, "Camp")
        XCTAssertEqual(camp.position.x, 2, accuracy: 0.0001, "The placing node keeps its own transform")
        XCTAssertEqual(camp.children.map(\.name), ["Pole", "Canvas"])
        XCTAssertNotNil(camp.children[0].mesh, "Expanded children carry the recipe's geometry")
        XCTAssertEqual(camp.children[1].position.y, 1.5, accuracy: 0.0001)
    }

    func testExpandedNodeRecordsRecipeProvenance() async throws {
        let directory = try makeTemporaryDirectory()
        try write(Self.tentRecipe, to: directory, named: "tent.aasset")
        try write(
            """
            { "version": 1, "nodes": [{ "name": "Camp", "recipe": { "asset": "tent.aasset" } }] }
            """,
            to: directory,
            named: "camp.ascene"
        )

        let scene = try await loadScene(at: directory.appendingPathComponent("camp.ascene"))

        // Provenance is what lets a host re-serialize the reference instead of the expansion, and
        // lets an editor tell generated children from authored ones.
        XCTAssertEqual(scene.nodes[0].recipeAssetReference, "tent.aasset")
        XCTAssertNil(scene.nodes[0].children[0].recipeAssetReference, "Only the placing node is a reference")
    }

    func testAuthoredChildrenFollowTheExpansion() async throws {
        let directory = try makeTemporaryDirectory()
        try write(Self.tentRecipe, to: directory, named: "tent.aasset")
        try write(
            """
            {
              "version": 1,
              "nodes": [{
                "name": "Camp",
                "recipe": { "asset": "tent.aasset" },
                "children": [{ "name": "Banner", "procedural": { "type": "cube" } }]
              }]
            }
            """,
            to: directory,
            named: "camp.ascene"
        )

        let scene = try await loadScene(at: directory.appendingPathComponent("camp.ascene"))

        // The recipe is the base; anything authored on the placing node reads as an addition on top.
        XCTAssertEqual(scene.nodes[0].children.map(\.name), ["Pole", "Canvas", "Banner"])
    }

    func testRecipeReferencingAnotherRecipeExpandsTransitively() async throws {
        let directory = try makeTemporaryDirectory()
        try write(Self.tentRecipe, to: directory, named: "tent.aasset")
        try write(
            """
            {
              "version": 1,
              "nodes": [
                { "name": "Tent A", "recipe": { "asset": "../tent.aasset" }, "position": [-1, 0, 0] },
                { "name": "Tent B", "recipe": { "asset": "../tent.aasset" }, "position": [1, 0, 0] }
              ]
            }
            """,
            to: directory,
            named: "camp.aasset"
        )
        try write(
            """
            { "version": 1, "nodes": [{ "name": "Site", "recipe": { "asset": "camp.aasset" } }] }
            """,
            to: directory,
            named: "site.ascene"
        )

        let scene = try await loadScene(at: directory.appendingPathComponent("site.ascene"))

        XCTAssertEqual(scene.issues.count, 0)
        let site = scene.nodes[0]
        XCTAssertEqual(site.children.map(\.name), ["Tent A", "Tent B"])
        XCTAssertEqual(site.children[0].children.map(\.name), ["Pole", "Canvas"])
        XCTAssertEqual(site.children[1].children.map(\.name), ["Pole", "Canvas"])
        XCTAssertEqual(site.children[1].position.x, 1, accuracy: 0.0001)
    }

    func testSelfReferencingRecipeReportsACycleInsteadOfRecursing() async throws {
        let directory = try makeTemporaryDirectory()
        try write(
            """
            {
              "version": 1,
              "nodes": [
                { "name": "Body", "procedural": { "type": "cube" } },
                { "name": "Nested", "recipe": { "asset": "../loop.aasset" } }
              ]
            }
            """,
            to: directory,
            named: "loop.aasset"
        )
        try write(
            """
            { "version": 1, "nodes": [{ "name": "Placed", "recipe": { "asset": "loop.aasset" } }] }
            """,
            to: directory,
            named: "scene.ascene"
        )

        let scene = try await loadScene(at: directory.appendingPathComponent("scene.ascene"))

        // The outer expansion succeeds; only the inner self-reference is refused, so the recipe's
        // own geometry still loads.
        let placed = scene.nodes[0]
        XCTAssertEqual(placed.children.map(\.name), ["Body", "Nested"])
        XCTAssertTrue(placed.children[1].children.isEmpty, "The cyclic reference expands to nothing")

        let issue = try XCTUnwrap(scene.issues.first)
        XCTAssertEqual(scene.issues.count, 1)
        XCTAssertEqual(issue.kind, .missingRecipeFile)
        XCTAssertEqual(issue.referencedPath, "../loop.aasset", "Reported exactly as the document wrote it")
        XCTAssertTrue(
            issue.underlyingErrorDescription.contains("cycle"),
            "Expected a cycle diagnosis, got: \(issue.underlyingErrorDescription)"
        )
    }

    func testMutualRecipeCycleIsRefusedAtTheSecondHop() async throws {
        let directory = try makeTemporaryDirectory()
        try write(
            """
            { "version": 1, "nodes": [{ "name": "A Body", "recipe": { "asset": "../b.aasset" } }] }
            """,
            to: directory,
            named: "a.aasset"
        )
        try write(
            """
            { "version": 1, "nodes": [{ "name": "B Body", "recipe": { "asset": "../a.aasset" } }] }
            """,
            to: directory,
            named: "b.aasset"
        )
        try write(
            """
            { "version": 1, "nodes": [{ "name": "Placed", "recipe": { "asset": "a.aasset" } }] }
            """,
            to: directory,
            named: "scene.ascene"
        )

        let scene = try await loadScene(at: directory.appendingPathComponent("scene.ascene"))

        XCTAssertEqual(scene.nodes[0].children.map(\.name), ["A Body"])
        XCTAssertEqual(scene.nodes[0].children[0].children.map(\.name), ["B Body"])
        XCTAssertTrue(scene.nodes[0].children[0].children[0].children.isEmpty)
        XCTAssertEqual(scene.issues.count, 1)
        XCTAssertEqual(scene.issues[0].kind, .missingRecipeFile)
    }

    func testMissingRecipeFileDegradesToAnIssueAndKeepsTheNode() async throws {
        let directory = try makeTemporaryDirectory()
        try write(
            """
            {
              "version": 1,
              "nodes": [{
                "name": "Camp",
                "recipe": { "asset": "absent.aasset" },
                "position": [0, 3, 0],
                "children": [{ "name": "Banner", "procedural": { "type": "cube" } }]
              }]
            }
            """,
            to: directory,
            named: "camp.ascene"
        )

        let scene = try await loadScene(at: directory.appendingPathComponent("camp.ascene"))

        let camp = scene.nodes[0]
        XCTAssertEqual(camp.position.y, 3, accuracy: 0.0001, "An unresolved recipe keeps the node's transform")
        XCTAssertEqual(camp.children.map(\.name), ["Banner"], "and its authored children")
        XCTAssertEqual(scene.issues.count, 1)
        XCTAssertEqual(scene.issues[0].kind, .missingRecipeFile)
        XCTAssertEqual(scene.issues[0].referencedPath, "absent.aasset")
        XCTAssertEqual(scene.issues[0].path, "nodes[0].recipe.asset")
    }

    func testRecipeFromANewerFormatVersionIsRefused() async throws {
        let directory = try makeTemporaryDirectory()
        try write(
            """
            { "version": 99, "nodes": [{ "name": "Body", "procedural": { "type": "cube" } }] }
            """,
            to: directory,
            named: "future.aasset"
        )
        try write(
            """
            { "version": 1, "nodes": [{ "name": "Placed", "recipe": { "asset": "future.aasset" } }] }
            """,
            to: directory,
            named: "scene.ascene"
        )

        let scene = try await loadScene(at: directory.appendingPathComponent("scene.ascene"))

        // Expanding a partially-understood recipe would silently drop content; refusing it reports.
        XCTAssertTrue(scene.nodes[0].children.isEmpty)
        XCTAssertEqual(scene.issues.count, 1)
        XCTAssertEqual(scene.issues[0].kind, .missingRecipeFile)
        XCTAssertTrue(scene.issues[0].underlyingErrorDescription.contains("unsupportedRecipeVersion"))
    }

    // MARK: - Parameters

    func testPlacementOverridesDriveGeometryThroughParameterReferences() async throws {
        let directory = try makeTemporaryDirectory()
        try write(Self.parameterizedTent, to: directory, named: "tent.aasset")
        try write(
            """
            {
              "version": 1,
              "nodes": [
                { "name": "Default", "recipe": { "asset": "tent.aasset" } },
                { "name": "Tall", "recipe": { "asset": "tent.aasset", "parameters": { "height": 4 } } }
              ]
            }
            """,
            to: directory,
            named: "camp.ascene"
        )

        let scene = try await loadScene(at: directory.appendingPathComponent("camp.ascene"))

        XCTAssertEqual(scene.issues.count, 0)
        let byDefault = try XCTUnwrap(scene.nodes.first { $0.name == "Default" })
        let tall = try XCTUnwrap(scene.nodes.first { $0.name == "Tall" })

        // The declared default drives the first placement…
        XCTAssertEqual(byDefault.children[0].scale.y, 2, accuracy: 0.0001)
        // …and the override drives the second, from the same document.
        XCTAssertEqual(tall.children[0].scale.y, 4, accuracy: 0.0001)
        // A reference with scale/offset applies both: height * 0.5 + 0.05.
        XCTAssertEqual(byDefault.children[1].position.y, 1.05, accuracy: 0.0001)
        XCTAssertEqual(tall.children[1].position.y, 2.05, accuracy: 0.0001)
        // Literal components alongside a reference are untouched.
        XCTAssertEqual(tall.children[0].scale.x, 0.1, accuracy: 0.0001)
    }

    func testOverrideOutsideTheDeclaredRangeIsClamped() async throws {
        let directory = try makeTemporaryDirectory()
        try write(Self.parameterizedTent, to: directory, named: "tent.aasset")
        try write(
            """
            {
              "version": 1,
              "nodes": [
                { "name": "Huge", "recipe": { "asset": "tent.aasset", "parameters": { "height": 99 } } }
              ]
            }
            """,
            to: directory,
            named: "camp.ascene"
        )

        let scene = try await loadScene(at: directory.appendingPathComponent("camp.ascene"))

        // Pinned to the declared maximum rather than producing geometry the author called impossible.
        XCTAssertEqual(scene.nodes[0].children[0].scale.y, 5, accuracy: 0.0001)
    }

    func testUnknownParameterReferenceFallsBackToItsOwnDefault() async throws {
        let directory = try makeTemporaryDirectory()
        try write(
            """
            {
              "version": 1,
              "parameters": [{ "key": "height", "default": 2 }],
              "nodes": [
                { "name": "Pole", "procedural": { "type": "cube" },
                  "scale": [1, { "param": "heigth", "default": 3 }, 1] }
              ]
            }
            """,
            to: directory,
            named: "typo.aasset"
        )
        try write(
            """
            { "version": 1, "nodes": [{ "name": "Placed", "recipe": { "asset": "typo.aasset" } }] }
            """,
            to: directory,
            named: "scene.ascene"
        )

        let scene = try await loadScene(at: directory.appendingPathComponent("scene.ascene"))

        // A misspelled parameter must not silently collapse the part to zero; it falls back to the
        // reference's own declared default. (Reporting it is a documented residual — resolution runs
        // on the nonisolated load path too, where the issue collector is unreachable.)
        XCTAssertEqual(scene.nodes[0].children[0].scale.y, 3, accuracy: 0.0001)
    }

    func testOverrideOfAnUndeclaredParameterIsIgnored() async throws {
        let directory = try makeTemporaryDirectory()
        try write(Self.parameterizedTent, to: directory, named: "tent.aasset")
        try write(
            """
            {
              "version": 1,
              "nodes": [
                { "name": "Placed", "recipe": { "asset": "tent.aasset", "parameters": { "width": 9 } } }
              ]
            }
            """,
            to: directory,
            named: "camp.ascene"
        )

        let scene = try await loadScene(at: directory.appendingPathComponent("camp.ascene"))

        // The recipe's parameter list is its contract: an override it never declared changes nothing.
        XCTAssertEqual(scene.nodes[0].children[0].scale.y, 2, accuracy: 0.0001)
        XCTAssertEqual(scene.issues.count, 0)
    }

    func testParameterReferencesReachInsideProceduralPayloads() async throws {
        let directory = try makeTemporaryDirectory()
        try write(
            """
            {
              "version": 1,
              "parameters": [{ "key": "width", "default": 1, "min": 0.5, "max": 8 }],
              "nodes": [
                { "name": "Slab", "procedural": {
                    "type": "plane",
                    "data": { "width": { "param": "width" }, "depth": 2 } } }
              ]
            }
            """,
            to: directory,
            named: "slab.aasset"
        )
        try write(
            """
            {
              "version": 1,
              "nodes": [
                { "name": "Narrow", "recipe": { "asset": "slab.aasset" } },
                { "name": "Wide", "recipe": { "asset": "slab.aasset", "parameters": { "width": 6 } } }
              ]
            }
            """,
            to: directory,
            named: "scene.ascene"
        )

        let scene = try await loadScene(at: directory.appendingPathComponent("scene.ascene"))

        XCTAssertEqual(scene.issues.count, 0)
        let narrow = try XCTUnwrap(scene.nodes.first { $0.name == "Narrow" }?.children.first?.mesh)
        let wide = try XCTUnwrap(scene.nodes.first { $0.name == "Wide" }?.children.first?.mesh)

        // The dial reaches a generator's own parameter, not just the node transform: the two
        // placements build genuinely different geometry from one document.
        let narrowSpan = narrow.vertices.map(\.position.x)
        let wideSpan = wide.vertices.map(\.position.x)
        let narrowWidth = (narrowSpan.max() ?? 0) - (narrowSpan.min() ?? 0)
        let wideWidth = (wideSpan.max() ?? 0) - (wideSpan.min() ?? 0)
        XCTAssertEqual(narrowWidth, 1, accuracy: 0.0001)
        XCTAssertEqual(wideWidth, 6, accuracy: 0.0001)
    }

    func testProceduralPayloadKeepsObjectsThatMerelyContainAParamKey() async throws {
        let directory = try makeTemporaryDirectory()
        try write(
            """
            {
              "version": 1,
              "parameters": [{ "key": "size", "default": 2 }],
              "nodes": [
                { "name": "Box", "procedural": {
                    "type": "cube",
                    "data": { "size": { "param": "size" }, "note": { "param": "size", "extra": 1 } } } }
              ]
            }
            """,
            to: directory,
            named: "box.aasset"
        )
        try write(
            """
            { "version": 1, "nodes": [{ "name": "Placed", "recipe": { "asset": "box.aasset" } }] }
            """,
            to: directory,
            named: "scene.ascene"
        )

        let scene = try await loadScene(at: directory.appendingPathComponent("scene.ascene"))

        // `note` carries a foreign key alongside `param`, so it is a generator's own object, not a
        // reference — it must survive untouched while the real reference resolves.
        let mesh = try XCTUnwrap(scene.nodes[0].children.first?.mesh)
        let span = mesh.vertices.map(\.position.x)
        XCTAssertEqual((span.max() ?? 0) - (span.min() ?? 0), 2, accuracy: 0.0001)
    }

    func testOrdinarySceneVectorsAreUnaffectedByTheReferenceForm() async throws {
        let directory = try makeTemporaryDirectory()
        try write(
            """
            {
              "version": 1,
              "nodes": [{ "name": "Plain", "procedural": { "type": "cube" }, "scale": [2, 3, 4] }]
            }
            """,
            to: directory,
            named: "plain.ascene"
        )

        let scene = try await loadScene(at: directory.appendingPathComponent("plain.ascene"))

        // Plain numeric vectors decode exactly as before parameters existed.
        XCTAssertEqual(scene.nodes[0].scale.x, 2, accuracy: 0.0001)
        XCTAssertEqual(scene.nodes[0].scale.y, 3, accuracy: 0.0001)
        XCTAssertEqual(scene.nodes[0].scale.z, 4, accuracy: 0.0001)
        XCTAssertEqual(scene.issues.count, 0)
    }

    // MARK: - .aasset packages

    func testRecipeInsideAnAssetPackageExpandsLikeABareOne() async throws {
        let directory = try makeTemporaryDirectory()
        try writePackage(named: "Tent", payload: Self.tentRecipe, in: directory)
        try write(
            """
            { "version": 1, "nodes": [{ "name": "Camp", "recipe": { "asset": "Tent.aasset" } }] }
            """,
            to: directory,
            named: "camp.ascene"
        )

        let scene = try await loadScene(at: directory.appendingPathComponent("camp.ascene"))

        XCTAssertEqual(scene.issues.count, 0)
        XCTAssertEqual(scene.nodes[0].children.map(\.name), ["Pole", "Canvas"])
        XCTAssertEqual(scene.nodes[0].recipeAssetReference, "Tent.aasset")
    }

    func testPackageResolvesMeshReferencesRelativeToItself() async throws {
        let directory = try makeTemporaryDirectory()
        // A recipe's generated geometry lives inside its package; the payload addresses it relative to
        // the package root, which is the whole point of keeping the two together.
        try writePackage(
            named: "Tent",
            payload: """
                {
                  "version": 1,
                  "nodes": [{ "name": "Body", "mesh": "Meshes/body.amesh" }]
                }
                """,
            in: directory
        )
        let meshesURL = directory.appendingPathComponent("Tent.aasset/Meshes")
        try FileManager.default.createDirectory(at: meshesURL, withIntermediateDirectories: true)
        try Data(Self.triangleMeshJSON.utf8).write(to: meshesURL.appendingPathComponent("body.amesh"))
        try write(
            """
            { "version": 1, "nodes": [{ "name": "Camp", "recipe": { "asset": "Tent.aasset" } }] }
            """,
            to: directory,
            named: "camp.ascene"
        )

        let registry = AssetRegistry(loaders: [AtomicMeshAssetLoader(), AtomicSceneAssetLoader()])
        let context = AssetLoadingContext(registry: registry)
        let asset = try await registry.load(
            AssetLoadRequest(url: directory.appendingPathComponent("camp.ascene"), requestedKind: .scene),
            context: context
        )
        guard case .scene(let scene) = asset else { return XCTFail("Expected a scene") }

        XCTAssertEqual(scene.issues.count, 0, "The in-package mesh must resolve")
        XCTAssertNotNil(scene.nodes[0].children.first?.mesh)
    }

    func testPackageDeclaringAnotherKindIsRefused() async throws {
        let directory = try makeTemporaryDirectory()
        try writePackage(named: "Tent", payload: Self.tentRecipe, in: directory, kind: "somethingElse")
        try write(
            """
            { "version": 1, "nodes": [{ "name": "Camp", "recipe": { "asset": "Tent.aasset" } }] }
            """,
            to: directory,
            named: "camp.ascene"
        )

        let scene = try await loadScene(at: directory.appendingPathComponent("camp.ascene"))

        // Refused rather than guessed: the manifest is the authority on what the payload is.
        XCTAssertTrue(scene.nodes[0].children.isEmpty)
        XCTAssertEqual(scene.issues.first?.kind, .missingRecipeFile)
    }

    func testPackageWithoutAManifestIsRefused() async throws {
        let directory = try makeTemporaryDirectory()
        let packageURL = directory.appendingPathComponent("Tent.aasset")
        try FileManager.default.createDirectory(at: packageURL, withIntermediateDirectories: true)
        try Data(Self.tentRecipe.utf8).write(to: packageURL.appendingPathComponent("recipe.ascene"))
        try write(
            """
            { "version": 1, "nodes": [{ "name": "Camp", "recipe": { "asset": "Tent.aasset" } }] }
            """,
            to: directory,
            named: "camp.ascene"
        )

        let scene = try await loadScene(at: directory.appendingPathComponent("camp.ascene"))

        // A directory with a payload but no manifest is not an asset — otherwise any folder named
        // `.aasset` would be silently adopted.
        XCTAssertTrue(scene.nodes[0].children.isEmpty)
        XCTAssertEqual(scene.issues.first?.kind, .missingRecipeFile)
    }

    func testManifestFromANewerVersionIsRefused() async throws {
        let directory = try makeTemporaryDirectory()
        try writePackage(named: "Tent", payload: Self.tentRecipe, in: directory, manifestVersion: 99)
        try write(
            """
            { "version": 1, "nodes": [{ "name": "Camp", "recipe": { "asset": "Tent.aasset" } }] }
            """,
            to: directory,
            named: "camp.ascene"
        )

        let scene = try await loadScene(at: directory.appendingPathComponent("camp.ascene"))

        XCTAssertTrue(scene.nodes[0].children.isEmpty)
        XCTAssertEqual(scene.issues.first?.kind, .missingRecipeFile)
    }

    // MARK: - Size limit

    func testSizeLimitIsPositionalNotJustDimensional() {
        let manifest = AtomicAssetPackage.Manifest(
            kind: .recipe,
            name: "Camp",
            maximumSize: [6, 4, 6]
        )

        // A 1 m cube standing on the ground at the centre fits.
        let centred = AxisAlignedBoundingBox(min: Vector3(-0.5, 0, -0.5), max: Vector3(0.5, 1, 0.5))
        XCTAssertEqual(manifest.exceededAxes(for: centred), [])

        // The same cube moved outside the footprint does NOT fit, even though it is still 1 m wide.
        // Comparing sizes alone would call this a fit and contradict the grid the author is looking at.
        let outside = AxisAlignedBoundingBox(min: Vector3(3.2, 0, -0.5), max: Vector3(4.2, 1, 0.5))
        XCTAssertEqual(manifest.exceededAxes(for: outside), ["past the width"])

        // Height is measured from the ground up, not centred: a tall object breaches upward only.
        let tall = AxisAlignedBoundingBox(min: Vector3(-0.5, 0, -0.5), max: Vector3(0.5, 5, 0.5))
        XCTAssertEqual(manifest.exceededAxes(for: tall), ["over the height"])

        // Sunk below the floor also counts — the limit box stands on y = 0 — and says so, rather
        // than reporting "height" and reading as "too tall".
        let sunk = AxisAlignedBoundingBox(min: Vector3(-0.5, -1, -0.5), max: Vector3(0.5, 1, 0.5))
        XCTAssertEqual(manifest.exceededAxes(for: sunk), ["below the ground"])
    }

    func testNoLimitDeclaredNeverReportsAnything() {
        let manifest = AtomicAssetPackage.Manifest(kind: .recipe, name: "Free")
        let huge = AxisAlignedBoundingBox(min: Vector3(-50, 0, -50), max: Vector3(50, 50, 50))
        XCTAssertEqual(manifest.exceededAxes(for: huge), [])
    }

    func testRewrittenSceneNeedsCacheBypassOnOneRegistry() async throws {
        let directory = try makeTemporaryDirectory()
        try write(Self.tentRecipe, to: directory, named: "tent.arecipe")
        let sceneURL = directory.appendingPathComponent("main.ascene")
        try write(
            """
            { "version": 1, "nodes": [{ "name": "Lone Light", "light": { "type": "directional" } }] }
            """,
            to: directory,
            named: "main.ascene"
        )

        // ONE registry across the whole cycle - the editor holds one for the lifetime of a project,
        // and every earlier round-trip test built a fresh registry per load, which is exactly why
        // none of them caught this.
        let registry = AssetRegistry(loaders: [AtomicSceneAssetLoader()])
        let context = AssetLoadingContext(registry: registry)

        let first = try await registry.load(
            AssetLoadRequest(url: sceneURL, requestedKind: .scene), context: context
        )
        guard case .scene(let template) = first else { throw XCTSkip("expected scene") }
        XCTAssertEqual(template.nodes.count, 1)

        // The scene gains a placement ON DISK - what the asset-editing flow's entry save does.
        try write(
            """
            {
              "version": 1,
              "nodes": [
                { "name": "Lone Light", "light": { "type": "directional" } },
                { "name": "Camp", "recipe": { "asset": "tent.arecipe" } }
              ]
            }
            """,
            to: directory,
            named: "main.ascene"
        )

        // .useCached serves the stale pre-placement scene - the documented trap that made a placed
        // asset vanish when leaving the asset editor.
        let cached = try await registry.load(
            AssetLoadRequest(url: sceneURL, requestedKind: .scene), context: context
        )
        guard case .scene(let stale) = cached else { throw XCTSkip("expected scene") }
        XCTAssertEqual(stale.nodes.count, 1, "useCached must serve the cache - that is its contract")

        // .reloadIgnoringCache is what the flow must use after writing the file it is about to read.
        let fresh = try await registry.load(
            AssetLoadRequest(url: sceneURL, requestedKind: .scene, cachePolicy: .reloadIgnoringCache),
            context: context
        )
        guard case .scene(let reloaded) = fresh else { throw XCTSkip("expected scene") }
        XCTAssertEqual(reloaded.nodes.count, 2)
        let camp = try XCTUnwrap(reloaded.nodes.first { $0.name == "Camp" })
        XCTAssertEqual(camp.recipeAssetReference, "tent.arecipe")
        XCTAssertFalse(camp.children.isEmpty, "The placement must come back expanded")
    }

    // MARK: - Helpers

    private static let parameterizedTent = """
        {
          "version": 1,
          "name": "Tent",
          "parameters": [
            { "key": "height", "title": "Height", "default": 2, "min": 1, "max": 5, "group": "Proportions" }
          ],
          "nodes": [
            { "name": "Pole", "procedural": { "type": "cube" },
              "scale": [0.1, { "param": "height" }, 0.1] },
            { "name": "Ridge", "procedural": { "type": "cube" },
              "position": [0, { "param": "height", "scale": 0.5, "offset": 0.05 }, 0] }
          ]
        }
        """

    private static let tentRecipe = """
        {
          "version": 1,
          "name": "Tent",
          "nodes": [
            { "name": "Pole", "procedural": { "type": "cube" }, "scale": [0.1, 2, 0.1] },
            { "name": "Canvas", "procedural": { "type": "plane" }, "position": [0, 1.5, 0] }
          ]
        }
        """

    private func loadScene(at url: URL) async throws -> SceneAsset {
        let registry = AssetRegistry(loaders: [AtomicSceneAssetLoader()])
        let context = AssetLoadingContext(registry: registry)
        let asset = try await registry.load(
            AssetLoadRequest(url: url, requestedKind: .scene),
            context: context
        )
        guard case .scene(let sceneAsset) = asset else {
            throw XCTSkip("Expected a scene asset")
        }
        return sceneAsset
    }

    /// Writes a `.aasset` package: manifest plus payload, the shape the editor creates.
    private func writePackage(
        named name: String,
        payload: String,
        in directory: URL,
        kind: String = "recipe",
        manifestVersion: Int = 1
    ) throws {
        let packageURL = directory.appendingPathComponent("\(name).aasset")
        try FileManager.default.createDirectory(at: packageURL, withIntermediateDirectories: true)
        let manifest = """
            { "version": \(manifestVersion), "type": "\(kind)", "name": "\(name)" }
            """
        try Data(manifest.utf8).write(to: packageURL.appendingPathComponent("asset.json"))
        try Data(payload.utf8).write(to: packageURL.appendingPathComponent("recipe.ascene"))
    }

    private static let triangleMeshJSON = """
        {
          "vertices": [
            { "position": [0, 0, 0] },
            { "position": [1, 0, 0] },
            { "position": [0, 1, 0] }
          ],
          "indices": [0, 1, 2]
        }
        """

    /// Writes a test document. A `.aasset` name produces a package (manifest + payload); anything
    /// else is written verbatim, which is what scene documents need.
    private func write(_ json: String, to directory: URL, named name: String) throws {
        let url = directory.appendingPathComponent(name)
        guard AtomicAssetPackage.isPackage(url) else {
            try Data(json.utf8).write(to: url)
            return
        }
        try writePackage(
            named: url.deletingPathExtension().lastPathComponent,
            payload: json,
            in: directory
        )
    }

    private func makeTemporaryDirectory() throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: directory) }
        return directory
    }
}
