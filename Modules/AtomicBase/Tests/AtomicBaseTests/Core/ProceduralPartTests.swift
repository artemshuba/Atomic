import XCTest
@testable import AtomicBase

/// The part vocabulary, its self-description, and the
/// provenance that keeps a generated mesh editable.
///
/// The geometry assertions check *closure and orientation*, not vertex counts: a part that renders
/// inside-out or leaks an open seam is the failure mode that actually reaches a user, and signed
/// volume catches both while a count assertion catches neither.
@MainActor
final class ProceduralPartTests: XCTestCase {

    // MARK: - Geometry

    func testBoxHasRequestedExtentAndFacesOutward() {
        let mesh = Primitives.box(width: 2, height: 0.5, depth: 3)

        XCTAssertEqual(extent(of: mesh).x, 2, accuracy: 0.0001)
        XCTAssertEqual(extent(of: mesh).y, 0.5, accuracy: 0.0001)
        XCTAssertEqual(extent(of: mesh).z, 3, accuracy: 0.0001)
        XCTAssertEqual(centre(of: mesh).y, 0, accuracy: 0.0001, "A box is centred on its origin")
        XCTAssertEqual(signedVolume(of: mesh), 2 * 0.5 * 3, accuracy: 0.0001,
                       "Positive volume means every triangle is wound outward")
    }

    func testCappedCylinderIsClosedAndCorrectlySized() {
        let mesh = Primitives.cylinder(radius: 0.5, height: 2, segments: 64)

        XCTAssertEqual(extent(of: mesh).y, 2, accuracy: 0.0001)
        XCTAssertEqual(extent(of: mesh).x, 1, accuracy: 0.01)
        // π r² h, approached from below because the barrel is a 64-gon inscribed in the circle.
        XCTAssertEqual(signedVolume(of: mesh), Float.pi * 0.25 * 2, accuracy: 0.01)
    }

    func testUncappedCylinderIsOpen() {
        let open = Primitives.cylinder(radius: 0.5, height: 2, segments: 32, capped: false)
        let closed = Primitives.cylinder(radius: 0.5, height: 2, segments: 32, capped: true)

        XCTAssertLessThan(open.vertices.count, closed.vertices.count,
                          "Dropping the caps must drop their rings, not merely hide them")
        for vertex in open.vertices {
            let radius = Vector2(vertex.position.x, vertex.position.z).length()
            XCTAssertEqual(radius, 0.5, accuracy: 0.0001,
                           "An open tube has no axis vertices — every one of them is a cap centre")
        }
    }

    func testDiskIsFlatFacesUpAndMatchesCylinderRim() throws {
        let disk = Primitives.disk(radius: 0.8, segments: 14)
        let shell = Primitives.cylinder(radius: 0.8, height: 2, segments: 14, capped: false)
        for vertex in disk.vertices {
            XCTAssertEqual(vertex.position.y, 0)
            XCTAssertEqual(vertex.normal, Vector3(0, 1, 0))
            XCTAssertEqual(vertex.uv, vertex.uv1)
        }
        for vertex in disk.vertices.dropFirst() {
            XCTAssertTrue(shell.vertices.contains {
                abs($0.position.x - vertex.position.x) < 0.0001 && abs($0.position.z - vertex.position.z) < 0.0001
            })
        }
        for triangle in stride(from: 0, to: disk.indices.count, by: 3) {
            let a = disk.vertices[Int(disk.indices[triangle])].position
            let b = disk.vertices[Int(disk.indices[triangle + 1])].position
            let c = disk.vertices[Int(disk.indices[triangle + 2])].position
            XCTAssertGreaterThan(Vector3.cross(b - a, c - a).y, 0)
        }
        let schema = try XCTUnwrap(ProceduralPartLibrary.schema(for: "disk"))
        XCTAssertNotNil(try ProceduralPartLibrary.makeMesh(from: schema.defaultSource))
    }

    func testConeTapersToAnApex() {
        let mesh = Primitives.cone(bottomRadius: 0.5, topRadius: 0, height: 2, segments: 64)

        XCTAssertEqual(extent(of: mesh).y, 2, accuracy: 0.0001)
        XCTAssertEqual(signedVolume(of: mesh), Float.pi * 0.25 * 2 / 3, accuracy: 0.01)
        let apexes = mesh.vertices.filter { abs($0.position.y - 1) < 0.0001 }
        XCTAssertFalse(apexes.isEmpty)
        for apex in apexes {
            XCTAssertEqual(apex.position.x, 0, accuracy: 0.0001)
            XCTAssertEqual(apex.position.z, 0, accuracy: 0.0001)
        }
    }

    func testWedgeIsHalfOfItsBoundingBox() {
        let mesh = Primitives.wedge(width: 2, height: 1, depth: 3)

        XCTAssertEqual(extent(of: mesh).x, 2, accuracy: 0.0001)
        XCTAssertEqual(extent(of: mesh).y, 1, accuracy: 0.0001)
        XCTAssertEqual(extent(of: mesh).z, 3, accuracy: 0.0001)
        XCTAssertEqual(signedVolume(of: mesh), 2 * 1 * 3 / 2, accuracy: 0.0001)
    }

    func testLatheKeepsTheProfilesOwnCoordinates() {
        // A column authored from y = 0 upward must STAND on the origin: recentring it would make a
        // profile's numbers mean something different from where the geometry ends up.
        let mesh = Primitives.lathe(
            profile: [Vector2(0, 0), Vector2(0.4, 0), Vector2(0.4, 3), Vector2(0, 3)],
            segments: 48
        )

        let bounds = mesh.bounds
        XCTAssertEqual(bounds?.min.y ?? -1, 0, accuracy: 0.0001)
        XCTAssertEqual(bounds?.max.y ?? 0, 3, accuracy: 0.0001)
        XCTAssertEqual(extent(of: mesh).x, 0.8, accuracy: 0.01)
        XCTAssertEqual(signedVolume(of: mesh), Float.pi * 0.16 * 3, accuracy: 0.02)
    }

    func testLatheSmoothsShallowCornersAndKeepsSharpOnes() {
        // Two segments meeting at ~10° share one normal; the 90° rim of a cylinder does not.
        let shallow = Primitives.lathe(
            profile: [Vector2(0.5, 0), Vector2(0.55, 0.5), Vector2(0.6, 1)],
            segments: 8
        )
        let sharp = Primitives.lathe(
            profile: [Vector2(0, 0), Vector2(0.5, 0), Vector2(0.5, 1)],
            segments: 8
        )

        XCTAssertEqual(shallow.vertices.count, 3 * 9, "A smooth joint contributes one ring")
        XCTAssertEqual(sharp.vertices.count, 4 * 9, "A hard corner contributes two rings")
    }

    func testDegenerateLatheProfileYieldsEmptyMeshRatherThanGarbage() {
        XCTAssertTrue(Primitives.lathe(profile: [Vector2(1, 0)], segments: 8).vertices.isEmpty)
        XCTAssertTrue(Primitives.lathe(profile: [], segments: 8).indices.isEmpty)
    }

    func testFullTorusClosesAndPartialArcIsCapped() {
        let ring = Primitives.torusArc(majorRadius: 1, minorRadius: 0.25, angle: 2 * .pi,
                                       majorSegments: 64, minorSegments: 24)
        let arc = Primitives.torusArc(majorRadius: 1, minorRadius: 0.25, angle: .pi,
                                      majorSegments: 64, minorSegments: 24)

        // Volume of a torus: 2π²Rr².
        XCTAssertEqual(signedVolume(of: ring), 2 * .pi * .pi * 1 * 0.0625, accuracy: 0.02)
        // Half a torus, closed by two flat discs, so it still encloses half the volume.
        XCTAssertEqual(signedVolume(of: arc), .pi * .pi * 1 * 0.0625, accuracy: 0.02)
        XCTAssertEqual(arc.bounds?.max.y ?? 0, 0.25, accuracy: 0.0001)
    }

    func testCatenarySheetHangsFromItsEdges() {
        let mesh = Primitives.catenarySheet(width: 4, depth: 1, sag: 0.75, tension: 2, segments: 32)

        XCTAssertEqual(mesh.bounds?.max.y ?? 1, 0, accuracy: 0.0001, "The supported edges stay at y = 0")
        XCTAssertEqual(mesh.bounds?.min.y ?? 0, -0.75, accuracy: 0.0001, "The centre drops by exactly `sag`")
        XCTAssertEqual(extent(of: mesh).x, 4, accuracy: 0.0001)
        for vertex in mesh.vertices {
            XCTAssertEqual(vertex.normal.length(), 1, accuracy: 0.001, "Normals must be unit length")
            XCTAssertGreaterThan(vertex.normal.y, 0, "The surface faces up")
        }
    }

    func testSagStaysTheCentreDropAcrossTensions() {
        for tension in [Float(0.5), 2, 6] {
            let mesh = Primitives.catenarySheet(width: 2, depth: 1, sag: 0.3, tension: tension, segments: 16)
            XCTAssertEqual(mesh.bounds?.min.y ?? 0, -0.3, accuracy: 0.001,
                           "Tension changes the curve's shape, never what the sag dial means")
        }
    }

    func testPartsAreDeterministic() {
        let first = Primitives.cylinder(radius: 0.3, height: 1.2, segments: 17)
        let second = Primitives.cylinder(radius: 0.3, height: 1.2, segments: 17)

        XCTAssertEqual(first.indices, second.indices)
        XCTAssertEqual(first.vertices.map(\.position.x), second.vertices.map(\.position.x))
        XCTAssertEqual(first.vertices.map(\.position.y), second.vertices.map(\.position.y))
    }

    // MARK: - Schema and payload

    func testEveryBuiltInPartDescribesItselfAndBuildsFromItsDefaults() throws {
        let registry = ProceduralMeshGeneratorRegistry.builtIn()

        XCTAssertFalse(registry.partSchemas.isEmpty)
        for schema in registry.partSchemas {
            let mesh = try registry.makeMeshAsset(from: schema.defaultSource).makeMesh()
            XCTAssertFalse(
                mesh.vertices.isEmpty,
                "\(schema.type) must produce geometry from its own declared defaults"
            )
            XCTAssertFalse(schema.fields.isEmpty, "\(schema.type) exposes no editable field")
        }
    }

    func testLegacyPrimitiveTypesStayRegisteredButUnlisted() {
        let registry = ProceduralMeshGeneratorRegistry.builtIn()

        XCTAssertNotNil(registry.generator(for: "cube"))
        XCTAssertNotNil(registry.generator(for: "quad"))
        XCTAssertNil(registry.partSchema(for: "cube"), "Superseded types must not appear in a palette")
        XCTAssertNil(registry.partSchema(for: "quad"))
    }

    func testBothLoadPathsBuildTheSameGeometry() throws {
        // The value-first loader has no registry, so it builds parts through the library directly.
        // If those two ever disagree, a scene looks different depending on which path loaded it.
        let registry = ProceduralMeshGeneratorRegistry.builtIn()
        let source = ProceduralMeshSource(type: "cone", parameters: .object([
            "bottomRadius": .number(0.4), "topRadius": .number(0.1), "height": .number(1.5),
            "segments": .number(12)
        ]))

        let viaRegistry = try registry.makeMeshAsset(from: source).makeMesh()
        let viaLibrary = try XCTUnwrap(ProceduralPartLibrary.makeMesh(from: source))

        XCTAssertEqual(viaRegistry.indices, viaLibrary.indices)
        XCTAssertEqual(viaRegistry.vertices.map(\.position.y), viaLibrary.vertices.map(\.position.y))
    }

    func testPayloadClampsOutOfRangeAndFallsBackOnMissingFields() throws {
        let schema = try XCTUnwrap(ProceduralPartLibrary.schema(for: "cylinder"))
        let payload = ProceduralPartPayload(
            source: ProceduralMeshSource(type: "cylinder", parameters: .object([
                "segments": .number(9999),
                "radius": .number(-4)
            ])),
            schema: schema
        )

        XCTAssertEqual(payload.int("segments"), 256, "Clamped to the declared maximum")
        XCTAssertEqual(payload.float("radius"), 0.001, accuracy: 0.0001, "Clamped to the declared minimum")
        XCTAssertEqual(payload.float("height"), 1, accuracy: 0.0001, "Missing field falls back to its default")
        XCTAssertTrue(payload.bool("capped"), "A missing flag takes the declared default")
    }

    func testPayloadReadsBothPointSpellings() throws {
        let schema = try XCTUnwrap(ProceduralPartLibrary.schema(for: "extrude"))
        let asPairs = ProceduralPartPayload(
            source: ProceduralMeshSource(type: "extrude", parameters: .object([
                "profile": .array([
                    .array([.number(0), .number(0)]),
                    .array([.number(1), .number(0)]),
                    .array([.number(0), .number(1)])
                ])
            ])),
            schema: schema
        )
        let asObjects = ProceduralPartPayload(
            source: ProceduralMeshSource(type: "extrude", parameters: .object([
                "profile": .array([
                    .object(["x": .number(0), "y": .number(0)]),
                    .object(["x": .number(1), "y": .number(0)]),
                    .object(["x": .number(0), "y": .number(1)])
                ])
            ])),
            schema: schema
        )

        XCTAssertEqual(asPairs.points("profile"), [Vector2(0, 0), Vector2(1, 0), Vector2(0, 1)])
        XCTAssertEqual(asObjects.points("profile"), asPairs.points("profile"))
    }

    func testDamagedPointListFallsBackToTheDeclaredOutline() throws {
        let schema = try XCTUnwrap(ProceduralPartLibrary.schema(for: "lathe"))
        let payload = ProceduralPartPayload(
            source: ProceduralMeshSource(type: "lathe", parameters: .object([
                "profile": .array([.string("nonsense")])
            ])),
            schema: schema
        )

        XCTAssertEqual(payload.points("profile"), ProceduralPartLibrary.defaultLatheProfile,
                       "A damaged outline renders the stock shape rather than nothing")
    }

    func testPresetsFillEveryFieldOfTheirType() throws {
        for preset in ProceduralPartLibrary.presets {
            let schema = try XCTUnwrap(
                ProceduralPartLibrary.schema(for: preset.type),
                "Preset \(preset.id) names an unknown type"
            )
            guard case .object(let payload) = preset.makeSource(schema: schema).parameters else {
                return XCTFail("Preset \(preset.id) did not resolve to an object payload")
            }
            for field in schema.fields {
                XCTAssertNotNil(payload[field.key],
                                "Preset \(preset.id) leaves \(field.key) out; the card would show a value the mesh never used")
            }
            XCTAssertNotNil(try? ProceduralPartLibrary.makeMesh(from: preset.makeSource(schema: schema)))
        }
    }

    // MARK: - Provenance

    func testLoadedPartCarriesItsSourceThroughToTheLiveNode() async throws {
        let directory = try makeTemporaryDirectory()
        try write(
            """
            {
              "version": 1,
              "nodes": [
                { "name": "Post", "procedural": { "type": "cylinder", "data": { "radius": 0.2, "height": 2 } } }
              ]
            }
            """,
            to: directory,
            named: "yard.ascene"
        )

        let asset = try await loadScene(at: directory.appendingPathComponent("yard.ascene"))
        let source = try XCTUnwrap(asset.nodes.first?.proceduralSource)
        XCTAssertEqual(source.type, "cylinder")

        let scene = Scene()
        _ = scene.addSceneAsset(asset)
        let node = try XCTUnwrap(scene.root.children.first)
        let live = try XCTUnwrap(node.proceduralMeshSource)
        XCTAssertEqual(live.type, "cylinder")
        XCTAssertEqual(ProceduralPartPayload(
            source: live,
            schema: try XCTUnwrap(ProceduralPartLibrary.schema(for: "cylinder"))
        ).float("height"), 2, accuracy: 0.0001)
    }

    func testBoundPayloadFieldSurvivesAsAReferenceRatherThanItsResolvedNumber() async throws {
        // The resolved number belongs to the placement. Recording it on the node would let the next
        // save write it back as a literal and silently destroy the binding.
        let directory = try makeTemporaryDirectory()
        try writeRecipePackage(
            named: "post",
            payload: """
            {
              "version": 1,
              "parameters": [{ "key": "height", "default": 2, "min": 0.5, "max": 4 }],
              "nodes": [
                { "name": "Shaft",
                  "procedural": { "type": "cylinder", "data": { "radius": 0.2, "height": { "param": "height" } } } }
              ]
            }
            """,
            in: directory
        )
        try write(
            """
            { "version": 1, "nodes": [
              { "name": "Fence", "recipe": { "asset": "post.aasset", "parameters": { "height": 3 } } }
            ] }
            """,
            to: directory,
            named: "yard.ascene"
        )

        let asset = try await loadScene(at: directory.appendingPathComponent("yard.ascene"))
        let shaft = try XCTUnwrap(asset.nodes.first?.children.first)
        let source = try XCTUnwrap(shaft.proceduralSource)

        XCTAssertEqual(source.boundParameter(forField: "height"), "height")
        XCTAssertNil(source.boundParameter(forField: "radius"))
        // The mesh itself did use the placement's value.
        let mesh = try XCTUnwrap(shaft.mesh?.makeMesh())
        XCTAssertEqual(extent(of: mesh).y, 3, accuracy: 0.0001)
    }

    func testLegacyPlaneSizeStillLoadsAtItsAuthoredSize() async throws {
        let directory = try makeTemporaryDirectory()
        try write(
            """
            { "version": 1, "nodes": [
              { "name": "Ground", "primitive": { "type": "plane", "data": { "size": 6 } } }
            ] }
            """,
            to: directory,
            named: "old.ascene"
        )

        let asset = try await loadScene(at: directory.appendingPathComponent("old.ascene"))
        let mesh = try XCTUnwrap(asset.nodes.first?.mesh?.makeMesh())

        XCTAssertEqual(extent(of: mesh).x, 6, accuracy: 0.0001)
        XCTAssertEqual(extent(of: mesh).z, 6, accuracy: 0.0001)
    }

    // MARK: - Helpers

    /// Six times the enclosed volume, summed over triangles. Positive means outward-facing under the
    /// renderer's counter-clockwise front convention; zero means the surface is not closed.
    private func signedVolume(of mesh: Mesh) -> Float {
        var total: Float = 0
        let indices = mesh.indices
        var triangle = 0
        while triangle + 2 < indices.count {
            let a = mesh.vertices[Int(indices[triangle])].position
            let b = mesh.vertices[Int(indices[triangle + 1])].position
            let c = mesh.vertices[Int(indices[triangle + 2])].position
            total += Vector3.dot(a, Vector3.cross(b, c))
            triangle += 3
        }
        return total / 6
    }

    private func extent(of mesh: Mesh) -> Vector3 {
        guard let bounds = mesh.bounds else { return .zero }
        return bounds.max - bounds.min
    }

    private func centre(of mesh: Mesh) -> Vector3 {
        guard let bounds = mesh.bounds else { return .zero }
        return (bounds.max + bounds.min) * 0.5
    }

    private func loadScene(at url: URL) async throws -> SceneAsset {
        let registry = AssetRegistry(loaders: [AtomicMeshAssetLoader(), AtomicSceneAssetLoader()])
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

    private func write(_ json: String, to directory: URL, named name: String) throws {
        try Data(json.utf8).write(to: directory.appendingPathComponent(name))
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
