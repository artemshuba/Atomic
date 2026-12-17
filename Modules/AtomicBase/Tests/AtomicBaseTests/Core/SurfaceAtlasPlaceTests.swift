import Metal
import XCTest

@testable import AtomicBase

/// Which light a surface reads: its own place in the surface atlas, another mesh's
/// (``Mesh/readingLightmap(of:)``), one traced beside the body it lies in, or the room it stands in.
@MainActor
final class SurfaceAtlasPlaceTests: XCTestCase {
    /// The square image the tests render, in pixels.
    private static let imageSize = 128
    private static let grey = BasicMaterial(color: Vector3(0.7, 0.7, 0.7))

    // MARK: - Another mesh's place

    func testAFaceThatReachesPastTheSourceKeepsItsPlace() throws {
        let source = box(from: Vector3(0, 0, 0), to: Vector3(2, 1, 0.2)).withLightmapCharts()
        let longer = box(from: Vector3(0, 0, 0), to: Vector3(2.1, 1, 0.2))

        let read = longer.readingLightmap(of: [source])

        XCTAssertEqual(read.lightmapSource, Mesh.LightmapSource(source))
        XCTAssertFalse(read.isLightmapped, "It asks for no place of its own")
        XCTAssertEqual(read.indices.count, longer.indices.count)
        let places = Dictionary(source.vertices.map { (Place($0), $0.uv1) }, uniquingKeysWith: { first, _ in first })
        for vertex in read.vertices where vertex.position.x == 0 && abs(vertex.normal.z) > 0.9 {
            let place = try XCTUnwrap(places[Place(vertex)])
            XCTAssertEqual(vertex.uv1.x, place.x, accuracy: 1e-4)
            XCTAssertEqual(vertex.uv1.y, place.y, accuracy: 1e-4)
        }
        let end = read.vertices.filter { $0.normal.x > 0.9 }
        XCTAssertFalse(end.isEmpty)
        XCTAssertTrue(end.allSatisfy { $0.uv1.x < 0 }, "The source has no face on the new end's plane")
    }

    /// A wall gains its neighbour's whole thickness at a corner whose other wall is gone, more than the atlas holds.
    func testAFaceThatRunsOnPastTheAtlasReadsItsEdge() throws {
        let source = box(from: Vector3(0, 0, 0), to: Vector3(2, 1, 0.2)).withLightmapCharts()
        let longer = box(from: Vector3(0, 0, 0), to: Vector3(2.4, 1, 0.2))

        let read = longer.readingLightmap(of: [source])

        let held = source.vertices.map(\.uv1.x).max()! + Mesh.lightmapReach + 1e-4
        let sides = read.vertices.filter { abs($0.normal.z) > 0.9 }
        XCTAssertFalse(sides.isEmpty)
        XCTAssertTrue(sides.allSatisfy { $0.uv1.x >= -Mesh.lightmapReach - 1e-4 && $0.uv1.x <= held })
        XCTAssertTrue(sides.contains { $0.uv1 != Vector2(-1, -1) && $0.position.x > 2.3 }, "Its far end has a place too")
    }

    func testAMeshNoSourceHoldsStaysAsItIs() {
        let source = box(from: Vector3(0, 0, 0), to: Vector3(2, 1, 0.2)).withLightmapCharts()
        let far = box(from: Vector3(0, 0, 3), to: Vector3(2, 1.5, 3.2)).withLightmapCharts()

        let read = far.readingLightmap(of: [source])

        XCTAssertEqual(read.id, far.id)
        XCTAssertNil(read.lightmapSource)
        XCTAssertTrue(read.isLightmapped)
    }

    func testOfTwoSourcesTheOneThatHoldsTheMostIsRead() {
        let left = box(from: Vector3(0, 0, 0), to: Vector3(1, 1, 0.2)).withLightmapCharts()
        let right = box(from: Vector3(1, 0, 0), to: Vector3(3, 1, 0.2)).withLightmapCharts()

        let read = box(from: Vector3(1, 0, 0), to: Vector3(2.9, 1, 0.2)).readingLightmap(of: [left, right])

        XCTAssertEqual(read.lightmapSource, Mesh.LightmapSource(right))
    }

    func testAMeshDrawnInAnothersPlaceIsLitAsThatOneIs() async throws {
        guard MTLCreateSystemDefaultDevice()?.supportsRaytracing == true else { throw XCTSkip("No hardware RT") }
        let scene = makeScene()
        let lit = Primitives.plane(width: 6, depth: 6).withLightmapCharts()
        let source = scene.addMesh(name: "Lit floor", mesh: lit, material: Self.grey)
        source.getComponent(MeshComponent.self)?.isShadowOnly = true
        // Drawn slightly smaller, so it is another mesh; what lights the scene does not know it.
        let drawn = scene.addMesh(name: "Drawn floor",
                                  mesh: Primitives.plane(width: 5.8, depth: 5.8).readingLightmap(of: [lit]),
                                  material: Self.grey)
        drawn.getComponent(MeshComponent.self)?.castsShadows = false
        drawn.getComponent(MeshComponent.self)?.contributesToPathTracing = false
        addUnseen("Slab", from: Vector3(-4, 1, -4), to: Vector3(0, 1.1, 4), to: scene)

        let pixels = try await render(scene, with: try makeRenderer())

        let covered = green(pixels, column: 32, row: 64)
        let open = green(pixels, column: 104, row: 64)
        XCTAssertGreaterThan(open, 40)
        XCTAssertLessThan(covered, open / 2, "The slab's shade, traced on the unseen floor")
    }

    // MARK: - Inside another body

    /// A floor that runs on under a wall that is not drawn: no dark strip where the wall stands, on the axes or aslant,
    /// and none at the corner where two walls meet.
    func testAFloorUnderUnseenWallsIsLitAsItIsBesideThem() async throws {
        guard MTLCreateSystemDefaultDevice()?.supportsRaytracing == true else { throw XCTSkip("No hardware RT") }
        let scene = makeScene()
        scene.addMesh(name: "Floor", mesh: Primitives.plane(width: 6, depth: 6).withLightmapCharts(),
                      material: Self.grey)
        addUnseen("Wall", from: Vector3(-0.15, 0, -3), to: Vector3(0.15, 0.3, 3), to: scene)
        addUnseen("Wall across", from: Vector3(0.15, 0, -0.15), to: Vector3(3, 0.3, 0.15), to: scene)

        let pixels = try await render(scene, with: try makeRenderer())

        let beside = green(pixels, column: 52, row: 88)
        XCTAssertGreaterThan(beside, 40)
        for (column, row) in [(64, 88), (64, 40), (64, 64), (90, 64)] {
            XCTAssertGreaterThan(green(pixels, column: column, row: row), beside / 2, "Under a wall: \(column), \(row)")
        }
    }

    // MARK: - The room a thing stands in

    /// What stands against the room's edge is in the room, though it faces the outside.
    func testAThingByTheRoomsEdgeReadsItsOwnRoom() async throws {
        let scene = makeScene()
        let camera = scene.addCamera(position: Vector3(3, 0.5, 0), lookAt: Vector3(0, 0.5, 0), fov: 40)
        scene.addMesh(name: "Cabinet", mesh: box(from: Vector3(-1, 0, -1), to: Vector3(-0.1, 1, 1)),
                      material: Self.grey)
        let renderer = try MetalRenderer()
        func face(isInWall: Bool) async throws -> Int {
            renderer.shadowSettings.interiorDaylight.rooms = RendererRoomLightGrid(
                origin: SIMD2(-2, -2), cellSize: 0.5, columns: 8, rows: 8, floorHeight: -1, ceilingHeight: 3,
                cells: (0..<64).map { index in
                    index % 8 < 4
                        ? RendererRoomLightGrid.Cell(bounce: .zero, skyShare: 0, isInWall: isInWall) : .outside
                })
            let pixels = try await render(scene, with: renderer, camera: camera)
            return green(pixels, column: 64, row: 64)
        }

        let inTheRoom = try await face(isInWall: false)
        XCTAssertLessThan(inTheRoom, 10, "No sky reaches the room, nor a cabinet's side by its edge")
        let inAWallOfTheRoom = try await face(isInWall: true)
        XCTAssertLessThan(inAWallOfTheRoom, 10, "Facing the outside, a thing within the room's half is the room's")
    }

    // MARK: - Scene

    /// A vertex by where it is and which way it faces.
    private struct Place: Hashable {
        let position: SIMD3<Float>
        let normal: SIMD3<Float>

        init(_ vertex: Vertex) {
            position = SIMD3(vertex.position.x, vertex.position.y, vertex.position.z)
            normal = SIMD3(vertex.normal.x, vertex.normal.y, vertex.normal.z)
        }
    }

    /// Nothing but a white ambient, seen straight from above.
    private func makeScene() -> Scene {
        let scene = Scene(environment: SceneEnvironment(background: .color(.zero),
                                                        ambientLight: .color(Vector3(0.5, 0.5, 0.5))))
        scene.addCamera(position: Vector3(0, 6, 0.01), lookAt: .zero, fov: 50)
        return scene
    }

    private func makeRenderer() throws -> MetalRenderer {
        let renderer = try MetalRenderer()
        renderer.shadowSettings.cachesRayTracedShadowsOnSurfaces = true
        renderer.shadowSettings.interiorDaylight.tracesSkyOnSurfaces = true
        return renderer
    }

    private func addUnseen(_ name: String, from lower: Vector3, to upper: Vector3, to scene: Scene) {
        let node = scene.addMesh(name: name, mesh: box(from: lower, to: upper), material: Self.grey)
        node.getComponent(MeshComponent.self)?.isShadowOnly = true
    }

    private func box(from lower: Vector3, to upper: Vector3) -> Mesh {
        let cube = Primitives.cube(size: 1)
        let vertices = cube.vertices.map { vertex -> Vertex in
            var placed = vertex
            placed.position = Vector3(lower.x + (vertex.position.x + 0.5) * (upper.x - lower.x),
                                      lower.y + (vertex.position.y + 0.5) * (upper.y - lower.y),
                                      lower.z + (vertex.position.z + 0.5) * (upper.z - lower.z))
            return placed
        }
        return Mesh(vertices: vertices, indices: cube.indices)
    }

    // MARK: - Reading

    /// The scene's second still: every layer of the atlas is traced by then.
    private func render(_ scene: Scene, with renderer: MetalRenderer, camera: Node? = nil) async throws -> [UInt8] {
        let camera = try XCTUnwrap(camera ?? scene.activeCamera)
        let size = CGSize(width: Self.imageSize, height: Self.imageSize)
        _ = await renderer.renderImage(scene: scene, camera: camera, size: size, supersampleFactor: 1)
        let frame = await renderer.renderImage(scene: scene, camera: camera, size: size, supersampleFactor: 1)
        return try XCTUnwrap(frame).rgba8Pixels
    }

    private func green(_ pixels: [UInt8], column: Int, row: Int) -> Int {
        Int(pixels[(row * Self.imageSize + column) * 4 + 1])
    }
}
