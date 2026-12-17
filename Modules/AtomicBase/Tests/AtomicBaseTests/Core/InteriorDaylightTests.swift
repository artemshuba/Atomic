import Metal
import XCTest

@testable import AtomicBase

/// ``RendererInteriorDaylightSettings``: the sky's layer on the surface atlas and the rooms' grid.
@MainActor
final class InteriorDaylightTests: XCTestCase {
    /// The square image the tests render, in pixels.
    private static let imageSize = 96
    /// The image row the tests read: the middle of the floor.
    private static let row = 48
    /// The image column over the floor at x < 0, under the slab.
    private static let coveredColumn = 24
    /// The image column over the floor at x > 0, in the open.
    private static let openColumn = 72
    /// The square image of the floor beside a tall opening, seen from above, in pixels.
    private static let besideOpeningImageSize = 128
    /// The image rows over that floor that ``besideOpeningColumns`` reads, clear of the side walls.
    private static let besideOpeningRows = 24..<104
    /// The image columns over the floor from about a metre off the opening to its foot.
    private static let besideOpeningColumns = 84..<112

    func testSettingsAreOffByDefault() {
        let settings = RendererShadowSettings()
        XCTAssertFalse(settings.interiorDaylight.tracesSkyOnSurfaces)
        XCTAssertNil(settings.interiorDaylight.rooms)
        XCTAssertFalse(settings.interiorDaylight.isEnabled)
    }

    func testRoomCellPacksOutsideAsNegativeSkyShare() {
        XCTAssertEqual(RendererRoomLightGrid.Cell.outside.packed.w, -1)
        let cell = RendererRoomLightGrid.Cell(bounce: SIMD3(-1, 0.5, 2), skyShare: 1.5)
        XCTAssertEqual(cell.packed, SIMD4<Float>(0, 0.5, 2, 1))
        let inWall = RendererRoomLightGrid.Cell(bounce: .zero, skyShare: 0.25, isInWall: true)
        XCTAssertEqual(inWall.packed.w, 2.25)
        let edge = RendererRoomLightGrid.Cell(bounce: .zero, skyShare: nil, isInWall: true, edgeSkyShare: 0.25)
        XCTAssertEqual(edge.packed.w, -2.25)
    }

    func testSkyLayerDarkensTheFloorUnderASlabOnly() async throws {
        guard MTLCreateSystemDefaultDevice()?.supportsRaytracing == true else { throw XCTSkip("No hardware RT") }
        let renderer = try MetalRenderer()
        let scene = makeScene(withSlab: true)

        renderer.shadowSettings.cachesRayTracedShadowsOnSurfaces = true
        let (plainCovered, plainOpen) = try await floor(renderer: renderer, scene: scene)
        XCTAssertEqual(Double(plainCovered), Double(plainOpen), accuracy: 3, "No sky layer: the ambient is uniform")

        renderer.shadowSettings.interiorDaylight.tracesSkyOnSurfaces = true
        let (covered, open) = try await settledFloor(renderer: renderer, scene: scene)
        XCTAssertGreaterThan(open, 40)
        XCTAssertLessThan(covered, open / 2, "The slab hides most of the sky from the floor under it")
    }

    func testSkyRaysEndingOutsideEveryRoomSeeTheSky() async throws {
        guard MTLCreateSystemDefaultDevice()?.supportsRaytracing == true else { throw XCTSkip("No hardware RT") }
        let renderer = try MetalRenderer()
        let scene = makeScene(withSlab: true)
        renderer.shadowSettings.cachesRayTracedShadowsOnSurfaces = true
        renderer.shadowSettings.interiorDaylight.tracesSkyOnSurfaces = true
        renderer.shadowSettings.interiorDaylight.rooms = roomGrid { _ in .outside }

        let (covered, open) = try await settledFloor(renderer: renderer, scene: scene)
        XCTAssertEqual(Double(covered), Double(open), accuracy: 6, "The slab lies outside every room: not a roof")
    }

    func testTheFloorInAnOuterWallsDoorwaySeesNoSkyInTheClosedDoor() async throws {
        guard MTLCreateSystemDefaultDevice()?.supportsRaytracing == true else { throw XCTSkip("No hardware RT") }
        let renderer = try MetalRenderer()
        let scene = makeScene(withSlab: true)
        renderer.shadowSettings.cachesRayTracedShadowsOnSurfaces = true
        renderer.shadowSettings.interiorDaylight.tracesSkyOnSurfaces = true
        // The slab's half of the floor lies within an outer wall, past its room's edge.
        renderer.shadowSettings.interiorDaylight.rooms = roomGrid { x in
            x < 0 ? RendererRoomLightGrid.Cell(bounce: .zero, skyShare: nil, isInWall: true, edgeSkyShare: 0)
                : .outside
        }

        let (covered, open) = try await settledFloor(renderer: renderer, scene: scene)
        XCTAssertGreaterThan(open, 40)
        XCTAssertLessThan(covered, open / 2, "What hides the sky within the wall is not the sky")
    }

    func testPortalsLightTheRoomAsTheHemisphereDoesWithLessNoise() async throws {
        guard MTLCreateSystemDefaultDevice()?.supportsRaytracing == true else { throw XCTSkip("No hardware RT") }
        let scene = makeRoomScene()
        let rooms = roomGrid { x in
            x > -2 && x < 2 ? RendererRoomLightGrid.Cell(bounce: .zero, skyShare: 0.1) : .outside
        }
        let opening = RendererSkyPortal(center: Vector3(2, 1.25, 0), normal: Vector3(-1, 0, 0),
                                        widthAxis: Vector3(0, 0, 1), width: 4, height: 2.5)
        func render(portals: [RendererSkyPortal]) async throws -> [UInt8] {
            let renderer = try MetalRenderer()
            renderer.shadowSettings.cachesRayTracedShadowsOnSurfaces = true
            renderer.shadowSettings.interiorDaylight = RendererInteriorDaylightSettings(
                tracesSkyOnSurfaces: true, rooms: rooms, portals: portals)
            let camera = try XCTUnwrap(scene.activeCamera)
            let size = CGSize(width: Self.imageSize, height: Self.imageSize)
            _ = await renderer.renderImage(scene: scene, camera: camera, size: size, supersampleFactor: 1)
            let frame = await renderer.renderImage(scene: scene, camera: camera, size: size, supersampleFactor: 1)
            return try XCTUnwrap(frame).rgba8Pixels
        }

        let aimed = try await render(portals: [opening])
        let spread = try await render(portals: [])
        let near = pixel(aimed, column: Self.openColumn).y
        let far = pixel(aimed, column: Self.coveredColumn).y
        XCTAssertGreaterThan(near, far + 10, "Brighter by the opening")
        let (aimedMean, aimedNoise) = rowStatistics(aimed)
        let (spreadMean, spreadNoise) = rowStatistics(spread)
        XCTAssertEqual(aimedMean, spreadMean, accuracy: spreadMean * 0.15, "The same light on average")
        XCTAssertLessThan(aimedNoise, spreadNoise, "Less noise")
    }

    func testTheFloorBesideATallOpeningComesOutSmooth() async throws {
        guard MTLCreateSystemDefaultDevice()?.supportsRaytracing == true else { throw XCTSkip("No hardware RT") }
        let scene = makeRoomScene()
        let size = Self.besideOpeningImageSize
        let camera = scene.addCamera(position: Vector3(0.5, 3.2, 0.01), lookAt: Vector3(0.5, 0, 0), fov: 60)
        let renderer = try MetalRenderer()
        renderer.shadowSettings.cachesRayTracedShadowsOnSurfaces = true
        renderer.shadowSettings.interiorDaylight = RendererInteriorDaylightSettings(
            tracesSkyOnSurfaces: true,
            rooms: roomGrid { x in
                x > -2 && x < 2 ? RendererRoomLightGrid.Cell(bounce: .zero, skyShare: 0.1) : .outside
            },
            portals: [RendererSkyPortal(center: Vector3(2, 1.25, 0), normal: Vector3(-1, 0, 0),
                                        widthAxis: Vector3(0, 0, 1), width: 4, height: 2.5)],
            daylightGain: 3)

        var pixels = [UInt8]()
        for _ in 0..<2 {
            let frame = await renderer.renderImage(scene: scene, camera: camera,
                                                   size: CGSize(width: size, height: size), supersampleFactor: 1)
            pixels = try XCTUnwrap(frame).rgba8Pixels
        }

        // The floor from about a metre off the opening to its foot: how far each pixel strays from its
        // neighbours' mean along the opening's normal.
        var stray = 0.0
        var count = 0
        for row in Self.besideOpeningRows {
            for column in Self.besideOpeningColumns {
                func green(_ column: Int) -> Double { Double(pixels[(row * size + column) * 4 + 1]) }
                stray += abs(green(column) - (green(column - 1) + green(column + 1)) / 2)
                count += 1
            }
        }
        XCTAssertLessThan(stray / Double(count), 1.5, "A point on the opening centimetres away must not speckle")
    }

    /// The wall at a right angle to a window right in the corner, its light cut by the window's post: blotches as if of
    /// a coarse texture, and a ragged bright edge in the corner, if each texel looks at the window through points of
    /// its own or through points spread evenly over the window's area.
    func testTheWallBesideAWindowInTheCornerComesOutSmooth() async throws {
        guard MTLCreateSystemDefaultDevice()?.supportsRaytracing == true else { throw XCTSkip("No hardware RT") }
        let scene = makeRoomScene()
        let grey = BasicMaterial(color: Vector3(0.7, 0.7, 0.7))
        let cube = Primitives.cube(size: 1)
        let vertices = cube.vertices.map { vertex in
            var placed = vertex
            placed.position = Vector3(vertex.position.x * 4, vertex.position.y * 2.5 + 1.25,
                                      vertex.position.z * 0.1 - 1.95)
            return placed
        }
        scene.addMesh(name: "Wall", mesh: Mesh(vertices: vertices, indices: cube.indices).withLightmapCharts(),
                      material: grey)
        // The wall the window is in, around it, then the window's post and the side of its frame.
        let parts: [(position: Vector3, scale: Vector3)] = [
            (Vector3(2.05, 0.4, 0), Vector3(0.1, 0.8, 4.2)),
            (Vector3(2.05, 2.3, 0), Vector3(0.1, 0.4, 4.2)),
            (Vector3(2.05, 1.25, 0.7), Vector3(0.1, 2.5, 2.8)),
            (Vector3(1.94, 1.25, -1.3), Vector3(0.08, 2.5, 0.06)),
            (Vector3(1.94, 1.25, -1.87), Vector3(0.08, 2.5, 0.06))
        ]
        for (index, part) in parts.enumerated() {
            let node = scene.addMesh(name: "Window wall \(index)", mesh: Primitives.cube(size: 1), material: grey,
                                     position: part.position, scale: part.scale)
            node.getComponent(MeshComponent.self)?.isShadowOnly = true
        }
        let size = Self.besideOpeningImageSize
        let camera = scene.addCamera(position: Vector3(1.2, 1.4, -0.2), lookAt: Vector3(1.2, 1.4, -1.9), fov: 50)
        let renderer = try MetalRenderer()
        renderer.shadowSettings.cachesRayTracedShadowsOnSurfaces = true
        renderer.shadowSettings.interiorDaylight = RendererInteriorDaylightSettings(
            tracesSkyOnSurfaces: true,
            rooms: roomGrid { x in
                x > -2 && x < 2 ? RendererRoomLightGrid.Cell(bounce: .zero, skyShare: 0.1) : .outside
            },
            portals: [RendererSkyPortal(center: Vector3(2, 1.45, -1.3), normal: Vector3(-1, 0, 0),
                                        widthAxis: Vector3(0, 0, 1), width: 1.2, height: 1.3)],
            daylightGain: 2)

        var pixels = [UInt8]()
        for _ in 0..<2 {
            let frame = await renderer.renderImage(scene: scene, camera: camera,
                                                   size: CGSize(width: size, height: size), supersampleFactor: 1)
            pixels = try XCTUnwrap(frame).rgba8Pixels
        }

        // How far each pixel strays from the mean of the two a texel away up and down the wall, along which the light
        // changes slowly.
        func green(_ column: Int, _ row: Int) -> Double { Double(pixels[(row * size + column) * 4 + 1]) }
        let step = 4
        var stray = 0.0
        var light = 0.0
        var count = 0.0
        for row in (size / 4)..<(size * 3 / 4) {
            for column in (size / 4)..<(size * 15 / 16) {
                let mean = (green(column, row - step) + green(column, row + step)) / 2
                stray += abs(green(column, row) - mean)
                light += mean
                count += 1
            }
        }
        XCTAssertGreaterThan(light / count, 20, "The window lights the wall")
        XCTAssertLessThan(stray / count, 0.45, "Blotches")
    }

    /// An opening a room cannot see costs it nothing and gives it nothing, whether its list leaves the opening out or
    /// the rays find it hidden; more openings than fit a frame's inline uniforms work too.
    func testARoomAimsOnlyAtTheOpeningsItsListNames() async throws {
        guard MTLCreateSystemDefaultDevice()?.supportsRaytracing == true else { throw XCTSkip("No hardware RT") }
        let scene = makeRoomScene()
        let rooms = roomGrid { x in
            x > -2 && x < 2 ? RendererRoomLightGrid.Cell(bounce: .zero, skyShare: 0.1, room: 0) : .outside
        }
        let opening = RendererSkyPortal(center: Vector3(2, 1.25, 0), normal: Vector3(-1, 0, 0),
                                        widthAxis: Vector3(0, 0, 1), width: 4, height: 2.5)
        let hidden = RendererSkyPortal(center: Vector3(-5, 1.25, 0), normal: Vector3(1, 0, 0),
                                       widthAxis: Vector3(0, 0, 1), width: 2, height: 2)
        let portals = [RendererSkyPortal](repeating: hidden, count: 99) + [opening]
        func render(roomPortals: [[Int]]) async throws -> [UInt8] {
            let renderer = try MetalRenderer()
            renderer.shadowSettings.cachesRayTracedShadowsOnSurfaces = true
            renderer.shadowSettings.interiorDaylight = RendererInteriorDaylightSettings(
                tracesSkyOnSurfaces: true, rooms: rooms, portals: portals, roomPortals: roomPortals)
            let camera = try XCTUnwrap(scene.activeCamera)
            let size = CGSize(width: Self.imageSize, height: Self.imageSize)
            _ = await renderer.renderImage(scene: scene, camera: camera, size: size, supersampleFactor: 1)
            let frame = await renderer.renderImage(scene: scene, camera: camera, size: size, supersampleFactor: 1)
            return try XCTUnwrap(frame).rgba8Pixels
        }

        let named = rowStatistics(try await render(roomPortals: [[99]])).mean
        let every = rowStatistics(try await render(roomPortals: [])).mean
        let none = rowStatistics(try await render(roomPortals: [[]])).mean

        XCTAssertGreaterThan(named, 10)
        XCTAssertEqual(named, every, accuracy: 1, "The hidden openings add no light")
        XCTAssertLessThan(none, 3, "A room that sees no opening is dark")
    }

    func testRoomGridSetsSkyShareAndAddsBounceInsideRoomsOnly() async throws {
        let renderer = try MetalRenderer()
        let scene = makeScene(withSlab: false)
        renderer.shadowSettings.interiorDaylight.rooms = roomGrid { x in
            x < 0 ? RendererRoomLightGrid.Cell(bounce: SIMD3(0.4, 0, 0), skyShare: 0) : .outside
        }

        let camera = try XCTUnwrap(scene.activeCamera)
        let frame = await renderer.renderImage(scene: scene, camera: camera,
                                               size: CGSize(width: Self.imageSize, height: Self.imageSize),
                                               supersampleFactor: 1)
        let pixels = try XCTUnwrap(frame).rgba8Pixels
        let room = pixel(pixels, column: Self.coveredColumn)
        let outside = pixel(pixels, column: Self.openColumn)
        XCTAssertGreaterThan(room.x, room.y + 20, "The room's red bounce over no sky")
        XCTAssertLessThan(room.y, 10, "No sky in the room")
        XCTAssertEqual(Double(outside.x), Double(outside.y), accuracy: 3, "Outside the rooms: the plain grey ambient")
        XCTAssertGreaterThan(outside.y, 40)
    }

    func testAnEqualGridInOtherStorageIsKeptForTheNextComparison() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let rooms = MetalRoomLightGridTexture(device: device)
        func address(_ grid: RendererRoomLightGrid?) -> UnsafeRawPointer? {
            grid?.cells.withUnsafeBytes(\.baseAddress)
        }

        let first = roomGrid { _ in .outside }
        let second = roomGrid { _ in .outside }
        rooms.update(to: first)
        let texture = rooms.texture
        rooms.update(to: second)
        XCTAssertEqual(address(rooms.grid), address(second))
        XCTAssertTrue(rooms.texture === texture, "the light is the same")
    }

    func testMetalInARoomWithoutSkyReflectsTheRoom() async throws {
        let renderer = try MetalRenderer()
        let scene = makeScene(withSlab: false)
        let metal = BasicMaterial(color: Vector3(0.8, 0.8, 0.8))
        metal.metallic = 1
        metal.roughness = 0.4
        scene.addMesh(name: "Plate", mesh: Primitives.plane(width: 6, depth: 6), material: metal,
                      position: Vector3(0, 0.1, 0))

        func plate(bounce: Float) async throws -> Int {
            renderer.shadowSettings.interiorDaylight.rooms = roomGrid { _ in
                RendererRoomLightGrid.Cell(bounce: SIMD3(repeating: bounce), skyShare: 0)
            }
            return try await floor(renderer: renderer, scene: scene).covered
        }

        let dark = try await plate(bounce: 0)
        let lit = try await plate(bounce: 0.4)
        XCTAssertLessThan(dark, 10, "Nothing to reflect")
        XCTAssertGreaterThan(lit, dark + 40, "The room's surfaces in the metal")
    }

    // MARK: - Scene

    /// A room 4 m square and 2.5 m high around the origin, open along its x = 2 side: a grey charted floor and
    /// shadow-only walls and ceiling under a white ambient, seen from above.
    private func makeRoomScene() -> Scene {
        let scene = makeScene(withSlab: false)
        let grey = BasicMaterial(color: Vector3(0.7, 0.7, 0.7))
        let thickness: Float = 0.1
        let parts: [(position: Vector3, scale: Vector3)] = [
            (Vector3(0, 2.5 + thickness / 2, 0), Vector3(4.2, thickness, 4.2)),
            (Vector3(-2 - thickness / 2, 1.25, 0), Vector3(thickness, 2.5, 4.2)),
            (Vector3(0, 1.25, -2 - thickness / 2), Vector3(4.2, 2.5, thickness)),
            (Vector3(0, 1.25, 2 + thickness / 2), Vector3(4.2, 2.5, thickness))
        ]
        for (index, part) in parts.enumerated() {
            let node = scene.addMesh(name: "Shell \(index)", mesh: Primitives.cube(size: 1), material: grey,
                                     position: part.position, scale: part.scale)
            node.getComponent(MeshComponent.self)?.isShadowOnly = true
        }
        return scene
    }

    /// A grey charted floor under a white ambient, seen from above; with `withSlab`, a shadow-only slab a metre
    /// over the floor's x < 0 half.
    private func makeScene(withSlab: Bool) -> Scene {
        let ambient: Float = 0.5
        let scene = Scene(environment: SceneEnvironment(background: .color(.zero),
                                                        ambientLight: .color(Vector3(ambient, ambient, ambient))))
        scene.addCamera(position: Vector3(0, 5, 3), lookAt: .zero, fov: 50)
        let grey = BasicMaterial(color: Vector3(0.7, 0.7, 0.7))
        scene.addMesh(name: "Floor", mesh: Primitives.plane(width: 6, depth: 6).withLightmapCharts(), material: grey)
        if withSlab {
            let slab = scene.addMesh(name: "Slab", mesh: Primitives.cube(size: 1), material: grey,
                                     position: Vector3(-1.75, 1.0, 0), scale: Vector3(3.5, 0.1, 8))
            slab.getComponent(MeshComponent.self)?.isShadowOnly = true
        }
        return scene
    }

    /// A grid over the floor, 0.5 m cells, each made by `cell` from its centre's world x.
    private func roomGrid(_ cell: (Float) -> RendererRoomLightGrid.Cell) -> RendererRoomLightGrid {
        let size: Float = 0.5
        let count = 16
        let origin = SIMD2<Float>(-4, -4)
        var cells = [RendererRoomLightGrid.Cell]()
        for _ in 0..<count {
            for column in 0..<count {
                cells.append(cell(origin.x + (Float(column) + 0.5) * size))
            }
        }
        return RendererRoomLightGrid(origin: origin, cellSize: size, columns: count, rows: count, floorHeight: -1,
                                     ceilingHeight: 3, cells: cells)
    }

    // MARK: - Reading

    /// The floor's green channel under the slab and in the open, after one frame.
    private func floor(renderer: MetalRenderer, scene: Scene) async throws -> (covered: Int, open: Int) {
        let camera = try XCTUnwrap(scene.activeCamera)
        let frame = await renderer.renderImage(scene: scene, camera: camera,
                                               size: CGSize(width: Self.imageSize, height: Self.imageSize),
                                               supersampleFactor: 1)
        let pixels = try XCTUnwrap(frame).rgba8Pixels
        return (pixel(pixels, column: Self.coveredColumn).y, pixel(pixels, column: Self.openColumn).y)
    }

    /// ``floor(renderer:scene:)`` once the atlas holds every layer: a still render bakes it whole, but render twice
    /// so a fade from the first frame has ended.
    private func settledFloor(renderer: MetalRenderer, scene: Scene) async throws -> (covered: Int, open: Int) {
        _ = try await floor(renderer: renderer, scene: scene)
        return try await floor(renderer: renderer, scene: scene)
    }

    /// The mean of the floor's green channel along the middle row, between the two columns the tests read, and how
    /// far each pixel strays from its neighbours' mean: the noise, not the gradient toward the opening.
    private func rowStatistics(_ pixels: [UInt8]) -> (mean: Double, noise: Double) {
        let values = (Self.coveredColumn...Self.openColumn).map { Double(pixel(pixels, column: $0).y) }
        let mean = values.reduce(0, +) / Double(values.count)
        let strays = values.indices.dropFirst().dropLast().map { index in
            abs(values[index] - (values[index - 1] + values[index + 1]) / 2)
        }
        return (mean, strays.reduce(0, +) / Double(strays.count))
    }

    private func pixel(_ pixels: [UInt8], column: Int) -> SIMD3<Int> {
        let index = (Self.row * Self.imageSize + column) * 4
        return SIMD3(Int(pixels[index]), Int(pixels[index + 1]), Int(pixels[index + 2]))
    }
}
