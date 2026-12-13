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

    // MARK: - Scene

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

    private func pixel(_ pixels: [UInt8], column: Int) -> SIMD3<Int> {
        let index = (Self.row * Self.imageSize + column) * 4
        return SIMD3(Int(pixels[index]), Int(pixels[index + 1]), Int(pixels[index + 2]))
    }
}
