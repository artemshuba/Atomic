import XCTest

@testable import AtomicBase

/// ``SurfaceSky``: which openings each room's sky rays aim at, and what a change of them traces again.
final class SurfaceSkyTests: XCTestCase {
    /// The grid's cells, metres, and how many lie along each side.
    private static let cellSize: Float = 1
    private static let side = 4

    func testARoomSeesItsListAndACellWithoutOneSeesEveryPortal() {
        let sky = makeSky(roomPortals: [[0], [0, 1, 7]])

        XCTAssertEqual(sky.portalIndices(ofRoom: 0), [0])
        XCTAssertEqual(sky.portalIndices(ofRoom: 1), [0, 1], "There is no portal 7")
        XCTAssertEqual(sky.portalIndices(ofRoom: 2), [0, 1], "A room without a list")
        XCTAssertEqual(sky.portalIndices(ofRoom: nil), [0, 1])
        XCTAssertEqual(sky.longestPortalList, 2)
        XCTAssertEqual(makeSky(roomPortals: [[0], [1]]).longestPortalList, 1)
    }

    func testOtherOpeningsChangeTheAimAndNotTheRoomsShape() {
        let closed = makeSky(roomPortals: [[0], [1]])
        let opened = makeSky(roomPortals: [[0, 1], [0, 1]])
        let brighter = makeSky(roomPortals: [[0], [1]], bounce: 0.5)

        XCTAssertEqual(closed.shapeKey, opened.shapeKey)
        XCTAssertNotEqual(closed.aimKey, opened.aimKey)
        XCTAssertEqual(closed.shapeKey, brighter.shapeKey)
        XCTAssertEqual(closed.aimKey, brighter.aimKey)
    }

    func testOnlyTheRoomsThatSeeOtherOpeningsChange() throws {
        let old = makeSky(roomPortals: [[0], [1]])
        let new = makeSky(roomPortals: [[0, 1], [1]])
        let up = SIMD3<Float>(0, 1, 0)

        let change = try XCTUnwrap(SurfaceSkyChange(from: old, to: new))
        let picked = try SurfaceShadowSelectionProbe().pick(
            [
                .init(SIMD3(-1.5, 0, 0.5), normal: up),  // in the first room
                .init(SIMD3(1.5, 0, 0.5), normal: up),  // in the second
                .init(SIMD3(-9, 0, 0.5), normal: up),  // past the grid
                .init(SIMD3(-1.5, 9, 0.5), normal: up),  // over the storey
                // A wall's face lies on the line between the rooms; it belongs to the one it faces.
                .init(SIMD3(0, 1, 0.5), normal: SIMD3(-1, 0, 0)),
                .init(SIMD3(0, 1, 0.5), normal: SIMD3(1, 0, 0))
            ],
            regions: nil, lights: [SurfaceShadowSelectionProbe.sky, SurfaceShadowSelectionProbe.sun], skyChange: change)

        XCTAssertEqual(picked, [[0, 4], []], "The sky's only: the sun's rays aim at no openings")
        XCTAssertNil(SurfaceSkyChange(from: old, to: makeSky(roomPortals: [[0], [1]], bounce: 1)))
    }

    func testRoomsNumberedAnewSeeNothingNew() {
        let old = makeSky(roomPortals: [[0], [1]])
        let renumbered = makeSky(roomPortals: [[1], [0]], firstRoom: 1)

        XCTAssertNil(SurfaceSkyChange(from: old, to: renumbered))
    }

    /// Two rooms, x < 0 and x > 0, of which the one at x < 0 is `firstRoom`, and a portal in each one's outer wall.
    private func makeSky(roomPortals: [[Int]], firstRoom: Int = 0, bounce: Float = 0) -> SurfaceSky {
        let half = Float(Self.side) / 2 * Self.cellSize
        let cells = (0..<Self.side * Self.side).map { index in
            RendererRoomLightGrid.Cell(bounce: SIMD3(repeating: bounce), skyShare: 0.1,
                                       room: index % Self.side < Self.side / 2 ? firstRoom : 1 - firstRoom)
        }
        let portals = [-half, half].map {
            RendererSkyPortal(center: Vector3($0, 1.5, 0), normal: Vector3(1, 0, 0), widthAxis: Vector3(0, 0, 1),
                              width: 1, height: 1)
        }
        return SurfaceSky(rooms: RendererRoomLightGrid(origin: SIMD2(-half, -half), cellSize: Self.cellSize,
                                                       columns: Self.side, rows: Self.side, floorHeight: -1,
                                                       ceilingHeight: 3, cells: cells),
                          portals: portals, roomPortals: roomPortals)
    }
}
