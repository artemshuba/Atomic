import Foundation
import simd

/// The rooms of one storey as a grid over the ground plane, for ``RendererInteriorDaylightSettings``: per cell the
/// light the room's surfaces bounce and the share of the sky a surface there sees on average.
///
/// Cells are square, laid out row by row: a row runs along world X, rows follow world Z. The grid covers world Y
/// from ``floorHeight`` to ``ceilingHeight``; above and below it, and in a cell outside every room, nothing changes.
public struct RendererRoomLightGrid: Equatable, Sendable {
    /// One cell of the grid.
    public struct Cell: Equatable, Sendable {
        /// A cell outside every room.
        public static let outside = Cell(bounce: .zero, skyShare: nil)

        /// Radiance the room's surfaces bounce, in ambient units: added to the ambient term of every surface in
        /// the room.
        public var bounce: SIMD3<Float>
        /// The share of the ambient term a surface without a place in the surface atlas keeps: the room's mean
        /// view of the sky through its openings, `0...1`. `nil` marks a cell outside every room.
        public var skyShare: Float?
        /// The cell's room, an index into ``RendererInteriorDaylightSettings/roomPortals``. `nil`: the sky's rays from
        /// here aim at every portal.
        public var room: Int?

        /// Creates a cell.
        public init(bounce: SIMD3<Float>, skyShare: Float?, room: Int? = nil) {
            self.bounce = bounce
            self.skyShare = skyShare
            self.room = room
        }

        /// The cell as the shader reads it: rgb = bounce, a = sky share, negative outside every room.
        var packed: SIMD4<Float> {
            SIMD4<Float>(simd_max(bounce, .zero), skyShare.map { min(max($0, 0), 1) } ?? -1)
        }
    }

    /// The step a surface looks up its room in front of itself, in metres: more than half the thickest wall's,
    /// less than the narrowest room's.
    public static let defaultFaceOffset: Float = 0.2

    /// World (x, z) of the first cell's outer corner.
    public var origin: SIMD2<Float>
    /// Side of a cell, in metres. Clamped to at least 0.01.
    public var cellSize: Float
    /// Cells per row (along X) and rows (along Z).
    public var columns: Int
    public var rows: Int
    /// World Y range the grid applies to: the storey's floor and its ceiling.
    public var floorHeight: Float
    public var ceilingHeight: Float
    /// How far in front of a surface its room is looked up, in metres.
    public var faceOffset: Float
    /// `columns × rows` cells, row by row. A grid whose count differs is ignored.
    public var cells: [Cell]

    /// Creates a grid.
    public init(origin: SIMD2<Float>, cellSize: Float, columns: Int, rows: Int, floorHeight: Float,
                ceilingHeight: Float, faceOffset: Float = Self.defaultFaceOffset, cells: [Cell]) {
        self.origin = origin
        self.cellSize = max(cellSize, 0.01)
        self.columns = max(columns, 0)
        self.rows = max(rows, 0)
        self.floorHeight = floorHeight
        self.ceilingHeight = ceilingHeight
        self.faceOffset = max(faceOffset, 0)
        self.cells = cells
    }

    /// Whether the cells fill the grid.
    var isValid: Bool { columns > 0 && rows > 0 && cells.count == columns * rows }
}
