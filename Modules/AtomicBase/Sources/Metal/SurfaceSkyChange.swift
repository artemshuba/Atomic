import simd

/// The grid cells that see the sky through other openings than when the surface atlas was traced: a door opened or
/// closed, a window moved. Only the surfaces in them have their sky traced again.
struct SurfaceSkyChange {
    private struct RoomPair: Hashable {
        let old: Int?
        let new: Int?
    }

    private let grid: RendererRoomLightGrid
    private let changed: [Bool]

    /// What differs from `old` to `new`, two skies over rooms of one shape; nil when nothing does.
    init?(from old: SurfaceSky, to new: SurfaceSky) {
        guard let grid = new.rooms, let oldGrid = old.rooms, grid.isValid,
              oldGrid.cells.count == grid.cells.count else { return nil }

        // A storey has a handful of rooms and thousands of cells.
        var known: [RoomPair: Bool] = [:]
        let changed = zip(oldGrid.cells, grid.cells).map { oldCell, cell in
            // A room's edge too: the floor there takes the light of the room beside it.
            guard cell.skyShare != nil || cell.edgeSkyShare != nil else { return false }

            let pair = RoomPair(old: oldCell.room, new: cell.room)
            if let differs = known[pair] { return differs }
            let differs = old.aim(ofRoom: pair.old) != new.aim(ofRoom: pair.new)
            known[pair] = differs
            return differs
        }
        guard changed.contains(true) else { return nil }

        self.grid = grid
        self.changed = changed
    }

    /// Whether the surface at `position`, facing along `normal`, looks its room up in a changed cell: the lookup of
    /// `rt_sky_visibility`.
    func contains(_ position: SIMD3<Float>, normal: SIMD3<Float>) -> Bool {
        let point = position + normal * grid.faceOffset
        guard point.y >= grid.floorHeight, point.y <= grid.ceilingHeight else { return false }

        let column = ((point.x - grid.origin.x) / grid.cellSize).rounded(.down)
        let row = ((point.z - grid.origin.y) / grid.cellSize).rounded(.down)
        guard column >= 0, row >= 0, column < Float(grid.columns), row < Float(grid.rows) else { return false }

        return changed[Int(row) * grid.columns + Int(column)]
    }
}
