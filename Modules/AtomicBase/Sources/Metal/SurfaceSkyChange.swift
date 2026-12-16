import simd

/// The grid cells that see the sky through other openings than when the surface atlas was traced: a door opened or
/// closed, a window moved. Only the surfaces in them have their sky traced again.
struct SurfaceSkyChange {
    private struct RoomPair: Hashable {
        let old: Int?
        let new: Int?
    }

    /// The rooms after the change.
    let grid: RendererRoomLightGrid
    /// Per cell of ``grid``, 1 where it sees other openings: what `surface_shadow_select` looks a surface up in.
    let changedCells: [UInt8]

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
        changedCells = changed.map { $0 ? 1 : 0 }
    }

    /// Writes where ``changedCells`` lie into `selection`.
    func write(to selection: inout GPUSurfaceShadowSelection) {
        selection.grid = SIMD4(grid.origin.x, grid.origin.y, Float(grid.columns), Float(grid.rows))
        selection.gridParams = SIMD4(grid.cellSize, grid.floorHeight, grid.ceilingHeight, grid.faceOffset)
    }
}
