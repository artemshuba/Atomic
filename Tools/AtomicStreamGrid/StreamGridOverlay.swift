import AtomicBase

/// Debug overlay for a ``StreamGrid``: every cell's footprint drawn as a rectangle in its state's
/// colour, attached cells additionally as a box up to their tallest prop. Lines draw on top of the
/// scene so cells stay readable behind terrain.
package enum StreamGridOverlay {
    /// Height of the footprint rectangles, just above the ground's highest point.
    package static let footprintHeight: Float = 2.6
    /// Rectangles are inset so neighbouring cells in different states stay distinguishable.
    package static let inset: Float = 0.6

    /// Linear RGB colour of a state; legend for the HUD.
    package static func color(for state: StreamCellState) -> Vector3 {
        switch state {
        case .unloaded: Vector3(0.35, 0.35, 0.38)
        case .requested: Vector3(1, 0.85, 0.1)
        case .preparing: Vector3(1, 0.45, 0.05)
        case .ready: Vector3(0.1, 0.85, 0.95)
        case .attached: Vector3(0.15, 0.95, 0.25)
        case .warm: Vector3(0.25, 0.4, 1)
        case .evicted: Vector3(0.95, 0.12, 0.12)
        }
    }

    @MainActor
    package static func lines(grid: StreamGrid, states: [StreamGridCellID: StreamCellState]) -> [RendererOverlayLine3D] {
        var lines: [RendererOverlayLine3D] = []
        lines.reserveCapacity(grid.cells.count * 4 + 64)
        for cell in grid.cells {
            let state = states[cell.id] ?? .unloaded
            let color = color(for: state)
            let alpha: Float = state == .unloaded ? 0.35 : 0.95
            let minX = cell.bounds.min.x + inset, maxX = cell.bounds.max.x - inset
            let minZ = cell.bounds.min.z + inset, maxZ = cell.bounds.max.z - inset
            appendRectangle(minX: minX, maxX: maxX, minZ: minZ, maxZ: maxZ, y: footprintHeight,
                            color: color, alpha: alpha, into: &lines)
            guard state == .attached else { continue }
            let top = max(footprintHeight, cell.bounds.max.y)
            appendRectangle(minX: minX, maxX: maxX, minZ: minZ, maxZ: maxZ, y: top,
                            color: color, alpha: alpha, into: &lines)
            for (x, z) in [(minX, minZ), (maxX, minZ), (maxX, maxZ), (minX, maxZ)] {
                lines.append(RendererOverlayLine3D(start: Vector3(x, footprintHeight, z), end: Vector3(x, top, z),
                                                   color: color, alpha: alpha, depthMode: .alwaysVisible))
            }
        }
        return lines
    }

    /// Overlay settings for the driver's current states. `lines3DRevision` follows the driver's state
    /// revision, so the renderer rebuilds the line geometry only when a cell changes state.
    @MainActor
    package static func settings(for driver: NaiveStreamingDriver) -> RendererViewportOverlaySettings {
        settings(grid: driver.grid, states: driver.states, revision: driver.stateRevision)
    }

    /// Overlay settings for the prepared driver's current states (preparing cells show in orange).
    @MainActor
    package static func settings(for driver: PreparedStreamingDriver) -> RendererViewportOverlaySettings {
        settings(grid: driver.grid, states: driver.states, revision: driver.stateRevision)
    }

    @MainActor
    private static func settings(grid: StreamGrid, states: [StreamGridCellID: StreamCellState],
                                 revision: Int) -> RendererViewportOverlaySettings {
        RendererViewportOverlaySettings(lines3D: lines(grid: grid, states: states), lines3DRevision: revision + 1)
    }

    private static func appendRectangle(
        minX: Float, maxX: Float, minZ: Float, maxZ: Float, y: Float,
        color: Vector3, alpha: Float, into lines: inout [RendererOverlayLine3D]
    ) {
        let corners = [Vector3(minX, y, minZ), Vector3(maxX, y, minZ), Vector3(maxX, y, maxZ), Vector3(minX, y, maxZ)]
        for index in 0..<4 {
            lines.append(RendererOverlayLine3D(start: corners[index], end: corners[(index + 1) % 4],
                                               color: color, alpha: alpha, depthMode: .alwaysVisible))
        }
    }
}
