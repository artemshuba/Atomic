import AtomicBase

/// Where a streamed cell is in its life cycle. The overlay colours cell bounds by this state.
///
/// The naive driver only produces ``unloaded``, ``attached`` and ``evicted``: with today's API a
/// cell is either in the scene (and resident) or released. ``requested``, ``preparing``, ``ready``
/// and ``warm`` belong to off-frame preparation and residency.
package enum StreamCellState: String, CaseIterable, Sendable, Codable {
    /// Never wanted yet.
    case unloaded
    /// Wanted, preparation not started.
    case requested
    /// Resources decoding/uploading off the frame path.
    case preparing
    /// Prepared, waiting to attach.
    case ready
    /// In the scene.
    case attached
    /// Left the scene; resources kept warm within the residency budget.
    case warm
    /// Left the scene; resources released.
    case evicted
}

/// Today's way to stream: attach every cell whose centre is within the load radius of the camera,
/// detach every other attached cell, synchronously on the main actor, with no preparation, no
/// hysteresis and no residency budget. It exists to record the "before" numbers of the
/// world-streaming plan; later slices replace it and flip the assertions it supports.
@MainActor
package final class NaiveStreamingDriver {
    /// Cells that changed during one ``update(cameraPosition:)``, sorted.
    package struct Update: Equatable, Sendable {
        package var attached: [StreamGridCellID] = []
        package var detached: [StreamGridCellID] = []
        /// Subset of ``attached`` that had been attached and released before.
        package var reattached: [StreamGridCellID] = []

        package var isStructuralChange: Bool { !attached.isEmpty || !detached.isEmpty }
    }

    package let grid: StreamGrid
    package let loadRadius: Float
    package private(set) var states: [StreamGridCellID: StreamCellState] = [:]
    /// Bumped whenever any state changes, for overlay caching.
    package private(set) var stateRevision = 0

    package init(grid: StreamGrid, loadRadius: Float? = nil) {
        self.grid = grid
        self.loadRadius = loadRadius ?? grid.configuration.loadRadius
        for cell in grid.cells { states[cell.id] = .unloaded }
    }

    /// Cells whose centre is within the load radius of `position`, measured horizontally.
    package func desiredCells(around position: Vector3) -> Set<StreamGridCellID> {
        let radiusSquared = loadRadius * loadRadius
        var desired = Set<StreamGridCellID>()
        for cell in grid.cells {
            let dx = cell.center.x - position.x, dz = cell.center.z - position.z
            if dx * dx + dz * dz <= radiusSquared { desired.insert(cell.id) }
        }
        return desired
    }

    /// Attaches and detaches cells for a camera at `cameraPosition`.
    @discardableResult
    package func update(cameraPosition: Vector3) -> Update {
        let desired = desiredCells(around: cameraPosition)
        var update = Update()
        for cell in grid.cells {
            let state = states[cell.id] ?? .unloaded
            let wanted = desired.contains(cell.id)
            if wanted, state != .attached {
                grid.world.addChild(cell.root)
                if state == .evicted { update.reattached.append(cell.id) }
                states[cell.id] = .attached
                update.attached.append(cell.id)
            } else if !wanted, state == .attached {
                cell.root.removeFromParent()
                states[cell.id] = .evicted
                update.detached.append(cell.id)
            }
        }
        if update.isStructuralChange { stateRevision += 1 }
        return update
    }

    /// Detaches every cell and forgets their history.
    package func reset() {
        for cell in grid.cells {
            cell.root.removeFromParent()
            states[cell.id] = .unloaded
        }
        stateRevision += 1
    }

    package var attachedCells: [StreamGridCellID] {
        states.filter { $0.value == .attached }.map(\.key).sorted()
    }
}
