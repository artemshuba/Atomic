import AtomicBase

/// Streaming with off-frame preparation: every cell the camera wants is
/// prepared with ``Renderer/prepareResources(for:priority:)`` first and attached only once its ticket is
/// prepared, so the frame that first draws it does no load or upload work. A cell that stops being
/// wanted while preparing has its ticket cancelled; a detached cell's ticket is cancelled too, so its
/// resources follow scene membership exactly as with the naive driver (there is no residency budget yet).
///
/// Attach and detach are still structural edits on the main actor (S2 makes them incremental).
@MainActor
package final class PreparedStreamingDriver {
    /// Cells that changed during one ``update(cameraPosition:)`` or ``attachReadyCells()``, sorted.
    package struct Update: Equatable, Sendable {
        package var attached: [StreamGridCellID] = []
        package var detached: [StreamGridCellID] = []
        /// Subset of ``attached`` that had been attached and released before.
        package var reattached: [StreamGridCellID] = []
        /// Cells whose preparation started.
        package var preparationStarted: [StreamGridCellID] = []
        /// Cells whose preparation was cancelled before they attached.
        package var preparationCancelled: [StreamGridCellID] = []
        /// Prepared cells whose ticket failed; they attach anyway and load on the frame path.
        package var preparationFailed: [StreamGridCellID] = []

        package var isStructuralChange: Bool { !attached.isEmpty || !detached.isEmpty }

        /// Attach/detach bookkeeping in the naive driver's shape, for ``StreamingCounters``.
        package var structural: NaiveStreamingDriver.Update {
            var update = NaiveStreamingDriver.Update()
            update.attached = attached
            update.detached = detached
            update.reattached = reattached
            return update
        }

        /// Appends `other`'s cells (one tick that called both update and attach).
        package mutating func merge(_ other: Update) {
            attached += other.attached
            detached += other.detached
            reattached += other.reattached
            preparationStarted += other.preparationStarted
            preparationCancelled += other.preparationCancelled
            preparationFailed += other.preparationFailed
            attached.sort(); detached.sort(); reattached.sort()
            preparationStarted.sort(); preparationCancelled.sort(); preparationFailed.sort()
        }
    }

    package let grid: StreamGrid
    package let renderer: any Renderer
    package let loadRadius: Float
    package let priority: ResourcePreparationPriority
    package private(set) var states: [StreamGridCellID: StreamCellState] = [:]
    /// Bumped whenever any state changes, for overlay caching.
    package private(set) var stateRevision = 0
    private var tickets: [StreamGridCellID: ResourcePreparationTicket] = [:]
    /// Cells that were attached at least once (a later attach is a return).
    private var everAttached: Set<StreamGridCellID> = []

    package init(grid: StreamGrid, renderer: any Renderer, loadRadius: Float? = nil,
                 priority: ResourcePreparationPriority = .normal) {
        self.grid = grid
        self.renderer = renderer
        self.loadRadius = loadRadius ?? grid.configuration.loadRadius
        self.priority = priority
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

    /// Starts preparing newly wanted cells, cancels or detaches unwanted ones, and attaches every
    /// wanted cell whose preparation finished.
    @discardableResult
    package func update(cameraPosition: Vector3) -> Update {
        let desired = desiredCells(around: cameraPosition)
        var update = Update()
        for cell in grid.cells {
            let state = states[cell.id] ?? .unloaded
            let wanted = desired.contains(cell.id)
            switch (wanted, state) {
            case (true, .unloaded), (true, .evicted):
                tickets[cell.id] = renderer.prepareResources(
                    for: ResourcePreparationRequest(subtree: cell.root), priority: priority)
                states[cell.id] = .preparing
                update.preparationStarted.append(cell.id)
            case (false, .preparing), (false, .ready):
                tickets.removeValue(forKey: cell.id)?.cancel()
                states[cell.id] = everAttached.contains(cell.id) ? .evicted : .unloaded
                update.preparationCancelled.append(cell.id)
            case (false, .attached):
                cell.root.removeFromParent()
                // The scene owns the resources now; cancelling releases nothing it still references.
                tickets.removeValue(forKey: cell.id)?.cancel()
                states[cell.id] = .evicted
                update.detached.append(cell.id)
            default:
                break
            }
        }
        update.merge(attachReadyCells())
        if update != Update() { stateRevision += 1 }
        return update
    }

    /// Attaches every preparing cell whose ticket finished (a failed ticket attaches too; its missing
    /// resources then load on the frame path).
    @discardableResult
    package func attachReadyCells() -> Update {
        var update = Update()
        for cell in grid.cells where states[cell.id] == .preparing {
            guard let ticket = tickets[cell.id] else { continue }
            switch ticket.state {
            case .preparing, .cancelled:
                continue
            case .failed:
                update.preparationFailed.append(cell.id)
            case .prepared:
                break
            }
            grid.world.addChild(cell.root)
            if everAttached.contains(cell.id) { update.reattached.append(cell.id) }
            everAttached.insert(cell.id)
            states[cell.id] = .attached
            update.attached.append(cell.id)
        }
        if update != Update() { stateRevision += 1 }
        return update
    }

    /// The ticket of a cell that is preparing or attached, if any.
    package func ticket(for id: StreamGridCellID) -> ResourcePreparationTicket? {
        tickets[id]
    }

    /// Tickets of cells still preparing (tests await them per tick).
    package var pendingTickets: [ResourcePreparationTicket] {
        grid.cells.compactMap { states[$0.id] == .preparing ? tickets[$0.id] : nil }
    }

    /// Cancels every ticket, detaches every cell and forgets their history.
    package func reset() {
        for cell in grid.cells {
            tickets.removeValue(forKey: cell.id)?.cancel()
            cell.root.removeFromParent()
            states[cell.id] = .unloaded
        }
        everAttached.removeAll()
        stateRevision += 1
    }

    package var attachedCells: [StreamGridCellID] {
        states.filter { $0.value == .attached }.map(\.key).sorted()
    }
}
