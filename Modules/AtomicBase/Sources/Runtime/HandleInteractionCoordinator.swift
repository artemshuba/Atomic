import Foundation

/// Ties a ``HandleSet`` to viewport pointer input, matching the ``InputCaptureView`` callback style so a
/// host can drive manipulation handles with a few closures. The coordinator owns the pick-priority and
/// drag-suppression policy the feature contract requires:
///
/// - **Hover** (`updateHover`) picks the topmost handle under the cursor via ``HandlePicker`` and reports
///   its id through ``onHover`` (or `nil`), so the host can brighten/tooltip. It also updates the bound
///   ``HandleSet/hoveredID`` if a set accessor is wired.
/// - **Drag begin** (`beginDrag`) returns `true` when the pointer went down **on a handle**, which the
///   host returns from `InputCaptureView.onPrimaryDrag` to **capture** the gesture — suppressing the
///   scene pick and the camera orbit for the duration of the drag (the request's requirement).
/// - **Drag change/end/cancel** report the constrained geometric ``HandleDelta`` through ``onDragChanged``
///   and fire ``onDragBegan`` / ``onDragEnded`` / ``onDragCancelled``. The engine never interprets the
///   delta; the host maps it.
///
/// The coordinator is a pure input/geometry router — it holds no GPU state and never mutates the scene.
/// Provide the current handle set, view-projection, camera position, and viewport each call (typically
/// captured once per frame by the host); the coordinator constructs pick rays itself.
@MainActor
public final class HandleInteractionCoordinator {
    /// Called on hover with the topmost handle id under the cursor, or `nil` when over none. Fires only
    /// when the hovered id changes.
    public var onHover: ((Int?) -> Void)?
    /// Called when a drag begins on a handle, with its id.
    public var onDragBegan: ((Int) -> Void)?
    /// Called on each drag change with the handle id and the constrained geometric ``HandleDelta``.
    public var onDragChanged: ((Int, HandleDelta) -> Void)?
    /// Called when a handle drag ends normally (pointer up), with its id.
    public var onDragEnded: ((Int) -> Void)?
    /// Called when a handle drag is cancelled (Escape), with its id. State is restored without the host
    /// mutating its domain — the host discards the in-progress edit.
    public var onDragCancelled: ((Int) -> Void)?

    private var interaction = HandleInteractionController()
    private var hoveredID: Int?

    /// Creates an idle coordinator; wire the callbacks after construction.
    public init() {}

    /// The id of the handle currently being dragged, or `nil` when idle.
    public var activeHandleID: Int? { interaction.activeHandleID }

    /// Whether a handle drag is in progress (the host should suppress scene pick + orbit while `true`).
    public var isDragging: Bool { interaction.isDragging }

    /// The id of the handle currently hovered, or `nil`.
    public var currentHoveredID: Int? { hoveredID }

    /// Updates the hover state from a pointer move. Returns the hovered handle id (or `nil`) and fires
    /// ``onHover`` when it changes. Ignored while a drag is active (the active handle stays hovered).
    @discardableResult
    public func updateHover(
        in set: HandleSet,
        at point: Vector2,
        viewProjectionMatrix: Matrix4x4,
        viewportSize: Vector2
    ) -> Int? {
        guard !interaction.isDragging else { return hoveredID }
        let hit = HandlePicker.pick(
            in: set,
            at: point,
            viewProjectionMatrix: viewProjectionMatrix,
            viewportSize: viewportSize
        )
        let newHovered = hit?.id
        if newHovered != hoveredID {
            hoveredID = newHovered
            onHover?(newHovered)
        }
        return newHovered
    }

    /// Attempts to begin a handle drag at `point`. Returns `true` when the pointer is over a handle (the
    /// drag was captured — the host should suppress its scene pick + camera orbit), `false` otherwise.
    ///
    /// The host wires this to `InputCaptureView.onPrimaryDrag`'s `.began` phase and returns its result so
    /// the capture propagates through the Bool-capture model. When it returns `false` the host proceeds
    /// with its normal scene pick / orbit.
    public func beginDrag(
        in set: HandleSet,
        at point: Vector2,
        viewProjectionMatrix: Matrix4x4,
        cameraPosition: Vector3,
        viewportSize: Vector2
    ) -> Bool {
        guard let hit = HandlePicker.pick(
            in: set,
            at: point,
            viewProjectionMatrix: viewProjectionMatrix,
            viewportSize: viewportSize
        ),
        let handle = set.handles.first(where: { $0.id == hit.id }) else {
            return false
        }
        let id = interaction.begin(
            handle: handle,
            at: point,
            viewProjectionMatrix: viewProjectionMatrix,
            cameraPosition: cameraPosition,
            viewportSize: viewportSize
        )
        hoveredID = id
        onDragBegan?(id)
        return true
    }

    /// Advances the active drag, reporting the constrained delta through ``onDragChanged``. No-op when no
    /// drag is active or the solve is degenerate.
    public func updateDrag(
        at point: Vector2,
        viewProjectionMatrix: Matrix4x4,
        cameraPosition: Vector3,
        viewportSize: Vector2
    ) {
        guard let id = interaction.activeHandleID else { return }
        guard let delta = interaction.update(
            at: point,
            viewProjectionMatrix: viewProjectionMatrix,
            cameraPosition: cameraPosition,
            viewportSize: viewportSize
        ) else {
            return
        }
        onDragChanged?(id, delta)
    }

    /// Ends the active drag (pointer up), firing ``onDragEnded``. No-op when idle.
    public func endDrag() {
        guard let id = interaction.end() else { return }
        onDragEnded?(id)
    }

    /// Cancels the active drag (Escape), firing ``onDragCancelled``. Returns `true` when a drag was
    /// cancelled (so the host can consume the Escape), `false` when idle.
    @discardableResult
    public func cancelDrag() -> Bool {
        guard let id = interaction.cancel() else { return false }
        onDragCancelled?(id)
        return true
    }
}
