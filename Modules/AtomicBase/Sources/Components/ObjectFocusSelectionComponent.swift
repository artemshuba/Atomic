import Foundation

/// The outcome a custom viewport picker can return: fall back to the default picker, select an
/// explicit hit, or clear selection with no fallback.
///
/// This lets a host resolve a click itself — including a deliberate *miss* that clears selection —
/// without leaking selection logic into app code via sentinel nodes. See
/// ``ObjectFocusSelectionComponent/viewportPickOverrideHandler``. Not `Sendable`: ``hit`` carries a
/// ``ScenePickResult`` (which references a `Node`), so it stays on the main actor.
public enum ViewportPickOverride {
    /// Let the built-in ``ScenePicker`` resolve the click (the default behavior).
    case useDefault
    /// Select this pick result; no default picking runs.
    case hit(ScenePickResult)
    /// Clear selection; no default picking runs (an explicit empty-space click).
    case miss
}

/// A click-to-select behavior for a camera node: on a primary click it ray-picks the scene (or
/// defers to ``viewportPickOverrideHandler`` / ``viewportPickHandler``), highlights the hit (bounds
/// outline and/or material tint), and can focus the orbit camera on it. Attach it to the camera node
/// alongside an ``OrbitCameraControllerComponent``.
@MainActor
public final class ObjectFocusSelectionComponent: Component {
    /// How the selected object's material is highlighted.
    public enum MaterialHighlightMode: Sendable, Equatable {
        /// Leave the material unchanged.
        case none
        /// Temporarily replace the material with a flat highlight color.
        case replaceWithColor(Vector3)
    }

    /// Node this component is attached to.
    public weak var node: Node?
    /// Root searched when ray-picking.
    public weak var sceneRoot: Node?
    /// Camera controller used to focus on the selection. Assigning a controller adopts its input
    /// scope; the last scope stays retained when the weak controller is released or set to nil.
    public weak var cameraController: OrbitCameraControllerComponent? {
        didSet {
            if let cameraController { input = cameraController.input }
        }
    }

    /// The currently selected node, or `nil`.
    public private(set) weak var selectedNode: Node?
    /// Bounds of the current selection, if any.
    public private(set) var selectedWorldBounds: AxisAlignedBoundingBox?
    /// Focus point derived from the current selection, if any.
    public private(set) var selectedFocusPoint: Vector3?
    /// Highlight color used by material and bounds highlighting.
    public var highlightColor: Vector3
    /// Material highlight mode used on selection.
    public var materialHighlightMode: MaterialHighlightMode
    /// Whether a bounds highlight mesh is shown around the selection.
    public var showsBoundsHighlight: Bool
    /// Line width used by the bounds highlight mesh.
    public var boundsHighlightLineWidth: Float
    /// Whether selecting eases the camera to the object instead of snapping.
    public var focusesCameraAnimated: Bool
    /// Whether click/ray-pick selection should move the orbit camera to the selected object.
    /// Direct callers can still override focus per call with `select(node:focusCamera:)`.
    public var focusesCameraOnSelection: Bool
    /// When true, selecting re-homes the orbit pivot onto the selection **without moving the camera**
    /// (no view jump), so a subsequent orbit rotates around the selected object. Independent of
    /// ``focusesCameraOnSelection`` (which does move the camera); this only applies when the camera is
    /// not being focused for that selection.
    public var recentersPivotOnSelection: Bool = false
    /// Optional custom pick: given the click and camera node, return the node to select (or `nil`).
    ///
    /// A `nil` return falls back to the default ``ScenePicker``, so this handler cannot express an
    /// explicit "clear selection, do not fall back". For that, adopt ``viewportPickOverrideHandler``,
    /// which takes precedence over this handler when both are set.
    public var viewportPickHandler: ((PointerClick, Node) -> Node?)?
    /// Optional tri-state custom pick: given the click and camera node, return ``ViewportPickOverride``
    /// to select an explicit hit, clear selection with no fallback (``ViewportPickOverride/miss``), or
    /// defer to the default ``ScenePicker`` (``ViewportPickOverride/useDefault``).
    ///
    /// When set, this handler wins over ``viewportPickHandler``; the older handler is consulted only if
    /// this one is `nil` or returns ``ViewportPickOverride/useDefault``.
    public var viewportPickOverrideHandler: ((PointerClick, Node) -> ViewportPickOverride)?
    /// Called whenever the selection changes (including to `nil`).
    public var onSelectedNodeChange: ((Node?) -> Void)?
    /// Called for every primary-click pick resolution, even when the picked node is already selected.
    public var onSelectionPick: ((Node?, PointerClick) -> Void)?

    private var input: Input
    private var originalMaterial: (node: Node, material: (any Material)?)?
    private weak var boundsHighlightNode: Node?
    private var boundsHighlightMeshSize: Vector3?

    /// Creates a click-to-select focus component consuming the camera controller’s input scope.
    public init(
        sceneRoot: Node,
        cameraController: OrbitCameraControllerComponent,
        highlightColor: Vector3 = Vector3(1.0, 0.82, 0.24),
        materialHighlightMode: MaterialHighlightMode = .none,
        showsBoundsHighlight: Bool = true,
        boundsHighlightLineWidth: Float = 0.04,
        focusesCameraAnimated: Bool = false,
        focusesCameraOnSelection: Bool = true
    ) {
        self.sceneRoot = sceneRoot
        self.input = cameraController.input
        self.cameraController = cameraController
        self.highlightColor = highlightColor
        self.materialHighlightMode = materialHighlightMode
        self.showsBoundsHighlight = showsBoundsHighlight
        self.boundsHighlightLineWidth = boundsHighlightLineWidth
        self.focusesCameraAnimated = focusesCameraAnimated
        self.focusesCameraOnSelection = focusesCameraOnSelection
    }

    /// Per-frame: consumes a pending primary click to (re)select or clear; otherwise keeps the
    /// current selection's bounds highlight in sync.
    public func update(deltaTime: Float) {
        guard let click = input.getPrimaryClick() else {
            if selectedNode != nil {
                refreshSelectionBounds(focusCamera: false)
            }
            return
        }

        guard let cameraNode = node,
              let sceneRoot else {
            return
        }

        // Tri-state override wins over the legacy `viewportPickHandler`: `.hit` selects, `.miss`
        // clears with no fallback, `.useDefault` (or an absent handler) falls through to default
        // picking.
        switch viewportPickOverrideHandler?(click, cameraNode) ?? .useDefault {
        case .hit(let pick):
            select(pick, focusCamera: shouldFocusCamera(for: click))
            onSelectionPick?(pick.node, click)
            return
        case .miss:
            clearSelection()
            onSelectionPick?(nil, click)
            return
        case .useDefault:
            break
        }

        if let pickedNode = viewportPickHandler?(click, cameraNode) {
            select(node: pickedNode, focusCamera: shouldFocusCamera(for: click))
            onSelectionPick?(pickedNode, click)
            return
        }

        guard let pick = ScenePicker.pick(
            inRoot: sceneRoot,
            cameraNode: cameraNode,
            screenPoint: click.position,
            viewportSize: click.viewportSize
        ) else {
            clearSelection()
            onSelectionPick?(nil, click)
            return
        }

        select(pick, focusCamera: shouldFocusCamera(for: click))
        onSelectionPick?(pick.node, click)
    }

    /// Clears the current selection, restoring the object's material and removing the highlight.
    public func clearSelection(notify: Bool = true) {
        let didChange = selectedNode != nil
        restoreOriginalMaterial()
        removeBoundsHighlight()
        selectedNode = nil
        selectedWorldBounds = nil
        selectedFocusPoint = nil
        if didChange, notify {
            onSelectedNodeChange?(nil)
        }
    }

    /// Selects the result of a ray pick, highlighting it and optionally focusing the camera.
    public func select(
        _ pick: ScenePickResult,
        focusCamera: Bool = true,
        recenterPivot: Bool? = nil,
        notify: Bool = true
    ) {
        selectedWorldBounds = pick.worldBounds
        selectedFocusPoint = pick.focusPoint

        let didChange = selectedNode !== pick.node
        if didChange {
            restoreOriginalMaterial()
            selectedNode = pick.node
            applyHighlight(to: pick.node)
        }

        if showsBoundsHighlight {
            applyBoundsHighlight(to: pick.worldBounds)
        }
        if didChange, notify {
            onSelectedNodeChange?(pick.node)
        }
        if focusCamera {
            cameraController?.focus(on: pick.focusPoint, animated: focusesCameraAnimated)
        } else if recenterPivot ?? recentersPivotOnSelection {
            cameraController?.recenterPivot(on: pick.focusPoint)
        }
    }

    /// Selects `node` directly (e.g. from a hierarchy panel), highlighting its whole subtree's
    /// bounds and optionally focusing the camera.
    public func select(
        node: Node,
        focusCamera: Bool = true,
        recenterPivot: Bool? = nil,
        notify: Bool = true
    ) {
        let didChange = selectedNode !== node
        if didChange {
            restoreOriginalMaterial()
            selectedNode = node
            applyHighlight(to: node)
        }

        selectedWorldBounds = subtreeWorldBounds(for: node)
        selectedFocusPoint = selectedWorldBounds?.center ?? node.worldPosition

        if showsBoundsHighlight, let selectedWorldBounds {
            applyBoundsHighlight(to: selectedWorldBounds)
        } else {
            removeBoundsHighlight()
        }

        if didChange, notify {
            onSelectedNodeChange?(node)
        }

        if focusCamera, let selectedFocusPoint {
            cameraController?.focus(on: selectedFocusPoint, animated: focusesCameraAnimated)
        } else if recenterPivot ?? recentersPivotOnSelection, let selectedFocusPoint {
            cameraController?.recenterPivot(on: selectedFocusPoint)
        }
    }

    /// Recomputes the selection's bounds/focus highlight (after the object moved or changed),
    /// clearing the selection if it no longer exists. Returns whether a selection remains.
    @discardableResult
    public func refreshSelectionBounds(focusCamera: Bool = false) -> Bool {
        guard let selectedNode else {
            clearSelection()
            return false
        }

        selectedWorldBounds = subtreeWorldBounds(for: selectedNode)
        selectedFocusPoint = selectedWorldBounds?.center ?? selectedNode.worldPosition

        if showsBoundsHighlight, let worldBounds = selectedWorldBounds {
            applyBoundsHighlight(to: worldBounds)
        } else {
            removeBoundsHighlight()
        }
        if focusCamera, let selectedFocusPoint {
            cameraController?.focus(on: selectedFocusPoint, animated: focusesCameraAnimated)
        }

        return true
    }

    /// Frames the current selection in the camera (the "frame selected" / F action): recenters the orbit
    /// on the selection and backs off to a distance that fits its bounds. No-op without a selection or a
    /// camera controller. Falls back to a plain recenter when the selection has no measurable bounds.
    public func frameSelectionInCamera(animated: Bool = true) {
        guard let cameraController else { return }
        if let bounds = selectedWorldBounds {
            let radius = max((bounds.max - bounds.min).length() * 0.5, 0.05)
            cameraController.frame(center: bounds.center, radius: radius, animated: animated)
        } else if let selectedFocusPoint {
            cameraController.focus(on: selectedFocusPoint, animated: animated)
        }
    }

    private func shouldFocusCamera(for click: PointerClick) -> Bool {
        focusesCameraOnSelection || click.clickCount >= 2
    }

    private func applyHighlight(to node: Node) {
        guard let mesh = node.getComponent(MeshComponent.self) else { return }

        guard case let .replaceWithColor(color) = materialHighlightMode else {
            originalMaterial = nil
            return
        }

        originalMaterial = (node, mesh.material)
        mesh.material = BasicMaterial(color: color)
    }

    private func applyBoundsHighlight(to bounds: AxisAlignedBoundingBox) {
        guard let sceneRoot else { return }

        let boundsSize = Vector3(
            bounds.max.x - bounds.min.x,
            bounds.max.y - bounds.min.y,
            bounds.max.z - bounds.min.z
        )
        let material = BasicMaterial(
            color: Vector3(1, 1, 1),
            isEmissive: true,
            lightingEnabled: false,
            usesVertexColor: true,
            cullMode: .none
        )

        if let boundsHighlightNode,
           let meshComponent = boundsHighlightNode.getComponent(MeshComponent.self) {
            if shouldRebuildBoundsHighlightMesh(for: boundsSize) {
                meshComponent.mesh = makeBoundsHighlightMesh(size: boundsSize)
                boundsHighlightMeshSize = boundsSize
            }
            configureBoundsHighlightMesh(meshComponent)
            meshComponent.material = material
            boundsHighlightNode.position = bounds.center
            return
        }

        let helper = Node(name: "Selection Bounds")
        helper.position = bounds.center
        helper.addComponent(MeshComponent(
            mesh: makeBoundsHighlightMesh(size: boundsSize),
            material: material,
            isSelectable: false,
            castsShadows: false,
            contributesToPathTracing: false
        ))
        sceneRoot.addChild(helper)
        boundsHighlightNode = helper
        boundsHighlightMeshSize = boundsSize
    }

    private func configureBoundsHighlightMesh(_ meshComponent: MeshComponent) {
        meshComponent.isSelectable = false
        meshComponent.castsShadows = false
        meshComponent.contributesToPathTracing = false
    }

    private func removeBoundsHighlight() {
        boundsHighlightNode?.removeFromParent()
        boundsHighlightNode = nil
        boundsHighlightMeshSize = nil
    }

    private func restoreOriginalMaterial() {
        guard let originalMaterial,
              let mesh = originalMaterial.node.getComponent(MeshComponent.self) else {
            self.originalMaterial = nil
            return
        }

        mesh.material = originalMaterial.material
        self.originalMaterial = nil
    }

    private func subtreeWorldBounds(for node: Node) -> AxisAlignedBoundingBox? {
        var bounds: [AxisAlignedBoundingBox] = []
        collectWorldBounds(from: node, into: &bounds)
        return AxisAlignedBoundingBox.enclosing(points: bounds.flatMap(\.corners))
    }

    private func collectWorldBounds(from node: Node, into bounds: inout [AxisAlignedBoundingBox]) {
        if let mesh = node.getComponent(MeshComponent.self),
           let worldBounds = mesh.worldBounds {
            bounds.append(worldBounds)
        }

        for child in node.children {
            collectWorldBounds(from: child, into: &bounds)
        }
    }

    private func shouldRebuildBoundsHighlightMesh(for size: Vector3) -> Bool {
        guard let boundsHighlightMeshSize else { return true }

        return abs(boundsHighlightMeshSize.x - size.x) > 0.0001
            || abs(boundsHighlightMeshSize.y - size.y) > 0.0001
            || abs(boundsHighlightMeshSize.z - size.z) > 0.0001
    }

    private func makeBoundsHighlightMesh(size: Vector3) -> Mesh {
        let halfSize = size * 0.5
        let localBounds = AxisAlignedBoundingBox(min: -halfSize, max: halfSize)
        return Primitives.bounds(localBounds, lineWidth: boundsHighlightLineWidth, color: highlightColor)
    }
}
