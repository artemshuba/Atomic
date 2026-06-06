import Foundation

@MainActor
public final class ObjectFocusSelectionComponent: Component {
    public enum MaterialHighlightMode: Sendable, Equatable {
        case none
        case replaceWithColor(Vector3)
    }

    public weak var node: Node?
    public weak var sceneRoot: Node?
    public weak var cameraController: OrbitCameraControllerComponent?

    public private(set) weak var selectedNode: Node?
    public private(set) var selectedWorldBounds: AxisAlignedBoundingBox?
    public private(set) var selectedFocusPoint: Vector3?
    public var highlightColor: Vector3
    public var materialHighlightMode: MaterialHighlightMode
    public var showsBoundsHighlight: Bool
    public var boundsHighlightLineWidth: Float

    private var originalMaterial: (node: Node, material: (any Material)?)?
    private weak var boundsHighlightNode: Node?
    private var boundsHighlightMeshSize: Vector3?

    public init(
        sceneRoot: Node,
        cameraController: OrbitCameraControllerComponent,
        highlightColor: Vector3 = Vector3(1.0, 0.82, 0.24),
        materialHighlightMode: MaterialHighlightMode = .none,
        showsBoundsHighlight: Bool = true,
        boundsHighlightLineWidth: Float = 0.04
    ) {
        self.sceneRoot = sceneRoot
        self.cameraController = cameraController
        self.highlightColor = highlightColor
        self.materialHighlightMode = materialHighlightMode
        self.showsBoundsHighlight = showsBoundsHighlight
        self.boundsHighlightLineWidth = boundsHighlightLineWidth
    }

    public func update(deltaTime: Float) {
        guard let click = Input.shared.getPrimaryClick(),
              let cameraNode = node,
              let sceneRoot else {
            return
        }

        guard let pick = ScenePicker.pick(
            inRoot: sceneRoot,
            cameraNode: cameraNode,
            screenPoint: click.position,
            viewportSize: click.viewportSize
        ) else {
            clearSelection()
            return
        }

        select(pick)
    }

    public func clearSelection() {
        restoreOriginalMaterial()
        removeBoundsHighlight()
        selectedNode = nil
        selectedWorldBounds = nil
        selectedFocusPoint = nil
    }

    public func select(_ pick: ScenePickResult) {
        selectedWorldBounds = pick.worldBounds
        selectedFocusPoint = pick.focusPoint

        if selectedNode !== pick.node {
            restoreOriginalMaterial()
            selectedNode = pick.node
            applyHighlight(to: pick.node)
        }

        if showsBoundsHighlight {
            applyBoundsHighlight(to: pick.worldBounds)
        }
        cameraController?.focus(on: pick.focusPoint)
    }

    @discardableResult
    public func refreshSelectionBounds(focusCamera: Bool = false) -> Bool {
        guard let selectedNode,
              let mesh = selectedNode.getComponent(MeshComponent.self),
              let localBounds = mesh.mesh.bounds else {
            clearSelection()
            return false
        }

        let worldBounds = localBounds.transformed(by: selectedNode.worldMatrix)
        selectedWorldBounds = worldBounds
        selectedFocusPoint = worldBounds.center

        if showsBoundsHighlight {
            applyBoundsHighlight(to: worldBounds)
        }
        if focusCamera {
            cameraController?.focus(on: worldBounds.center)
        }

        return true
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
            meshComponent.material = material
            boundsHighlightNode.position = bounds.center
            return
        }

        let helper = Node(name: "Selection Bounds")
        helper.position = bounds.center
        helper.addComponent(MeshComponent(mesh: makeBoundsHighlightMesh(size: boundsSize), material: material, isSelectable: false))
        sceneRoot.addChild(helper)
        boundsHighlightNode = helper
        boundsHighlightMeshSize = boundsSize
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
