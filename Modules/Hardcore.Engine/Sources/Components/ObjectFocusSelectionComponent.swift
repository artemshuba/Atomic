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

    public init(
        sceneRoot: Node,
        cameraController: OrbitCameraControllerComponent,
        highlightColor: Vector3 = Vector3(1.0, 0.82, 0.24),
        materialHighlightMode: MaterialHighlightMode = .none,
        showsBoundsHighlight: Bool = true,
        boundsHighlightLineWidth: Float = 0.03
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

        let boundsMesh = Primitives.bounds(bounds, lineWidth: boundsHighlightLineWidth, color: highlightColor)
        let material = BasicMaterial(
            color: Vector3(1, 1, 1),
            isEmissive: true,
            lightingEnabled: false,
            usesVertexColor: true,
            cullMode: .none
        )

        if let boundsHighlightNode,
           let meshComponent = boundsHighlightNode.getComponent(MeshComponent.self) {
            meshComponent.mesh = boundsMesh
            meshComponent.material = material
            return
        }

        let helper = Node(name: "Selection Bounds")
        helper.addComponent(MeshComponent(mesh: boundsMesh, material: material, isSelectable: false))
        sceneRoot.addChild(helper)
        boundsHighlightNode = helper
    }

    private func removeBoundsHighlight() {
        boundsHighlightNode?.removeFromParent()
        boundsHighlightNode = nil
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
}
