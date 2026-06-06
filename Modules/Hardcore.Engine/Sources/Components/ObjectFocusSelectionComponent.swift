import Foundation

@MainActor
public final class ObjectFocusSelectionComponent: Component {
    public weak var node: Node?
    public weak var sceneRoot: Node?
    public weak var cameraController: OrbitCameraControllerComponent?

    public private(set) weak var selectedNode: Node?
    public var highlightColor: Vector3
    public var showsBoundsHighlight: Bool
    public var boundsHighlightLineWidth: Float

    private var originalMaterial: (node: Node, material: (any Material)?)?
    private weak var boundsHighlightNode: Node?

    public init(
        sceneRoot: Node,
        cameraController: OrbitCameraControllerComponent,
        highlightColor: Vector3 = Vector3(1.0, 0.82, 0.24),
        showsBoundsHighlight: Bool = true,
        boundsHighlightLineWidth: Float = 0.03
    ) {
        self.sceneRoot = sceneRoot
        self.cameraController = cameraController
        self.highlightColor = highlightColor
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
    }

    public func select(_ pick: ScenePickResult) {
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

    private func applyHighlight(to node: Node) {
        guard let mesh = node.getComponent(MeshComponent.self) else { return }
        originalMaterial = (node, mesh.material)
        mesh.material = BasicMaterial(color: highlightColor)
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
