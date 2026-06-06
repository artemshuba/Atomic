import Foundation

@MainActor
public final class ObjectFocusSelectionComponent: Component {
    public weak var node: Node?
    public weak var sceneRoot: Node?
    public weak var cameraController: OrbitCameraControllerComponent?

    public private(set) weak var selectedNode: Node?
    public var highlightColor: Vector3

    private var originalMaterial: (node: Node, material: (any Material)?)?

    public init(
        sceneRoot: Node,
        cameraController: OrbitCameraControllerComponent,
        highlightColor: Vector3 = Vector3(1.0, 0.82, 0.24)
    ) {
        self.sceneRoot = sceneRoot
        self.cameraController = cameraController
        self.highlightColor = highlightColor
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
        selectedNode = nil
    }

    public func select(_ pick: ScenePickResult) {
        if selectedNode !== pick.node {
            restoreOriginalMaterial()
            selectedNode = pick.node
            applyHighlight(to: pick.node)
        }

        cameraController?.focus(on: pick.focusPoint)
    }

    private func applyHighlight(to node: Node) {
        guard let mesh = node.getComponent(MeshComponent.self) else { return }
        originalMaterial = (node, mesh.material)
        mesh.material = BasicMaterial(color: highlightColor)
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
