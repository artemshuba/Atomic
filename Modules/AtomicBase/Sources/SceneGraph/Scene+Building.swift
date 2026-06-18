import Foundation

public extension Scene {
    @discardableResult
    func addNode(
        name: String,
        position: Vector3 = .zero,
        rotation: Vector3 = .zero,
        scale: Vector3 = Vector3(1, 1, 1),
        parent: Node? = nil
    ) -> Node {
        let node = Node(name: name)
        node.position = position
        node.rotation = rotation
        node.scale = scale
        (parent ?? root).addChild(node)
        return node
    }

    @discardableResult
    func addCamera(
        name: String = "Camera",
        position: Vector3,
        lookAt target: Vector3? = nil,
        rotation: Vector3 = .zero,
        fov: Float = 65,
        near: Float = 0.1,
        far: Float = 1000
    ) -> Node {
        let node = Node(name: name)
        node.position = position
        node.rotation = rotation
        if let target {
            node.lookAt(target: target)
        }

        let camera = CameraComponent(fov: fov, near: near, far: far)
        node.addComponent(camera)

        root.addChild(node)
        activeCamera = node
        return node
    }

    @discardableResult
    func addMesh(
        name: String,
        mesh: Mesh,
        material: (any Material)? = nil,
        position: Vector3 = .zero,
        rotation: Vector3 = .zero,
        scale: Vector3 = Vector3(1, 1, 1),
        isSelectable: Bool = true,
        castsShadows: Bool = true,
        renderLayer: MeshRenderLayer = .main,
        parent: Node? = nil
    ) -> Node {
        let node = Node(name: name)
        node.position = position
        node.rotation = rotation
        node.scale = scale
        node.addComponent(MeshComponent(mesh: mesh,
                                        material: material,
                                        isSelectable: isSelectable,
                                        castsShadows: castsShadows,
                                        renderLayer: renderLayer))
        (parent ?? root).addChild(node)
        return node
    }

    @discardableResult
    func addLight(
        name: String = "Light",
        type: LightType = .point,
        color: Vector3 = Vector3(1, 1, 1),
        intensity: Float = 1,
        range: Float = 10,
        sourceRadius: Float = LightComponent.defaultSourceRadius,
        castsShadows: Bool = false,
        innerConeAngle: Float = LightComponent.defaultInnerConeAngle,
        outerConeAngle: Float = LightComponent.defaultOuterConeAngle,
        position: Vector3 = .zero,
        rotation: Vector3 = .zero,
        parent: Node? = nil
    ) -> Node {
        let node = Node(name: name)
        node.position = position
        node.rotation = rotation
        node.addComponent(LightComponent(type: type, color: color, intensity: intensity, range: range,
                                         sourceRadius: sourceRadius,
                                         castsShadows: castsShadows,
                                         innerConeAngle: innerConeAngle, outerConeAngle: outerConeAngle))
        (parent ?? root).addChild(node)
        return node
    }
}
