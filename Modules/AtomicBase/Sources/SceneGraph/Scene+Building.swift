import Foundation

/// Imperative scene-construction helpers. Each `add…` method creates a ``Node``, configures it, and
/// attaches it under `parent` (or ``Scene/root``), returning the new node for further setup.
public extension Scene {
    /// Adds an empty transform node.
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

    /// Adds a camera node and makes it the scene's ``Scene/activeCamera``. Pass `lookAt` to orient
    /// it toward a point, or set `rotation` directly. `fov` is in degrees along `fovAxis`.
    @discardableResult
    func addCamera(
        name: String = "Camera",
        position: Vector3,
        lookAt target: Vector3? = nil,
        rotation: Vector3 = .zero,
        fov: Float = 65,
        fovAxis: CameraFieldOfViewAxis = .vertical,
        near: Float = 0.1,
        far: Float = 1000,
        aperture: Float = CameraComponent.defaultAperture,
        focusDistance: Float = CameraComponent.defaultFocusDistance
    ) -> Node {
        let node = Node(name: name)
        node.position = position
        node.rotation = rotation
        if let target {
            node.lookAt(target: target)
        }

        let camera = CameraComponent(
            fieldOfViewDegrees: fov,
            axis: fovAxis,
            near: near,
            far: far,
            aperture: aperture,
            focusDistance: focusDistance
        )
        node.addComponent(camera)

        root.addChild(node)
        activeCamera = node
        return node
    }

    /// Adds a renderable node with a ``MeshComponent``. See ``MeshComponent/castsShadows`` and
    /// ``MeshComponent/contributesToPathTracing`` for world-system participation and
    /// ``MeshRenderLayer`` for draw ordering. Foreground meshes default out of picking, shadows, and
    /// path-tracing geometry unless those flags are explicitly supplied.
    @discardableResult
    func addMesh(
        name: String,
        mesh: Mesh,
        material: (any Material)? = nil,
        position: Vector3 = .zero,
        rotation: Vector3 = .zero,
        scale: Vector3 = Vector3(1, 1, 1),
        isSelectable: Bool? = nil,
        castsShadows: Bool? = nil,
        renderLayer: MeshRenderLayer = .main,
        contributesToPathTracing: Bool? = nil,
        ignoresClipPlane: Bool = false,
        depthBias: MeshDepthBias = .none,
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
                                        renderLayer: renderLayer,
                                        contributesToPathTracing: contributesToPathTracing,
                                        ignoresClipPlane: ignoresClipPlane,
                                        depthBias: depthBias))
        (parent ?? root).addChild(node)
        return node
    }

    /// Adds a light node with a ``LightComponent``. Shadows are off by default — set `castsShadows`
    /// to give the light a shadow map (subject to the renderer's shadow budget).
    @discardableResult
    func addLight(
        name: String = "Light",
        type: LightType = .point,
        color: Vector3 = Vector3(1, 1, 1),
        intensity: Float = 1,
        intensityUnit: LightIntensityUnit = .legacy,
        intensityMultiplier: Float = 1,
        range: Float = 10,
        distanceFalloff: LightDistanceFalloff = .smooth,
        luxAtDistance: Float = LightComponent.defaultLuxAtDistance,
        sourceRadius: Float = LightComponent.defaultSourceRadius,
        castsShadows: Bool = false,
        shadowTechnique: LightShadowTechnique = .inherit,
        angularRadius: Float = 0,
        participatesInVolumetrics: Bool = true,
        volumetricMultiplier: Float = 1,
        innerConeAngle: Float = LightComponent.defaultInnerConeAngle,
        outerConeAngle: Float = LightComponent.defaultOuterConeAngle,
        areaWidth: Float = LightComponent.defaultAreaExtent,
        areaHeight: Float = LightComponent.defaultAreaExtent,
        isTwoSided: Bool = false,
        shade: LightShade? = nil,
        position: Vector3 = .zero,
        rotation: Vector3 = .zero,
        parent: Node? = nil
    ) -> Node {
        let node = Node(name: name)
        node.position = position
        node.rotation = rotation
        node.addComponent(LightComponent(type: type, color: color, intensity: intensity,
                                         intensityUnit: intensityUnit,
                                         intensityMultiplier: intensityMultiplier,
                                         range: range,
                                         distanceFalloff: distanceFalloff,
                                         luxAtDistance: luxAtDistance,
                                         sourceRadius: sourceRadius,
                                         castsShadows: castsShadows,
                                         shadowTechnique: shadowTechnique,
                                         angularRadius: angularRadius,
                                         participatesInVolumetrics: participatesInVolumetrics,
                                         volumetricMultiplier: volumetricMultiplier,
                                         innerConeAngle: innerConeAngle, outerConeAngle: outerConeAngle,
                                         areaWidth: areaWidth, areaHeight: areaHeight,
                                         isTwoSided: isTwoSided))
        node.getComponent(LightComponent.self)?.shade = shade
        (parent ?? root).addChild(node)
        return node
    }
}
