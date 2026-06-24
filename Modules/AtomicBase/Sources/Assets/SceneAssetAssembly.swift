import Foundation

/// Helpers that materialize loaded ``SceneAsset`` data (value-type DTOs) into live ``Node``s.
public extension Scene {
    /// Adds a mesh node from a ``MeshAsset`` (+ optional ``MaterialAsset``), converting them to
    /// runtime types.
    @discardableResult
    func addMesh(
        name: String,
        meshAsset: MeshAsset,
        material: MaterialAsset? = nil,
        position: Vector3 = .zero,
        rotation: Vector3 = .zero,
        scale: Vector3 = Vector3(1, 1, 1),
        parent: Node? = nil
    ) -> Node {
        addMesh(
            name: name,
            mesh: meshAsset.makeMesh(),
            material: material?.makeMaterial(),
            position: position,
            rotation: rotation,
            scale: scale,
            parent: parent
        )
    }

    /// Populates the scene from a loaded ``SceneAsset``: sets the environment, adds the cameras
    /// (selecting the active one), lights, top-level meshes, and the node hierarchy under `parent`
    /// (or ``Scene/root``). Returns the created top-level nodes.
    @discardableResult
    func addSceneAsset(_ asset: SceneAsset, parent: Node? = nil) -> [Node] {
        environment = asset.environment

        let cameraNodes = asset.cameras.map { camera in
            addCamera(
                name: camera.name,
                position: camera.position,
                lookAt: camera.lookAt,
                rotation: camera.rotation,
                fov: camera.fov,
                near: camera.near,
                far: camera.far
            )
        }

        if let activeIndex = asset.cameras.firstIndex(where: { $0.isActive }) {
            activeCamera = cameraNodes[activeIndex]
        } else if activeCamera == nil {
            activeCamera = cameraNodes.first
        }

        for light in asset.lights {
            addLight(
                name: light.name,
                type: light.type,
                color: light.color,
                intensity: light.intensity,
                range: light.range,
                sourceRadius: light.sourceRadius,
                castsShadows: light.castsShadows,
                innerConeAngle: light.innerConeAngle,
                outerConeAngle: light.outerConeAngle,
                position: light.position,
                rotation: light.rotation,
                parent: parent
            )
        }

        var nodes = asset.meshes.map { entry in
            addMesh(
                name: entry.name,
                meshAsset: entry.mesh,
                material: entry.material,
                position: entry.position,
                rotation: entry.rotation,
                scale: entry.scale,
                parent: parent
            )
        }

        nodes.append(contentsOf: asset.nodes.map { entry in
            addSceneNode(entry, parent: parent)
        })

        return nodes
    }

    /// Same as ``addSceneAsset(_:parent:)`` but cooperatively yields to the main run loop every
    /// `yieldEvery` top-level nodes. `Node`/`Scene` are `@MainActor`, so a large scene must still be
    /// built on the main actor — yielding keeps the UI responsive (events + a loading spinner keep
    /// running) instead of freezing while ~thousands of nodes are created. Output is identical.
    @discardableResult
    func addSceneAssetYielding(_ asset: SceneAsset, parent: Node? = nil, yieldEvery: Int = 64) async -> [Node] {
        environment = asset.environment

        let cameraNodes = asset.cameras.map { camera in
            addCamera(
                name: camera.name, position: camera.position, lookAt: camera.lookAt,
                rotation: camera.rotation, fov: camera.fov, near: camera.near, far: camera.far)
        }
        if let activeIndex = asset.cameras.firstIndex(where: { $0.isActive }) {
            activeCamera = cameraNodes[activeIndex]
        } else if activeCamera == nil {
            activeCamera = cameraNodes.first
        }

        for light in asset.lights {
            addLight(
                name: light.name, type: light.type, color: light.color, intensity: light.intensity,
                range: light.range, sourceRadius: light.sourceRadius, castsShadows: light.castsShadows,
                innerConeAngle: light.innerConeAngle, outerConeAngle: light.outerConeAngle,
                position: light.position, rotation: light.rotation, parent: parent)
        }

        let step = max(1, yieldEvery)
        var nodes: [Node] = []
        nodes.reserveCapacity(asset.meshes.count + asset.nodes.count)
        var built = 0
        for entry in asset.meshes {
            nodes.append(addMesh(
                name: entry.name, meshAsset: entry.mesh, material: entry.material,
                position: entry.position, rotation: entry.rotation, scale: entry.scale, parent: parent))
            built += 1
            if built % step == 0 { await Task.yield() }
        }
        for entry in asset.nodes {
            nodes.append(addSceneNode(entry, parent: parent))
            built += 1
            if built % step == 0 { await Task.yield() }
        }
        return nodes
    }

    @discardableResult
    private func addSceneNode(_ asset: SceneNodeAsset, parent: Node?) -> Node {
        let node = addNode(
            name: asset.name,
            position: asset.position,
            rotation: asset.rotation,
            scale: asset.scale,
            parent: parent
        )
        node.isVisible = asset.isVisible
        node.isSelectable = asset.isSelectable

        if let mesh = asset.mesh {
            node.addComponent(MeshComponent(mesh: mesh.makeMesh(), material: asset.material?.makeMaterial()))
        }

        if let camera = asset.camera {
            node.addComponent(CameraComponent(
                fov: camera.fov,
                near: camera.near,
                far: camera.far
            ))
            if camera.isActive || activeCamera == nil {
                activeCamera = node
            }
        }

        if let light = asset.light {
            node.addComponent(LightComponent(
                type: light.type,
                color: light.color,
                intensity: light.intensity,
                range: light.range,
                sourceRadius: light.sourceRadius,
                castsShadows: light.castsShadows,
                innerConeAngle: light.innerConeAngle,
                outerConeAngle: light.outerConeAngle
            ))
        }

        for child in asset.children {
            addSceneNode(child, parent: node)
        }

        return node
    }
}
