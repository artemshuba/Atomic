import Foundation

public extension Scene {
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

    @discardableResult
    func addSceneAsset(_ asset: SceneAsset, parent: Node? = nil) -> [Node] {
        asset.meshes.map { entry in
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
    }
}
