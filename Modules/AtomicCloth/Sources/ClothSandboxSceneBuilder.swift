import AtomicBase

/// Builds a small cloth sandbox: a sheet pinned at its top corners that drapes over a sphere and
/// settles onto the floor. For development and the editor demo.
public enum ClothSandboxSceneBuilder {
    @MainActor
    public static func makeScene() -> Scene {
        let scene = Scene()
        scene.addSystem(ClothSystem())

        scene.addCamera(
            name: "Cloth Camera",
            position: Vector3(4, 3, 6),
            lookAt: Vector3(0, 1.6, 0),
            fov: 55
        )

        scene.addLight(
            name: "Cloth Key Light",
            type: .directional,
            color: Vector3(1, 0.96, 0.9),
            intensity: 3.0,
            castsShadows: true,
            rotation: Vector3(-0.8, -0.5, 0)
        )
        scene.addLight(
            name: "Cloth Fill Light",
            type: .ambient,
            color: Vector3(0.55, 0.6, 0.72),
            intensity: 0.4
        )

        scene.addMesh(
            name: "Cloth Floor",
            mesh: Primitives.plane(width: 12, depth: 12),
            material: BasicMaterial(color: Vector3(0.42, 0.45, 0.48), roughness: 0.85),
            castsShadows: false
        )

        let sphereCenter = Vector3(0, 1.5, 0)
        let sphereRadius: Float = 0.5
        scene.addMesh(
            name: "Cloth Obstacle",
            mesh: Primitives.sphere(radius: sphereRadius, latitudeSegments: 24, longitudeSegments: 32),
            material: BasicMaterial(color: Vector3(0.2, 0.48, 0.95), roughness: 0.4),
            position: sphereCenter
        )

        let rows = 28
        let columns = 28
        let width: Float = 2.4
        let height: Float = 2.4
        let cloth = ClothComponent.grid(
            rows: rows,
            columns: columns,
            origin: Vector3(-width * 0.5, 3.2, 0),
            columnStep: Vector3(width / Float(columns - 1), 0, 0),
            rowStep: Vector3(0, -height / Float(rows - 1), 0),
            particleMass: 1,
            settings: ClothSettings(),
            colliders: [
                .plane(normal: Vector3(0, 1, 0), offset: 0),
                .sphere(center: sphereCenter, radius: sphereRadius)
            ],
            color: Vector3(0.85, 0.3, 0.35),
            isPinned: { row, column in row == 0 && (column == 0 || column == columns - 1) }
        )

        let clothNode = scene.addMesh(
            name: "Cloth",
            mesh: cloth.renderMesh(),
            material: BasicMaterial(color: cloth.color, roughness: 0.8),
            castsShadows: true
        )
        clothNode.addComponent(cloth)

        return scene
    }
}
