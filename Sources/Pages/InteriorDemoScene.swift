import HardcoreEngine

@MainActor
enum InteriorDemoScene {
    static func makeScene(displayAssetCube assetCube: MeshAsset?) -> HardcoreEngine.Scene {
        let scene = HardcoreEngine.Scene()

        let cameraPosition = Vector3(4.1, 2.4, 5.1)
        let cameraTarget = Vector3(0, 0.8, 0)
        let camera = scene.addCamera(
            position: cameraPosition,
            lookAt: cameraTarget,
            fov: 55
        )
        let cameraController = OrbitCameraControllerComponent(
            cameraPosition: cameraPosition,
            target: cameraTarget,
            minDistance: 1.5,
            maxDistance: 12
        )
        camera.addComponent(cameraController)
        camera.addComponent(ObjectFocusSelectionComponent(sceneRoot: scene.root, cameraController: cameraController))

        scene.addLight(
            name: "Window Key Light",
            type: .directional,
            color: Vector3(1.0, 0.96, 0.88),
            intensity: 1.25,
            rotation: Vector3(-0.7, -0.45, 0)
        )
        scene.addLight(
            name: "Ceiling Fill Light",
            type: .point,
            color: Vector3(0.75, 0.88, 1.0),
            intensity: 0.85,
            range: 7,
            position: Vector3(0, 2.2, 0.8)
        )
        scene.addLight(type: .ambient, color: Vector3(0.22, 0.24, 0.26), intensity: 0.45)

        addRoomShell(to: scene)
        addFurniture(to: scene)
        addLoadedAssetPreview(assetCube, to: scene)

        return scene
    }

    private static func addRoomShell(to scene: HardcoreEngine.Scene) {
        addBox(
            to: scene,
            name: "Oak Floor",
            color: Vector3(0.58, 0.47, 0.33),
            position: Vector3(0, -0.04, 0),
            scale: Vector3(6.2, 0.08, 5.2)
        )
        addBox(
            to: scene,
            name: "Back Wall",
            color: Vector3(0.74, 0.76, 0.72),
            position: Vector3(0, 1.25, -2.6),
            scale: Vector3(6.2, 2.5, 0.08)
        )
        addBox(
            to: scene,
            name: "Left Wall",
            color: Vector3(0.68, 0.72, 0.76),
            position: Vector3(-3.1, 1.25, 0),
            scale: Vector3(0.08, 2.5, 5.2)
        )
        addBox(
            to: scene,
            name: "Right Wall",
            color: Vector3(0.70, 0.70, 0.67),
            position: Vector3(3.1, 1.25, 0),
            scale: Vector3(0.08, 2.5, 5.2)
        )
        addBox(
            to: scene,
            name: "Room Rug",
            color: Vector3(0.28, 0.42, 0.48),
            position: Vector3(0.1, 0.015, 0.7),
            scale: Vector3(3.0, 0.04, 2.1)
        )
    }

    private static func addFurniture(to scene: HardcoreEngine.Scene) {
        addBox(
            to: scene,
            name: "Sofa Seat",
            color: Vector3(0.18, 0.30, 0.36),
            position: Vector3(-1.35, 0.32, -1.35),
            scale: Vector3(1.7, 0.36, 0.72)
        )
        addBox(
            to: scene,
            name: "Sofa Back",
            color: Vector3(0.14, 0.24, 0.30),
            position: Vector3(-1.35, 0.74, -1.72),
            scale: Vector3(1.78, 0.82, 0.18)
        )
        addBox(
            to: scene,
            name: "Sofa Left Arm",
            color: Vector3(0.14, 0.24, 0.30),
            position: Vector3(-2.28, 0.56, -1.35),
            scale: Vector3(0.16, 0.62, 0.78)
        )
        addBox(
            to: scene,
            name: "Sofa Right Arm",
            color: Vector3(0.14, 0.24, 0.30),
            position: Vector3(-0.42, 0.56, -1.35),
            scale: Vector3(0.16, 0.62, 0.78)
        )

        addBox(
            to: scene,
            name: "Coffee Table Top",
            color: Vector3(0.55, 0.39, 0.24),
            position: Vector3(0.35, 0.48, 0.15),
            scale: Vector3(1.25, 0.12, 0.72)
        )
        addBox(
            to: scene,
            name: "Coffee Table Base",
            color: Vector3(0.20, 0.19, 0.18),
            position: Vector3(0.35, 0.24, 0.15),
            scale: Vector3(0.95, 0.34, 0.46)
        )

        addBox(
            to: scene,
            name: "Storage Cabinet",
            color: Vector3(0.42, 0.32, 0.24),
            position: Vector3(1.8, 0.42, -1.85),
            scale: Vector3(1.15, 0.84, 0.32)
        )
        addBox(
            to: scene,
            name: "Wall Art",
            color: Vector3(0.90, 0.63, 0.32),
            position: Vector3(1.8, 1.45, -2.54),
            scale: Vector3(0.9, 0.52, 0.04)
        )
    }

    private static func addLoadedAssetPreview(_ assetCube: MeshAsset?, to scene: HardcoreEngine.Scene) {
        guard let assetCube else { return }

        let node = scene.addMesh(
            name: "Loaded .hmesh Decor Cube",
            meshAsset: assetCube,
            material: .basic(BasicMaterialDescriptor(color: Vector3(0.95, 0.62, 0.18))),
            position: Vector3(0.35, 0.78, 0.15),
            scale: Vector3(0.38, 0.38, 0.38)
        )
        node.addComponent(RotationComponent(speed: Vector3(0.0, 0.65, 0.0)))
    }

    @discardableResult
    private static func addBox(
        to scene: HardcoreEngine.Scene,
        name: String,
        color: Vector3,
        position: Vector3,
        scale: Vector3,
        rotation: Vector3 = .zero
    ) -> Node {
        scene.addMesh(
            name: name,
            mesh: Primitives.cube(),
            material: BasicMaterial(color: color),
            position: position,
            rotation: rotation,
            scale: scale
        )
    }
}
