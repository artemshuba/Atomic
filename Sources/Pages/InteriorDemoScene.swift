import HardcoreEngine

@MainActor
enum InteriorDemoScene {
    static func makeLoadingScene() -> HardcoreEngine.Scene {
        let scene = HardcoreEngine.Scene()
        scene.addCamera(position: Vector3(4.1, 2.4, 5.1), lookAt: Vector3(0, 0.8, 0), fov: 55)
        scene.addLight(type: .ambient, color: Vector3(0.2, 0.24, 0.28), intensity: 0.5)
        return scene
    }

    static func addViewerControls(to scene: HardcoreEngine.Scene) {
        addDebugGrid(to: scene)

        guard let camera = scene.activeCamera else { return }
        let cameraPosition = camera.position
        let cameraTarget = Vector3(0, 0.8, 0)
        let cameraController = OrbitCameraControllerComponent(
            cameraPosition: cameraPosition,
            target: cameraTarget,
            minDistance: 1.5,
            maxDistance: 12
        )
        camera.addComponent(cameraController)
        camera.addComponent(ObjectFocusSelectionComponent(sceneRoot: scene.root, cameraController: cameraController))
    }

    private static func addDebugGrid(to scene: HardcoreEngine.Scene) {
        scene.addMesh(
            name: "Viewer Debug Grid",
            mesh: Primitives.grid(
                size: 8,
                divisions: 16,
                lineWidth: 0.015,
                color: Vector3(0.24, 0.28, 0.30),
                majorLineEvery: 4,
                majorColor: Vector3(0.34, 0.38, 0.40)
            ),
            material: BasicMaterial(
                color: Vector3(1, 1, 1),
                isEmissive: true,
                lightingEnabled: false,
                usesVertexColor: true,
                cullMode: .none
            ),
            position: Vector3(0, 0.018, 0),
            isSelectable: false
        )
    }
}
