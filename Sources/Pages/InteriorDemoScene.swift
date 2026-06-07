import Foundation
import AtomicFoundation

@MainActor
struct InteriorViewerControls {
    let scene: AtomicFoundation.Scene
    let selection: ObjectFocusSelectionComponent
}

@MainActor
enum InteriorDemoScene {
    static func makeLoadingScene() -> AtomicFoundation.Scene {
        let scene = AtomicFoundation.Scene()
        scene.addCamera(position: Vector3(4.1, 2.4, 5.1), lookAt: Vector3(0, 0.8, 0), fov: 55)
        scene.addLight(type: .ambient, color: Vector3(0.2, 0.24, 0.28), intensity: 0.5)
        return scene
    }

    @discardableResult
    static func addViewerControls(to scene: AtomicFoundation.Scene) -> InteriorViewerControls? {
        addDebugGrid(to: scene)
        addDynamicShadowValidationCaster(to: scene)

        guard let camera = scene.activeCamera else { return nil }
        let cameraPosition = camera.position
        let cameraTarget = Vector3(0, 0.8, 0)
        let cameraController = OrbitCameraControllerComponent(
            cameraPosition: cameraPosition,
            target: cameraTarget,
            minDistance: 1.5,
            maxDistance: 12
        )
        let selection = ObjectFocusSelectionComponent(sceneRoot: scene.root, cameraController: cameraController)

        camera.addComponent(cameraController)
        camera.addComponent(selection)

        return InteriorViewerControls(scene: scene, selection: selection)
    }

    private static func addDebugGrid(to scene: AtomicFoundation.Scene) {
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

    private static func addDynamicShadowValidationCaster(to scene: AtomicFoundation.Scene) {
        let caster = scene.addMesh(
            name: "Dynamic Shadow Caster",
            mesh: Primitives.cube(),
            material: BasicMaterial(
                color: Vector3(1.0, 0.74, 0.22),
                specularStrength: 0.25,
                roughness: 0.45
            ),
            position: Vector3(0.15, 1.05, 0.2),
            scale: Vector3(0.22, 0.22, 0.22),
            isSelectable: true
        )
        caster.addComponent(LoopingMotionComponent(
            basePosition: caster.position,
            amplitude: Vector3(0.45, 0.0, 0.0),
            speed: 0.85
        ))
    }
}

@MainActor
private final class LoopingMotionComponent: Component {
    weak var node: Node?

    private let basePosition: Vector3
    private let amplitude: Vector3
    private let speed: Float
    private var elapsedTime: Float = 0

    init(basePosition: Vector3, amplitude: Vector3, speed: Float) {
        self.basePosition = basePosition
        self.amplitude = amplitude
        self.speed = speed
    }

    func update(deltaTime: Float) {
        elapsedTime += deltaTime
        let phase = sin(elapsedTime * speed * 2 * .pi)
        node?.position = basePosition + amplitude * phase
    }
}
