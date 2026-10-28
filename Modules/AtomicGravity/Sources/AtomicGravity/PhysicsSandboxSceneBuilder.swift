import Foundation
import AtomicBase

/// Builds a small rigid-body sandbox scene for development and tests.
public enum PhysicsSandboxSceneBuilder {
    /// Creates a scene with a floor, lights, camera, and a few dynamic bodies.
    @MainActor
    public static func makeScene() -> Scene {
        let scene = Scene()
        scene.addSystem(PhysicsSystem())

        scene.addCamera(
            name: "Physics Camera",
            position: Vector3(5, 4, 7),
            lookAt: Vector3(0, 1, 0),
            fov: 55
        )

        scene.addLight(
            name: "Physics Key Light",
            type: .directional,
            color: Vector3(1, 0.96, 0.9),
            intensity: 3.0,
            castsShadows: true,
            rotation: Vector3(-0.8, -0.5, 0)
        )

        scene.addLight(
            name: "Physics Fill Light",
            type: .ambient,
            color: Vector3(0.55, 0.6, 0.72),
            intensity: 0.35
        )

        let floor = scene.addMesh(
            name: "Physics Floor",
            mesh: Primitives.plane(width: 12, depth: 12),
            material: BasicMaterial(color: Vector3(0.42, 0.45, 0.48), roughness: 0.85),
            castsShadows: false
        )
        floor.addComponent(RigidBodyComponent(bodyType: .static))
        floor.addComponent(ColliderComponent(
            shape: .plane(),
            material: PhysicsMaterial(friction: 0.8, restitution: 0.05)
        ))

        let cubeMesh = Primitives.cube(size: 0.8)
        let cubeMaterial = BasicMaterial(color: Vector3(0.9, 0.32, 0.22), roughness: 0.55)
        for index in 0..<5 {
            let x = Float(index % 2) * 0.9 - 0.45
            let y = 0.7 + Float(index) * 0.9
            let z = Float(index / 2) * 0.35
            let cube = scene.addMesh(
                name: "Physics Cube \(index + 1)",
                mesh: cubeMesh,
                material: cubeMaterial,
                position: Vector3(x, y, z)
            )
            cube.addComponent(RigidBodyComponent(mass: 1.2, linearDamping: 0.03))
            cube.addComponent(ColliderComponent(
                shape: .box(size: Vector3(0.8, 0.8, 0.8)),
                material: PhysicsMaterial(friction: 0.7, restitution: 0.12)
            ))
        }

        let sphereMesh = Primitives.sphere(radius: 0.35, latitudeSegments: 18, longitudeSegments: 32)
        let sphereMaterial = BasicMaterial(color: Vector3(0.2, 0.48, 0.95), roughness: 0.38)
        for index in 0..<3 {
            let sphere = scene.addMesh(
                name: "Physics Ball \(index + 1)",
                mesh: sphereMesh,
                material: sphereMaterial,
                position: Vector3(Float(index) * 0.9 - 0.9, 4.8 + Float(index) * 0.4, -1.2)
            )
            let body = RigidBodyComponent(mass: 0.8, linearDamping: 0.01)
            body.applyImpulse(Vector3(0.8 - Float(index) * 0.35, 0, 0.25))
            sphere.addComponent(body)
            sphere.addComponent(ColliderComponent(
                shape: .sphere(radius: 0.35),
                material: PhysicsMaterial(friction: 0.45, restitution: 0.45)
            ))
        }

        return scene
    }
}
