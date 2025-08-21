import Foundation

/// Manages all objects in the 3D scene/world
class Scene {
    private var objects: [UUID: SceneObject] = [:]
    
    /// Main camera for the scene
    var camera: Camera
    
    /// Input manager for handling keyboard and mouse input
    var inputManager: InputManager
    
    // MARK: - Initialization
    
    init(camera: Camera = Camera(position: Vector3(32, 150, -1328), rotation: Quaternion.identity)) {
        self.camera = camera
        self.inputManager = InputManager(camera: camera)
    }
    
    /// Add an object to the scene
    func addObject(_ object: SceneObject) {
        objects[object.id] = object
    }
    
    /// Add multiple objects to the scene
    func addObjects(_ objects: [SceneObject]) {
        for object in objects {
            self.objects[object.id] = object
        }
    }
    
    /// Remove an object from the scene
    func removeObject(withId id: UUID) {
        objects.removeValue(forKey: id)
    }
    
    /// Get all objects in the scene
    var allObjects: [SceneObject] {
        return Array(objects.values)
    }
    
    /// Get an object by ID
    func getObject(withId id: UUID) -> SceneObject? {
        return objects[id]
    }
    
    /// Clear all objects from the scene
    func clear() {
        objects.removeAll()
    }
    
    /// Update all scene systems (call every frame)
    func update(deltaTime: Float) {
        inputManager.updateMovementInput()
        camera.updateMovement(deltaTime: deltaTime)
    }
    
    /// Update physics systems with fixed timestep
    func updatePhysics(timestep: Float) {
        // TODO: Add physics update when physics system is implemented
        // physics.update(timestep)
        // collision.update(timestep)
    }
    
    /// Update input state (call every frame) - deprecated, use update() instead
    func updateInput() {
        inputManager.updateMovementInput()
    }
}
