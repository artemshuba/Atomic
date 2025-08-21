import Foundation

/// Manages all objects in the 3D scene/world
class Scene {
    private var objects: [UUID: SceneObject] = [:]
    
    /// Main camera for the scene
    var camera: Camera
    
    // MARK: - Initialization
    
    init(camera: Camera = Camera(position: Vector3(32, 150, -1328), rotation: Quaternion.identity)) {
        self.camera = camera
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
}
