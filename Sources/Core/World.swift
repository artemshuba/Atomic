import Foundation

/// Manages all objects in the 3D scene/world
class World {
    private var objects: [UUID: SceneObject] = [:]
    
    /// Add an object to the scene
    func addObject(_ object: SceneObject) {
        objects[object.id] = object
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
