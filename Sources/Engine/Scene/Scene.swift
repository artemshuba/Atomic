import Foundation
import HardcoreCore

/// Manages all objects in the 3D scene/world
class Scene {
    private var objects: [UUID: SceneObject] = [:]
    
    /// Main camera for the scene
    var camera: Camera
    
    /// Camera controller for handling camera behavior
    var cameraController: CameraController
    
    /// Input manager for handling keyboard and mouse input
    var inputManager: InputManager
    
    /// Scene geometry loaded from maps
    var geometry: [SceneGeometry] = []
    
    /// Spatial index for optimizing rendering and physics
    var spatialIndex: SpatialIndex?
    
    // MARK: - Initialization
    
    init(camera: Camera = Camera(position: Vector3(32, 150, -1328), rotation: Quaternion.identity)) {
        self.camera = camera
        
        // Create a first-person camera controller by default
        self.cameraController = FirstPersonCameraController(camera: camera)
        
        // Initialize input manager with the camera controller
        self.inputManager = InputManager(cameraController: cameraController)
    }
    
    /// Initialize with a specific camera controller
    init(camera: Camera, cameraController: CameraController) {
        self.camera = camera
        self.cameraController = cameraController
        self.inputManager = InputManager(cameraController: cameraController)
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
        inputManager.update(deltaTime: deltaTime)
    }
    
    /// Update physics systems with fixed timestep
    func updatePhysics(timestep: Float) {
        // TODO: Add physics update when physics system is implemented
        // physics.update(timestep)
        // collision.update(timestep)
    }
    
    /// Set a new camera controller
    func setCameraController(_ controller: CameraController) {
        self.cameraController = controller
        self.inputManager.setCameraController(controller)
    }
    
    // MARK: - Map Loading
    
    /// Load geometry from map data
    func loadGeometry(_ geometry: [SceneGeometry]) {
        self.geometry = geometry
        self.spatialIndex = SpatialIndex(geometry: geometry)
    }
    
    /// Get visible geometry from camera using spatial index
    func getVisibleGeometry(from camera: Camera) -> [SceneGeometry] {
        return spatialIndex?.getVisibleGeometry(from: camera) ?? geometry
    }
}
