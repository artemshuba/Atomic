import Foundation

/// Manages all objects in the 3D scene/world
public class Scene {
    private var components: [SceneComponent] = []
    
    /// Main camera for the scene
//    var camera: Camera
    
    /// Camera controller for handling camera behavior
//    var cameraController: CameraController
    
    /// Input manager for handling keyboard and mouse input
//    var inputManager: InputManager
    
    /// Scene geometry loaded from maps
    public private(set) var geometry: [SceneGeometry] = []
    
    /// Spatial index for optimizing rendering and physics
//    var spatialIndex: SpatialIndex?
    
    // MARK: - Initialization
    
    public init() {

    }
    
    /// Initialize with a specific camera controller
//    init(camera: Camera, cameraController: CameraController) {
//        self.camera = camera
//        self.cameraController = cameraController
//        self.inputManager = InputManager(cameraController: cameraController)
//    }
//    

    public func addComponent<T: SceneComponent>(_ component: T) {
        components.append(component)
    }
    
    public func removeComponent(withId id: UUID) {
        components.removeAll(where: { $0.id == id })
    }
    
    public func component<T>(ofType type: T.Type) -> T? {
        components.first(where: { $0 is T }) as? T
    }

    public func components<T>(ofType type: T.Type) -> [T] {
        components.compactMap { $0 as? T }
    }
    
    /// Clear all objects from the scene
    public func clear() {
        components.removeAll()
    }
    
    /// Update all scene systems (call every frame)
    public func update(deltaTime: Float) {
        for component in components {
            component.update(deltaTime: deltaTime)
        }
//        inputManager.update(deltaTime: deltaTime)
    }
    
    /// Update physics systems with fixed timestep
    public func updatePhysics(timestep: Float) {
        // TODO: Add physics update when physics system is implemented
        // physics.update(timestep)
        // collision.update(timestep)
    }
    
    /// Set a new camera controller
//    public func setCameraController(_ controller: CameraController) {
//        self.cameraController = controller
//        self.inputManager.setCameraController(controller)
//    }
    
    // MARK: - Map Loading
    
    /// Load geometry from map data
    public func loadGeometry(_ geometry: [SceneGeometry]) {
//        self.geometry = geometry
//        self.spatialIndex = SpatialIndex(geometry: geometry)
    }
    
    /// Get visible geometry from camera using spatial index
//    public func getVisibleGeometry(from camera: Camera) -> [SceneGeometry] {
//        spatialIndex?.getVisibleGeometry(from: camera) ?? geometry
//        []
//    }
}
