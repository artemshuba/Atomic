import Foundation

/// Manages all objects in the 3D scene/world
public class Scene {
    private let context = SceneContext()
    
    /// Scene geometry loaded from maps
    public private(set) var geometry: [SceneGeometry] = []
    
    // MARK: - Initialization
    
    public init() {

    }

    public init(with components: any SceneComponent...) {
        addComponents(components)
    }
    
    public func addComponent(_ component: SceneComponent) {
        context.addComponent(component)
    }
    
    public func addComponents(_ components: [any SceneComponent]) {
        for component in components {
            addComponent(component)
        }
    }
    
    public func removeComponent(withId id: UUID) {
        context.removeComponent(withId: id)
    }
    
    public func component<T>(ofType type: T.Type) -> T? {
        context.component(ofType: type)
    }

    public func components<T>(ofType type: T.Type) -> [T] {
        context.components(ofType: type)
    }
    
    /// Clear all objects from the scene
    public func clear() {
        context.clear()
    }
    
    /// Update all scene systems (call every frame)
    public func update(deltaTime: Float) {
        for component in context.components.values {
            component.update(deltaTime: deltaTime, context: context)
        }
    }

    public func setup() {
        for component in context.components.values {
            component.setup(withContext: context)
        }
    }

    public func addGeometry(_ geometry: [SceneGeometry]) {
        self.geometry = geometry
    }
}

