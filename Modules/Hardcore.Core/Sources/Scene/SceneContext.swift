import Foundation

public class SceneContext {
    internal var components: [UUID: SceneComponent] = [:]
    
    internal func addComponent<T: SceneComponent>(_ component: T) {
        let id = UUID()
        components[id] = component
    }

    internal func removeComponent(withId id: UUID) {
        components.removeValue(forKey: id)
    }

    public func component<T>(ofType type: T.Type) -> T? {
        components.values.first(where: { $0 is T }) as? T
    }

    public func components<T>(ofType type: T.Type) -> [T] {
        components.values.compactMap { $0 as? T }
    }

    internal func clear() {
        components.removeAll()
    }
}
