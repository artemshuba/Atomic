import Foundation

/// Represents geometry in the scene with all necessary data for rendering and physics.
public struct SceneGeometry {
    public var mesh: Mesh
    public var material: Material
    public var transform: Transform
    public var bounds: AABB
    public var collisionData: CollisionData?
    
    public init(mesh: Mesh, material: Material, transform: Transform, bounds: AABB, collisionData: CollisionData? = nil) {
        self.mesh = mesh
        self.material = material
        self.transform = transform
        self.bounds = bounds
        self.collisionData = collisionData
    }
}

/// Types of collision for physics system
public enum CollisionType {
    case none       // Passes through (decorations)
    case solid      // Solid body (walls, floor)
}

/// Collision data for physics calculations
public struct CollisionData {
    public var bounds: AABB
    public var type: CollisionType
    
    public init(bounds: AABB, type: CollisionType) {
        self.bounds = bounds
        self.type = type
    }
}
