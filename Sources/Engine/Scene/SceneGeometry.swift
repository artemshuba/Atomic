import Foundation
import HardcoreCore

/// Represents geometry in the scene with all necessary data for rendering and physics
struct SceneGeometry {
    var mesh: Mesh
    var material: Material
    var transform: Transform
    var bounds: AABB
    var collisionData: CollisionData?
}

/// Types of collision for physics system
enum CollisionType {
    case none       // Passes through (decorations)
    case solid      // Solid body (walls, floor)
}

/// Collision data for physics calculations
struct CollisionData {
    var bounds: AABB
    var type: CollisionType
}
