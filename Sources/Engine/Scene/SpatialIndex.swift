import Foundation
import HardcoreCore

/// Simple spatial index for optimizing scene rendering and physics
/// Currently returns all geometry, will be optimized later with Octree/Grid
class SpatialIndex {
    var geometry: [SceneGeometry]
    
    init(geometry: [SceneGeometry]) {
        self.geometry = geometry
    }
    
    /// Get visible geometry from camera (currently returns all)
    func getVisibleGeometry(from camera: Camera) -> [SceneGeometry] {
        // TODO: Implement frustum culling and spatial optimization
        // For now, just return all geometry
        return geometry
    }
    
    /// Get collision data at specific position
    func getCollision(at position: Vector3) -> CollisionData? {
        // Simple collision check - find first object containing the position
        // TODO: Implement proper spatial querying
        return geometry.first { sceneGeometry in
            sceneGeometry.bounds.contains(position)
        }?.collisionData
    }
}
