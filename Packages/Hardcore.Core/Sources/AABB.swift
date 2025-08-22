import Foundation

/// Axis-Aligned Bounding Box for collision detection and spatial queries.
public struct AABB {
    public private(set) var min: Vector3
    public private(set) var max: Vector3
    
    /// Get the center point of this AABB
    public var center: Vector3 {
        (min + max) * 0.5
    }
    
    /// Get the size of this AABB
    public var size: Vector3 {
        max - min
    }
    
    /// Initialize with min and max points
    public init(min: Vector3, max: Vector3) {
        self.min = min
        self.max = max
    }
    
    /// Initialize with center and size
    public init(center: Vector3, size: Vector3) {
        let halfSize = size * 0.5
        
        self.min = center - halfSize
        self.max = center + halfSize
    }
    
    /// Check if a point is inside this AABB
    public func contains(_ point: Vector3) -> Bool {
        point.x >= min.x && point.x <= max.x &&
        point.y >= min.y && point.y <= max.y &&
        point.z >= min.z && point.z <= max.z
    }
    
    /// Check if this AABB intersects with another
    public func intersects(_ other: AABB) -> Bool {
        !(max.x < other.min.x || min.x > other.max.x ||
          max.y < other.min.y || min.y > other.max.y ||
          max.z < other.min.z || min.z > other.max.z)
    }
    
    /// Expand this AABB to include a point
    public mutating func expand(toInclude point: Vector3) {
        min.x = Swift.min(min.x, point.x)
        min.y = Swift.min(min.y, point.y)
        min.z = Swift.min(min.z, point.z)
        max.x = Swift.max(max.x, point.x)
        max.y = Swift.max(max.y, point.y)
        max.z = Swift.max(max.z, point.z)
    }
    
    /// Expand this AABB to include another AABB
    public mutating func expand(toInclude other: AABB) {
        expand(toInclude: other.min)
        expand(toInclude: other.max)
    }
}
