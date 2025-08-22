import Foundation

/// Axis-Aligned Bounding Box for collision detection and spatial queries.
/// Provides efficient collision testing, containment checks, and spatial operations
/// for 3D game development and physics systems.
public struct AABB: Sendable, Codable {
    // MARK: - Properties
    
    /// Minimum corner of the bounding box
    public var min: Vector3
    
    /// Maximum corner of the bounding box
    public var max: Vector3
    
    // MARK: - Computed Properties
    
    /// Get the center point of this AABB
    public var center: Vector3 {
        (min + max) * 0.5
    }
    
    /// Get the size of this AABB
    public var size: Vector3 {
        max - min
    }
    
    /// Get the half-size of this AABB
    public var halfSize: Vector3 {
        size * 0.5
    }
    
    /// Get the volume of this AABB
    public var volume: Float {
        size.x * size.y * size.z
    }
    
    /// Get the surface area of this AABB
    public var surfaceArea: Float {
        let s = size
        return 2.0 * (s.x * s.y + s.y * s.z + s.z * s.x)
    }
    
    /// Check if this AABB is valid (min <= max for all components)
    public var isValid: Bool {
        min.x <= max.x && min.y <= max.y && min.z <= max.z
    }
    
    /// Check if this AABB is empty (zero size)
    public var isEmpty: Bool {
        size.x <= Float.ulpOfOne && size.y <= Float.ulpOfOne && size.z <= Float.ulpOfOne
    }
    
    // MARK: - Initialization
    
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
    
    /// Initialize with center and uniform size
    public init(center: Vector3, size: Float) {
        self.init(center: center, size: Vector3(size))
    }
    
    /// Initialize an empty AABB at origin
    public init() {
        self.min = Vector3.zero
        self.max = Vector3.zero
    }
    
    /// Initialize from a single point
    public init(point: Vector3) {
        self.min = point
        self.max = point
    }
    
    /// Initialize from multiple points
    public init(points: [Vector3]) {
        guard !points.isEmpty else {
            self.init()
            return
        }
        
        var minPoint = points[0]
        var maxPoint = points[0]
        
        for point in points.dropFirst() {
            minPoint.x = Swift.min(minPoint.x, point.x)
            minPoint.y = Swift.min(minPoint.y, point.y)
            minPoint.z = Swift.min(minPoint.z, point.z)
            
            maxPoint.x = Swift.max(maxPoint.x, point.x)
            maxPoint.y = Swift.max(maxPoint.y, point.y)
            maxPoint.z = Swift.max(maxPoint.z, point.z)
        }
        
        self.init(min: minPoint, max: maxPoint)
    }
    
    // MARK: - Collision Detection
    
    /// Check if a point is inside this AABB
    public func contains(_ point: Vector3) -> Bool {
        point.x >= min.x && point.x <= max.x &&
        point.y >= min.y && point.y <= max.y &&
        point.z >= min.z && point.z <= max.z
    }
    
    /// Check if a point is inside this AABB (exclusive of boundaries)
    public func containsExclusive(_ point: Vector3) -> Bool {
        point.x > min.x && point.x < max.x &&
        point.y > min.y && point.y < max.y &&
        point.z > min.z && point.z < max.z
    }
    
    /// Check if this AABB intersects with another
    public func intersects(_ other: AABB) -> Bool {
        !(max.x < other.min.x || min.x > other.max.x ||
          max.y < other.min.y || min.y > other.max.y ||
          max.z < other.min.z || min.z > other.max.z)
    }
    
    /// Check if this AABB is completely contained within another
    public func isContained(within other: AABB) -> Bool {
        other.min.x <= min.x && max.x <= other.max.x &&
        other.min.y <= min.y && max.y <= other.max.y &&
        other.min.z <= min.z && max.z <= other.max.z
    }
    
    /// Check if this AABB completely contains another
    public func contains(_ other: AABB) -> Bool {
        other.isContained(within: self)
    }
    
    /// Get the intersection AABB with another AABB
    public func intersection(with other: AABB) -> AABB? {
        guard intersects(other) else { return nil }
        
        let intersectionMin = Vector3(
            Swift.max(min.x, other.min.x),
            Swift.max(min.y, other.min.y),
            Swift.max(min.z, other.min.z)
        )
        
        let intersectionMax = Vector3(
            Swift.min(max.x, other.max.x),
            Swift.min(max.y, other.max.y),
            Swift.min(max.z, other.max.z)
        )
        
        return AABB(min: intersectionMin, max: intersectionMax)
    }
    
    // MARK: - Expansion Methods
    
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
    
    /// Expand this AABB by a margin in all directions
    public mutating func expand(by margin: Float) {
        let marginVector = Vector3(margin)
        min -= marginVector
        max += marginVector
    }
    
    /// Expand this AABB by a margin vector
    public mutating func expand(by margin: Vector3) {
        min -= margin
        max += margin
    }
    
    // MARK: - Utility Methods
    
    /// Get the closest point on this AABB to a given point
    public func closestPoint(to point: Vector3) -> Vector3 {
        Vector3(
            Swift.max(min.x, Swift.min(max.x, point.x)),
            Swift.max(min.y, Swift.min(max.y, point.y)),
            Swift.max(min.z, Swift.min(max.z, point.z))
        )
    }
    
    /// Get the distance to a point
    public func distance(to point: Vector3) -> Float {
        let closest = closestPoint(to: point)
        return closest.distance(to: point)
    }
    
    /// Get the squared distance to a point (faster)
    public func distanceSquared(to point: Vector3) -> Float {
        let closest = closestPoint(to: point)
        return closest.distanceSquared(to: point)
    }
    
    /// Get the distance to another AABB
    public func distance(to other: AABB) -> Float {
        let otherClosestPoint = other.closestPoint(to: center)
        let myClosestPoint = closestPoint(to: otherClosestPoint)
        return myClosestPoint.distance(to: otherClosestPoint)
    }
    
    /// Transform this AABB by a matrix (approximate - may expand)
    public func transformed(by matrix: Matrix4) -> AABB {
        // Transform the 8 corners and create a new AABB
        let corners = [
            Vector3(min.x, min.y, min.z),
            Vector3(max.x, min.y, min.z),
            Vector3(min.x, max.y, min.z),
            Vector3(max.x, max.y, min.z),
            Vector3(min.x, min.y, max.z),
            Vector3(max.x, min.y, max.z),
            Vector3(min.x, max.y, max.z),
            Vector3(max.x, max.y, max.z)
        ]
        
        let transformedCorners = corners.map { matrix.transformPoint($0) }
        return AABB(points: transformedCorners)
    }
    
    /// Get the corners of this AABB as an array
    public var corners: [Vector3] {
        [
            Vector3(min.x, min.y, min.z),
            Vector3(max.x, min.y, min.z),
            Vector3(min.x, max.y, min.z),
            Vector3(max.x, max.y, min.z),
            Vector3(min.x, min.y, max.z),
            Vector3(max.x, min.y, max.z),
            Vector3(min.x, max.y, max.z),
            Vector3(max.x, max.y, max.z)
        ]
    }
    
    /// Create a copy of this AABB
    public func copy() -> AABB {
        AABB(min: min, max: max)
    }
}

// MARK: - Operators

extension AABB {
    /// Combine two AABBs (union)
    public static func + (lhs: AABB, rhs: AABB) -> AABB {
        var result = lhs.copy()
        result.expand(toInclude: rhs)
        return result
    }
    
    /// Expand AABB by a point
    public static func + (lhs: AABB, rhs: Vector3) -> AABB {
        var result = lhs.copy()
        result.expand(toInclude: rhs)
        return result
    }
    
    /// Expand AABB by a point (commutative)
    public static func + (lhs: Vector3, rhs: AABB) -> AABB {
        rhs + lhs
    }
}

// MARK: - Equatable

extension AABB: Equatable {
    public static func == (lhs: AABB, rhs: AABB) -> Bool {
        lhs.min == rhs.min && lhs.max == rhs.max
    }
}

// MARK: - CustomStringConvertible

extension AABB: CustomStringConvertible {
    public var description: String {
        "AABB(min: \(min), max: \(max))"
    }
}
