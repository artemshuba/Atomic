import Foundation

/// Vertex structure used throughout the engine for rendering and geometry.
/// Represents a single vertex with position, color, normal, and texture coordinates.
/// Provides utilities for vertex manipulation and validation.
public struct Vertex: Sendable, Codable {
    // MARK: - Properties
    
    /// 3D position of the vertex in world space
    public var position: Vector3
    
    /// Color of the vertex (RGBA)
    public var color: Vector4
    
    /// Surface normal at this vertex
    public var normal: Vector3
    
    /// Texture coordinates (UV mapping)
    public var uv: Vector2
    
    // MARK: - Initializers
    
    /// Create a vertex with all components
    public init(position: Vector3, color: Vector4 = Vector4.white,
         normal: Vector3 = Vector3.up, uv: Vector2 = Vector2.zero) {
        self.position = position
        self.color = color
        self.normal = normal
        self.uv = uv
    }
    
    /// Create a vertex with position only (defaults for other components)
    public init(position: Vector3) {
        self.init(position: position, color: Vector4.white, normal: Vector3.up, uv: Vector2.zero)
    }
    
    /// Create a vertex with position and color
    public init(position: Vector3, color: Vector4) {
        self.init(position: position, color: color, normal: Vector3.up, uv: Vector2.zero)
    }
    
    /// Create a vertex with position and normal
    public init(position: Vector3, normal: Vector3) {
        self.init(position: position, color: Vector4.white, normal: normal, uv: Vector2.zero)
    }
    
    /// Create a vertex with position, normal, and UV coordinates
    public init(position: Vector3, normal: Vector3, uv: Vector2) {
        self.init(position: position, color: Vector4.white, normal: normal, uv: uv)
    }
    
    // MARK: - Utility Methods
    
    /// Check if this vertex has valid data
    public var isValid: Bool {
        // Check if normal is normalized (approximately)
        let normalLength = normal.length
        let isNormalValid = abs(normalLength - 1.0) < 0.01 || normalLength < Float.ulpOfOne
        
        // Check if UV coordinates are in reasonable range
        let isUVValid = uv.x.isFinite && uv.y.isFinite &&
                       uv.x >= -1000 && uv.x <= 1000 &&
                       uv.y >= -1000 && uv.y <= 1000
        
        // Check if position is finite
        let isPositionValid = position.x.isFinite && position.y.isFinite && position.z.isFinite
        
        // Check if color components are in valid range
        let isColorValid = color.x >= 0 && color.x <= 1 &&
                          color.y >= 0 && color.y <= 1 &&
                          color.z >= 0 && color.z <= 1 &&
                          color.w >= 0 && color.w <= 1
        
        return isNormalValid && isUVValid && isPositionValid && isColorValid
    }
    
    /// Normalize the normal vector
    public mutating func normalizeNormal() {
        normal.normalize()
    }
    
    /// Create a copy of this vertex
    public func copy() -> Vertex {
        Vertex(position: position, color: color, normal: normal, uv: uv)
    }
    
    /// Create a vertex with modified position
    public func withPosition(_ newPosition: Vector3) -> Vertex {
        Vertex(position: newPosition, color: color, normal: normal, uv: uv)
    }
    
    /// Create a vertex with modified color
    public func withColor(_ newColor: Vector4) -> Vertex {
        Vertex(position: position, color: newColor, normal: normal, uv: uv)
    }
    
    /// Create a vertex with modified normal
    public func withNormal(_ newNormal: Vector3) -> Vertex {
        Vertex(position: position, color: color, normal: newNormal, uv: uv)
    }
    
    /// Create a vertex with modified UV coordinates
    public func withUV(_ newUV: Vector2) -> Vertex {
        Vertex(position: position, color: color, normal: normal, uv: newUV)
    }
    
    /// Transform this vertex by a matrix
    public func transformed(by matrix: Matrix4) -> Vertex {
        let transformedPosition = matrix.transformPoint(position)
        let transformedNormal = matrix.transformDirection(normal)
        return Vertex(position: transformedPosition, color: color, normal: transformedNormal, uv: uv)
    }
    
    /// Transform this vertex by a transform
    public func transformed(by transform: Transform) -> Vertex {
        let transformedPosition = transform.transformPoint(position)
        let transformedNormal = transform.transformDirection(normal)
        return Vertex(position: transformedPosition, color: color, normal: transformedNormal, uv: uv)
    }
    
    /// Interpolate between two vertices
    public func interpolated(with other: Vertex, t: Float) -> Vertex {
        let interpolatedPosition = position.lerp(to: other.position, t: t)
        let interpolatedColor = color.lerp(to: other.color, t: t)
        let interpolatedNormal = normalize(normal.lerp(to: other.normal, t: t))
        let interpolatedUV = uv.lerp(to: other.uv, t: t)
        
        return Vertex(
            position: interpolatedPosition,
            color: interpolatedColor,
            normal: interpolatedNormal,
            uv: interpolatedUV
        )
    }
}

// MARK: - Vertex Array Utilities

extension Array where Element == Vertex {
    /// Get all positions from vertex array
    public var positions: [Vector3] {
        map { $0.position }
    }
    
    /// Get all colors from vertex array
    public var colors: [Vector4] {
        map { $0.color }
    }
    
    /// Get all normals from vertex array
    public var normals: [Vector3] {
        map { $0.normal }
    }
    
    /// Get all UV coordinates from vertex array
    public var uvs: [Vector2] {
        map { $0.uv }
    }
    
    /// Transform all vertices by a matrix
    public func transformed(by matrix: Matrix4) -> [Vertex] {
        map { $0.transformed(by: matrix) }
    }
    
    /// Transform all vertices by a transform
    public func transformed(by transform: Transform) -> [Vertex] {
        map { $0.transformed(by: transform) }
    }
    
    /// Normalize all normal vectors
    public mutating func normalizeNormals() {
        for i in indices {
            self[i].normalizeNormal()
        }
    }
    
    /// Check if all vertices are valid
    public var allValid: Bool {
        allSatisfy { $0.isValid }
    }
    
    /// Get the bounding box of all vertices
    public var boundingBox: AABB {
        AABB(points: positions)
    }
    
    /// Get the center point of all vertices
    public var center: Vector3 {
        let total = positions.reduce(Vector3.zero, +)
        return total / Float(count)
    }
}

// MARK: - Equatable

extension Vertex: Equatable {
    public static func == (lhs: Vertex, rhs: Vertex) -> Bool {
        lhs.position == rhs.position &&
        lhs.color == rhs.color &&
        lhs.normal == rhs.normal &&
        lhs.uv == rhs.uv
    }
}

// MARK: - CustomStringConvertible

extension Vertex: CustomStringConvertible {
    public var description: String {
        "Vertex(position: \(position), color: \(color), normal: \(normal), uv: \(uv))"
    }
}

// MARK: - Global Functions

/// Interpolate between two vertices
public func lerp(_ a: Vertex, _ b: Vertex, t: Float) -> Vertex {
    a.interpolated(with: b, t: t)
}

/// Transform a vertex by a matrix
public func transform(_ vertex: Vertex, by matrix: Matrix4) -> Vertex {
    vertex.transformed(by: matrix)
}

/// Transform a vertex by a transform
public func transform(_ vertex: Vertex, by transform: Transform) -> Vertex {
    vertex.transformed(by: transform)
}
