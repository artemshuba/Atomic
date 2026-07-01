//
//  Vector3D.swift
//  AtomicBase
//
//  Double-precision sibling of `Vector3` for large-coordinate world math (planet-scale
//  scenes). Generic: any host with a large coordinate space
//  (space, GIS, large CAD) can keep world positions in double and narrow to `Vector3`/`Float` only
// near a rendering origin.
//

import Foundation

/// A 3-component double-precision vector for high-precision world positions and offsets.
///
/// Mirrors `Vector3`'s conventions at double precision. Convert to/from `Vector3` explicitly
/// (`Vector3(_:)` narrows to `Float` and is lossy; `Vector3D(_:)` widens losslessly).
public struct Vector3D: Sendable, Equatable {
    /// X component.
    public var x: Double
    /// Y component.
    public var y: Double
    /// Z component.
    public var z: Double

    /// The zero vector `(0, 0, 0)`.
    public static let zero: Vector3D = .init(0, 0, 0)

    /// Creates a vector from three components.
    public init(_ x: Double, _ y: Double, _ z: Double) {
        self.x = x
        self.y = y
        self.z = z
    }

    /// Component-wise addition.
    public static func + (lhs: Vector3D, rhs: Vector3D) -> Vector3D {
        Vector3D(lhs.x + rhs.x, lhs.y + rhs.y, lhs.z + rhs.z)
    }

    /// Component-wise subtraction.
    public static func - (lhs: Vector3D, rhs: Vector3D) -> Vector3D {
        Vector3D(lhs.x - rhs.x, lhs.y - rhs.y, lhs.z - rhs.z)
    }

    /// Negation.
    public static prefix func - (value: Vector3D) -> Vector3D {
        Vector3D(-value.x, -value.y, -value.z)
    }

    /// Scalar multiplication.
    public static func * (lhs: Vector3D, rhs: Double) -> Vector3D {
        Vector3D(lhs.x * rhs, lhs.y * rhs, lhs.z * rhs)
    }

    /// Scalar multiplication.
    public static func * (lhs: Double, rhs: Vector3D) -> Vector3D {
        rhs * lhs
    }

    /// Scalar division.
    public static func / (lhs: Vector3D, rhs: Double) -> Vector3D {
        Vector3D(lhs.x / rhs, lhs.y / rhs, lhs.z / rhs)
    }

    /// Dot product.
    public func dot(_ other: Vector3D) -> Double {
        x * other.x + y * other.y + z * other.z
    }

    /// Cross product.
    public func cross(_ other: Vector3D) -> Vector3D {
        Vector3D(
            y * other.z - z * other.y,
            z * other.x - x * other.z,
            x * other.y - y * other.x)
    }

    /// Squared Euclidean length (avoids the square root).
    public var lengthSquared: Double { x * x + y * y + z * z }

    /// Euclidean length.
    public var length: Double { lengthSquared.squareRoot() }

    /// A unit-length copy, or ``zero`` when the vector has no length.
    public var normalized: Vector3D {
        let len = length
        return len > 0 ? self / len : .zero
    }

    /// Distance to another point.
    public func distance(to other: Vector3D) -> Double { (self - other).length }
}

public extension Vector3 {
    /// Narrows a double-precision vector to single precision. Lossy far from the origin — narrow only
    /// after subtracting a nearby rendering origin (see the camera-relative pattern).
    init(_ v: Vector3D) {
        self.init(Float(v.x), Float(v.y), Float(v.z))
    }
}

public extension Vector3D {
    /// Widens a single-precision vector to double precision (lossless).
    init(_ v: Vector3) {
        self.init(Double(v.x), Double(v.y), Double(v.z))
    }
}
