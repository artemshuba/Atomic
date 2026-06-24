//
//  Vector3.swift
//  AtomicBase
//
//  Created by Artem Shuba on 31/08/2025.
//

import Foundation

/// A 3-component single-precision vector used for positions, directions, and linear colors.
public struct Vector3 : Sendable, Equatable {
    /// X component.
    public var x: Float
    /// Y component.
    public var y: Float
    /// Z component.
    public var z: Float

    /// The zero vector `(0, 0, 0)`.
    public static let zero: Vector3 = .init(0, 0, 0)

    /// Creates a vector from three components.
    public init(_ x: Float, _ y: Float, _ z: Float) {
        self.x = x
        self.y = y
        self.z = z
    }

    /// Component-wise addition.
    public static func + (lhs: Vector3, rhs: Vector3) -> Vector3 {
        Vector3(lhs.x + rhs.x, lhs.y + rhs.y, lhs.z + rhs.z)
    }

    /// Component-wise subtraction.
    public static func - (lhs: Vector3, rhs: Vector3) -> Vector3 {
        Vector3(lhs.x - rhs.x, lhs.y - rhs.y, lhs.z - rhs.z)
    }

    /// Component-wise negation.
    public static prefix func - (v: Vector3) -> Vector3 {
        Vector3(-v.x, -v.y, -v.z)
    }

    /// Scalar multiplication.
    public static func * (lhs: Vector3, rhs: Float) -> Vector3 {
        Vector3(lhs.x * rhs, lhs.y * rhs, lhs.z * rhs)
    }

    /// Scalar division.
    public static func / (lhs: Vector3, rhs: Float) -> Vector3 {
        Vector3(lhs.x / rhs, lhs.y / rhs, lhs.z / rhs)
    }

    /// The Euclidean length (magnitude) of the vector.
    public func length() -> Float {
        sqrt(x*x + y*y + z*z)
    }

    /// A unit-length copy, or the original vector if its length is zero.
    public func normalized() -> Vector3 {
        let len = length()
        return len > 0 ? self / len : self
    }

    /// The dot product of two vectors.
    public static func dot(_ a: Vector3, _ b: Vector3) -> Float {
        a.x*b.x + a.y*b.y + a.z*b.z
    }

    /// The cross product `a × b` (right-handed).
    public static func cross(_ a: Vector3, _ b: Vector3) -> Vector3 {
        Vector3(
            a.y*b.z - a.z*b.y,
            a.z*b.x - a.x*b.z,
            a.x*b.y - a.y*b.x
        )
    }
}
