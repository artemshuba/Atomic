//
//  Vector2.swift
//  AtomicBase
//
//  Created by Artem Shuba on 27/01/2025.
//

import Foundation

/// A 2-component single-precision vector, used for UV coordinates and 2D quantities.
public struct Vector2 : Sendable, Equatable {
    public var x: Float
    public var y: Float

    /// The zero vector `(0, 0)`.
    public static let zero: Vector2 = .init(0, 0)

    public init(_ x: Float, _ y: Float) {
        self.x = x
        self.y = y
    }

    public static func + (lhs: Vector2, rhs: Vector2) -> Vector2 {
        Vector2(lhs.x + rhs.x, lhs.y + rhs.y)
    }

    public static func - (lhs: Vector2, rhs: Vector2) -> Vector2 {
        Vector2(lhs.x - rhs.x, lhs.y - rhs.y)
    }

    public static prefix func - (v: Vector2) -> Vector2 {
        Vector2(-v.x, -v.y)
    }

    public static func * (lhs: Vector2, rhs: Float) -> Vector2 {
        Vector2(lhs.x * rhs, lhs.y * rhs)
    }

    public static func / (lhs: Vector2, rhs: Float) -> Vector2 {
        Vector2(lhs.x / rhs, lhs.y / rhs)
    }

    /// The Euclidean length (magnitude) of the vector.
    public func length() -> Float {
        sqrt(x*x + y*y)
    }

    /// A unit-length copy, or the original vector if its length is zero.
    public func normalized() -> Vector2 {
        let len = length()
        return len > 0 ? self / len : self
    }

    /// The dot product of two vectors.
    public static func dot(_ a: Vector2, _ b: Vector2) -> Float {
        a.x*b.x + a.y*b.y
    }
}
