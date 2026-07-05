//
//  Vector2.swift
//  AtomicBase
//
//  Created by Artem Shuba on 27/01/2025.
//

import Foundation
import simd

/// A 2-component single-precision vector, used for UV coordinates and 2D quantities.
///
/// - Note: The stored representation is two packed `Float`s (8-byte stride), matching
///   `MTLVertexFormat.float2` so that ``Vertex`` and other GPU-mirrored structs keep a stable
///   layout (guarded by `VertexLayoutGuardTests`). Arithmetic routes through a `SIMD2<Float>`
///   bridge (``simd``) so the storage stays layout-compatible while the math is vectorized.
public struct Vector2 : Sendable, Equatable {
    /// X component.
    public var x: Float
    /// Y component.
    public var y: Float

    /// The zero vector `(0, 0)`.
    public static let zero: Vector2 = .init(0, 0)

    /// Creates a vector from two components.
    public init(_ x: Float, _ y: Float) {
        self.x = x
        self.y = y
    }

    /// Vectorized bridge to `SIMD2<Float>`. Read to feed SIMD math; the stored form remains two
    /// packed `Float`s, so this is a per-access pack/unpack, not a reinterpret.
    @inline(__always)
    var simd: SIMD2<Float> {
        get { SIMD2<Float>(x, y) }
        set { x = newValue.x; y = newValue.y }
    }

    /// Creates a vector from a `SIMD2<Float>`.
    @inline(__always)
    init(_ v: SIMD2<Float>) {
        self.init(v.x, v.y)
    }

    /// Component-wise addition.
    public static func + (lhs: Vector2, rhs: Vector2) -> Vector2 {
        Vector2(lhs.simd + rhs.simd)
    }

    /// Component-wise subtraction.
    public static func - (lhs: Vector2, rhs: Vector2) -> Vector2 {
        Vector2(lhs.simd - rhs.simd)
    }

    /// Component-wise negation.
    public static prefix func - (v: Vector2) -> Vector2 {
        Vector2(-v.simd)
    }

    /// Scalar multiplication.
    public static func * (lhs: Vector2, rhs: Float) -> Vector2 {
        Vector2(lhs.simd * rhs)
    }

    /// Scalar division.
    public static func / (lhs: Vector2, rhs: Float) -> Vector2 {
        Vector2(lhs.simd / rhs)
    }

    /// The Euclidean length (magnitude) of the vector.
    public func length() -> Float {
        simd_length(simd)
    }

    /// A unit-length copy, or the original vector if its length is zero.
    public func normalized() -> Vector2 {
        let len = length()
        return len > 0 ? self / len : self
    }

    /// The dot product of two vectors.
    public static func dot(_ a: Vector2, _ b: Vector2) -> Float {
        simd_dot(a.simd, b.simd)
    }
}
