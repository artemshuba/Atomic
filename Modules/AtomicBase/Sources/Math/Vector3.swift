//
//  Vector3.swift
//  AtomicBase
//
//  Created by Artem Shuba on 31/08/2025.
//

import Foundation
import simd

/// A 3-component single-precision vector used for positions, directions, and linear colors.
///
/// - Note: The stored representation is three packed `Float`s (12-byte stride), matching
///   `MTLVertexFormat.float3` so that ``Vertex`` and other GPU-mirrored structs keep a stable
///   layout (guarded by `VertexLayoutGuardTests`). Arithmetic routes through a `SIMD3<Float>`
///   bridge (``simd``) so the CPU hot paths (culling, bounds, BVH) use vectorized math while the
///   storage stays layout-compatible; `SIMD3<Float>` itself has a 16-byte stride and cannot be the
///   stored form here.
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

    /// Vectorized bridge to `SIMD3<Float>`. Read to feed SIMD math; the stored form remains three
    /// packed `Float`s, so this is a per-access pack/unpack, not a reinterpret.
    @inline(__always)
    var simd: SIMD3<Float> {
        get { SIMD3<Float>(x, y, z) }
        set { x = newValue.x; y = newValue.y; z = newValue.z }
    }

    /// Creates a vector from a `SIMD3<Float>`.
    @inline(__always)
    init(_ v: SIMD3<Float>) {
        self.init(v.x, v.y, v.z)
    }

    /// Component-wise addition.
    public static func + (lhs: Vector3, rhs: Vector3) -> Vector3 {
        Vector3(lhs.simd + rhs.simd)
    }

    /// Component-wise subtraction.
    public static func - (lhs: Vector3, rhs: Vector3) -> Vector3 {
        Vector3(lhs.simd - rhs.simd)
    }

    /// Component-wise negation.
    public static prefix func - (v: Vector3) -> Vector3 {
        Vector3(-v.simd)
    }

    /// Scalar multiplication.
    public static func * (lhs: Vector3, rhs: Float) -> Vector3 {
        Vector3(lhs.simd * rhs)
    }

    /// Scalar division.
    public static func / (lhs: Vector3, rhs: Float) -> Vector3 {
        Vector3(lhs.simd / rhs)
    }

    /// The Euclidean length (magnitude) of the vector.
    public func length() -> Float {
        simd_length(simd)
    }

    /// A unit-length copy, or the original vector if its length is zero.
    public func normalized() -> Vector3 {
        let len = length()
        return len > 0 ? self / len : self
    }

    /// The dot product of two vectors.
    public static func dot(_ a: Vector3, _ b: Vector3) -> Float {
        simd_dot(a.simd, b.simd)
    }

    /// The cross product `a × b` (right-handed).
    public static func cross(_ a: Vector3, _ b: Vector3) -> Vector3 {
        Vector3(simd_cross(a.simd, b.simd))
    }
}
