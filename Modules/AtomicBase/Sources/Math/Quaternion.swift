//
//  Quaternion.swift
//  AtomicBase
//
//  Created by Artem Shuba on 05/07/2026.
//

import Foundation
import simd

/// A single-precision rotation quaternion (the orientation representation used by ``Node``).
///
/// Conventions:
/// - Component order is `(x, y, z, w)`, where `(x, y, z)` is the vector part and `w` is the scalar
///   part. Identity is `(0, 0, 0, 1)`.
/// - A unit quaternion rotates a vector by `q · v · q⁻¹`; multiplication composes rotations so that
///   `(a * b)` applies `b` first, then `a` — the same order as matrix multiplication.
/// - The rotation matrix produced by ``matrix`` is row-major with the engine's column-vector
///   convention, byte-for-byte the same rotation as `Matrix4x4.rotationZ · rotationY · rotationX`
///   for the equivalent Euler angles (see ``init(eulerZYX:)`` / ``eulerZYX``).
/// - Normalization: axis-angle and Euler constructors return unit quaternions. Composition
///   (``*``) and ``slerp(_:_:_:)`` keep unit inputs unit to float precision; call ``normalized()``
///   after long chains of accumulation if drift matters.
public struct Quaternion: Sendable, Equatable {
    /// Vector part, x component.
    public var x: Float
    /// Vector part, y component.
    public var y: Float
    /// Vector part, z component.
    public var z: Float
    /// Scalar part.
    public var w: Float

    /// The identity rotation `(0, 0, 0, 1)`.
    public static let identity: Quaternion = .init(0, 0, 0, 1)

    /// Creates a quaternion from raw components `(x, y, z, w)`. Not normalized.
    public init(_ x: Float, _ y: Float, _ z: Float, _ w: Float) {
        self.x = x
        self.y = y
        self.z = z
        self.w = w
    }

    /// Bridge to `simd_quatf`. Read to feed simd math; `simd_quatf` stores `(ix, iy, iz, r)`, i.e.
    /// the same `(x, y, z, w)` order.
    @inline(__always)
    var simd: simd_quatf {
        get { simd_quatf(ix: x, iy: y, iz: z, r: w) }
        set { x = newValue.imag.x; y = newValue.imag.y; z = newValue.imag.z; w = newValue.real }
    }

    /// Creates a quaternion from a `simd_quatf`.
    @inline(__always)
    init(_ q: simd_quatf) {
        self.init(q.imag.x, q.imag.y, q.imag.z, q.real)
    }

    /// Creates a unit quaternion representing a rotation of `angle` radians about `axis`.
    ///
    /// `axis` is normalized internally; a zero-length axis yields the identity rotation.
    public init(axis: Vector3, angle: Float) {
        let len = axis.length()
        guard len > 0 else {
            self = .identity
            return
        }
        self.init(simd_quatf(angle: angle, axis: axis.simd / len))
    }

    /// Creates a unit quaternion from Euler angles in **radians**, applied Z·Y·X — matching the
    /// engine's ``Matrix4x4`` local-rotation convention (`Rz · Ry · Rx`, so a vector is rotated
    /// about X first, then Y, then Z).
    ///
    /// - Parameter e: `(x, y, z)` rotations about the respective axes, in radians.
    public init(eulerZYX e: Vector3) {
        let qx = simd_quatf(angle: e.x, axis: SIMD3<Float>(1, 0, 0))
        let qy = simd_quatf(angle: e.y, axis: SIMD3<Float>(0, 1, 0))
        let qz = simd_quatf(angle: e.z, axis: SIMD3<Float>(0, 0, 1))
        self.init(qz * qy * qx)
    }

    /// Creates a unit quaternion from the upper-left 3×3 rotation of a row-major ``Matrix4x4``.
    ///
    /// The matrix is assumed to be a pure rotation (orthonormal upper-left 3×3); scale/shear are
    /// not removed. Inverse of ``matrix``.
    public init(rotationMatrix m: Matrix4x4) {
        // Matrix4x4 is row-major; simd_float3x3(rows:) rebuilds the same basis for simd_quatf.
        let rot = simd_float3x3(rows: [
            SIMD3<Float>(m[0, 0], m[0, 1], m[0, 2]),
            SIMD3<Float>(m[1, 0], m[1, 1], m[1, 2]),
            SIMD3<Float>(m[2, 0], m[2, 1], m[2, 2])
        ])
        self.init(simd_quatf(rot))
    }

    /// The Euler angles in **radians** that reproduce this rotation under the Z·Y·X convention
    /// (inverse of ``init(eulerZYX:)``).
    ///
    /// - Important: Euler extraction is not unique. This returns the canonical solution with the Y
    ///   (pitch) angle in `[-π/2, π/2]`. At the gimbal poles (`|pitch| = π/2`, where the X and Z
    ///   axes align) the X/Z split is arbitrary; this convention assigns the combined rotation to Z
    ///   (yaw) and sets X (roll) to zero. Round-tripping `orientation → rotation → orientation`
    ///   therefore preserves the *rotation* but not necessarily the individual angles at a pole.
    public var eulerZYX: Vector3 {
        // Upper-left 3x3 of Rz·Ry·Rx (see Matrix4x4.rotation*), read row-major from `matrix` so the
        // extraction stays consistent with quaternion→matrix conversion. Element identities:
        //   R20 = -sin(y);  R21 = cos(y)·sin(x);  R22 = cos(y)·cos(x)
        //   R10 =  sin(z)·cos(y);  R00 = cos(z)·cos(y)
        let m = matrix
        let r00 = m[0, 0], r01 = m[0, 1]
        let r10 = m[1, 0], r11 = m[1, 1]
        let r20 = m[2, 0], r21 = m[2, 1], r22 = m[2, 2]

        let clampedR20 = max(-1, min(1, r20))
        let pitch = asin(-clampedR20)
        if abs(clampedR20) < 0.9999995 {
            let roll = atan2(r21, r22)
            let yaw = atan2(r10, r00)
            return Vector3(roll, pitch, yaw)
        } else {
            // Gimbal pole: cos(pitch) ≈ 0, so R21/R22/R10/R00 all collapse toward 0. Fold the
            // degenerate X/Z pair into yaw and set roll = 0.
            //   R01 = cos(z)·sin(y)·sin(x) - sin(z)·cos(x); R11 = sin(z)·sin(y)·sin(x) + cos(z)·cos(x)
            let yaw = atan2(-r01, r11)
            return Vector3(0, pitch, yaw)
        }
    }

    /// Composes two rotations. `(a * b)` applies `b` first, then `a` (matrix-multiplication order).
    public static func * (lhs: Quaternion, rhs: Quaternion) -> Quaternion {
        Quaternion(lhs.simd * rhs.simd)
    }

    /// The squared magnitude of the quaternion.
    public var lengthSquared: Float {
        x * x + y * y + z * z + w * w
    }

    /// The magnitude of the quaternion.
    public func length() -> Float {
        sqrt(lengthSquared)
    }

    /// A unit-length copy, or ``identity`` if the quaternion has no length.
    public func normalized() -> Quaternion {
        let len = length()
        return len > 0 ? Quaternion(x / len, y / len, z / len, w / len) : .identity
    }

    /// The row-major rotation ``Matrix4x4`` for this quaternion (upper-left 3×3 rotation, identity
    /// translation). Normalizes internally, so non-unit quaternions still produce a pure rotation.
    public var matrix: Matrix4x4 {
        let r = simd_matrix4x4(normalized().simd) // column-major simd 4x4
        // simd_float4x4 is column-major; Matrix4x4.init(rows:) expects row-major, so read columns
        // as the transpose to preserve the engine's row-major storage.
        return Matrix4x4([
            r[0][0], r[1][0], r[2][0], r[3][0],
            r[0][1], r[1][1], r[2][1], r[3][1],
            r[0][2], r[1][2], r[2][2], r[3][2],
            r[0][3], r[1][3], r[2][3], r[3][3]
        ])
    }

    /// Spherical linear interpolation from `a` to `b` at parameter `t` (typically `0...1`), taking
    /// the shortest arc. Inputs are normalized; the result is a unit quaternion.
    public static func slerp(_ a: Quaternion, _ b: Quaternion, _ t: Float) -> Quaternion {
        Quaternion(simd_slerp(a.normalized().simd, b.normalized().simd, t))
    }
}
