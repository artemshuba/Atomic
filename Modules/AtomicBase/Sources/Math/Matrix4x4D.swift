//
//  Matrix4x4D.swift
//  AtomicBase
//
//  Double-precision sibling of `Matrix4x4` for large-coordinate world transforms. Same row-major /
//  column-vector convention; narrow to `Matrix4x4`/`Float` only after rebasing onto a nearby
// rendering origin.
//

import Foundation
import simd

/// Row-major double-precision 4x4 matrix used with column vectors (`Matrix4x4D * point`).
///
/// Mirrors `Matrix4x4`'s conventions at double precision: translation lives in the last column
/// (`m[3]`, `m[7]`, `m[11]`); `simd_double4x4(rows:)` preserves the row-major layout. Convert to
/// `Matrix4x4` with `Matrix4x4(_:)` (narrows to `Float`, lossy far from the origin).
public struct Matrix4x4D: Sendable {
    private var storage: simd_double4x4

    /// Row-major flat view of the 16 elements.
    public var m: [Double] {
        [
            self[0], self[1], self[2], self[3],
            self[4], self[5], self[6], self[7],
            self[8], self[9], self[10], self[11],
            self[12], self[13], self[14], self[15]
        ]
    }

    var simdMatrix: simd_double4x4 { storage }

    /// Creates a matrix from 16 row-major values.
    public init(_ m: [Double]) {
        precondition(m.count == 16)
        self.storage = simd_double4x4(rows: [
            SIMD4<Double>(m[0], m[1], m[2], m[3]),
            SIMD4<Double>(m[4], m[5], m[6], m[7]),
            SIMD4<Double>(m[8], m[9], m[10], m[11]),
            SIMD4<Double>(m[12], m[13], m[14], m[15])
        ])
    }

    private init(storage: simd_double4x4) {
        self.storage = storage
    }

    /// Accesses a row-major element by flat index in `0..<16`.
    public subscript(index: Int) -> Double {
        get {
            precondition((0..<16).contains(index))
            return self[index / 4, index % 4]
        }
        set {
            precondition((0..<16).contains(index))
            self[index / 4, index % 4] = newValue
        }
    }

    /// Accesses a matrix element by row and column.
    public subscript(row: Int, column: Int) -> Double {
        get {
            precondition((0..<4).contains(row) && (0..<4).contains(column))
            return storage[column][row]
        }
        set {
            precondition((0..<4).contains(row) && (0..<4).contains(column))
            storage[column][row] = newValue
        }
    }

    /// The identity matrix.
    public static func identity() -> Matrix4x4D {
        Matrix4x4D(storage: matrix_identity_double4x4)
    }

    /// A translation matrix.
    public static func translation(_ t: Vector3D) -> Matrix4x4D {
        var r = identity()
        r[3] = t.x
        r[7] = t.y
        r[11] = t.z
        return r
    }

    /// Matrix product (same convention as `Matrix4x4`).
    public static func * (lhs: Matrix4x4D, rhs: Matrix4x4D) -> Matrix4x4D {
        Matrix4x4D(storage: lhs.storage * rhs.storage)
    }

    /// Transforms a point (implicit `w = 1`), perspective-dividing the result.
    public func transformPoint(_ p: Vector3D) -> Vector3D {
        let v = storage * SIMD4<Double>(p.x, p.y, p.z, 1)
        let w = v.w == 0 ? 1 : v.w
        return Vector3D(v.x / w, v.y / w, v.z / w)
    }

    /// Matrix inverse.
    public var inverse: Matrix4x4D {
        Matrix4x4D(storage: storage.inverse)
    }
}

public extension Matrix4x4 {
    /// Narrows a double-precision matrix to single precision. Lossy far from the origin — rebase onto a
    /// nearby rendering origin first (see the camera-relative pattern).
    init(_ d: Matrix4x4D) {
        self.init(d.m.map { Float($0) })
    }
}

public extension Matrix4x4D {
    /// Widens a single-precision matrix to double precision (lossless).
    init(_ f: Matrix4x4) {
        self.init(f.m.map { Double($0) })
    }
}

public extension Matrix4x4 {
    /// Builds an origin-relative ("camera-relative" / floating-origin) model matrix: rebases a
    /// double-precision world transform onto `origin` (typically the camera's world position) and
    /// narrows to `Float`. The result's translation is small (near `origin`), so it stays accurate in
    /// `Float` no matter how far `world` is from the absolute origin — the basis for jitter-free
    /// rendering at large scale. Render with the camera placed at the relative origin.
    static func cameraRelative(world: Matrix4x4D, origin: Vector3D) -> Matrix4x4 {
        Matrix4x4(Matrix4x4D.translation(-origin) * world)
    }
}

public extension Vector3 {
    /// The origin-relative position of a double-precision world point, narrowed to `Float`. Use to
    /// place objects/cameras in a camera-relative frame; accurate while `world` is near `origin`.
    static func cameraRelative(world: Vector3D, origin: Vector3D) -> Vector3 {
        Vector3(world - origin)
    }
}
