import simd

/// A joint's transform relative to its parent: scale, then rotation, then translation.
///
/// The module uses `simd` conventions: column-major `simd_float4x4` and column vectors, so a point
/// maps as `matrix * SIMD4(point, 1)`.
public struct JointTransform: Sendable, Equatable {
    public var translation: SIMD3<Float>
    public var rotation: simd_quatf
    public var scale: SIMD3<Float>

    public init(translation: SIMD3<Float> = .zero, rotation: simd_quatf = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1),
                scale: SIMD3<Float> = SIMD3(repeating: 1)) {
        self.translation = translation
        self.rotation = rotation
        self.scale = scale
    }

    /// No translation, no rotation, unit scale.
    public static let identity = JointTransform()

    /// The transform as a matrix: `T * R * S`.
    public var matrix: simd_float4x4 {
        let r = simd_float3x3(simd_normalize(rotation))
        return simd_float4x4(columns: (
            SIMD4(r.columns.0 * scale.x, 0),
            SIMD4(r.columns.1 * scale.y, 0),
            SIMD4(r.columns.2 * scale.z, 0),
            SIMD4(translation, 1)))
    }

    /// The transform `t` of the way from this one to `other`: translation and scale interpolate
    /// linearly, rotation along the shorter arc.
    public func interpolated(to other: JointTransform, _ t: Float) -> JointTransform {
        JointTransform(translation: simd_mix(translation, other.translation, SIMD3(repeating: t)),
                       rotation: Self.slerpShortest(rotation, other.rotation, t),
                       scale: simd_mix(scale, other.scale, SIMD3(repeating: t)))
    }

    /// Spherical interpolation along the shorter of the two arcs between `a` and `b`.
    static func slerpShortest(_ a: simd_quatf, _ b: simd_quatf, _ t: Float) -> simd_quatf {
        let target = simd_dot(a, b) < 0 ? -b : b
        return simd_slerp(a, target, t)
    }
}

