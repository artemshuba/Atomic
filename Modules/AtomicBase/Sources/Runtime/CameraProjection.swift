import Foundation

/// Perspective projection parameters (vertical FOV, aspect, near/far clip, optical-center offset)
/// and the ``matrix`` they produce. All inputs are sanitized to stay finite and valid.
public struct CameraProjection: Equatable {
    /// Default vertical field of view in degrees.
    public static let defaultFieldOfViewYDegrees: Float = 65.0
    /// Default near clipping plane distance.
    public static let defaultNearClip: Float = 0.1
    /// Default far clipping plane distance.
    public static let defaultFarClip: Float = 1000.0
    /// Default projection aspect ratio.
    public static let defaultAspectRatio: Float = 1.0

    /// Vertical field of view in radians.
    public var fieldOfViewYRadians: Float {
        didSet { sanitize() }
    }

    /// Projection aspect ratio (`width / height`).
    public var aspectRatio: Float {
        didSet { sanitize() }
    }

    /// Near clipping plane distance.
    public var nearClip: Float {
        didSet { sanitize() }
    }

    /// Far clipping plane distance.
    public var farClip: Float {
        didSet { sanitize() }
    }

    /// Optical-center shift of the projection, in clip/NDC units (each axis spans -1...1
    /// across the drawable). The default `.zero` is a symmetric frustum. A non-zero offset
    /// builds an asymmetric frustum so on-axis content lands off the drawable center —
    /// used to keep content centered within a safe area when panels overlap the viewport.
    /// It only shifts where the frustum points; the full drawable still renders (no clipping).
    public var principalPointOffset: SIMD2<Float> = .zero {
        didSet { sanitize() }
    }

    /// Vertical field of view in degrees.
    public var fieldOfViewYDegrees: Float {
        get { fieldOfViewYRadians * 180.0 / .pi }
        set { fieldOfViewYRadians = newValue * .pi / 180.0 }
    }

    /// Projection matrix derived from the sanitized projection parameters.
    public var matrix: Matrix4x4 {
        var result = Matrix4x4.perspective(
            fovY: fieldOfViewYRadians,
            aspect: aspectRatio,
            near: nearClip,
            far: farClip
        )
        // Asymmetric frustum: a point on the view axis projects to ndc = -offset, so this
        // shifts the optical center without scaling or clipping. (m[2] = row 0, col 2;
        // m[6] = row 1, col 2 — matching Matrix4x4's row-major layout.)
        result[2] = principalPointOffset.x
        result[6] = principalPointOffset.y
        return result
    }

    /// Creates a projection from a vertical field of view in degrees.
    public init(
        fieldOfViewYDegrees: Float = Self.defaultFieldOfViewYDegrees,
        aspectRatio: Float = Self.defaultAspectRatio,
        nearClip: Float = Self.defaultNearClip,
        farClip: Float = Self.defaultFarClip
    ) {
        self.fieldOfViewYRadians = fieldOfViewYDegrees * .pi / 180.0
        self.aspectRatio = aspectRatio
        self.nearClip = nearClip
        self.farClip = farClip
        sanitize()
    }

    /// Creates a projection from a vertical field of view in radians.
    public init(
        fieldOfViewYRadians: Float,
        aspectRatio: Float = Self.defaultAspectRatio,
        nearClip: Float = Self.defaultNearClip,
        farClip: Float = Self.defaultFarClip
    ) {
        self.fieldOfViewYRadians = fieldOfViewYRadians
        self.aspectRatio = aspectRatio
        self.nearClip = nearClip
        self.farClip = farClip
        sanitize()
    }

    /// Sets ``aspectRatio`` from viewport pixel dimensions. Ignores non-positive or non-finite sizes.
    public mutating func setAspect(width: Float, height: Float) {
        guard width.isFinite, height.isFinite, width > 0, height > 0 else { return }
        aspectRatio = width / height
    }

    private mutating func sanitize() {
        if !fieldOfViewYRadians.isFinite || fieldOfViewYRadians <= 0 {
            fieldOfViewYRadians = Self.defaultFieldOfViewYDegrees * .pi / 180.0
        }

        let maxFieldOfView = Float.pi - 0.001
        if fieldOfViewYRadians >= maxFieldOfView {
            fieldOfViewYRadians = maxFieldOfView
        }

        if !aspectRatio.isFinite || aspectRatio <= 0 {
            aspectRatio = Self.defaultAspectRatio
        }

        if !nearClip.isFinite || nearClip <= 0 {
            nearClip = Self.defaultNearClip
        }

        if !farClip.isFinite || farClip <= nearClip {
            farClip = max(nearClip + 0.001, Self.defaultFarClip)
        }

        if !principalPointOffset.x.isFinite || !principalPointOffset.y.isFinite {
            principalPointOffset = .zero
        }
    }
}
