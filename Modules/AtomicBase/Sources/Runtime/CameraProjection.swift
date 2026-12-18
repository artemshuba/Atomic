// atomic-feature: runtime.camera_field_of_view_axis
import Foundation

/// The view axis a camera's authored field of view spans.
///
/// The renderer rewrites a camera's aspect ratio from the drawable every frame; the axis decides
/// which angle survives that resize. The projection itself always works from the resulting
/// vertical field of view (``CameraProjection/fieldOfViewYRadians``).
public enum CameraFieldOfViewAxis: String, Sendable, CaseIterable {
    /// The angle spans the view's height. The vertical field of view is the angle at every aspect.
    case vertical
    /// The angle spans the view's width. The vertical field of view is
    /// `2·atan(tan(angle / 2) / aspect)`, so a wider view sees less vertically.
    case horizontal
    /// The angle spans the view's shorter side, so at least that angle is visible along both
    /// axes: vertical when `aspect >= 1` (landscape or square), horizontal when portrait.
    case fit
}

/// Perspective projection parameters (field of view and its axis, aspect, near/far clip,
/// optical-center offset) and the ``matrix`` they produce. All inputs are sanitized to stay
/// finite and valid.
///
/// The field of view is authored along ``fieldOfViewAxis`` (``fieldOfViewRadians``) and converted
/// to the vertical field of view the matrix needs whenever it is read, so a horizontal or fit lens
/// keeps its authored angle when ``aspectRatio`` changes. With the default `.vertical` axis the
/// authored angle *is* the vertical field of view.
public struct CameraProjection: Equatable, Sendable {
    /// Default vertical field of view in degrees.
    public static let defaultFieldOfViewYDegrees: Float = 65.0
    /// Largest field of view, in radians, along any axis (just under 180°).
    public static let maximumFieldOfViewRadians: Float = .pi - 0.001
    /// Default near clipping plane distance.
    public static let defaultNearClip: Float = 0.1
    /// Default far clipping plane distance.
    public static let defaultFarClip: Float = 1000.0
    /// Default projection aspect ratio.
    public static let defaultAspectRatio: Float = 1.0

    /// The authored field of view in radians, measured along ``fieldOfViewAxis``.
    ///
    /// Non-finite or non-positive values fall back to the default 65° (along the same axis);
    /// values are clamped to ``maximumFieldOfViewRadians``.
    public var fieldOfViewRadians: Float {
        didSet { sanitize() }
    }

    /// The axis ``fieldOfViewRadians`` spans. Defaults to `.vertical`.
    public var fieldOfViewAxis: CameraFieldOfViewAxis = .vertical

    /// The authored field of view in degrees, measured along ``fieldOfViewAxis``.
    public var fieldOfViewDegrees: Float {
        get { fieldOfViewRadians * 180.0 / .pi }
        set { fieldOfViewRadians = newValue * .pi / 180.0 }
    }

    /// The effective vertical field of view in radians at the current ``aspectRatio``.
    ///
    /// With the `.vertical` axis this is ``fieldOfViewRadians``. For the other axes it is derived
    /// from the authored angle and changes with ``aspectRatio``. Setting it keeps
    /// ``fieldOfViewAxis`` and stores the authored angle that yields this vertical field of view at
    /// the *current* aspect, so a later aspect change moves the vertical value again.
    public var fieldOfViewYRadians: Float {
        get {
            Self.verticalFieldOfView(
                fieldOfViewRadians, axis: fieldOfViewAxis, aspectRatio: aspectRatio
            )
        }
        set {
            guard newValue.isFinite, newValue > 0 else {
                fieldOfViewRadians = newValue  // sanitize() restores the default
                return
            }
            fieldOfViewRadians = Self.authoredFieldOfView(
                fromVertical: min(newValue, Self.maximumFieldOfViewRadians),
                axis: fieldOfViewAxis,
                aspectRatio: aspectRatio
            )
        }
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

    /// The effective vertical field of view in degrees at the current ``aspectRatio``
    /// (see ``fieldOfViewYRadians``).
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
        self.fieldOfViewRadians = fieldOfViewYDegrees * .pi / 180.0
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
        self.fieldOfViewRadians = fieldOfViewYRadians
        self.aspectRatio = aspectRatio
        self.nearClip = nearClip
        self.farClip = farClip
        sanitize()
    }

    /// Creates a projection from a field of view in degrees along `axis`.
    public init(
        fieldOfViewDegrees: Float,
        axis: CameraFieldOfViewAxis,
        aspectRatio: Float = Self.defaultAspectRatio,
        nearClip: Float = Self.defaultNearClip,
        farClip: Float = Self.defaultFarClip
    ) {
        self.init(
            fieldOfViewRadians: fieldOfViewDegrees * .pi / 180.0,
            axis: axis,
            aspectRatio: aspectRatio,
            nearClip: nearClip,
            farClip: farClip
        )
    }

    /// Creates a projection from a field of view in radians along `axis`.
    public init(
        fieldOfViewRadians: Float,
        axis: CameraFieldOfViewAxis,
        aspectRatio: Float = Self.defaultAspectRatio,
        nearClip: Float = Self.defaultNearClip,
        farClip: Float = Self.defaultFarClip
    ) {
        self.fieldOfViewRadians = fieldOfViewRadians
        self.fieldOfViewAxis = axis
        self.aspectRatio = aspectRatio
        self.nearClip = nearClip
        self.farClip = farClip
        sanitize()
    }

    /// The vertical field of view, in radians, that an angle along `axis` gives at `aspectRatio`
    /// (`width / height`). `.vertical` returns `angle` unchanged.
    public static func verticalFieldOfView(
        _ angle: Float, axis: CameraFieldOfViewAxis, aspectRatio: Float
    ) -> Float {
        switch axis {
        case .vertical:
            return angle
        case .horizontal:
            return 2 * atan(tan(angle * 0.5) / aspectRatio)
        case .fit:
            return aspectRatio >= 1 ? angle : 2 * atan(tan(angle * 0.5) / aspectRatio)
        }
    }

    /// The angle along `axis`, in radians, that gives the vertical field of view `verticalAngle`
    /// at `aspectRatio`; the inverse of ``verticalFieldOfView(_:axis:aspectRatio:)``.
    public static func authoredFieldOfView(
        fromVertical verticalAngle: Float, axis: CameraFieldOfViewAxis, aspectRatio: Float
    ) -> Float {
        switch axis {
        case .vertical:
            return verticalAngle
        case .horizontal:
            return 2 * atan(tan(verticalAngle * 0.5) * aspectRatio)
        case .fit:
            return aspectRatio >= 1 ? verticalAngle : 2 * atan(tan(verticalAngle * 0.5) * aspectRatio)
        }
    }

    /// Sets ``aspectRatio`` from viewport pixel dimensions. Ignores non-positive or non-finite sizes.
    public mutating func setAspect(width: Float, height: Float) {
        guard width.isFinite, height.isFinite, width > 0, height > 0 else { return }
        aspectRatio = width / height
    }

    private mutating func sanitize() {
        if !fieldOfViewRadians.isFinite || fieldOfViewRadians <= 0 {
            fieldOfViewRadians = Self.defaultFieldOfViewYDegrees * .pi / 180.0
        }

        // `>` rather than `>=`: the assignment re-enters this method through `didSet`, and a
        // value equal to the maximum must end that recursion (`>=` overflowed the stack).
        if fieldOfViewRadians > Self.maximumFieldOfViewRadians {
            fieldOfViewRadians = Self.maximumFieldOfViewRadians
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
