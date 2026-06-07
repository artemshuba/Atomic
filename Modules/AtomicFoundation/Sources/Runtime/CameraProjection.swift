import Foundation

public struct CameraProjection: Equatable {
    public static let defaultFieldOfViewYDegrees: Float = 65.0
    public static let defaultNearClip: Float = 0.1
    public static let defaultFarClip: Float = 1000.0
    public static let defaultAspectRatio: Float = 1.0

    public var fieldOfViewYRadians: Float {
        didSet { sanitize() }
    }

    public var aspectRatio: Float {
        didSet { sanitize() }
    }

    public var nearClip: Float {
        didSet { sanitize() }
    }

    public var farClip: Float {
        didSet { sanitize() }
    }

    public var fieldOfViewYDegrees: Float {
        get { fieldOfViewYRadians * 180.0 / .pi }
        set { fieldOfViewYRadians = newValue * .pi / 180.0 }
    }

    public var matrix: Matrix4x4 {
        Matrix4x4.perspective(
            fovY: fieldOfViewYRadians,
            aspect: aspectRatio,
            near: nearClip,
            far: farClip
        )
    }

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
    }
}
