import AtomicBase
import Foundation

/// A first-person (free-look) camera model: a heading (``yaw``) and an elevation (``pitch``) with a
/// pitch clamp and a look sensitivity. The first-person counterpart of `OrbitCameraRig`: a pure value
/// type that does no per-frame work and owns no position — apply ``orientation`` to a node.
///
/// Conventions match the engine (right-handed, +Y up, a camera looks along its local -Z):
/// - ``yaw`` turns about world +Y. `0` looks along -Z, and positive yaw turns left
///   (counter-clockwise seen from above). It is kept wrapped to `-π...π`, so long turns never lose
///   precision.
/// - ``pitch`` turns about the rig's ``right`` axis; positive looks up. It is clamped to
///   ``minPitch``...``maxPitch``, which are kept within `-π/2...π/2` so the view never flips over.
/// - Mouse deltas follow `Input`: x grows to the right and y grows downward, in points. Moving the
///   mouse right turns right; moving it down looks down unless ``isPitchInverted``.
///
/// The orientation is yaw applied after pitch with no roll, the same rotation `Node.lookAt(target:)`
/// produces for the equivalent view direction.
public struct FirstPersonCameraRig: Sendable, Equatable {
    /// Heading in radians about world +Y, wrapped to `-π...π`.
    public var yaw: Float
    /// Elevation in radians; positive looks up. Clamped to ``minPitch``...``maxPitch``.
    public var pitch: Float
    /// Lowest allowed pitch in radians, at least `-π/2`.
    public var minPitch: Float
    /// Highest allowed pitch in radians, at most `π/2`.
    public var maxPitch: Float
    /// Radians of turn per point of mouse movement, used by ``look(mouseDelta:)``.
    public var lookSensitivity: Float
    /// When `true`, moving the mouse down looks up.
    public var isPitchInverted: Bool

    /// Creates a rig from explicit angles in radians. Out-of-range values are sanitized (see
    /// ``sanitize()``).
    public init(
        yaw: Float = 0,
        pitch: Float = 0,
        minPitch: Float = -.pi * 0.49,
        maxPitch: Float = .pi * 0.49,
        lookSensitivity: Float = 0.0025,
        isPitchInverted: Bool = false
    ) {
        self.yaw = yaw
        self.pitch = pitch
        self.minPitch = minPitch
        self.maxPitch = maxPitch
        self.lookSensitivity = lookSensitivity
        self.isPitchInverted = isPitchInverted
        sanitize()
    }

    /// Creates a rig looking along `direction` (any length). A zero or non-finite direction looks
    /// along -Z, and a vertical one keeps heading `0`. A direction steeper than the pitch limits
    /// lands on the nearest allowed pitch.
    public init(
        lookingAlong direction: Vector3,
        minPitch: Float = -.pi * 0.49,
        maxPitch: Float = .pi * 0.49,
        lookSensitivity: Float = 0.0025,
        isPitchInverted: Bool = false
    ) {
        let length = direction.length()
        var yaw: Float = 0
        var pitch: Float = 0
        if length > 0, length.isFinite {
            let unit = direction / length
            // Straight up or down has no heading; atan2(-0, -0) would report -π.
            if unit.x * unit.x + unit.z * unit.z > 1e-12 {
                yaw = atan2(-unit.x, -unit.z)
            }
            pitch = asin(min(max(unit.y, -1), 1))
        }
        self.init(
            yaw: yaw,
            pitch: pitch,
            minPitch: minPitch,
            maxPitch: maxPitch,
            lookSensitivity: lookSensitivity,
            isPitchInverted: isPitchInverted
        )
    }

    /// The rig's rotation: ``yaw`` about world +Y applied after ``pitch`` about local +X, no roll.
    public var orientation: Quaternion {
        Quaternion(axis: Vector3(0, 1, 0), angle: yaw) * Quaternion(axis: Vector3(1, 0, 0), angle: clampedPitch)
    }

    /// Unit view direction, including pitch.
    public var forward: Vector3 {
        let horizontal = cos(clampedPitch)
        return Vector3(-sin(yaw) * horizontal, sin(clampedPitch), -cos(yaw) * horizontal)
    }

    /// Unit horizontal view direction: ``forward`` with pitch ignored.
    public var planarForward: Vector3 {
        Vector3(-sin(yaw), 0, -cos(yaw))
    }

    /// Unit right direction. It is horizontal for every pitch, because the rig has no roll.
    public var right: Vector3 {
        Vector3(cos(yaw), 0, -sin(yaw))
    }

    /// Turns by a mouse delta in points (x right, y down), scaled by ``lookSensitivity``.
    /// Non-finite deltas are ignored.
    public mutating func look(mouseDelta: Vector2) {
        let vertical = isPitchInverted ? -mouseDelta.y : mouseDelta.y
        turn(yawRadians: -mouseDelta.x * lookSensitivity, pitchRadians: -vertical * lookSensitivity)
    }

    /// Turns by explicit angles in radians: positive yaw turns left, positive pitch looks up. The
    /// result is wrapped and clamped; non-finite angles are ignored.
    public mutating func turn(yawRadians: Float, pitchRadians: Float = 0) {
        guard yawRadians.isFinite, pitchRadians.isFinite else { return }
        yaw += yawRadians
        pitch += pitchRadians
        sanitize()
    }

    /// The horizontal direction for signed axis amounts relative to the heading: `forward` along
    /// ``planarForward`` and `right` along ``right``, each nominally in `-1...1`. A combined length
    /// above `1` is scaled down to `1`, so diagonal input is no faster than straight input.
    public func planarDirection(forward: Float, right: Float) -> Vector3 {
        let direction = planarForward * forward + self.right * right
        let length = direction.length()
        return length > 1 ? direction / length : direction
    }

    /// Brings every field into its valid range: the pitch limits into `-π/2...π/2` (a non-finite
    /// limit becomes the matching bound) and ordered, ``yaw`` wrapped to `-π...π`, and ``pitch``
    /// clamped. A non-finite yaw or pitch becomes `0` (clamped). Call it after writing fields
    /// directly; the mutating methods call it themselves.
    public mutating func sanitize() {
        let limit = Float.pi / 2
        minPitch = minPitch.isNaN ? -limit : min(max(minPitch, -limit), limit)
        maxPitch = maxPitch.isNaN ? limit : min(max(maxPitch, -limit), limit)
        if maxPitch < minPitch {
            maxPitch = minPitch
        }
        yaw = yaw.isFinite ? yaw.remainder(dividingBy: 2 * .pi) : 0
        pitch = clamped(pitch.isFinite ? pitch : 0)
    }

    private var clampedPitch: Float {
        clamped(pitch)
    }

    private func clamped(_ value: Float) -> Float {
        min(max(value, minPitch), maxPitch)
    }
}
