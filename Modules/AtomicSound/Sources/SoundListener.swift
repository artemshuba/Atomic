import AtomicBase

/// Where the ears are.
@MainActor
public final class SoundListener {
    /// World position. ``node`` overrides it.
    public var position = Vector3.zero
    /// View direction. ``node`` overrides it.
    public var forward = Vector3(0, 0, -1)
    /// Direction to the top of the head. ``node`` overrides it.
    public var up = Vector3(0, 1, 0)
    /// A node the listener follows, usually the camera's. Its -Z axis is the view direction.
    public weak var node: Node?
    /// Asks the system to add the turn of the user's head from AirPods or other headphones that report it.
    ///
    /// This is a request. The system ignores it without the entitlement `com.apple.developer.coremotion.head-pose`, and
    /// it does not say so.
    public var isHeadTracked = false

    var pose: SoundPose { node.map { SoundPose($0) } ?? SoundPose(position: position, forward: forward, up: up) }

    init() {}
}
