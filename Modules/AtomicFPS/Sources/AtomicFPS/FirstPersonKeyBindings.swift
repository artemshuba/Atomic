import AtomicBase

/// Which keys drive each first-person action. Each action takes a set of `KeyCode` values and is
/// active while any key in its set is held, so one action can sit on several keys (WASD plus the
/// arrows) and one key can serve actions of different modes (Space ascends in fly mode and jumps in
/// walk mode). An empty set disables the action.
public struct FirstPersonKeyBindings: Sendable, Equatable {
    /// Move along the view (fly) or the heading (walk).
    public var forward: Set<UInt16>
    /// Move against the view or the heading.
    public var backward: Set<UInt16>
    /// Strafe left.
    public var left: Set<UInt16>
    /// Strafe right.
    public var right: Set<UInt16>
    /// Rise along world up. Fly mode only.
    public var ascend: Set<UInt16>
    /// Sink along world down. Fly mode only.
    public var descend: Set<UInt16>
    /// Request a jump. Walk mode only.
    public var jump: Set<UInt16>
    /// Move faster while held: fly speed scales by the controller's sprint multiplier, and the walk
    /// intent reports sprinting.
    public var sprint: Set<UInt16>

    /// Creates bindings. The defaults are WASD plus the arrow keys to move, E or Space to ascend,
    /// Q to descend, Space to jump, and Shift to sprint.
    public init(
        forward: Set<UInt16> = [KeyCode.w, KeyCode.upArrow],
        backward: Set<UInt16> = [KeyCode.s, KeyCode.downArrow],
        left: Set<UInt16> = [KeyCode.a, KeyCode.leftArrow],
        right: Set<UInt16> = [KeyCode.d, KeyCode.rightArrow],
        ascend: Set<UInt16> = [KeyCode.e, KeyCode.space],
        descend: Set<UInt16> = [KeyCode.q],
        jump: Set<UInt16> = [KeyCode.space],
        sprint: Set<UInt16> = [KeyCode.shift]
    ) {
        self.forward = forward
        self.backward = backward
        self.left = left
        self.right = right
        self.ascend = ascend
        self.descend = descend
        self.jump = jump
        self.sprint = sprint
    }

    /// The default bindings (see ``init(forward:backward:left:right:ascend:descend:jump:sprint:)``).
    public static let standard = FirstPersonKeyBindings()
}
