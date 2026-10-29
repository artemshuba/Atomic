import AtomicBase

/// What a character wants to do on one fixed step: the input a character controller turns into
/// motion. A pure value type with no physics of its own.
///
/// A navigation controller (first- or third-person, player or scripted) publishes one intent per
/// fixed step, and the character controller that owns the capsule applies it — with collision,
/// gravity, slopes and steps — so the publisher never moves the node itself. The intent is
/// generic: it carries no gameplay semantics beyond walking, sprinting and jumping.
///
/// Directions are expressed in the parent space of the node being moved, which is world space for
/// a root node. "Planar" means the horizontal plane: the component along world up is always zero.
public struct CharacterMovementIntent: Sendable, Equatable {
    /// Desired horizontal movement direction. Its `y` is zero and its length is in `0...1`: zero
    /// means stand still, `1` means full speed, and values between allow analog input.
    public var direction: Vector3
    /// Whether the character wants its sprint speed instead of its walk speed.
    public var isSprinting: Bool
    /// Whether a jump was requested on this step. Edge-triggered: `true` only on the step on which
    /// the jump input went down, so a held key requests one jump.
    public var jumpRequested: Bool
    /// Whether the jump input is held on this step, for controllers that shorten a jump when it is
    /// released early.
    public var isJumpHeld: Bool

    /// Standing still: no movement, no sprint, no jump.
    public static let idle = CharacterMovementIntent()

    /// Creates an intent, sanitizing `direction` into the planar unit disc: its vertical component
    /// is dropped, a length above `1` is scaled down to `1`, and a non-finite direction becomes zero.
    public init(
        direction: Vector3 = .zero,
        isSprinting: Bool = false,
        jumpRequested: Bool = false,
        isJumpHeld: Bool = false
    ) {
        self.direction = Self.planarUnitDisc(direction)
        self.isSprinting = isSprinting
        self.jumpRequested = jumpRequested
        self.isJumpHeld = isJumpHeld
    }

    /// Whether the intent asks for horizontal movement.
    public var isMoving: Bool {
        direction != .zero
    }

    private static func planarUnitDisc(_ direction: Vector3) -> Vector3 {
        guard direction.x.isFinite, direction.z.isFinite else { return .zero }
        let planar = Vector3(direction.x, 0, direction.z)
        let length = planar.length()
        return length > 1 ? planar / length : planar
    }
}
