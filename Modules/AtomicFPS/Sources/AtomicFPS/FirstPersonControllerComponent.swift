import AtomicBase
import AtomicGravity

/// How a ``FirstPersonControllerComponent`` turns movement keys into motion. Mouse look works the
/// same in every mode.
public enum FirstPersonNavigationMode: Sendable, Equatable {
    /// Look around only. Movement keys are ignored and the node never moves.
    case look
    /// Free flight without collision: forward and backward follow the full view direction including
    /// pitch, strafing follows the rig's right axis, and ascend/descend follow world up. The
    /// controller moves its own node, or, when it drives a character (see
    /// ``FirstPersonControllerComponent/characterController``), the character's node with the
    /// character suspended, so walk mode resumes it wherever the flight ended.
    case fly
    /// Walking: movement keys become a `CharacterMovementIntent` along the heading, published each
    /// step and handed to a `CharacterControllerComponent`, which applies it with collision on the
    /// next step. The controller never moves the node in this mode.
    case walk
}

/// When a ``FirstPersonControllerComponent`` applies mouse movement to the view.
public enum FirstPersonLookActivation: Sendable, Equatable {
    /// Every mouse movement the scope reports turns the view.
    case always
    /// Only while the scope is in relative-mouse mode (`Input.isPointerLocked`), the usual choice
    /// with an `InputCaptureView` that applies `pointerLock(_:)`: an unlocked cursor moving over the
    /// viewport toward a menu does not turn the view.
    case whilePointerLocked
    /// Only while the given mouse button is held — drag-to-look, for hosts without pointer lock.
    case whileMouseButtonHeld(MouseButton)
}

/// A ``Component`` that drives its node as a first-person viewer. Each fixed step it reads its
/// `Input` scope: mouse movement turns the ``rig`` (when ``lookActivation`` allows), and the
/// ``keyBindings`` move the node (``FirstPersonNavigationMode/fly``) or publish a
/// ``movementIntent`` (``FirstPersonNavigationMode/walk``). The rig's orientation is then written to
/// the node.
///
/// The controller has no gameplay semantics; a walkthrough host uses it as readily as a game. It
/// writes only the node's local `orientation`, plus `position` in fly mode, so directions are in
/// the node's parent space — world space for a root node. Applying a walk intent with collision
/// belongs to a `CharacterControllerComponent` from `AtomicGravity`, not to this component: in walk
/// mode it hands every intent to ``characterController``. The usual layout puts the character
/// controller on a body node at the feet and this controller with the camera on a child at eye
/// height, so the body stays upright while the view pitches.
///
/// **Switching between fly and walk.** With a character, fly moves the character's node (the body)
/// rather than this one and disables the character, so it neither falls nor collides while flying
/// and the camera keeps its offset above the feet. The first walk step after flying re-enables the
/// character where the body is, at rest, so it falls or settles from there. The camera's world pose
/// is continuous across both switches, and the look mode leaves the character as it is. The body
/// must be unrotated (the character controller requires it anyway), so this node's parent space and
/// the body's agree.
///
/// - Important: The controller consumes the scope's mouse delta (`Input.getMouseDelta()`) every
///   step, even while look is inactive, so motion gathered before look activates never arrives as a
///   jump. Give each viewport its own `Input` scope and one mouse-delta consumer.
@MainActor
public final class FirstPersonControllerComponent: Component, ComponentAttachable {
    /// Node this component is attached to.
    public weak var node: Node?
    /// Input scope shared with this viewport's capture view.
    public let input: Input
    /// The view model this controller drives. Edits take effect on the next step; call
    /// `FirstPersonCameraRig.sanitize()` after writing its fields directly.
    public var rig: FirstPersonCameraRig
    /// How movement keys act. Switching away from ``FirstPersonNavigationMode/walk`` resets
    /// ``movementIntent`` to `CharacterMovementIntent.idle` on the next step.
    ///
    /// Setting ``FirstPersonNavigationMode/fly`` suspends the character at once, so it does not fall
    /// or collide on the steps before this controller next updates.
    public var mode: FirstPersonNavigationMode {
        didSet {
            if mode == .fly { suspendCharacterForFlight() }
        }
    }
    /// Keys for each movement action.
    public var keyBindings: FirstPersonKeyBindings
    /// When mouse movement turns the view.
    public var lookActivation: FirstPersonLookActivation
    /// Fly-mode speed in world units per second.
    public var flySpeed: Float
    /// Factor applied to ``flySpeed`` while a sprint key is held.
    public var sprintMultiplier: Float
    /// The intent published on the latest step. Updated every step in walk mode, and
    /// `CharacterMovementIntent.idle` in the other modes.
    public private(set) var movementIntent: CharacterMovementIntent = .idle
    /// Called with every walk-mode intent, once per step, including idle ones, so a consumer sees
    /// the character stop. Not called in the other modes.
    public var onMovementIntent: (@MainActor (CharacterMovementIntent) -> Void)?
    /// The character controller that receives walk-mode intents. When `nil` (the default), each
    /// walk step hands the intent to the nearest `CharacterControllerComponent` on this node or an
    /// ancestor, if any. The character applies an intent on the step after it is published (see
    /// `CharacterControllerComponent`). Leaving walk mode hands it `CharacterMovementIntent.idle`
    /// once, so the character stops. Fly mode moves this character's node and suspends the character
    /// instead of moving this node (see ``FirstPersonNavigationMode/fly``).
    public weak var characterController: CharacterControllerComponent?

    private var wasJumpHeld = false
    private var wasWalking = false
    /// The character fly mode disabled, re-enabled by the next walk step.
    private weak var suspendedCharacter: CharacterControllerComponent?

    /// Creates a first-person controller.
    ///
    /// - Parameters:
    ///   - rig: Initial view; `FirstPersonCameraRig(lookingAlong:)` starts from a direction.
    ///   - mode: Initial navigation mode.
    ///   - keyBindings: Keys for each movement action.
    ///   - lookActivation: When mouse movement turns the view. The default follows pointer lock.
    ///   - flySpeed: Fly-mode speed in world units per second.
    ///   - sprintMultiplier: Factor applied to the fly speed while sprinting.
    ///   - input: The viewport's scope, shared with its capture view. Defaults to the legacy shared
    ///     scope.
    public init(
        rig: FirstPersonCameraRig = FirstPersonCameraRig(),
        mode: FirstPersonNavigationMode = .look,
        keyBindings: FirstPersonKeyBindings = .standard,
        lookActivation: FirstPersonLookActivation = .whilePointerLocked,
        flySpeed: Float = 5,
        sprintMultiplier: Float = 2,
        input: Input = .shared
    ) {
        self.input = input
        self.rig = rig
        self.mode = mode
        self.keyBindings = keyBindings
        self.lookActivation = lookActivation
        self.flySpeed = flySpeed
        self.sprintMultiplier = sprintMultiplier
    }

    /// Whether mouse movement turns the view right now, per ``lookActivation``.
    public var isLookActive: Bool {
        switch lookActivation {
        case .always:
            return true
        case .whilePointerLocked:
            return input.isPointerLocked
        case .whileMouseButtonHeld(.left):
            return input.isLeftMouseButtonPressed
        case .whileMouseButtonHeld(.right):
            return input.isRightMouseButtonPressed
        }
    }

    /// Writes the rig's orientation to the node as soon as it is attached, before the first step, and
    /// in fly mode suspends the character it would drive, so a viewer that starts flying does not
    /// drop or settle on the first step. That needs the character to resolve at attach time: attach
    /// this controller after its node is under the body (or set ``mode`` once the layout is built).
    public func onAttach() {
        applyOrientationToNode()
        if mode == .fly { suspendCharacterForFlight() }
    }

    /// Per-step update: consumes mouse movement into the rig, acts on held keys for the current
    /// ``mode``, and writes the orientation to the node. A non-finite or negative `deltaTime` moves
    /// nothing; identical input sequences produce identical results.
    public func update(deltaTime: Float) {
        let mouseDelta = input.getMouseDelta()
        if isLookActive {
            rig.look(mouseDelta: mouseDelta)
        }
        let step = deltaTime.isFinite ? max(deltaTime, 0) : 0
        let isJumpHeld = isHeld(keyBindings.jump)
        defer {
            wasJumpHeld = isJumpHeld
            wasWalking = mode == .walk
        }

        switch mode {
        case .look:
            movementIntent = .idle
        case .fly:
            movementIntent = .idle
            let character = suspendCharacterForFlight()
            fly(moving: character?.node ?? node, step: step)
        case .walk:
            if let character = suspendedCharacter {
                // Resume at rest where flying left the body; it falls or settles from there.
                if let body = character.node {
                    character.teleport(to: body.position)
                }
                character.isEnabled = true
                suspendedCharacter = nil
            }
            movementIntent = CharacterMovementIntent(
                direction: rig.planarDirection(forward: forwardAxis, right: rightAxis),
                isSprinting: isHeld(keyBindings.sprint),
                jumpRequested: isJumpHeld && !wasJumpHeld,
                isJumpHeld: isJumpHeld
            )
            resolvedCharacterController?.movementIntent = movementIntent
            onMovementIntent?(movementIntent)
        }
        if mode != .walk, wasWalking {
            resolvedCharacterController?.movementIntent = .idle
        }
        applyOrientationToNode()
    }

    /// Disables the character this controller drives, if any, and remembers it so the next walk step
    /// resumes it. Returns that character.
    @discardableResult
    private func suspendCharacterForFlight() -> CharacterControllerComponent? {
        guard let character = resolvedCharacterController else { return nil }
        character.isEnabled = false
        suspendedCharacter = character
        return character
    }

    /// ``characterController``, or the nearest character controller on this node or an ancestor.
    private var resolvedCharacterController: CharacterControllerComponent? {
        if let characterController { return characterController }
        var candidate = node
        while let current = candidate {
            if let controller = current.getComponent(CharacterControllerComponent.self) { return controller }
            candidate = current.parent
        }
        return nil
    }

    private func fly(moving node: Node?, step: Float) {
        guard let node, step > 0 else { return }
        var direction = rig.forward * forwardAxis + rig.right * rightAxis + Vector3(0, 1, 0) * upAxis
        let length = direction.length()
        if length > 1 {
            direction = direction / length
        }
        let speed = flySpeed * (isHeld(keyBindings.sprint) ? sprintMultiplier : 1)
        let displacement = direction * (speed * step)
        if displacement != .zero {
            node.position = node.position + displacement
        }
    }

    private var forwardAxis: Float {
        axis(positive: keyBindings.forward, negative: keyBindings.backward)
    }

    private var rightAxis: Float {
        axis(positive: keyBindings.right, negative: keyBindings.left)
    }

    private var upAxis: Float {
        axis(positive: keyBindings.ascend, negative: keyBindings.descend)
    }

    private func axis(positive: Set<UInt16>, negative: Set<UInt16>) -> Float {
        (isHeld(positive) ? 1 : 0) - (isHeld(negative) ? 1 : 0)
    }

    private func isHeld(_ keys: Set<UInt16>) -> Bool {
        keys.contains(where: input.isKeyPressed)
    }

    private func applyOrientationToNode() {
        guard let node else { return }
        let orientation = rig.orientation
        // Writing marks the transform dirty, so skip it when nothing turned.
        if node.orientation != orientation {
            node.orientation = orientation
        }
    }
}
