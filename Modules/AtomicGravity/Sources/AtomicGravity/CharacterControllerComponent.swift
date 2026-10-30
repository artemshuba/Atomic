import simd
import AtomicBase

/// Walks, jumps, and falls with collision: turns a ``CharacterMovementIntent`` into motion of its
/// node through a ``CharacterMover``.
///
/// Each fixed step ``CharacterControllerSystem`` (phase `preSimulation`) calls ``step(deltaTime:query:)``
/// with a fresh ``PhysicsQuery`` snapshot. The step accelerates the horizontal velocity toward the
/// intent (walk or sprint speed along its direction), starts a jump from walkable ground, applies
/// gravity while airborne, moves the capsule, removes the velocity that pushed into what it hit,
/// pushes dynamic bodies it walks into, and writes the node's position. Rigid bodies, other
/// components, and the camera then see the final pose of that step.
///
/// **Intent.** ``movementIntent`` is latched: it stays until the publisher replaces it, so a host
/// can set it once. `jumpRequested` is consumed by the step that reads it. A
/// `FirstPersonControllerComponent` in walk mode hands its intent to the controller on its node or
/// an ancestor every step. Components update after the simulation phases, so an intent published
/// on step N moves the character on step N+1 — one fixed step (16.7 ms at 60 Hz) of movement
/// latency; mouse look is not delayed.
///
/// **Node.** The node's position is the capsule's bottom (the feet); give a camera child an eye
/// height. The controller moves the node in world space with world +Y up and never rotates it, so
/// keep it a direct child of the scene root (or under parents without rotation or scale) and leave
/// its orientation at identity when a child publishes intents in its own parent space.
///
/// **Rigid bodies.** The character's queries skip colliders on its node and descendants. Add
/// ``makeCollider(material:)``'s capsule to the node when dynamic bodies should collide with the
/// character (the solver treats it as immovable). Walking into a dynamic body pushes it with at
/// most ``maximumPushForce``.
@MainActor
public final class CharacterControllerComponent: Component {
    /// Node this component moves.
    public weak var node: Node?
    /// Moved by ``CharacterControllerSystem`` in `preSimulation`, not by the component tick.
    public var wantsFixedUpdate: Bool { false }

    /// Capsule shape and collision behavior: radius, height, step height, slope limit.
    public var mover: CharacterMover
    /// Horizontal speed at full walking intent, in world units per second. Default 4.
    public var walkSpeed: Float
    /// Horizontal speed at full sprinting intent, in world units per second. Default 7.
    public var sprintSpeed: Float
    /// How fast the horizontal velocity reaches the intended one on walkable ground, in world units
    /// per second squared; the same rate brakes when the intent stops. `.infinity` responds
    /// instantly. Default 40.
    public var acceleration: Float
    /// Fraction of ``acceleration`` available in the air, in `0...1`. Without movement intent an
    /// airborne character keeps its momentum. Default 0.3.
    public var airControl: Float
    /// Approximate apex of a jump above the take-off point, in world units. Default 1.
    public var jumpHeight: Float
    /// Downward acceleration while airborne, in world units per second squared. Default 9.81.
    public var gravity: Float
    /// Cap on the falling speed, in world units per second. Default 50.
    public var maximumFallSpeed: Float
    /// Largest force with which the character pushes a dynamic body it walks into, in newtons
    /// (mass × world units per second squared). The push drives the body toward the character's
    /// speed into it, horizontally; zero disables pushing. Default 100.
    public var maximumPushForce: Float
    /// Which colliders block the character. Its own node and descendants are always skipped.
    public var filter: PhysicsQueryFilter
    /// Whether the system moves this character. A disabled controller keeps its state.
    public var isEnabled: Bool

    /// What the character wants to do; latched until replaced. The next step consumes
    /// `jumpRequested`.
    public var movementIntent: CharacterMovementIntent = .idle
    /// Current velocity in world units per second. Writable, for launch pads or knock-back: an
    /// upward velocity lifts a grounded character off like a jump. The vertical part is otherwise
    /// cleared while the character stands on walkable ground.
    public var velocity: Vector3 = .zero
    /// The surface under the character after the latest step, walkable or not.
    public private(set) var ground: CharacterGround?
    /// The latest step's full move result, including contacts.
    public private(set) var lastMove: CharacterMoveResult?

    /// Whether the character stood on walkable ground after the latest step.
    public var isGrounded: Bool { ground?.isWalkable ?? false }

    /// Creates a character controller. See the properties for units and defaults.
    public init(
        mover: CharacterMover = CharacterMover(),
        walkSpeed: Float = 4,
        sprintSpeed: Float = 7,
        acceleration: Float = 40,
        airControl: Float = 0.3,
        jumpHeight: Float = 1,
        gravity: Float = 9.81,
        maximumFallSpeed: Float = 50,
        maximumPushForce: Float = 100,
        filter: PhysicsQueryFilter = PhysicsQueryFilter(),
        isEnabled: Bool = true
    ) {
        self.mover = mover
        self.walkSpeed = walkSpeed
        self.sprintSpeed = sprintSpeed
        self.acceleration = acceleration
        self.airControl = airControl
        self.jumpHeight = jumpHeight
        self.gravity = gravity
        self.maximumFallSpeed = maximumFallSpeed
        self.maximumPushForce = maximumPushForce
        self.filter = filter
        self.isEnabled = isEnabled
    }

    /// A capsule collider matching ``mover``, centered on the capsule, for the character's node.
    /// With it, dynamic bodies collide with the character; the controller's own queries skip it.
    public func makeCollider(material: PhysicsMaterial = PhysicsMaterial()) -> ColliderComponent {
        ColliderComponent(
            shape: .capsule(radius: mover.resolved.radius, height: 2 * mover.centerHeight),
            center: Vector3(0, mover.centerHeight, 0),
            material: material
        )
    }

    /// Places the character at `position` (its feet, in its node's parent space) and forgets its
    /// velocity and ground, so it starts falling or settles from there on the next step.
    public func teleport(to position: Vector3) {
        node?.position = position
        velocity = .zero
        ground = nil
        lastMove = nil
    }

    /// Advances the character by one fixed step through `query`.
    ///
    /// ``CharacterControllerSystem`` calls this every step; call it directly only when driving the
    /// character without the system. A disabled controller, a detached component, or a non-finite
    /// or non-positive `deltaTime` does nothing. Identical inputs give bit-identical motion.
    public func step(deltaTime: Float, query: PhysicsQuery) {
        guard isEnabled, let node, deltaTime.isFinite, deltaTime > 0 else { return }
        let intent = movementIntent
        movementIntent.jumpRequested = false
        let wasGrounded = isGrounded

        var current = velocity.simdVector
        if !current.isFinite { current = .zero }
        var horizontal = SIMD2<Float>(current.x, current.z)
        if wasGrounded || intent.isMoving {
            let speed = Self.sanitized(intent.isSprinting ? sprintSpeed : walkSpeed)
            let target = SIMD2<Float>(intent.direction.x, intent.direction.z) * speed
            let control = wasGrounded ? 1 : min(Self.sanitized(airControl), 1)
            let rate = acceleration.isNaN ? 0 : max(acceleration, 0)
            let maximumChange = control > 0 && rate > 0 ? rate * control * deltaTime : 0
            horizontal = Self.moveToward(horizontal, target, maximumChange: maximumChange)
        }

        // A grounded step ends with no vertical velocity, so an upward one here was set by the host
        // (a launch) and lifts off like a jump.
        var vertical = current.y
        var jumped = false
        let gravity = Self.sanitized(self.gravity)
        if wasGrounded {
            let height = Self.sanitized(jumpHeight)
            if intent.jumpRequested, height > 0, gravity > 0 {
                vertical = max(vertical, (2 * gravity * height).squareRoot())
            }
            jumped = vertical > 0
            if !jumped { vertical = 0 }
        }
        if !wasGrounded || jumped {
            vertical -= gravity * deltaTime
            vertical = max(vertical, -Self.sanitized(maximumFallSpeed))
        }
        var motion = SIMD3<Float>(horizontal.x, vertical, horizontal.y)

        var moveFilter = filter
        Self.collectSubtree(node, into: &moveFilter.excludedNodeIDs)
        let start = node.worldPosition
        let result = mover.move(
            from: start,
            by: (motion * deltaTime).vector3,
            ground: wasGrounded && !jumped ? ground : nil,
            in: query,
            filter: moveFilter
        )

        push(result.contacts, velocity: motion, deltaTime: deltaTime)
        for contact in result.contacts {
            if contact.isWalkable {
                motion.y = max(motion.y, 0)
            } else {
                let normal = contact.normal.simdVector
                let into = simd_dot(motion, normal)
                if into < 0 { motion -= normal * into }
            }
        }
        if result.isGrounded, !jumped {
            motion.y = 0
        }

        velocity = motion.vector3
        ground = result.ground
        lastMove = result
        let delta = result.position.simdVector - start.simdVector
        if delta != .zero {
            node.position = (node.position.simdVector + delta).vector3
        }
    }

    // MARK: - Helpers

    /// Pushes each dynamic body met during the move once, horizontally away from the character,
    /// toward the character's speed into it and by at most ``maximumPushForce`` over the step.
    private func push(_ contacts: [CharacterContact], velocity: SIMD3<Float>, deltaTime: Float) {
        let force = Self.sanitized(maximumPushForce)
        guard force > 0 else { return }
        var pushed: Set<ObjectIdentifier> = []
        for contact in contacts where contact.bodyType == .dynamic && !pushed.contains(contact.nodeID) {
            guard let body = contact.node.getComponent(RigidBodyComponent.self),
                  body.bodyType == .dynamic, body.isSimulationEnabled, !body.isManualTransformActive else { continue }
            let away = -contact.surfaceNormal.simdVector
            let planar = SIMD3<Float>(away.x, 0, away.z)
            let length = simd_length(planar)
            guard length > 1e-3 else { continue }
            let direction = planar / length
            let approach = simd_dot(velocity, direction)
            let bodySpeed = simd_dot(body.linearVelocity.simdVector, direction)
            guard approach > 0, approach > bodySpeed else { continue }
            let impulse = min(body.mass * (approach - bodySpeed), force * deltaTime)
            body.applyImpulse((direction * impulse).vector3)
            pushed.insert(contact.nodeID)
        }
    }

    private static func collectSubtree(_ node: Node, into identifiers: inout Set<ObjectIdentifier>) {
        identifiers.insert(ObjectIdentifier(node))
        for child in node.children {
            collectSubtree(child, into: &identifiers)
        }
    }

    private static func moveToward(_ current: SIMD2<Float>, _ target: SIMD2<Float>, maximumChange: Float) -> SIMD2<Float> {
        let difference = target - current
        let distance = simd_length(difference)
        guard distance > maximumChange else { return target }
        return current + difference * (maximumChange / distance)
    }

    /// A finite, non-negative value: negative and non-finite tuning counts as zero.
    private static func sanitized(_ value: Float) -> Float {
        value.isFinite ? max(value, 0) : 0
    }
}

/// Moves every enabled ``CharacterControllerComponent`` in a scene once per fixed step, in the
/// `preSimulation` phase, through one shared ``PhysicsQuery`` snapshot.
///
/// Running before the rigid-body solve means pushes reach dynamic bodies on the same step and
/// every component and the camera see the character's final pose. Characters move in scene order
/// (depth-first, children in order) against the snapshot taken before any of them moved.
///
/// - Performance: The controller list is gathered once per scene content revision. A step with no
///   enabled controller costs nothing more; otherwise it builds one snapshot, which walks the scene
///   (see ``PhysicsQuery``).
@MainActor
public final class CharacterControllerSystem: SceneSystem {
    /// Characters move before solvers run.
    public let phase: SceneSystemPhase = .preSimulation
    /// Enables moving characters. Hosts can pause without removing the system.
    public var isEnabled: Bool

    private var controllers: [CharacterControllerComponent] = []
    private weak var gatheredScene: Scene?
    private var gatheredRevision: UInt64?

    public init(isEnabled: Bool = true) {
        self.isEnabled = isEnabled
    }

    public func update(scene: Scene, context: SceneUpdateContext) {
        guard isEnabled else { return }
        gatherIfNeeded(scene)
        let active = controllers.filter { $0.isEnabled && $0.node != nil }
        guard !active.isEmpty else { return }
        let query = PhysicsQuery(scene: scene)
        for controller in active {
            controller.step(deltaTime: context.deltaTime, query: query)
        }
    }

    private func gatherIfNeeded(_ scene: Scene) {
        let revision = scene.revisions.contentRevision
        guard gatheredScene !== scene || gatheredRevision != revision else { return }
        controllers.removeAll(keepingCapacity: true)
        var pending: [Node] = [scene.root]
        while let node = pending.popLast() {
            for component in node.components {
                if let controller = component as? CharacterControllerComponent {
                    controllers.append(controller)
                }
            }
            pending.append(contentsOf: node.children.reversed())
        }
        gatheredScene = scene
        gatheredRevision = revision
    }
}
