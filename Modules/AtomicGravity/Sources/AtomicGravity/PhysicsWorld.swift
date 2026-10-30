import Foundation
import simd
import AtomicBase
import AtomicCollision

/// Tuning values for the reference physics world.
public struct PhysicsWorldSettings: Sendable, Equatable {
    /// Contact normal speed below which a resting contact is clamped instead of bouncing forever.
    public var restingVelocityThreshold: Float
    /// Number of TGS substeps the fixed step `h` is split into (Box2D v3 "Soft Step" style). The one
    /// detection per step is reused across every substep — separation is re-evaluated analytically per
    /// substep from tracked contact anchors, not re-detected. More substeps converge coupled stacks and
    /// high mass ratios better at higher integration cost. Default 4 matches Box2D v3.
    public var substepCount: Int
    /// Deprecated alias for the old "N velocity iterations + N positional passes" solver. The TGS
    /// substepping solver has no separate iteration count; this maps to nothing and is retained only so
    /// existing call sites keep compiling. Use ``substepCount`` instead.
    @available(*, deprecated, message: "The TGS substepping solver has no iteration count; use substepCount.")
    public var solverIterations: Int {
        get { substepCount }
        set { substepCount = max(1, newValue) }
    }
    /// Contact constraint natural frequency in Hertz for the soft-constraint bias (Box2D v3 default
    /// 30 Hz). Internally clamped to at most `1/4` of the substep rate (Nyquist) so it can never
    /// oscillate. Static contacts use twice this hertz (stiffer) to keep bodies off the ground.
    public var contactHertz: Float
    /// Contact constraint damping ratio for the soft-constraint bias (Box2D v3 default 10; ζ = 1 is
    /// critical damping). Higher values dissipate the soft-pushout oscillation faster.
    public var contactDampingRatio: Float
    /// Allowed overlap the soft bias tolerates before it starts pushing bodies apart. Feeds the
    /// separation fed to the bias (a small negative "slop" so resting contacts do not jitter).
    public var penetrationSlop: Float
    /// Maximum magnitude of the soft-constraint bias velocity (the pushout speed cap). Replaces the old
    /// per-pass positional-correction cap; the positional-correction loop itself is gone (soft bias +
    /// relax pass replace it). Kept under the old name so existing call sites compile; think of it as
    /// `maxBiasVelocity` (Box2D v3's contact push speed, default 3 m/s).
    public var maximumPositionCorrection: Float
    /// Maximum linear speed used as a guardrail for the experimental solver.
    public var maximumLinearSpeed: Float
    /// Maximum angular speed used as a guardrail for the experimental solver.
    public var maximumAngularSpeed: Float
    /// Linear speed below which a contacted dynamic body can become sleeping.
    public var sleepLinearVelocityThreshold: Float
    /// Angular speed below which a contacted dynamic body can become sleeping.
    public var sleepAngularVelocityThreshold: Float
    /// Number of contacted solver frames a slow body must spend before sleeping.
    public var sleepDelayFrames: Int
    /// Contact normal speed required to wake a sleeping dynamic body through another body.
    public var sleepWakeVelocityThreshold: Float
    /// Minimum box-axis alignment with a support normal before a contact can be parked as a stable
    /// rest. This effectively bounds how tilted a body may be when it sleeps: `0.99999 ≈ 0.26°`.
    public var stableRestingAxisAlignment: Float
    /// Plane-contact tolerance used only after a box is close enough to a stable face rest.
    public var stableRestingContactTolerance: Float
    /// Plane-contact tolerance used while a box is still tipping or settling.
    public var activeContactTolerance: Float
    /// Uniform spatial-hash cell size used by the broadphase. `0` (default) auto-sizes each step to
    /// `2×` the median max-extent of the dynamic bodies present that step, clamped to a sane floor —
    /// the classic "roughly twice the average object size" heuristic. A positive value pins the cell
    /// size (useful for reproducible profiling of a known scene).
    public var broadphaseCellSize: Float

    public init(
        restingVelocityThreshold: Float = 0.5,
        substepCount: Int = 4,
        contactHertz: Float = 30,
        contactDampingRatio: Float = 10,
        penetrationSlop: Float = 0.001,
        maximumPositionCorrection: Float = 3,
        maximumLinearSpeed: Float = 80,
        maximumAngularSpeed: Float = 8,
        sleepLinearVelocityThreshold: Float = 0.08,
        sleepAngularVelocityThreshold: Float = 0.25,
        sleepDelayFrames: Int = 12,
        sleepWakeVelocityThreshold: Float = 0.25,
        stableRestingAxisAlignment: Float = 0.99999,
        stableRestingContactTolerance: Float = 0.04,
        activeContactTolerance: Float = 0.001,
        broadphaseCellSize: Float = 0
    ) {
        self.restingVelocityThreshold = max(0, restingVelocityThreshold)
        self.substepCount = max(1, substepCount)
        self.contactHertz = max(0, contactHertz)
        self.contactDampingRatio = max(0, contactDampingRatio)
        self.penetrationSlop = max(0, penetrationSlop)
        self.maximumPositionCorrection = max(0, maximumPositionCorrection)
        self.maximumLinearSpeed = max(0, maximumLinearSpeed)
        self.maximumAngularSpeed = max(0, maximumAngularSpeed)
        self.sleepLinearVelocityThreshold = max(0, sleepLinearVelocityThreshold)
        self.sleepAngularVelocityThreshold = max(0, sleepAngularVelocityThreshold)
        self.sleepDelayFrames = max(1, sleepDelayFrames)
        self.sleepWakeVelocityThreshold = max(0, sleepWakeVelocityThreshold)
        self.stableRestingAxisAlignment = clamp(stableRestingAxisAlignment, 0, 1)
        self.stableRestingContactTolerance = max(0, stableRestingContactTolerance)
        self.activeContactTolerance = max(0, activeContactTolerance)
        self.broadphaseCellSize = max(0, broadphaseCellSize)
    }
}

/// A contact emitted by ``PhysicsWorld`` after a fixed simulation step.
public struct PhysicsContactEvent: Equatable {
    /// Identity of the primary body node involved in the contact.
    public let bodyNodeID: ObjectIdentifier
    /// Identity of the other collider node, when available.
    public let otherNodeID: ObjectIdentifier?
    /// Approximate world-space contact point.
    public let point: Vector3
    /// Contact normal pointing toward the primary body.
    public let normal: Vector3
    /// Depth corrected by the solver.
    public let penetrationDepth: Float

    public init(
        bodyNodeID: ObjectIdentifier,
        otherNodeID: ObjectIdentifier?,
        point: Vector3,
        normal: Vector3,
        penetrationDepth: Float
    ) {
        self.bodyNodeID = bodyNodeID
        self.otherNodeID = otherNodeID
        self.point = point
        self.normal = normal
        self.penetrationDepth = penetrationDepth
    }
}

/// A small reference rigid-body world used by the experimental ``AtomicGravity`` module.
///
/// This is intentionally not a production solver. It establishes the public world/system/component
/// shape and supports enough primitive rigid-body response for editor sandboxing.
///
/// ## Body store & sync boundaries
///
/// The solver's hot state lives in a flat structure-of-arrays ``BodyStore`` keyed by generational
/// body handles, not in the scene graph. Each step:
/// 1. **sync-in** — `collect(from:)` walks the tree once, matches each node to its store slot via a
///    persistent `[ObjectIdentifier: BodyHandle]` map, and copies pose/velocity/mass plus the drained
///    force/impulse accumulators and sleep/manual flags node→store;
/// 2. **solve** — integrate, constraint building, velocity iterations, and positional correction read
///    and write only the store arrays (no `Node`, no `ObjectIdentifier` hashing inside iterations);
/// 3. **sync-out** — pose, velocity, and sleep state are written store→node/component once, only for
///    awake non-manual dynamic bodies.
@MainActor
public final class PhysicsWorld {
    /// Gravity acceleration applied to dynamic bodies.
    public var gravity: Vector3
    /// Solver tuning values.
    public var settings: PhysicsWorldSettings
    /// Contacts produced by the most recent step.
    public private(set) var contactEvents: [PhysicsContactEvent] = []

    /// Flat per-body simulation state. Owned here; solved in place; synced to/from nodes at the step
    /// boundaries only.
    private var store = BodyStore()
    /// Persistent node→slot mapping maintained across steps. Touched once per body per step (during
    /// `collect`), never inside solver iterations. Slots whose nodes disappear are freed (generation
    /// bump).
    private var handleForNode: [ObjectIdentifier: BodyHandle] = [:]

    /// Accumulated contact impulses from the previous step, keyed by contact pair. Re-applied as the
    /// initial guess each step (warm-starting) so resting contacts converge almost immediately.
    private var warmStartCache: [ContactKey: [StoredImpulse]] = [:]

    /// The previous step's contact-island assignment, keyed by generational body handle: every dynamic
    /// body that shared a dynamic-dynamic contact island last step maps to the same island id. Persisted
    /// so waking any body this step can wake its whole *previous-step* island as a unit (§8) — the group
    /// a per-pair wake would otherwise miss (e.g. the top box of a stack whose bottom box was hit). Keyed
    /// by handle, not slot, so a slot reused by a different body never inherits a stale island.
    private var previousIslandForHandle: [BodyHandle: Int] = [:]

    /// Reused broadphase scratch, kept across steps to avoid per-step allocation on the hot path
    /// (`ENGINE_PERFORMANCE_GUIDELINES` — pooled buffers, `removeAll(keepingCapacity:)`). `cellEntries`
    /// is the flat `(packed cell, slot)` list sorted to group co-residents into contiguous runs;
    /// `cellRange` indexes each occupied cell to its `[start, end)` run in `cellEntries` for O(1)
    /// neighbour lookup; `candidateList` is the sorted pair output. None escapes a step.
    private var cellEntries: [(cell: Int64, slot: Int32)] = []
    private var cellRange: [Int64: Range<Int>] = [:]
    private var candidateList: [SlotPair] = []

    /// This step's soft-constraint parameters, derived from `contactHertz`/`contactDampingRatio` and
    /// the substep `h` in ``step(scene:context:)`` before constraints are built. `staticSoftness` is
    /// stiffer (2× hertz) so bodies do not sink into the ground.
    private var contactSoftness = Softness.rigid
    private var staticSoftness = Softness.rigid

    public init(
        gravity: Vector3 = Vector3(0, -9.81, 0),
        settings: PhysicsWorldSettings = PhysicsWorldSettings()
    ) {
        self.gravity = gravity
        self.settings = settings
    }

    /// Advances all supported rigid bodies in `scene` by one fixed step.
    /// The number of live body store slots (test/diagnostic hook). A compound body occupies exactly one
    /// slot regardless of its child count.
    var bodySlotCount: Int {
        (0..<store.count).reduce(0) { $0 + (store.isAlive($1) ? 1 : 0) }
    }

    public func step(scene: Scene, context: SceneUpdateContext) {
        contactEvents.removeAll(keepingCapacity: true)

        // Sync-in: populate/update the store from the scene graph, and resolve the dynamic/static
        // slot partition for this step.
        var dynamicSlots: [Int] = []
        var staticSlots: [Int] = []
        var nodeForSlot: [Int: Node] = [:]
        // Slots whose component was woken outside the solver since last step (impulse, manual transform,
        // or a host `wakeUp()`): island-wide wake propagates from them (§8).
        var externallyWoken = Set<Int>()
        syncIn(
            scene: scene,
            deltaTime: context.deltaTime,
            dynamicSlots: &dynamicSlots,
            staticSlots: &staticSlots,
            nodeForSlot: &nodeForSlot,
            externallyWoken: &externallyWoken
        )
        store.clearStepScratch()

        // An externally-woken body wakes its whole *previous-step* island as a unit, before constraints
        // are built this step, so the whole group integrates and re-solves together (§8).
        wakePreviousIslands(of: externallyWoken)

        // Derive this step's soft-constraint parameters from the substep timestep. Hertz is clamped to
        // at most 1/4 of the substep rate (Nyquist) so the soft bias can never oscillate; static
        // contacts use twice the hertz (stiffer) like Box2D v3.
        let substepCount = max(1, settings.substepCount)
        let h = context.deltaTime / Float(substepCount)
        let contactHertz = h > 0
            ? min(settings.contactHertz, 0.25 / h)
            : settings.contactHertz
        contactSoftness = makeSoft(hertz: contactHertz, dampingRatio: settings.contactDampingRatio, h: h)
        staticSoftness = makeSoft(hertz: 2 * contactHertz, dampingRatio: settings.contactDampingRatio, h: h)

        var contactedSlots = Set<Int>()
        var stableRestingSlots = Set<Int>()
        // Union-find over dynamic slots, unioned by dynamic-dynamic contacts confirmed this step, so
        // sleeping/waking is group-correct (§6–9). Seeded to every dynamic slot as its own singleton.
        var islands = IslandForest(dynamicSlots: dynamicSlots)

        // Detect every contact once, then drive a TGS soft-constraint substepping solve (Box2D v3
        // "Soft Step"). One detection is reused across every substep — each contact point tracks its
        // anchor offsets on both bodies at detection, so its current separation is re-evaluated
        // analytically per substep (base separation + relative anchor motion along the normal) with no
        // re-detection. This converges coupled stacks and high mass ratios far better than the old
        // "N velocity iterations + N positional passes" loop, which is deleted.
        var constraints = buildConstraints(
            dynamicSlots: dynamicSlots,
            staticSlots: staticSlots,
            contactedSlots: &contactedSlots,
            stableRestingSlots: &stableRestingSlots,
            islands: &islands
        )

        // Preserve islands through sleep. A fully-asleep pair generates no contact (the solver skips two
        // resting bodies), so it would otherwise fall back to singleton islands and lose its grouping —
        // then waking one member could not reach the rest. Re-union still-sleeping bodies that shared an
        // island last step, cheaply (no narrowphase), so a parked pile keeps its island for wake (§8).
        preserveSleepingIslands(dynamicSlots: dynamicSlots, islands: &islands)

        solveTGS(&constraints, dynamicSlots: dynamicSlots, deltaTime: context.deltaTime)

        storeWarmStart(constraints)

        updateSleepState(
            dynamicSlots,
            contactedSlots: contactedSlots,
            stableRestingSlots: stableRestingSlots,
            islands: &islands
        )

        // Persist this step's island assignment (handle-keyed) so next step's wake path can wake a
        // sleeping body's *previous-step* island as a unit (§8).
        recordIslands(dynamicSlots: dynamicSlots, islands: &islands)

        // Sync-out: write solved pose/velocity/sleep state back to nodes/components (awake non-manual
        // dynamic bodies only), then publish contact events mapping slots→nodes once.
        syncOut(dynamicSlots: dynamicSlots, nodeForSlot: nodeForSlot)
        publishContacts(constraints, nodeForSlot: nodeForSlot, scene: scene)
    }

    // MARK: - Sync boundaries

    /// Populates/updates the store from the scene graph and returns the dynamic/static slot partition
    /// for this step.
    ///
    /// Matches nodes to slots via ``handleForNode``: an existing node reuses its slot; a new node
    /// allocates one. Slots whose nodes vanished since last step are freed (generation bump), which
    /// invalidates any handle still holding the stale generation and drops the node's warm-start.
    private func syncIn(
        scene: Scene,
        deltaTime: Float,
        dynamicSlots: inout [Int],
        staticSlots: inout [Int],
        nodeForSlot: inout [Int: Node],
        externallyWoken: inout Set<Int>
    ) {
        var seen = Set<ObjectIdentifier>()
        collect(
            from: scene.root,
            deltaTime: deltaTime,
            dynamicSlots: &dynamicSlots,
            staticSlots: &staticSlots,
            nodeForSlot: &nodeForSlot,
            seen: &seen,
            externallyWoken: &externallyWoken
        )
        pruneMissingBodies(seen: seen)
    }

    private func collect(
        from node: Node,
        deltaTime: Float,
        dynamicSlots: inout [Int],
        staticSlots: inout [Int],
        nodeForSlot: inout [Int: Node],
        seen: inout Set<ObjectIdentifier>,
        externallyWoken: inout Set<Int>
    ) {
        let body = node.getComponent(RigidBodyComponent.self)
        let collider = node.getComponent(ColliderComponent.self)

        // A triangle mesh is static-only: on a dynamic body it is synced as an immovable collider.
        if let body, let collider, body.bodyType == .dynamic, !isTriangleMesh(collider.shape) {
            let slot = syncBody(
                node: node, body: body, collider: collider, deltaTime: deltaTime,
                seen: &seen, externallyWoken: &externallyWoken
            )
            dynamicSlots.append(slot)
            nodeForSlot[slot] = node
        } else if let collider {
            let slot = syncStatic(node: node, collider: collider, seen: &seen)
            staticSlots.append(slot)
            nodeForSlot[slot] = node
        } else if let body, body.bodyType == .static {
            // A static body without a collider is intentionally inert.
        }

        for child in node.children {
            collect(
                from: child,
                deltaTime: deltaTime,
                dynamicSlots: &dynamicSlots,
                staticSlots: &staticSlots,
                nodeForSlot: &nodeForSlot,
                seen: &seen,
                externallyWoken: &externallyWoken
            )
        }
    }

    /// Returns the store slot for `node`, copies dynamic-body authoring state node→store, and performs
    /// this step's integration.
    ///
    /// The component stays the authoring copy: gravity/forces/impulses are drained through
    /// ``RigidBodyComponent/integrateVelocity(gravity:inverseInertia:deltaTime:)`` (which mutates the
    /// component velocity and clears its accumulators), damping and the velocity guardrail are applied,
    /// and the resulting post-integration velocity plus the integrated pose are written into the store
    /// so the solver runs entirely off the arrays. Sleeping, manual-transform, and simulation-disabled
    /// bodies keep their authored pose and get zeroed inverse mass/inertia (immovable to the solver),
    /// matching the prior per-entry `inverseMass(for:)`/`inverseInertia(for:)` guards. A manual-
    /// transform body still refreshes its manual pose via `updateManualTransform()`.
    private func syncBody(
        node: Node,
        body: RigidBodyComponent,
        collider: ColliderComponent,
        deltaTime: Float,
        seen: inout Set<ObjectIdentifier>,
        externallyWoken: inout Set<Int>
    ) -> Int {
        let slot = slot(for: node, seen: &seen)

        // Detect an out-of-solver wake: the store parked this slot last step but the component reports
        // awake now (host `wakeUp()`, `applyImpulse`, or manual transform re-enabling it). Its whole
        // previous-step island wakes with it (§8). A freshly allocated slot has no `.sleeping` flag, so
        // a brand-new awake body is not treated as a wake event.
        if store.flags[slot].contains(.sleeping), !body.isSleeping {
            externallyWoken.insert(slot)
        }

        // Flags reflect the component's live authoring state for this step.
        var flags: BodyFlags = [.dynamic]
        if body.isSimulationEnabled { flags.insert(.simulationEnabled) }
        if body.isSleeping { flags.insert(.sleeping) }
        if body.isManualTransformActive { flags.insert(.manualTransform) }
        if collider.isTrigger { flags.insert(.trigger) }
        store.flags[slot] = flags

        store.shape[slot] = worldCollisionShape(for: collider, on: node)
        store.colliderCenterOffset[slot] = collider.center
        store.material[slot] = collider.material
        store.mass[slot] = body.mass

        let solvable = body.bodyType == .dynamic
            && body.isSimulationEnabled
            && !body.isManualTransformActive
            && !body.isSleeping

        if solvable {
            store.inverseMass[slot] = 1 / max(body.mass, 0.0001)
            let localDiagonal = localInverseInertia(mass: body.mass, shape: collider.shape)
            store.localInverseInertiaDiagonal[slot] = localDiagonal
            let massProps = massProperties(mass: body.mass, shape: collider.shape, colliderCenter: collider.center)
            store.localInverseInertia[slot] = massProps.inverseInertia
            store.centerOfMassOffset[slot] = massProps.centerOfMassOffset

            // Drain external force/impulse into the store but do NOT integrate here: the TGS substep
            // loop integrates velocity and position, splitting gravity across substeps (§3a). The
            // instantaneous impulse is a one-shot velocity delta applied up front (it is not per-substep
            // continuous like force); the continuous force/torque and gravity are applied each substep.
            // The angular inverse inertia used to convert authored torque/angular-impulse is the local
            // tensor diagonal (identical to `localDiagonal` for simple shapes; the compound approximation
            // drops off-diagonal coupling for authored-torque only — contact torque uses the full tensor).
            let angularInverseInertia = diagonalOf(massProps.inverseInertia)
            let drained = body.drainAccumulators(inverseInertia: angularInverseInertia)
            store.gravityScale[slot] = body.gravityScale
            store.linearAcceleration[slot] = drained.linearAcceleration
            store.angularAcceleration[slot] = drained.angularAcceleration
            store.linearDamping[slot] = body.linearDamping
            store.angularDamping[slot] = body.angularDamping

            store.linearVelocity[slot] = body.linearVelocity + drained.linearImpulse
            store.angularVelocity[slot] = body.angularVelocity + drained.angularImpulse
            store.worldPosition[slot] = node.position
            store.orientation[slot] = node.orientation
        } else {
            if body.isManualTransformActive {
                body.updateManualTransform()
            }
            store.inverseMass[slot] = 0
            store.localInverseInertiaDiagonal[slot] = .zero
            store.localInverseInertia[slot] = zeroInertia
            store.centerOfMassOffset[slot] = .zero
            store.gravityScale[slot] = 0
            store.linearAcceleration[slot] = .zero
            store.angularAcceleration[slot] = .zero
            store.linearDamping[slot] = 0
            store.angularDamping[slot] = 0
            store.linearVelocity[slot] = body.linearVelocity
            store.angularVelocity[slot] = body.angularVelocity
            store.worldPosition[slot] = node.position
            store.orientation[slot] = node.orientation
        }

        store.worldInverseInertia[slot] = worldInverseInertia(
            local: store.localInverseInertia[slot],
            orientation: store.orientation[slot]
        )
        return slot
    }

    /// Returns the store slot for a static collider `node`, allocating one if needed, and copies its
    /// pose/shape/material into the store with zeroed inverse mass (immovable).
    private func syncStatic(
        node: Node,
        collider: ColliderComponent,
        seen: inout Set<ObjectIdentifier>
    ) -> Int {
        let slot = slot(for: node, seen: &seen)
        var flags: BodyFlags = [.simulationEnabled]
        if collider.isTrigger { flags.insert(.trigger) }
        store.flags[slot] = flags
        store.worldPosition[slot] = node.position
        store.orientation[slot] = node.orientation
        store.shape[slot] = worldCollisionShape(for: collider, on: node)
        store.colliderCenterOffset[slot] = collider.center
        store.material[slot] = collider.material
        store.linearVelocity[slot] = .zero
        store.angularVelocity[slot] = .zero
        store.inverseMass[slot] = 0
        store.localInverseInertiaDiagonal[slot] = .zero
        store.localInverseInertia[slot] = zeroInertia
        store.centerOfMassOffset[slot] = .zero
        store.worldInverseInertia[slot] = zeroInertia
        return slot
    }

    /// Converts any node-relative infinite plane into the world-space plane equation used by the
    /// dedicated dynamic-vs-plane path. Bounded convex shapes stay local and are transformed by the
    /// slot pose later in broadphase/narrowphase.
    private func worldCollisionShape(for collider: ColliderComponent, on node: Node) -> CollisionShape {
        guard case let .plane(normal, offset) = collider.shape else {
            return collider.shape
        }

        let localNormal = normal.normalized()
        guard localNormal.length() > 0 else {
            return collider.shape
        }
        let worldNormal = rotate(node.orientation, localNormal).normalized()
        let worldPoint = node.position + rotate(node.orientation, collider.center + localNormal * offset)
        return .plane(normal: worldNormal, offset: Vector3.dot(worldNormal, worldPoint))
    }

    private func slot(for node: Node, seen: inout Set<ObjectIdentifier>) -> Int {
        let id = ObjectIdentifier(node)
        seen.insert(id)
        if let handle = handleForNode[id], store.isValid(handle) {
            return Int(handle.index)
        }
        let handle = store.allocate()
        handleForNode[id] = handle
        return Int(handle.index)
    }

    /// Frees slots whose nodes did not appear this step and drops their node→handle mapping.
    private func pruneMissingBodies(seen: Set<ObjectIdentifier>) {
        var removedKeys: [ObjectIdentifier] = []
        for (id, handle) in handleForNode where !seen.contains(id) {
            if store.isValid(handle) {
                store.free(Int(handle.index))
            }
            removedKeys.append(id)
        }
        for id in removedKeys {
            handleForNode.removeValue(forKey: id)
        }
    }

    /// Writes solved state store→node/component and reconciles sleep state.
    ///
    /// Pose and velocity are written back only for awake, non-manual, simulation-enabled dynamic
    /// bodies — a sleeping/manual/disabled body's node transform was never moved by the solver, so it
    /// stays as authored. Sleep transitions decided this step are pushed to the component via its
    /// public `sleep()`/`wakeUp()` (which keep `isSleeping` and its zeroed transient motion consistent
    /// for hosts and tests), matching the prior in-place component mutation.
    private func syncOut(dynamicSlots: [Int], nodeForSlot: [Int: Node]) {
        for slot in dynamicSlots {
            guard let node = nodeForSlot[slot],
                  let body = node.getComponent(RigidBodyComponent.self) else { continue }
            let flags = store.flags[slot]
            guard flags.contains(.dynamic) else { continue }

            let storeSleeping = flags.contains(.sleeping)

            // Reconcile sleep state first so `sleep()`'s velocity reset does not get overwritten below.
            if storeSleeping, !body.isSleeping {
                body.sleep()
            } else if !storeSleeping, body.isSleeping {
                body.wakeUp()
            }

            guard flags.contains(.simulationEnabled),
                  !flags.contains(.manualTransform),
                  !storeSleeping else { continue }

            node.position = store.worldPosition[slot]
            node.orientation = store.orientation[slot]
            body.linearVelocity = store.linearVelocity[slot]
            body.angularVelocity = store.angularVelocity[slot]
        }
    }

    private func publishContacts(_ constraints: [ContactConstraint], nodeForSlot: [Int: Node], scene: Scene) {
        for constraint in constraints {
            guard let nodeA = nodeForSlot[constraint.a] else { continue }
            // The other participant is the dynamic partner or the static collider, mapped slot→node
            // once here (never inside the solve). This matches the prior `b?.node ?? eventOtherNode`.
            let nodeB = constraint.eventOtherSlot.flatMap { nodeForSlot[$0] }
            contactEvents.append(PhysicsContactEvent(
                bodyNodeID: ObjectIdentifier(nodeA),
                otherNodeID: nodeB.map(ObjectIdentifier.init),
                point: constraint.eventPoint,
                normal: constraint.normal,
                penetrationDepth: constraint.eventPenetration
            ))

            // Publish to the scene's contact channel so decoupled consumers (e.g. destructibility)
            // can react without depending on the physics module. The impact strength is the total normal
            // impulse the contact delivered across all substeps (Box2D v3 `totalNormalImpulse`), not the
            // final resting impulse — a hard hit stopped over the step reads its full magnitude.
            let impulse = constraint.points.reduce(Float(0)) { $0 + $1.totalNormalImpulse }
            scene.publishContact(ContactEvent(
                nodeA: nodeA,
                nodeB: nodeB,
                point: constraint.eventPoint,
                normal: constraint.normal,
                penetration: constraint.eventPenetration,
                impulse: impulse
            ))
        }
    }

    private var zeroInertia: simd_float3x3 { simd_float3x3(diagonal: simd_float3(0, 0, 0)) }

    private func isSolvable(_ slot: Int) -> Bool {
        let flags = store.flags[slot]
        return flags.contains(.dynamic)
            && flags.contains(.simulationEnabled)
            && !flags.contains(.manualTransform)
            && !flags.contains(.sleeping)
    }

    // MARK: - Constraint building

    /// Builds this step's contact constraints. Infinite planes keep their dedicated per-dynamic loop
    /// (they cannot be hashed); every other pair — dynamic-dynamic and dynamic-vs-box/convex/sphere-
    /// static — is found by a uniform spatial-hash broadphase over the world AABBs, which turns the
    /// former O(n²) dynamic loop and O(n·m) dynamic-vs-static loop into work proportional to actual
    /// spatial overlap.
    ///
    /// Determinism: the broadphase emits its candidate pairs in a fixed slot-sorted order (see
    /// ``candidatePairs(hashableSlots:)``), so the constraint list — and therefore the sequential-
    /// impulse solve — is reproducible run-to-run for an identical scene.
    private func buildConstraints(
        dynamicSlots: [Int],
        staticSlots: [Int],
        contactedSlots: inout Set<Int>,
        stableRestingSlots: inout Set<Int>,
        islands: inout IslandForest
    ) -> [ContactConstraint] {
        var constraints: [ContactConstraint] = []

        // Infinite planes cannot be hashed (unbounded AABB), so they keep the dedicated per-dynamic
        // loop: correct and cheaper than routing through SAT. Planes are few (typically one ground).
        for staticSlot in staticSlots where !store.flags[staticSlot].contains(.trigger) {
            guard case let .plane(normal, offset) = store.shape[staticSlot] else { continue }
            let planeNormal = normal.normalized()
            for slot in dynamicSlots where isSolvable(slot) {
                emitPlaneConstraints(
                    slot, normal: planeNormal, offset: offset, staticSlot: staticSlot,
                    into: &constraints,
                    contactedSlots: &contactedSlots, stableRestingSlots: &stableRestingSlots
                )
            }
        }

        // Hashable slots: every dynamic body plus every non-plane static collider. Their world AABBs are
        // computed once here (moved out of the old pair loop) and stored on the SoA scratch. Only an
        // *awake* (solvable) dynamic body can generate a new active contact this step — a sleeping body
        // is unmoving and a sleeping-sleeping or sleeping-static pair yields no constraint — so track the
        // awake count and skip the whole broadphase when a scene has fully settled (its bodies re-solve
        // only when the wake path reactivates them). This keeps a parked pile as cheap as the pre-0d
        // sleeping cull made it, while the hash pays off once bodies are actually in motion.
        var hashableSlots: [Int] = []
        hashableSlots.reserveCapacity(dynamicSlots.count + staticSlots.count)
        var awakeDynamicCount = 0
        for slot in dynamicSlots {
            store.worldAABB[slot] = worldBounds(slot)
            hashableSlots.append(slot)
            if isSolvable(slot) { awakeDynamicCount += 1 }
        }
        var meshSlots: [Int] = []
        for slot in staticSlots where !isPlaneShape(store.shape[slot]) {
            store.worldAABB[slot] = worldBounds(slot)
            // A triangle mesh is usually large (terrain, a room): hashing it would floor the grid cell to
            // its extent. Like planes, meshes get a dedicated per-dynamic loop instead.
            if isTriangleMesh(store.shape[slot]) {
                meshSlots.append(slot)
            } else {
                hashableSlots.append(slot)
            }
        }

        for meshSlot in meshSlots where !store.flags[meshSlot].contains(.trigger) {
            for slot in dynamicSlots
            where isSolvable(slot) && boundsOverlap(store.worldAABB[slot], store.worldAABB[meshSlot]) {
                emitMeshConstraints(
                    slot, meshSlot, into: &constraints,
                    contactedSlots: &contactedSlots, stableRestingSlots: &stableRestingSlots
                )
            }
        }

        guard hashableSlots.count > 1, awakeDynamicCount > 0 else { return constraints }

        // Broadphase pair source: the spatial hash for spread scenes, the trivial all-pairs loop for
        // dense piles (see `broadphaseStrategy`). Both feed the same per-pair narrowphase dispatch in a
        // deterministic slot order, so the resulting constraint order is reproducible either way.
        switch broadphaseStrategy(hashableSlots: hashableSlots) {
        case .allPairs:
            // Inline all-pairs over slot-ordered candidates. `hashableSlots` lists dynamic slots (in
            // slot/tree order) then statics; a pair is `(min, max)` by slot, matching the hash path.
            let count = hashableSlots.count
            for i in 0..<count {
                let first = hashableSlots[i]
                let firstSolvable = isSolvable(first)
                for j in (i + 1)..<count {
                    let second = hashableSlots[j]
                    guard firstSolvable || isSolvable(second) else { continue }
                    let a = min(first, second)
                    let b = max(first, second)
                    processCandidatePair(
                        a, b, constraints: &constraints,
                        contactedSlots: &contactedSlots, stableRestingSlots: &stableRestingSlots,
                        islands: &islands
                    )
                }
            }
        case .spatialHash:
            for pair in candidatePairs(hashableSlots: hashableSlots) {
                processCandidatePair(
                    pair.a, pair.b, constraints: &constraints,
                    contactedSlots: &contactedSlots, stableRestingSlots: &stableRestingSlots,
                    islands: &islands
                )
            }
        }

        return constraints
    }

    /// Exact-overlap test + narrowphase dispatch for one broadphase candidate pair `(first < second)`.
    /// Shared by the hash and all-pairs paths so both build identical constraints in the same order.
    private func processCandidatePair(
        _ first: Int,
        _ second: Int,
        constraints: inout [ContactConstraint],
        contactedSlots: inout Set<Int>,
        stableRestingSlots: inout Set<Int>,
        islands: inout IslandForest
    ) {
        guard boundsOverlap(store.worldAABB[first], store.worldAABB[second]) else { return }

        let firstDynamic = store.flags[first].contains(.dynamic)
        let secondDynamic = store.flags[second].contains(.dynamic)

        if firstDynamic, secondDynamic {
            let madeContact = emitDynamicConstraints(
                first, second, into: &constraints,
                contactedSlots: &contactedSlots, stableRestingSlots: &stableRestingSlots
            )
            // A confirmed dynamic-dynamic contact unions the two bodies into one island (§6).
            if madeContact { islands.union(first, second) }
        } else {
            // Exactly one side is dynamic (static-static pairs are dropped upstream). The dynamic slot
            // must be `a` so the static stays an immovable body B in the narrowphase.
            let dynamicSlot = firstDynamic ? first : second
            let staticSlot = firstDynamic ? second : first
            guard isSolvable(dynamicSlot), !store.flags[staticSlot].contains(.trigger) else { return }
            // Dynamic-vs-static does NOT union: the static is an anchor, not an island mate (§6).
            emitStaticConstraints(
                dynamicSlot, staticSlot, into: &constraints,
                contactedSlots: &contactedSlots, stableRestingSlots: &stableRestingSlots
            )
        }
    }

    private enum BroadphaseStrategy { case allPairs, spatialHash }

    /// Chooses the broadphase pair source for this step from a cheap density estimate, without binning.
    ///
    /// The grid's asymptotic win comes from low cell occupancy (spread debris ≈ 1 body per cell → ~n
    /// candidate pairs). When bodies are packed many-to-a-cell, the same-cell and 13-neighbour scan does
    /// occupancy²-scale work with a much higher per-op constant than the pre-0d trivial all-pairs AABB
    /// cull, which at these body counts is genuinely cheap for a compact pile. So when the *estimated*
    /// average occupancy is not close to 1, this returns `.allPairs` — never a regression on a dense
    /// pile, and the grid keeps its clean win where it belongs (spread scenes, the destruction workload).
    ///
    /// The estimate is `n · cellVolume / unionVolume` (bodies × cell size ÷ the volume they span), a
    /// single O(n) pass over the AABBs — far cheaper than binning + sorting only to discover the scene is
    /// dense and throw the grid away.
    private func broadphaseStrategy(hashableSlots: [Int]) -> BroadphaseStrategy {
        let cellSize = broadphaseGridCellSize(for: hashableSlots)

        var unionMin = store.worldAABB[hashableSlots[0]].min
        var unionMax = store.worldAABB[hashableSlots[0]].max
        for slot in hashableSlots {
            let bounds = store.worldAABB[slot]
            unionMin = Vector3(min(unionMin.x, bounds.min.x), min(unionMin.y, bounds.min.y), min(unionMin.z, bounds.min.z))
            unionMax = Vector3(max(unionMax.x, bounds.max.x), max(unionMax.y, bounds.max.y), max(unionMax.z, bounds.max.z))
        }
        let span = unionMax - unionMin
        // Cells across the union along each axis (at least one), i.e. the grid's occupied-cell ceiling.
        let cellsX = max(1, span.x / cellSize)
        let cellsY = max(1, span.y / cellSize)
        let cellsZ = max(1, span.z / cellSize)
        let cellCount = cellsX * cellsY * cellsZ
        let estimatedOccupancy = Float(hashableSlots.count) / cellCount
        // >~2 bodies per cell on average → compact enough that all-pairs beats the grid's constants.
        return estimatedOccupancy > 2 ? .allPairs : .spatialHash
    }

    /// The grid cell size: the tuning cell size floored by the largest body AABB extent so the
    /// 27-neighbourhood query can never miss an overlap. Shared by the strategy estimate and the bin.
    private func broadphaseGridCellSize(for hashableSlots: [Int]) -> Float {
        max(broadphaseCellSize(for: hashableSlots), largestExtent(hashableSlots))
    }

    /// Emits the grid's deterministic, non-duplicated candidate pairs. Bins every hashable body into the
    /// uniform grid (one entry per body, its min-corner cell — single-cell insertion means a body appears
    /// in exactly one cell), sorts to group co-residents into contiguous cell runs, then scans each cell
    /// against the forward half of its neighbourhood so every unordered adjacent-cell pair is visited
    /// exactly once with no dedup pass. Only pairs touching an awake (solvable) dynamic are emitted (a
    /// sleeping-sleeping or sleeping-static pair yields no constraint). The list is slot-sorted so
    /// narrowphase — and thus the accumulated-impulse solve — is reproducible (determinism §4).
    ///
    /// - Performance: `cellEntries`, `cellRange`, and `candidateList` are reused across steps and cleared
    ///   with `removeAll(keepingCapacity:)`, so the grid runs with no per-step heap traffic (hot-path
    ///   allocation rule).
    private func candidatePairs(hashableSlots: [Int]) -> [SlotPair] {
        let inverseCellSize = 1 / broadphaseGridCellSize(for: hashableSlots)

        cellEntries.removeAll(keepingCapacity: true)
        cellRange.removeAll(keepingCapacity: true)
        candidateList.removeAll(keepingCapacity: true)

        for slot in hashableSlots {
            let bounds = store.worldAABB[slot]
            let cx = Int32((bounds.min.x * inverseCellSize).rounded(.down))
            let cy = Int32((bounds.min.y * inverseCellSize).rounded(.down))
            let cz = Int32((bounds.min.z * inverseCellSize).rounded(.down))
            cellEntries.append((packCell(cx, cy, cz), Int32(slot)))
        }
        cellEntries.sort { $0.cell != $1.cell ? $0.cell < $1.cell : $0.slot < $1.slot }

        let entryCount = cellEntries.count
        var indexStart = 0
        while indexStart < entryCount {
            var indexEnd = indexStart + 1
            let cell = cellEntries[indexStart].cell
            while indexEnd < entryCount && cellEntries[indexEnd].cell == cell { indexEnd += 1 }
            cellRange[cell] = indexStart..<indexEnd
            indexStart = indexEnd
        }

        let forwardNeighbours = Self.forwardNeighbourOffsets

        var runStart = 0
        while runStart < entryCount {
            var runEnd = runStart + 1
            let cell = cellEntries[runStart].cell
            while runEnd < entryCount && cellEntries[runEnd].cell == cell { runEnd += 1 }
            let (cx, cy, cz) = unpackCell(cell)

            // Same-cell pairs (i < j → slot-ascending, no dedup).
            for i in runStart..<runEnd {
                let first = Int(cellEntries[i].slot)
                let firstSolvable = isSolvable(first)
                for j in (i + 1)..<runEnd {
                    let second = Int(cellEntries[j].slot)
                    guard firstSolvable || isSolvable(second) else { continue }
                    appendCandidate(first, second)
                }
            }

            // Cross-cell pairs against the forward-half neighbourhood.
            for offset in forwardNeighbours {
                guard let neighbourRange = cellRange[packCell(cx + offset.0, cy + offset.1, cz + offset.2)] else { continue }
                for i in runStart..<runEnd {
                    let first = Int(cellEntries[i].slot)
                    let firstSolvable = isSolvable(first)
                    for k in neighbourRange {
                        let second = Int(cellEntries[k].slot)
                        guard firstSolvable || isSolvable(second) else { continue }
                        appendCandidate(first, second)
                    }
                }
            }
            runStart = runEnd
        }

        candidateList.sort { $0.a != $1.a ? $0.a < $1.a : $0.b < $1.b }
        return candidateList
    }

    /// Appends an ordered `(min, max)` slot pair to the candidate list.
    private func appendCandidate(_ x: Int, _ y: Int) {
        candidateList.append(x < y ? SlotPair(a: x, b: y) : SlotPair(a: y, b: x))
    }

    /// The largest world-AABB extent over `hashableSlots`, used to floor the cell size so the
    /// 27-neighbourhood query can never miss an overlap.
    private func largestExtent(_ hashableSlots: [Int]) -> Float {
        var largest: Float = 0
        for slot in hashableSlots {
            let bounds = store.worldAABB[slot]
            let size = bounds.max - bounds.min
            largest = max(largest, max(size.x, max(size.y, size.z)))
        }
        return largest
    }

    /// The 13 forward-half neighbour offsets: for each unordered pair of adjacent cells, exactly one of
    /// the two visits the other, so cross-cell candidate pairs are generated once without a dedup pass.
    private static let forwardNeighbourOffsets: [(Int32, Int32, Int32)] = [
        (1, 0, 0), (-1, 1, 0), (0, 1, 0), (1, 1, 0),
        (-1, -1, 1), (0, -1, 1), (1, -1, 1),
        (-1, 0, 1), (0, 0, 1), (1, 0, 1),
        (-1, 1, 1), (0, 1, 1), (1, 1, 1)
    ]

    /// Packs an integer cell coordinate into a single `Int64` key. Each axis is offset into a
    /// non-negative range and given 21 bits (±1,048,575 cells ≈ a very large world at any sane cell
    /// size), so distinct cells never collide.
    private func packCell(_ x: Int32, _ y: Int32, _ z: Int32) -> Int64 {
        let bias: Int64 = 1 << 20
        let px = (Int64(x) + bias) & 0x1F_FFFF
        let py = (Int64(y) + bias) & 0x1F_FFFF
        let pz = (Int64(z) + bias) & 0x1F_FFFF
        return (px << 42) | (py << 21) | pz
    }

    /// Inverse of ``packCell``.
    private func unpackCell(_ packed: Int64) -> (Int32, Int32, Int32) {
        let bias: Int64 = 1 << 20
        let x = ((packed >> 42) & 0x1F_FFFF) - bias
        let y = ((packed >> 21) & 0x1F_FFFF) - bias
        let z = (packed & 0x1F_FFFF) - bias
        return (Int32(x), Int32(y), Int32(z))
    }

    /// The broadphase cell size for this step: the pinned `settings.broadphaseCellSize` when positive,
    /// otherwise `2×` the median max-extent of the dynamic bodies present (the "twice the average object
    /// size" heuristic), clamped to a small positive floor so a degenerate all-zero-extent scene never
    /// divides by ~0.
    private func broadphaseCellSize(for hashableSlots: [Int]) -> Float {
        if settings.broadphaseCellSize > 0 { return settings.broadphaseCellSize }

        var extents: [Float] = []
        extents.reserveCapacity(hashableSlots.count)
        for slot in hashableSlots where store.flags[slot].contains(.dynamic) {
            let bounds = store.worldAABB[slot]
            let size = bounds.max - bounds.min
            extents.append(max(size.x, max(size.y, size.z)))
        }
        let floor: Float = 0.5
        guard !extents.isEmpty else { return floor }
        extents.sort()
        let median = extents[extents.count / 2]
        return max(floor, median * 2)
    }

    private func isPlaneShape(_ shape: CollisionShape) -> Bool {
        if case .plane = shape { return true }
        return false
    }

    private func isTriangleMesh(_ shape: CollisionShape) -> Bool {
        if case .triangleMesh = shape { return true }
        return false
    }

    private func isCapsule(_ shape: CollisionShape) -> Bool {
        if case .capsule = shape { return true }
        return false
    }

    /// Wakes every dynamic member of the previous-step island of each slot in `slots`, restoring a
    /// solvable inverse mass/inertia so the whole group integrates and re-solves together this step.
    /// Used by both the external-wake path (§8, at sync-in) and the impact-wake path (mid-narrowphase).
    private func wakePreviousIslands(of slots: Set<Int>) {
        guard !slots.isEmpty, !previousIslandForHandle.isEmpty else { return }
        var islandsToWake = Set<Int>()
        for slot in slots {
            guard let handle = store.handle(at: slot),
                  let island = previousIslandForHandle[handle] else { continue }
            islandsToWake.insert(island)
        }
        guard !islandsToWake.isEmpty else { return }
        for (handle, island) in previousIslandForHandle where islandsToWake.contains(island) {
            guard store.isValid(handle) else { continue }
            let slot = Int(handle.index)
            if store.flags[slot].contains(.sleeping) { wake(slot) }
        }
    }

    /// World-space axis-aligned bounds of a collider, for broadphase culling. A compound's bounds are
    /// the **union** of its children's world AABBs (Phase B1 §3).
    private func worldBounds(_ slot: Int) -> (min: Vector3, max: Vector3) {
        if case let .compound(children) = store.shape[slot] {
            let center = colliderWorldCenter(slot)
            let axes = boxAxes(slot)
            var union: (min: Vector3, max: Vector3)?
            for child in children where isConvexChildShape(child.shape) {
                let childCenter = center + axes.x * child.center.x + axes.y * child.center.y + axes.z * child.center.z
                let bounds = childShapeBounds(child.shape, center: childCenter, axes: axes)
                union = union.map { unionBounds($0, bounds) } ?? bounds
            }
            return union ?? (center, center)
        }
        return childShapeBounds(store.shape[slot], center: colliderWorldCenter(slot), axes: boxAxes(slot))
    }

    /// World-space AABB of a single convex shape placed at `center` with world basis `axes`. Shared by
    /// the whole-body broadphase and the per-child compound bounds. Plane/compound return a point bound
    /// (they never reach here as a compound child).
    private func childShapeBounds(
        _ shape: CollisionShape,
        center: Vector3,
        axes: (x: Vector3, y: Vector3, z: Vector3)
    ) -> (min: Vector3, max: Vector3) {
        switch shape {
        case let .sphere(radius):
            let r = max(0, radius)
            return (center - Vector3(r, r, r), center + Vector3(r, r, r))
        case let .box(size):
            let half = absVector(size) * 0.5
            return orientedBoxBounds(center: center, halfExtents: half, axes: axes)
        case let .convexHull(hull):
            var union: (min: Vector3, max: Vector3)?
            for vertex in hull.vertices {
                let world = center + axes.x * vertex.x + axes.y * vertex.y + axes.z * vertex.z
                let point = (min: world, max: world)
                union = union.map { unionBounds($0, point) } ?? point
            }
            return union ?? (center, center)
        case .capsule:
            guard let core = shape.roundedCore else { return (center, center) }
            let top = center + axes.y * core.end.y
            let bottom = center + axes.y * core.start.y
            let r = Vector3(core.radius, core.radius, core.radius)
            return unionBounds((top - r, top + r), (bottom - r, bottom + r))
        case let .triangleMesh(mesh):
            let bounds = mesh.localBounds
            let localCenter = (bounds.minimum + bounds.maximum) * 0.5
            let half = (bounds.maximum - bounds.minimum) * 0.5
            let worldCenter = center + axes.x * localCenter.x + axes.y * localCenter.y + axes.z * localCenter.z
            return orientedBoxBounds(center: worldCenter, halfExtents: half.vector3, axes: axes)
        case .plane, .compound:
            return (center, center)
        }
    }

    /// World AABB of an oriented box (center + half-extents projected along each world axis).
    private func orientedBoxBounds(
        center: Vector3,
        halfExtents: Vector3,
        axes: (x: Vector3, y: Vector3, z: Vector3)
    ) -> (min: Vector3, max: Vector3) {
        let extent = Vector3(
            abs(axes.x.x) * halfExtents.x + abs(axes.y.x) * halfExtents.y + abs(axes.z.x) * halfExtents.z,
            abs(axes.x.y) * halfExtents.x + abs(axes.y.y) * halfExtents.y + abs(axes.z.y) * halfExtents.z,
            abs(axes.x.z) * halfExtents.x + abs(axes.y.z) * halfExtents.y + abs(axes.z.z) * halfExtents.z
        )
        return (center - extent, center + extent)
    }

    private func unionBounds(
        _ a: (min: Vector3, max: Vector3),
        _ b: (min: Vector3, max: Vector3)
    ) -> (min: Vector3, max: Vector3) {
        (
            Vector3(min(a.min.x, b.min.x), min(a.min.y, b.min.y), min(a.min.z, b.min.z)),
            Vector3(max(a.max.x, b.max.x), max(a.max.y, b.max.y), max(a.max.z, b.max.z))
        )
    }

    /// Whether a compound child shape is a supported convex primitive (nested compound and plane are
    /// ignored per ``CompoundChild``).
    private func isConvexChildShape(_ shape: CollisionShape) -> Bool {
        switch shape {
        case .sphere, .box, .convexHull: return true
        case .plane, .compound, .capsule, .triangleMesh: return false
        }
    }

    private func boundsOverlap(_ a: (min: Vector3, max: Vector3), _ b: (min: Vector3, max: Vector3)) -> Bool {
        a.min.x <= b.max.x && a.max.x >= b.min.x
            && a.min.y <= b.max.y && a.max.y >= b.min.y
            && a.min.z <= b.max.z && a.max.z >= b.min.z
    }

    /// Builds this dynamic-vs-infinite-plane contact constraint(s) and appends them to `constraints`.
    /// A compound expands to one plane sub-contact per child that penetrates the plane, each keyed by
    /// its child index (Phase B1 §4–5); a simple body emits a single constraint (unchanged behaviour).
    private func emitPlaneConstraints(
        _ slot: Int,
        normal: Vector3,
        offset: Float,
        staticSlot: Int,
        into constraints: inout [ContactConstraint],
        contactedSlots: inout Set<Int>,
        stableRestingSlots: inout Set<Int>
    ) {
        guard normal.length() > 0 else { return }

        if case .compound = store.shape[slot] {
            for child in subColliders(slot) {
                guard let contact = planeContact(for: child, normal: normal, offset: offset) else { continue }
                appendPlaneSubContact(
                    slot: slot, staticSlot: staticSlot, childIndex: child.childIndex,
                    normal: normal, offset: offset, contact: contact, into: &constraints,
                    contactedSlots: &contactedSlots, stableRestingSlots: &stableRestingSlots
                )
            }
            return
        }

        guard let contact = planeContact(for: slot, normal: normal, offset: offset) else { return }
        appendPlaneSubContact(
            slot: slot, staticSlot: staticSlot, childIndex: -1,
            normal: normal, offset: offset, contact: contact, into: &constraints,
            contactedSlots: &contactedSlots, stableRestingSlots: &stableRestingSlots
        )
    }

    private func appendPlaneSubContact(
        slot: Int,
        staticSlot: Int,
        childIndex: Int32,
        normal: Vector3,
        offset: Float,
        contact: PlaneContact,
        into constraints: inout [ContactConstraint],
        contactedSlots: inout Set<Int>,
        stableRestingSlots: inout Set<Int>
    ) {
        contactedSlots.insert(slot)
        if contact.isStableRestingContact {
            stableRestingSlots.insert(slot)
        }

        let inverseMassA = store.inverseMass[slot]
        let inverseInertiaA = store.worldInverseInertia[slot]
        let material = combinedMaterial(store.material[slot], store.material[staticSlot])
        let points = makePointStates(
            a: slot, b: nil, normal: normal, points: contact.points,
            penetration: contact.penetration,
            aInverseMass: inverseMassA, bInverseMass: 0,
            aInverseInertia: inverseInertiaA, bInverseInertia: zeroInertia
        )
        constraints.append(ContactConstraint(
            a: slot, b: nil,
            key: ContactKey(a: handle(slot), b: handle(staticSlot), childA: childIndex, childB: -1),
            normal: normal, friction: material.friction,
            aInverseMass: inverseMassA, bInverseMass: 0,
            aInverseInertia: inverseInertiaA, bInverseInertia: zeroInertia,
            restitution: material.restitution, softness: staticSoftness,
            points: points, separation: .plane(offset: offset),
            eventOtherSlot: staticSlot,
            eventPoint: contact.point, eventPenetration: contact.penetration
        ))
    }

    /// Precomputes the per-point TGS solver data for a manifold: fixed anchors, effective normal mass,
    /// a stable two-axis friction basis, the base separation for anchor-tracked bias, and the pre-step
    /// approach speed for restitution. `normal` points toward body A (the push-A-out direction); for
    /// static contacts `b` is nil and the second body is treated as immovable. `penetration` is the
    /// contact's overlap depth (shared by every manifold point on the contact plane), so the base
    /// separation is `-penetration` with the anchor projection removed.
    private func makePointStates(
        a: Int,
        b: Int?,
        normal: Vector3,
        points: [Vector3],
        penetration: Float,
        aInverseMass: Float,
        bInverseMass: Float,
        aInverseInertia: simd_float3x3,
        bInverseInertia: simd_float3x3
    ) -> [ContactPointState] {
        let centerA = colliderWorldCenter(a)
        let centerB = b.map { colliderWorldCenter($0) }
        // Stable orthonormal tangent basis derived from the normal (smallest-component axis trick), not
        // from the contact's relative velocity — so it has a consistent cross-frame direction that both
        // warm-started friction impulses can carry along.
        let (tangent1, tangent2) = tangentBasis(for: normal)
        var states: [ContactPointState] = []
        states.reserveCapacity(points.count)

        for point in points {
            let radiusA = point - centerA
            let radiusB = centerB.map { point - $0 } ?? .zero
            let normalMass = invertedEffectiveMass(
                aInverseMass, bInverseMass, aInverseInertia, bInverseInertia,
                radiusA: radiusA, radiusB: radiusB, direction: normal
            )

            let velocityA = contactVelocity(a, radius: radiusA)
            let velocityB = b.map { contactVelocity($0, radius: radiusB) } ?? .zero
            let relative = velocityA - velocityB
            let approachSpeed = Vector3.dot(relative, normal)

            let tangentMass1 = invertedEffectiveMass(
                aInverseMass, bInverseMass, aInverseInertia, bInverseInertia,
                radiusA: radiusA, radiusB: radiusB, direction: tangent1
            )
            let tangentMass2 = invertedEffectiveMass(
                aInverseMass, bInverseMass, aInverseInertia, bInverseInertia,
                radiusA: radiusA, radiusB: radiusB, direction: tangent2
            )

            // baseSeparation removes the anchor projection so the substep loop can add back the current
            // (rotated) anchor offset to recover the live separation without re-detection.
            let baseSeparation = -penetration - Vector3.dot(radiusB - radiusA, normal)

            states.append(ContactPointState(
                point: point, radiusA: radiusA, radiusB: radiusB,
                baseSeparation: baseSeparation, normalMass: normalMass,
                tangent1: tangent1, tangent2: tangent2,
                tangentMass1: tangentMass1, tangentMass2: tangentMass2,
                relativeVelocity: approachSpeed
            ))
        }

        return states
    }

    /// Effective constraint mass along `direction`, already inverted for the impulse solve:
    /// `1 / (mA + mB + angular terms)` (Box2D v3 `cp->normalMass`). `0` when the K value is degenerate
    /// (two immovable bodies), so the point contributes no impulse.
    private func invertedEffectiveMass(
        _ aInverseMass: Float, _ bInverseMass: Float,
        _ aInverseInertia: simd_float3x3, _ bInverseInertia: simd_float3x3,
        radiusA: Vector3, radiusB: Vector3, direction: Vector3
    ) -> Float {
        let k = aInverseMass + bInverseMass
            + angularContactMass(aInverseInertia, radius: radiusA, direction: direction)
            + angularContactMass(bInverseInertia, radius: radiusB, direction: direction)
        return k > 0 ? 1 / k : 0
    }

    /// A stable orthonormal tangent basis `(t1, t2)` spanning the plane perpendicular to `normal`.
    /// Uses the smallest-normal-component axis to seed the first tangent (no velocity dependence), so
    /// the basis is reproducible frame to frame and both friction impulses warm-start cleanly.
    private func tangentBasis(for normal: Vector3) -> (Vector3, Vector3) {
        let n = normal.normalized()
        let seed: Vector3 = abs(n.x) <= abs(n.y) && abs(n.x) <= abs(n.z)
            ? Vector3(1, 0, 0)
            : (abs(n.y) <= abs(n.z) ? Vector3(0, 1, 0) : Vector3(0, 0, 1))
        var t1 = Vector3.cross(n, seed)
        let length = t1.length()
        t1 = length > 1e-6 ? t1 / length : Vector3(1, 0, 0)
        let t2 = Vector3.cross(n, t1)
        return (t1, t2)
    }

    /// Box2D v3 `b2MakeSoft(hertz, zeta, h)`: soft-constraint bias rate, mass scale, and impulse scale.
    /// `omega = 2π·hertz`; `biasRate = omega / (2ζ + h·omega)`; with `a2 = h·omega·(2ζ + h·omega)` and
    /// `a3 = 1/(1+a2)`, `massScale = a2·a3` and `impulseScale = a3` (so massScale + impulseScale == 1).
    private func makeSoft(hertz: Float, dampingRatio zeta: Float, h: Float) -> Softness {
        guard hertz > 0, h > 0 else { return Softness.rigid }
        let omega = 2 * Float.pi * hertz
        let a1 = 2 * zeta + h * omega
        let a2 = h * omega * a1
        let a3 = 1 / (1 + a2)
        return Softness(biasRate: omega / a1, massScale: a2 * a3, impulseScale: a3)
    }

    /// Unified dynamic-vs-static-collider contact for box, convex-hull, and sphere statics. The static
    /// slot is treated as an infinite-mass body B (`bInverseMass`/inertia already zero in the store), so
    /// the contact routes through the very same narrowphase used for dynamic pairs and therefore hits
    /// from any direction (side hits included). The constraint keeps `b == nil` so the solver never
    /// tries to move the static; the static slot is carried in the separation and event fields for
    /// penetration recompute and contact publishing.
    /// Builds this dynamic-vs-static contact constraint(s) and appends them to `constraints`. When
    /// either side is a **compound**, expands to per-child sub-pairs with an AABB pre-cull (a static
    /// compound routes through the same path as any static, Phase B1 §6). Each colliding sub-pair emits
    /// one constraint distinguished by child indices in the warm-start key.
    private func emitStaticConstraints(
        _ slot: Int,
        _ staticSlot: Int,
        into constraints: inout [ContactConstraint],
        contactedSlots: inout Set<Int>,
        stableRestingSlots: inout Set<Int>
    ) {
        // Fast path: neither side compound → single whole-body static contact (unchanged behaviour).
        if !isCompound(slot), !isCompound(staticSlot) {
            guard let contact = dynamicPairContact(slot, staticSlot) else { return }
            appendStaticSubContact(
                slot: slot, staticSlot: staticSlot, childA: -1, childB: -1,
                stableAligned: isStableStaticRestingContact(
                    aligned: isSlotAlignedWithSupport(slot, normal: -contact.normal),
                    firstToSecondNormal: contact.normal, points: contact.points
                ),
                contact: contact, into: &constraints,
                contactedSlots: &contactedSlots, stableRestingSlots: &stableRestingSlots
            )
            return
        }

        let childrenA = subColliders(slot)
        let childrenB = subColliders(staticSlot)
        for childA in childrenA {
            for childB in childrenB where boundsOverlap(childA.worldBounds, childB.worldBounds) {
                guard let contact = subPairContact(childA, childB) else { continue }
                appendStaticSubContact(
                    slot: slot, staticSlot: staticSlot, childA: childA.childIndex, childB: childB.childIndex,
                    stableAligned: isStableStaticRestingContact(
                        aligned: isChildAlignedWithSupport(childA, normal: -contact.normal),
                        firstToSecondNormal: contact.normal, points: contact.points
                    ),
                    contact: contact, into: &constraints,
                    contactedSlots: &contactedSlots, stableRestingSlots: &stableRestingSlots
                )
            }
        }
    }

    private func appendStaticSubContact(
        slot: Int,
        staticSlot: Int,
        childA: Int32,
        childB: Int32,
        stableAligned: Bool,
        contact: (normal: Vector3, penetration: Float, points: [Vector3]),
        into constraints: inout [ContactConstraint],
        contactedSlots: inout Set<Int>,
        stableRestingSlots: inout Set<Int>
    ) {
        contactedSlots.insert(slot)
        // Unlike the old top-face-only path (which always parked the body as a stable rest), the unified
        // path only marks a support-like contact: the normal must push the body up, the box/hull must be
        // face-aligned with it, and there must be a real (≥3-point) manifold — a body scraping a wall
        // (normal.y ≈ 0) is contacted but never parked, so it stays awake.
        if stableAligned {
            stableRestingSlots.insert(slot)
        }

        let inverseMassA = store.inverseMass[slot]
        let inverseInertiaA = store.worldInverseInertia[slot]
        // `contact.normal` points A→B (dynamic→static); negate so the constraint normal pushes A out.
        let normal = -contact.normal
        let material = combinedMaterial(store.material[slot], store.material[staticSlot])
        let points = makePointStates(
            a: slot, b: nil, normal: normal, points: contact.points,
            penetration: contact.penetration,
            aInverseMass: inverseMassA, bInverseMass: 0,
            aInverseInertia: inverseInertiaA, bInverseInertia: zeroInertia
        )
        constraints.append(ContactConstraint(
            a: slot, b: nil,
            key: ContactKey(a: handle(slot), b: handle(staticSlot), childA: childA, childB: childB),
            normal: normal, friction: material.friction,
            aInverseMass: inverseMassA, bInverseMass: 0,
            aInverseInertia: inverseInertiaA, bInverseInertia: zeroInertia,
            restitution: material.restitution, softness: staticSoftness,
            points: points, separation: .pair(other: staticSlot),
            eventOtherSlot: staticSlot,
            eventPoint: average(contact.points), eventPenetration: contact.penetration
        ))
    }

    /// Support-like test for parking a dynamic body resting on a static collider, mirroring the
    /// box-plane/dynamic-pair criteria: the push-A-out normal points upward (`normal.y > 0.5`), the
    /// body (or the resting compound child) is face-aligned with that normal, and the manifold has ≥3
    /// points. `firstToSecondNormal` points from the dynamic body toward the static (A→B). `aligned` is
    /// the caller's face-alignment result (slot-level for a simple body, child-level for a compound).
    private func isStableStaticRestingContact(
        aligned: Bool,
        firstToSecondNormal: Vector3,
        points: [Vector3]
    ) -> Bool {
        guard points.count >= 3 else { return false }
        guard (-firstToSecondNormal).y > 0.5 else { return false }
        return aligned
    }

    /// Whether a compound sub-collider's face is aligned (within tolerance) with `normal` (box axes for
    /// a box child, hull face normals for a hull child; a sphere child has no face to align).
    private func isChildAlignedWithSupport(_ child: ChildCollider, normal: Vector3) -> Bool {
        switch child.shape {
        case .box:
            guard let frame = boxFrame(for: child) else { return false }
            return isBoxAlignedWithSupport(frame: frame, normal: normal)
        case let .convexHull(hull):
            let axes = child.axes
            return hull.faces.contains { face in
                let worldNormal = nonZeroDirection(
                    axes.x * face.normal.x + axes.y * face.normal.y + axes.z * face.normal.z,
                    fallback: Vector3(0, 1, 0)
                )
                return abs(Vector3.dot(worldNormal, normal)) >= settings.stableRestingAxisAlignment
            }
        case .sphere, .plane, .compound, .capsule, .triangleMesh:
            return false
        }
    }

    /// Whether one of the dynamic slot's face normals is aligned (within tolerance) with `normal`. Uses
    /// the box axes for a box collider and the convex-hull face normals for a hull; other shapes (only
    /// spheres reach here, which have no face to align) are never treated as aligned.
    private func isSlotAlignedWithSupport(_ slot: Int, normal: Vector3) -> Bool {
        switch store.shape[slot] {
        case .box:
            guard let frame = boxFrame(slot) else { return false }
            return isBoxAlignedWithSupport(frame: frame, normal: normal)
        case let .convexHull(hull):
            let frame = convexFrame(slot, hull: hull)
            return frame.faceNormals.contains { faceNormal in
                abs(Vector3.dot(faceNormal, normal)) >= settings.stableRestingAxisAlignment
            }
        case .sphere, .plane, .compound, .capsule, .triangleMesh:
            // Compounds mark stable rest per resting child via `isChildAlignedWithSupport`; the whole
            // slot has no single face to align.
            return false
        }
    }

    /// Builds this pair's dynamic-dynamic contact constraint(s) and appends them to `constraints`.
    ///
    /// For a simple pair this is one constraint. When either side is a **compound**, the pair expands to
    /// per-child sub-pairs (compound×simple → one sub-pair per child; compound×compound → the cross
    /// product) each pre-culled by its child-AABB overlap, and every colliding sub-pair produces its own
    /// constraint distinguished by child indices in the warm-start key (Phase B1 §4–5). The TGS solver
    /// already handles multiple constraints between one body pair. Returns whether any contact was made
    /// (so the caller can union the island).
    @discardableResult
    private func emitDynamicConstraints(
        _ a: Int,
        _ b: Int,
        into constraints: inout [ContactConstraint],
        contactedSlots: inout Set<Int>,
        stableRestingSlots: inout Set<Int>
    ) -> Bool {
        guard !store.flags[a].contains(.trigger), !store.flags[b].contains(.trigger) else { return false }
        // Cheap pre-cull before the expensive narrowphase: two resting (sleeping/immovable) bodies can
        // neither move nor wake each other, so skip them entirely. A moving body vs a sleeper still
        // runs, so impacts continue to wake sleepers. This keeps a settled debris pile near-free.
        guard isSolvable(a) || isSolvable(b) else { return false }

        let inverseMassA = store.inverseMass[a]
        let inverseMassB = store.inverseMass[b]
        guard inverseMassA + inverseMassB > 0 else { return false }

        // Fast path: neither side is compound → single whole-body contact (unchanged behaviour).
        if !isCompound(a), !isCompound(b) {
            guard let contact = dynamicPairContact(a, b) else { return false }
            appendDynamicSubContact(
                a: a, b: b, childA: -1, childB: -1, contact: contact,
                into: &constraints, contactedSlots: &contactedSlots, stableRestingSlots: &stableRestingSlots
            )
            return true
        }

        // Compound expansion: cross-product of sub-colliders with a per-child AABB pre-cull.
        let childrenA = subColliders(a)
        let childrenB = subColliders(b)
        var madeContact = false
        for childA in childrenA {
            for childB in childrenB where boundsOverlap(childA.worldBounds, childB.worldBounds) {
                guard let contact = subPairContact(childA, childB) else { continue }
                appendDynamicSubContact(
                    a: a, b: b, childA: childA.childIndex, childB: childB.childIndex, contact: contact,
                    into: &constraints, contactedSlots: &contactedSlots, stableRestingSlots: &stableRestingSlots
                )
                madeContact = true
            }
        }
        return madeContact
    }

    /// Appends one dynamic-dynamic sub-contact constraint (child indices `-1` for a non-compound side)
    /// and folds its wake/contacted/stable-resting bookkeeping into the shared sets.
    private func appendDynamicSubContact(
        a: Int,
        b: Int,
        childA: Int32,
        childB: Int32,
        contact: (normal: Vector3, penetration: Float, points: [Vector3]),
        into constraints: inout [ContactConstraint],
        contactedSlots: inout Set<Int>,
        stableRestingSlots: inout Set<Int>
    ) {
        let wakeContact = BoxBoxContact(normal: contact.normal, penetration: contact.penetration, points: contact.points)
        wakeSleepingBodiesForContact(a, b, contact: wakeContact)

        contactedSlots.insert(a)
        contactedSlots.insert(b)
        markStableDynamicRestingContacts(a, b, contact: wakeContact, stableRestingSlots: &stableRestingSlots)

        // `contact.normal` points first(A)→second(B); the constraint normal pushes A out, away from B.
        let normal = -contact.normal
        let material = combinedMaterial(store.material[a], store.material[b])
        let inverseMassA = store.inverseMass[a]
        let inverseMassB = store.inverseMass[b]
        let inverseInertiaA = store.worldInverseInertia[a]
        let inverseInertiaB = store.worldInverseInertia[b]
        let points = makePointStates(
            a: a, b: b, normal: normal, points: contact.points,
            penetration: contact.penetration,
            aInverseMass: inverseMassA, bInverseMass: inverseMassB,
            aInverseInertia: inverseInertiaA, bInverseInertia: inverseInertiaB
        )
        constraints.append(ContactConstraint(
            a: a, b: b,
            key: ContactKey(a: handle(a), b: handle(b), childA: childA, childB: childB),
            normal: normal, friction: material.friction,
            aInverseMass: inverseMassA, bInverseMass: inverseMassB,
            aInverseInertia: inverseInertiaA, bInverseInertia: inverseInertiaB,
            restitution: material.restitution, softness: contactSoftness,
            points: points, separation: .pair(other: b),
            eventOtherSlot: b,
            eventPoint: average(contact.points), eventPenetration: contact.penetration
        ))
    }

    /// Narrow-phase for a dynamic pair: oriented SAT for box/box, AABB fallback otherwise. The
    /// returned normal points first(A)→second(B).
    private func dynamicPairContact(
        _ a: Int,
        _ b: Int
    ) -> (normal: Vector3, penetration: Float, points: [Vector3])? {
        if isCapsule(store.shape[a]) || isCapsule(store.shape[b]) {
            return roundedPairContact(subColliders(a)[0], subColliders(b)[0])
        }

        if isBox(store.shape[a]), isBox(store.shape[b]) {
            guard let contact = boxBoxContact(first: a, second: b) else { return nil }
            return (contact.normal, contact.penetration, contact.points)
        }

        // Any other polyhedron pair (convex-vs-convex, convex-vs-box) uses general SAT.
        if isPolyhedron(store.shape[a]), isPolyhedron(store.shape[b]),
           let frameA = polyhedronFrame(a),
           let frameB = polyhedronFrame(b) {
            return convexConvexContact(frameA, frameB)
        }

        let halfA = halfExtents(for: store.shape[a])
        let halfB = halfExtents(for: store.shape[b])
        guard hasVolume(halfA), hasVolume(halfB) else { return nil }

        let centerA = colliderWorldCenter(a)
        let centerB = colliderWorldCenter(b)
        let delta = centerB - centerA
        let overlap = Vector3(
            halfA.x + halfB.x - abs(delta.x),
            halfA.y + halfB.y - abs(delta.y),
            halfA.z + halfB.z - abs(delta.z)
        )
        guard overlap.x > 0, overlap.y > 0, overlap.z > 0 else { return nil }

        let contact = minimumPenetrationContact(delta: delta, overlap: overlap)
        let point = contactPointBetweenAABBs(
            firstCenter: centerA, firstHalf: halfA,
            secondCenter: centerB, secondHalf: halfB, normal: contact.normal
        )
        return (contact.normal, contact.penetration, [point])
    }

    private func colliderWorldCenter(_ slot: Int) -> Vector3 {
        store.worldPosition[slot] + rotatedLocalOffset(store.colliderCenterOffset[slot], slot: slot)
    }

    // MARK: - Compound narrowphase (sub-pair expansion)

    /// One sub-collider of a body for narrowphase: either the whole (non-compound) collider
    /// (`childIndex == -1`) or a specific compound child. Carries the world-space center, the body's
    /// world basis, and the convex shape, so a sub-pair's contact is computed with the same math as a
    /// whole-body pair. A child's world center = the body's collider world center + the body basis
    /// applied to the child's local `center` (no per-child rotation in B1).
    private struct ChildCollider {
        let slot: Int
        let childIndex: Int32
        let center: Vector3
        let axes: (x: Vector3, y: Vector3, z: Vector3)
        let shape: CollisionShape
        let worldBounds: (min: Vector3, max: Vector3)
    }

    /// The sub-colliders of a slot for narrowphase expansion: one entry per convex compound child, or a
    /// single whole-collider entry (`childIndex == -1`) for a non-compound shape.
    private func subColliders(_ slot: Int) -> [ChildCollider] {
        let axes = boxAxes(slot)
        let center = colliderWorldCenter(slot)
        guard case let .compound(children) = store.shape[slot] else {
            return [ChildCollider(
                slot: slot, childIndex: -1, center: center, axes: axes,
                shape: store.shape[slot], worldBounds: childShapeBounds(store.shape[slot], center: center, axes: axes)
            )]
        }
        var result: [ChildCollider] = []
        result.reserveCapacity(children.count)
        for index in children.indices where isConvexChildShape(children[index].shape) {
            let child = children[index]
            let childCenter = center + axes.x * child.center.x + axes.y * child.center.y + axes.z * child.center.z
            result.append(ChildCollider(
                slot: slot, childIndex: Int32(index), center: childCenter, axes: axes,
                shape: child.shape, worldBounds: childShapeBounds(child.shape, center: childCenter, axes: axes)
            ))
        }
        return result
    }

    private func isCompound(_ slot: Int) -> Bool {
        if case .compound = store.shape[slot] { return true }
        return false
    }

    /// Narrowphase between two sub-colliders. The returned normal points from `first` toward `second`
    /// (the whole-body convention). Mirrors ``dynamicPairContact`` but on explicit child frames.
    private func subPairContact(
        _ first: ChildCollider,
        _ second: ChildCollider
    ) -> (normal: Vector3, penetration: Float, points: [Vector3])? {
        if isCapsule(first.shape) || isCapsule(second.shape) {
            return roundedPairContact(first, second)
        }

        if isBox(first.shape), isBox(second.shape) {
            guard let a = boxFrame(for: first), let b = boxFrame(for: second),
                  let contact = boxBoxContact(first: a, second: b) else { return nil }
            return (contact.normal, contact.penetration, contact.points)
        }

        if isPolyhedron(first.shape), isPolyhedron(second.shape),
           let frameA = polyhedronFrame(for: first),
           let frameB = polyhedronFrame(for: second) {
            return convexConvexContact(frameA, frameB)
        }

        // AABB fallback for pairs involving a sphere.
        let halfA = halfExtents(for: first.shape)
        let halfB = halfExtents(for: second.shape)
        guard hasVolume(halfA), hasVolume(halfB) else { return nil }
        let delta = second.center - first.center
        let overlap = Vector3(
            halfA.x + halfB.x - abs(delta.x),
            halfA.y + halfB.y - abs(delta.y),
            halfA.z + halfB.z - abs(delta.z)
        )
        guard overlap.x > 0, overlap.y > 0, overlap.z > 0 else { return nil }
        let contact = minimumPenetrationContact(delta: delta, overlap: overlap)
        let point = contactPointBetweenAABBs(
            firstCenter: first.center, firstHalf: halfA,
            secondCenter: second.center, secondHalf: halfB, normal: contact.normal
        )
        return (contact.normal, contact.penetration, [point])
    }

    /// A box frame for a sub-collider (world center + body axes). `nil` if the shape is not a box.
    private func boxFrame(for child: ChildCollider) -> BoxFrame? {
        guard case let .box(size) = child.shape else { return nil }
        return BoxFrame(
            center: child.center, halfExtents: absVector(size) * 0.5,
            xAxis: child.axes.x, yAxis: child.axes.y, zAxis: child.axes.z
        )
    }

    /// A world-space polyhedron frame for a box/convex-hull sub-collider (world center + body axes).
    private func polyhedronFrame(for child: ChildCollider) -> PolyhedronFrame? {
        let center = child.center
        let axes = child.axes
        switch child.shape {
        case let .box(size):
            let half = absVector(size) * 0.5
            let frame = BoxFrame(center: center, halfExtents: half, xAxis: axes.x, yAxis: axes.y, zAxis: axes.z)
            return PolyhedronFrame(
                center: center,
                vertices: frame.vertices,
                faceNormals: [axes.x, -axes.x, axes.y, -axes.y, axes.z, -axes.z],
                facePoints: [
                    center + axes.x * half.x, center - axes.x * half.x,
                    center + axes.y * half.y, center - axes.y * half.y,
                    center + axes.z * half.z, center - axes.z * half.z
                ],
                edges: [axes.x, axes.y, axes.z]
            )
        case let .convexHull(hull):
            let vertices = hull.vertices.map { center + axes.x * $0.x + axes.y * $0.y + axes.z * $0.z }
            var faceNormals: [Vector3] = []
            var facePoints: [Vector3] = []
            var edges: [Vector3] = []
            for face in hull.faces {
                faceNormals.append(nonZeroDirection(
                    axes.x * face.normal.x + axes.y * face.normal.y + axes.z * face.normal.z,
                    fallback: Vector3(0, 1, 0)
                ))
                if let firstIndex = face.indices.first, firstIndex < vertices.count { facePoints.append(vertices[firstIndex]) }
                for index in face.indices.indices {
                    let start = face.indices[index]
                    let end = face.indices[(index + 1) % face.indices.count]
                    if start < vertices.count, end < vertices.count {
                        let edge = vertices[end] - vertices[start]
                        if edge.length() > 1e-5 { edges.append(edge) }
                    }
                }
            }
            guard faceNormals.count == facePoints.count, !vertices.isEmpty else { return nil }
            return PolyhedronFrame(
                center: center, vertices: vertices, faceNormals: faceNormals,
                facePoints: facePoints, edges: dedupedDirections(edges)
            )
        case .sphere, .plane, .compound, .capsule, .triangleMesh:
            return nil
        }
    }

    /// Plane contact for a single sub-collider (world center + body axes), mirroring ``planeContact``
    /// but on an explicit child frame. Used when a compound child rests on / hits an infinite plane.
    private func planeContact(
        for child: ChildCollider,
        normal: Vector3,
        offset: Float
    ) -> PlaneContact? {
        switch child.shape {
        case .box:
            guard let frame = boxFrame(for: child) else { return nil }
            return planeContactForVertices(
                frame.vertices, normal: normal, offset: offset,
                isAlignedWithSupport: isBoxAlignedWithSupport(frame: frame, normal: normal),
                fallbackSupport: { frame.supportPoint(along: -normal) }
            )
        case let .sphere(radius):
            let support = child.center - normal * max(0, radius)
            let signedDistance = Vector3.dot(normal, support) - offset
            guard signedDistance < 0 else { return nil }
            return PlaneContact(
                penetration: -signedDistance,
                points: [support - normal * signedDistance],
                isStableRestingContact: normal.y > 0.5
            )
        case let .convexHull(hull):
            let vertices = hull.vertices.map { child.center + child.axes.x * $0.x + child.axes.y * $0.y + child.axes.z * $0.z }
            let faceNormals = hull.faces.map { face in
                nonZeroDirection(
                    child.axes.x * face.normal.x + child.axes.y * face.normal.y + child.axes.z * face.normal.z,
                    fallback: Vector3(0, 1, 0)
                )
            }
            let aligned = faceNormals.contains { abs(Vector3.dot($0, normal)) >= settings.stableRestingAxisAlignment }
            return planeContactForVertices(
                vertices, normal: normal, offset: offset, isAlignedWithSupport: aligned,
                fallbackSupport: { ConvexFrame(vertices: vertices, faceNormals: faceNormals).supportPoint(along: -normal) }
            )
        case .plane, .compound, .capsule, .triangleMesh:
            // Capsules and meshes are never compound children; a whole capsule uses the slot path.
            return nil
        }
    }

    /// Shared vertex→plane manifold builder used by both box and convex-hull plane contacts (whole-body
    /// and per-child): deepest vertices within the adaptive tolerance projected onto the plane.
    private func planeContactForVertices(
        _ vertices: [Vector3],
        normal: Vector3,
        offset: Float,
        isAlignedWithSupport: Bool,
        fallbackSupport: () -> Vector3
    ) -> PlaneContact? {
        let vertexDistances = vertices.map { (vertex: $0, distance: Vector3.dot(normal, $0) - offset) }
        guard let minimumDistance = vertexDistances.map(\.distance).min(), minimumDistance < 0 else { return nil }
        let contactTolerance = isAlignedWithSupport
            ? settings.stableRestingContactTolerance
            : settings.activeContactTolerance
        let contactPoints = uniqueContactPoints(vertexDistances
            .filter { $0.distance <= minimumDistance + contactTolerance }
            .map { project($0.vertex, ontoPlaneNormal: normal, planeOffset: offset) })
        let points = contactPoints.isEmpty
            ? [project(fallbackSupport(), ontoPlaneNormal: normal, planeOffset: offset)]
            : reduceContactPoints(contactPoints, maximumCount: 4)
        return PlaneContact(
            penetration: -minimumDistance,
            points: points,
            isStableRestingContact: isStableBoxPlaneRest(
                normal: normal, isAlignedWithSupport: isAlignedWithSupport, contactPointCount: points.count
            )
        )
    }

    // MARK: - Capsule and triangle-mesh contacts

    /// A sphere or capsule core in world space: the segment between its cap centers and its radius.
    private typealias RoundedCore = (start: SIMD3<Float>, end: SIMD3<Float>, radius: Float)

    /// How much shallower another separating axis must be than a mesh triangle's own normal before a
    /// body is pushed along it. Favoring the face normal keeps bodies that slide across a flat mesh
    /// from catching on the internal edges between its triangles.
    private static let meshFaceNormalSlop: Float = 0.01

    private func worldRoundedCore(_ slot: Int) -> RoundedCore? {
        guard let core = store.shape[slot].roundedCore else { return nil }
        let center = colliderWorldCenter(slot).simdVector
        let up = boxAxes(slot).y.simdVector
        return (center + up * core.start.y, center + up * core.end.y, core.radius)
    }

    private func worldRoundedCore(_ child: ChildCollider) -> RoundedCore? {
        guard let core = child.shape.roundedCore else { return nil }
        let center = child.center.simdVector
        let up = child.axes.y.simdVector
        return (center + up * core.start.y, center + up * core.end.y, core.radius)
    }

    /// Whether a capsule's axis lies parallel to a contact plane within the resting alignment, so
    /// both caps belong in the manifold.
    private func isCapsuleAxisParallel(_ core: RoundedCore, to normal: SIMD3<Float>) -> Bool {
        let axis = core.end - core.start
        let length = simd_length(axis)
        guard length > 1e-6 else { return false }
        let alignment = settings.stableRestingAxisAlignment
        return abs(simd_dot(axis / length, normal)) <= (1 - alignment * alignment).squareRoot()
    }

    /// Capsule-vs-plane contact: each cap whose sphere is within tolerance of the deepest one, so a
    /// capsule lying on the plane rests on two points.
    private func capsulePlaneContact(for slot: Int, normal: Vector3, offset: Float) -> PlaneContact? {
        guard let core = worldRoundedCore(slot) else { return nil }
        let planeNormal = normal.simdVector
        let ends = [core.start, core.end]
        let separations = ends.map { simd_dot(planeNormal, $0) - offset - core.radius }
        guard let deepest = separations.min(), deepest < 0 else { return nil }
        let tolerance = isCapsuleAxisParallel(core, to: planeNormal)
            ? settings.stableRestingContactTolerance
            : settings.activeContactTolerance
        var points: [Vector3] = []
        for index in ends.indices where separations[index] <= deepest + tolerance {
            let end = ends[index]
            points.append((end - planeNormal * (simd_dot(planeNormal, end) - offset)).vector3)
        }
        return PlaneContact(
            penetration: -deepest,
            points: uniqueContactPoints(points),
            isStableRestingContact: normal.y > 0.5
        )
    }

    /// Contact between two sub-colliders where at least one is a capsule, from the shared collision
    /// kernels. The returned normal points first→second.
    private func roundedPairContact(
        _ first: ChildCollider,
        _ second: ChildCollider
    ) -> (normal: Vector3, penetration: Float, points: [Vector3])? {
        if let core = worldRoundedCore(first) {
            guard let contact = roundedContact(core, against: second) else { return nil }
            return ((-contact.normal).vector3, contact.depth, contact.points.map(\.vector3))
        }
        guard let core = worldRoundedCore(second), let contact = roundedContact(core, against: first) else {
            return nil
        }
        return (contact.normal.vector3, contact.depth, contact.points.map(\.vector3))
    }

    /// Penetration of a rounded core into a sphere, capsule, box, or convex-hull sub-collider, in
    /// world space, with its manifold. The normal pushes the core out of the target.
    private func roundedContact(
        _ core: RoundedCore,
        against target: ChildCollider
    ) -> (normal: SIMD3<Float>, depth: Float, points: [SIMD3<Float>])? {
        if let targetCore = worldRoundedCore(target) {
            guard let penetration = CollisionGeometry.penetration(
                segmentFrom: core.start, to: core.end, radius: core.radius,
                roundedFrom: targetCore.start, to: targetCore.end, targetRadius: targetCore.radius
            ) else { return nil }
            return (penetration.normal, penetration.depth, [penetration.point])
        }

        let polytope: CollisionPolytope
        switch target.shape {
        case let .box(size):
            polytope = .box(halfExtents: simd_abs(size.simdVector) * 0.5)
        case let .convexHull(hull):
            guard let hullPolytope = CollisionPolytope.hull(hull) else { return nil }
            polytope = hullPolytope
        case .sphere, .capsule, .plane, .compound, .triangleMesh:
            return nil
        }
        let rotation = simd_float3x3(target.axes.x.simdVector, target.axes.y.simdVector, target.axes.z.simdVector)
        let center = target.center.simdVector
        let start = rotation.transpose * (core.start - center)
        let end = rotation.transpose * (core.end - center)
        guard let penetration = CollisionGeometry.penetration(
            segmentFrom: start, to: end, radius: core.radius, polytope: polytope
        ) else { return nil }
        let points = roundedManifold((start, end, core.radius), penetration: penetration, polytope: polytope)
        return (rotation * penetration.normal, penetration.depth, points.map { rotation * $0 + center })
    }

    /// Manifold for a rounded core resting on a polytope or triangle face: both cap feet when the
    /// axis lies parallel to the face (or within the active tolerance) and each foot lands on the
    /// face; otherwise the single deepest point.
    private func roundedManifold(
        _ core: RoundedCore,
        penetration: CollisionPenetration,
        polytope: CollisionPolytope
    ) -> [SIMD3<Float>] {
        let normal = penetration.normal
        let top = polytope.projection(onto: normal).maximum
        let ends = [core.start, core.end]
        let separations = ends.map { simd_dot(normal, $0) - core.radius - top }
        guard let deepest = separations.min(), simd_distance_squared(core.start, core.end) > 1e-12 else {
            return [penetration.point]
        }
        let tolerance = isCapsuleAxisParallel(core, to: normal)
            ? settings.stableRestingContactTolerance
            : settings.activeContactTolerance
        var feet: [SIMD3<Float>] = []
        for index in ends.indices where separations[index] <= deepest + tolerance {
            let foot = ends[index] - normal * (simd_dot(normal, ends[index]) - top)
            if polytope.isOnSurface(foot, tolerance: 1e-3) { feet.append(foot) }
        }
        return feet.count == 2 ? feet : [penetration.point]
    }

    /// Builds a dynamic body's contacts with a static triangle mesh. Each triangle under a
    /// sub-collider's bounds that the sub-collider penetrates gives a contact; contacts whose normals
    /// agree within the resting alignment (adjacent coplanar triangles) merge into one manifold, so a
    /// body on a flat mesh gets the same single four-point constraint it gets on a box floor. A merged
    /// constraint is keyed by its lowest triangle ordinal, so warm starting follows the surface.
    private func emitMeshConstraints(
        _ slot: Int,
        _ meshSlot: Int,
        into constraints: inout [ContactConstraint],
        contactedSlots: inout Set<Int>,
        stableRestingSlots: inout Set<Int>
    ) {
        guard case let .triangleMesh(mesh) = store.shape[meshSlot] else { return }
        let axes = boxAxes(meshSlot)
        let rotation = simd_float3x3(axes.x.simdVector, axes.y.simdVector, axes.z.simdVector)
        let inverse = rotation.transpose
        let absoluteInverse = simd_float3x3(
            simd_abs(inverse.columns.0), simd_abs(inverse.columns.1), simd_abs(inverse.columns.2)
        )
        let center = colliderWorldCenter(meshSlot).simdVector

        for child in subColliders(slot) {
            let worldMinimum = child.worldBounds.min.simdVector
            let worldMaximum = child.worldBounds.max.simdVector
            let localCenter = inverse * ((worldMinimum + worldMaximum) * 0.5 - center)
            let localHalf = absoluteInverse * ((worldMaximum - worldMinimum) * 0.5)
            var manifolds: [(ordinal: Int, normal: Vector3, penetration: Float, points: [Vector3])] = []
            for ordinal in mesh.spatialIndex.triangleOrdinals(
                overlappingMinimum: localCenter - localHalf,
                maximum: localCenter + localHalf
            ) {
                let (a, b, c) = mesh.triangle(ordinal)
                guard let contact = triangleContact(
                    child, rotation * a + center, rotation * b + center, rotation * c + center
                ) else { continue }
                if let index = manifolds.firstIndex(where: {
                    Vector3.dot($0.normal, contact.normal) >= settings.stableRestingAxisAlignment
                }) {
                    manifolds[index].penetration = max(manifolds[index].penetration, contact.penetration)
                    manifolds[index].points += contact.points
                } else {
                    manifolds.append((ordinal, contact.normal, contact.penetration, contact.points))
                }
            }
            for manifold in manifolds {
                let points = reduceContactPoints(uniqueContactPoints(manifold.points), maximumCount: 4)
                let contact = (normal: manifold.normal, penetration: manifold.penetration, points: points)
                appendStaticSubContact(
                    slot: slot, staticSlot: meshSlot, childA: child.childIndex,
                    childB: Int32(clamping: manifold.ordinal),
                    stableAligned: isStableStaticRestingContact(
                        aligned: isChildAlignedWithSupport(child, normal: -contact.normal),
                        firstToSecondNormal: contact.normal, points: contact.points
                    ),
                    contact: contact, into: &constraints,
                    contactedSlots: &contactedSlots, stableRestingSlots: &stableRestingSlots
                )
            }
        }
    }

    /// Contact between a sub-collider and one world-space mesh triangle. The normal points from the
    /// sub-collider toward the triangle.
    private func triangleContact(
        _ child: ChildCollider,
        _ a: SIMD3<Float>,
        _ b: SIMD3<Float>,
        _ c: SIMD3<Float>
    ) -> (normal: Vector3, penetration: Float, points: [Vector3])? {
        guard let triangle = CollisionPolytope.triangle(a, b, c) else { return nil }
        if let core = worldRoundedCore(child) {
            guard let penetration = CollisionGeometry.penetration(
                segmentFrom: core.start, to: core.end, radius: core.radius, polytope: triangle
            ) else { return nil }
            let points = roundedManifold(core, penetration: penetration, polytope: triangle)
            return ((-penetration.normal).vector3, penetration.depth, points.map(\.vector3))
        }
        guard let frame = polyhedronFrame(for: child) else { return nil }
        return polyhedronTriangleContact(frame, triangle)
    }

    /// Separating-axis contact between a convex polyhedron (body A) and a two-sided triangle (B).
    ///
    /// Axes are the triangle normal (oriented to push the body back to the side its center is on),
    /// the polyhedron's face normals, and the edge cross products. The triangle normal is kept unless
    /// another axis overlaps by more than ``meshFaceNormalSlop`` less. A face contact's manifold is
    /// the body vertices within tolerance of the deepest whose foot lands on the triangle, plus the
    /// triangle corners inside the body; an edge contact uses one point between the supports.
    private func polyhedronTriangleContact(
        _ frame: PolyhedronFrame,
        _ triangle: CollisionPolytope
    ) -> (normal: Vector3, penetration: Float, points: [Vector3])? {
        let plane = triangle.planes[0]
        let bodyCenter = frame.center.simdVector
        let outward = plane.signedDistance(bodyCenter) >= 0 ? plane.normal : -plane.normal
        let planePosition = simd_dot(outward, triangle.vertices[0])
        let faceSupport = frame.support(along: outward.vector3)
        let faceDepth = planePosition - faceSupport.min
        guard faceDepth > 0 else { return nil }

        var axes = frame.faceNormals.map(\.simdVector)
        for edge in frame.edges {
            for triangleEdge in triangle.edgeDirections {
                let axis = simd_cross(edge.simdVector, triangleEdge)
                let length = simd_length(axis)
                if length > 1e-4 { axes.append(axis / length) }
            }
        }
        var otherDepth = Float.greatestFiniteMagnitude
        var otherNormal = -outward
        for axis in axes {
            let body = frame.support(along: axis.vector3)
            let projection = triangle.projection(onto: axis)
            // The smaller of the two pushes that separate the intervals. A flat triangle often projects
            // inside the body's interval, where the intervals' intersection length would understate it.
            let pushAlong = projection.maximum - body.min
            let pushAgainst = body.max - projection.minimum
            if pushAlong <= 0 || pushAgainst <= 0 { return nil }
            if pushAlong < otherDepth {
                otherDepth = pushAlong
                otherNormal = -axis
            }
            if pushAgainst < otherDepth {
                otherDepth = pushAgainst
                otherNormal = axis
            }
        }

        guard otherDepth < faceDepth - Self.meshFaceNormalSlop else {
            let aligned = frame.faceNormals.contains {
                abs(simd_dot($0.simdVector, outward)) >= settings.stableRestingAxisAlignment
            }
            let tolerance = aligned ? settings.stableRestingContactTolerance : settings.activeContactTolerance
            var points: [Vector3] = []
            for vertex in frame.vertices {
                let world = vertex.simdVector
                let distance = simd_dot(outward, world) - planePosition
                guard distance <= -faceDepth + tolerance else { continue }
                let foot = world - outward * distance
                if triangle.isOnSurface(foot, tolerance: 1e-3) { points.append(foot.vector3) }
            }
            for corner in triangle.vertices where frame.contains(corner.vector3, tolerance: 0.01) {
                points.append(corner.vector3)
            }
            let unique = uniqueContactPoints(points)
            let deepestPoint = frame.support(along: (-outward).vector3).point.simdVector
            let manifold = unique.isEmpty
                ? [(deepestPoint + outward * (faceDepth * 0.5)).vector3]
                : reduceContactPoints(unique, maximumCount: 4)
            return ((-outward).vector3, faceDepth, manifold)
        }

        let bodyPoint = frame.support(along: otherNormal.vector3).point.simdVector
        return (otherNormal.vector3, otherDepth, [(bodyPoint - otherNormal * (otherDepth * 0.5)).vector3])
    }

    // MARK: - TGS soft-constraint substepping solve

    /// Box2D v3 "Soft Step" substepping solve, reusing this step's single detection across every
    /// substep. Per substep: integrate velocity (gravity/force/damping split by `h`), warm-start with
    /// the accumulated impulses, solve the normal constraint with the soft bias against the analytically
    /// re-evaluated separation, integrate position deltas, then a relax pass (bias off) to remove the
    /// soft-pushout energy. A single restitution pass at the end bounces points whose pre-step approach
    /// speed exceeded the resting threshold. Two-axis friction is warm-started and solved in the relax
    /// pass (Box2D solves friction bias-free so it never fights the soft pushout).
    /// Box2D v3 runs 1 bias iteration + 1 relax iteration per substep. We run a couple extra Gauss-
    /// Seidel sweeps per substep so the manifold's normal impulses redistribute against friction torque
    /// within the substep (single-sweep left a shoved resting box mildly under-converged near zero
    /// tangential speed). Cheap relative to the narrowphase and keeps stacks/friction stable.
    private var biasIterations: Int { 4 }
    private var relaxIterations: Int { 2 }

    private func solveTGS(_ constraints: inout [ContactConstraint], dynamicSlots: [Int], deltaTime: Float) {
        let substepCount = max(1, settings.substepCount)
        let h = deltaTime / Float(substepCount)
        let invH = h > 0 ? 1 / h : 0

        // Seed warm-start impulses from last step and reset the per-body substep position deltas.
        for index in constraints.indices { seedWarmStart(&constraints[index]) }
        for slot in dynamicSlots {
            store.deltaPosition[slot] = .zero
            store.deltaRotation[slot] = .identity
        }

        for _ in 0..<substepCount {
            integrateVelocitiesSubstep(dynamicSlots, h: h)
            for index in constraints.indices { warmStartSubstep(&constraints[index]) }
            for _ in 0..<biasIterations {
                for index in constraints.indices {
                    solveContactSubstep(&constraints[index], useBias: true, invH: invH)
                }
            }
            integratePositionsSubstep(dynamicSlots, h: h)
            for _ in 0..<relaxIterations {
                for index in constraints.indices {
                    solveContactSubstep(&constraints[index], useBias: false, invH: invH)
                }
            }
        }

        for index in constraints.indices { applyRestitution(&constraints[index]) }

        // Fold the accumulated substep deltas back onto the store pose (single write, no per-substep
        // node touch), then clamp final velocities to the guardrail.
        for slot in dynamicSlots where isSolvable(slot) {
            store.worldPosition[slot] = store.worldPosition[slot] + store.deltaPosition[slot]
            store.orientation[slot] = normalizedComposition(store.deltaRotation[slot], store.orientation[slot])
            clampVelocities(slot)
        }
    }

    /// Substep velocity integration (§3a): apply gravity/force over `h` and Pade-approximated damping,
    /// matching Box2D v3's `b2IntegrateVelocitiesTask`.
    private func integrateVelocitiesSubstep(_ slots: [Int], h: Float) {
        for slot in slots where isSolvable(slot) {
            let linearDamping: Float = 1 / (1 + h * store.linearDamping[slot])
            let angularDamping: Float = 1 / (1 + h * store.angularDamping[slot])
            let linearDelta = store.linearAcceleration[slot] * h + gravity * (store.gravityScale[slot] * h)
            let angularDelta = store.angularAcceleration[slot] * h
            store.linearVelocity[slot] = (store.linearVelocity[slot] + linearDelta) * linearDamping
            store.angularVelocity[slot] = (store.angularVelocity[slot] + angularDelta) * angularDamping
        }
    }

    /// Substep position integration (§3d): clamp velocity to the guardrail (Box2D v3 clamps here, as a
    /// final constraint), then advance the accumulated position/rotation deltas by that velocity. Poses
    /// are not touched here — the anchors track separation against these deltas.
    private func integratePositionsSubstep(_ slots: [Int], h: Float) {
        for slot in slots where isSolvable(slot) {
            clampVelocities(slot)
            store.deltaPosition[slot] = store.deltaPosition[slot] + store.linearVelocity[slot] * h
            store.deltaRotation[slot] = integrateOrientation(
                orientation: store.deltaRotation[slot],
                angularVelocity: store.angularVelocity[slot],
                deltaTime: h
            )
        }
    }

    /// One TGS contact solve pass. With `useBias`, the normal constraint uses the soft bias against the
    /// analytically re-evaluated separation and friction is skipped; without bias (the relax pass) the
    /// normal constraint is rigid and the two-axis friction cone is solved. Friction solving only in the
    /// bias-free pass keeps it from fighting the soft pushout (Box2D v3 structure).
    private func solveContactSubstep(_ constraint: inout ContactConstraint, useBias: Bool, invH: Float) {
        let normal = constraint.normal
        let softness = constraint.softness
        let deltaP = relativeDeltaPosition(constraint)

        for index in constraint.points.indices where constraint.points[index].normalMass > 1e-9 {
            let point = constraint.points[index]

            // Current separation from the fixed anchors (rotated by each body's substep deltaRotation).
            // The raw geometric separation is used directly (Box2D v3): a resting contact sits at
            // separation ≈ 0 and the soft constraint finds equilibrium at a tiny penetration where the
            // bias balances gravity — that natural sag is the effective slop, so no offset is added here.
            let rotatedA = rotate(store.deltaRotation[constraint.a], point.radiusA)
            let rotatedB = constraint.b.map { rotate(store.deltaRotation[$0], point.radiusB) } ?? point.radiusB
            let separation = point.baseSeparation
                + Vector3.dot(deltaP + rotatedB - rotatedA, normal)

            var bias: Float = 0
            var massScale: Float = 1
            var impulseScale: Float = 0
            let normalSpeed = Vector3.dot(relativeVelocity(constraint, point), normal)
            if separation > 0 {
                // Speculative: bodies are still apart this substep — bias removes the closing gap only.
                bias = separation * invH
            } else if useBias {
                // Only push out the penetration that exceeds the slop (`penetrationSlop` is the allowed
                // resting overlap), clamped to the max bias/pushout speed. This keeps a resting stack
                // from jittering on the last fraction of a millimetre of overlap.
                let correctable = min(0, separation + settings.penetrationSlop)
                bias = max(softness.massScale * softness.biasRate * correctable, -settings.maximumPositionCorrection)
                massScale = softness.massScale
                impulseScale = softness.impulseScale
            }

            // `normal` points toward A (push-A-out); a closing contact has normalSpeed < 0, so the
            // impulse magnitude is `-(massScale·vn + bias)·mass` minus the decayed accumulated impulse.
            var delta = -point.normalMass * (massScale * normalSpeed + bias) - impulseScale * point.normalImpulse
            let updated = max(0, point.normalImpulse + delta)
            delta = updated - point.normalImpulse
            constraint.points[index].normalImpulse = updated
            // Accumulate every applied increment across substeps (Box2D v3 `totalNormalImpulse`): this is
            // the true impulse the contact delivered over the whole step (the impact magnitude published
            // to contact consumers and used as the restitution budget), not just the final resting value.
            constraint.points[index].totalNormalImpulse += delta
            applyConstraintImpulse(constraint, point, normal * delta)
        }

        guard !useBias, constraint.friction > 0 else { return }

        // Two-axis Coulomb friction (relax pass only), each axis clamped to the accumulated normal cone.
        for index in constraint.points.indices {
            let point = constraint.points[index]
            let limit = constraint.friction * point.normalImpulse
            guard limit > 0 else { continue }

            if point.tangentMass1 > 1e-9 {
                let speed = Vector3.dot(relativeVelocity(constraint, point), point.tangent1)
                var delta = -speed * point.tangentMass1
                let updated = clamp(point.tangentImpulse1 + delta, -limit, limit)
                delta = updated - point.tangentImpulse1
                constraint.points[index].tangentImpulse1 = updated
                applyConstraintImpulse(constraint, point, point.tangent1 * delta)
            }
            if point.tangentMass2 > 1e-9 {
                let speed = Vector3.dot(relativeVelocity(constraint, point), point.tangent2)
                var delta = -speed * point.tangentMass2
                let updated = clamp(point.tangentImpulse2 + delta, -limit, limit)
                delta = updated - point.tangentImpulse2
                constraint.points[index].tangentImpulse2 = updated
                applyConstraintImpulse(constraint, point, point.tangent2 * delta)
            }
        }
    }

    /// Final restitution pass (§4): for each point whose pre-step approach speed exceeded the resting
    /// threshold and that actually carried a normal impulse, add the impulse that reflects the incoming
    /// normal velocity by the restitution coefficient. Budgeted by the accumulated normal impulse.
    private func applyRestitution(_ constraint: inout ContactConstraint) {
        guard constraint.restitution > 0 else { return }
        let normal = constraint.normal
        let threshold = settings.restingVelocityThreshold
        for index in constraint.points.indices {
            let point = constraint.points[index]
            // `relativeVelocity` is the approach speed (negative when closing); a resting/separating
            // point or one that never carried an impulse does not bounce.
            guard -point.relativeVelocity > threshold, point.totalNormalImpulse > 0, point.normalMass > 1e-9 else { continue }
            let normalSpeed = Vector3.dot(relativeVelocity(constraint, point), normal)
            var delta = -point.normalMass * (normalSpeed + constraint.restitution * point.relativeVelocity)
            let updated = max(0, point.normalImpulse + delta)
            delta = updated - point.normalImpulse
            constraint.points[index].normalImpulse = updated
            applyConstraintImpulse(constraint, point, normal * delta)
        }
    }

    /// Relative accumulated substep position delta `deltaP_A − deltaP_B` used to re-evaluate separation.
    /// Note the separation formula is `baseSeparation + dot(dp + rotatedB − rotatedA, normal)`, where
    /// `dp = deltaP_B − deltaP_A`; we return that B−A delta.
    private func relativeDeltaPosition(_ constraint: ContactConstraint) -> Vector3 {
        let deltaA = store.deltaPosition[constraint.a]
        let deltaB = constraint.b.map { store.deltaPosition[$0] } ?? .zero
        return deltaB - deltaA
    }

    /// Contact-point velocity of A relative to B (B is at rest for static contacts).
    private func relativeVelocity(_ constraint: ContactConstraint, _ point: ContactPointState) -> Vector3 {
        let velocityA = contactVelocity(constraint.a, radius: point.radiusA)
        guard let b = constraint.b else { return velocityA }
        return velocityA - contactVelocity(b, radius: point.radiusB)
    }

    /// Applies `+impulse` to A and `-impulse` to B (when present), with their angular responses.
    private func applyConstraintImpulse(_ constraint: ContactConstraint, _ point: ContactPointState, _ impulse: Vector3) {
        if constraint.aInverseMass > 0 {
            store.linearVelocity[constraint.a] = store.linearVelocity[constraint.a] + impulse * constraint.aInverseMass
        }
        store.angularVelocity[constraint.a] = store.angularVelocity[constraint.a]
            + vector3(constraint.aInverseInertia * simd3(Vector3.cross(point.radiusA, impulse)))

        guard let b = constraint.b else { return }
        if constraint.bInverseMass > 0 {
            store.linearVelocity[b] = store.linearVelocity[b] - impulse * constraint.bInverseMass
        }
        store.angularVelocity[b] = store.angularVelocity[b]
            - vector3(constraint.bInverseInertia * simd3(Vector3.cross(point.radiusB, impulse)))
    }

    /// Seeds each contact point's accumulated normal and both tangent impulses from the nearest point
    /// cached last step (matched by proximity). Both friction impulses are warm-started now that the
    /// tangent basis is stable (normal-derived, not velocity-derived).
    /// Unmatched points start cold at zero.
    private func seedWarmStart(_ constraint: inout ContactConstraint) {
        guard let stored = warmStartCache[constraint.key], !stored.isEmpty else { return }
        let matchDistanceSquared: Float = 0.0025 // (0.05 m)^2
        for index in constraint.points.indices {
            let point = constraint.points[index].point
            var bestDistance = matchDistanceSquared
            var match: StoredImpulse?
            for candidate in stored {
                let offset = candidate.point - point
                let distance = Vector3.dot(offset, offset)
                if distance < bestDistance {
                    bestDistance = distance
                    match = candidate
                }
            }
            if let match {
                constraint.points[index].normalImpulse = match.normalImpulse
                constraint.points[index].tangentImpulse1 = match.tangentImpulse1
                constraint.points[index].tangentImpulse2 = match.tangentImpulse2
            }
        }
    }

    /// Re-applies a constraint's accumulated impulses (normal + both tangents) at the start of each
    /// substep — the TGS warm-start that carries the load already supported into the substep.
    private func warmStartSubstep(_ constraint: inout ContactConstraint) {
        for index in constraint.points.indices {
            let point = constraint.points[index]
            let impulse = constraint.normal * point.normalImpulse
                + point.tangent1 * point.tangentImpulse1
                + point.tangent2 * point.tangentImpulse2
            guard impulse != .zero else { continue }
            constraint.points[index].totalNormalImpulse += point.normalImpulse
            applyConstraintImpulse(constraint, point, impulse)
        }
    }

    /// Caches this step's solved normal and both tangent impulses for next step's warm start, dropping
    /// contacts that ended.
    private func storeWarmStart(_ constraints: [ContactConstraint]) {
        var cache: [ContactKey: [StoredImpulse]] = [:]
        cache.reserveCapacity(constraints.count)
        for constraint in constraints {
            cache[constraint.key] = constraint.points.map {
                StoredImpulse(
                    point: $0.point, normalImpulse: $0.normalImpulse,
                    tangentImpulse1: $0.tangentImpulse1, tangentImpulse2: $0.tangentImpulse2
                )
            }
        }
        warmStartCache = cache
    }

    /// World-space vertices of a box or convex-hull collider (empty for other shapes; compounds bound
    /// via their per-child union in ``worldBounds(_:)`` and never reach here).
    private func worldVertices(_ slot: Int) -> [Vector3] {
        switch store.shape[slot] {
        case .box:
            return boxFrame(slot)?.vertices ?? []
        case let .convexHull(hull):
            return convexFrame(slot, hull: hull).vertices
        case .sphere, .plane, .compound, .capsule, .triangleMesh:
            return []
        }
    }

    private func contactVelocity(_ slot: Int, radius: Vector3) -> Vector3 {
        store.linearVelocity[slot] + Vector3.cross(store.angularVelocity[slot], radius)
    }

    /// World-space inverse inertia tensor `R · I⁻¹_local · Rᵀ` from a local diagonal and orientation.
    /// For the isotropic shapes used today (cubes, spheres) this equals the local diagonal, but it is
    /// required for any non-cubic box once the body is rotated.
    private func worldInverseInertia(localDiagonal diagonal: Vector3, orientation: Quaternion) -> simd_float3x3 {
        let inverseLocal = simd_float3x3(diagonal: simd_float3(diagonal.x, diagonal.y, diagonal.z))
        return worldInverseInertia(local: inverseLocal, orientation: orientation)
    }

    /// World-space inverse inertia tensor `R · I⁻¹_local · Rᵀ` from a full local inverse-inertia tensor
    /// and orientation. Used for compounds, whose parallel-axis composition is not diagonal in general.
    private func worldInverseInertia(local inverseLocal: simd_float3x3, orientation: Quaternion) -> simd_float3x3 {
        guard inverseLocal != simd_float3x3(diagonal: simd_float3(0, 0, 0)) else {
            return simd_float3x3(diagonal: simd_float3(0, 0, 0))
        }
        let rotation = simd_float3x3(simdQuat(orientation))
        return rotation * inverseLocal * rotation.transpose
    }

    /// The contact constraint's angular contribution to the effective mass along `direction`:
    /// `direction · ((I⁻¹ (r × direction)) × r)`.
    private func angularContactMass(_ inverseInertia: simd_float3x3, radius: Vector3, direction: Vector3) -> Float {
        let angularAxis = simd3(Vector3.cross(radius, direction))
        let response = inverseInertia * angularAxis
        let back = simd_cross(response, simd3(radius))
        return simd_dot(back, simd3(direction))
    }

    /// Contact material of a collider pair: averaged friction, bounciest restitution. Density is not a
    /// contact property (it only feeds mass-from-shape helpers), so it is passed through untouched.
    private func combinedMaterial(_ first: PhysicsMaterial, _ second: PhysicsMaterial) -> PhysicsMaterial {
        PhysicsMaterial(
            friction: (first.friction + second.friction) * 0.5,
            restitution: max(first.restitution, second.restitution),
            density: first.density
        )
    }

    private func planeContact(
        for slot: Int,
        normal: Vector3,
        offset: Float
    ) -> PlaneContact? {
        switch store.shape[slot] {
        case .box:
            guard let frame = boxFrame(slot) else { return nil }
            let vertexDistances = frame.vertices.map { vertex in
                (vertex: vertex, distance: Vector3.dot(normal, vertex) - offset)
            }
            guard let minimumDistance = vertexDistances.map(\.distance).min(),
                  minimumDistance < 0 else {
                return nil
            }

            let isAlignedWithSupport = isBoxAlignedWithSupport(frame: frame, normal: normal)
            let contactTolerance = isAlignedWithSupport
                ? settings.stableRestingContactTolerance
                : settings.activeContactTolerance
            let contactPoints = uniqueContactPoints(vertexDistances
                .filter { $0.distance <= minimumDistance + contactTolerance }
                .map { project($0.vertex, ontoPlaneNormal: normal, planeOffset: offset) })
            let points = contactPoints.isEmpty
                ? [project(supportPoint(for: slot, against: -normal), ontoPlaneNormal: normal, planeOffset: offset)]
                : reduceContactPoints(contactPoints, maximumCount: 4)

            return PlaneContact(
                penetration: -minimumDistance,
                points: points,
                isStableRestingContact: isStableBoxPlaneRest(
                    normal: normal,
                    isAlignedWithSupport: isAlignedWithSupport,
                    contactPointCount: points.count
                )
            )

        case .sphere:
            let supportPoint = supportPoint(for: slot, against: -normal)
            let signedDistance = Vector3.dot(normal, supportPoint) - offset
            guard signedDistance < 0 else { return nil }
            return PlaneContact(
                penetration: -signedDistance,
                points: [supportPoint - normal * signedDistance],
                isStableRestingContact: normal.y > 0.5
            )

        case let .convexHull(hull):
            let frame = convexFrame(slot, hull: hull)
            let vertexDistances = frame.vertices.map { vertex in
                (vertex: vertex, distance: Vector3.dot(normal, vertex) - offset)
            }
            guard let minimumDistance = vertexDistances.map(\.distance).min(),
                  minimumDistance < 0 else {
                return nil
            }

            let isAlignedWithSupport = frame.faceNormals.contains { faceNormal in
                abs(Vector3.dot(faceNormal, normal)) >= settings.stableRestingAxisAlignment
            }
            let contactTolerance = isAlignedWithSupport
                ? settings.stableRestingContactTolerance
                : settings.activeContactTolerance
            let contactPoints = uniqueContactPoints(vertexDistances
                .filter { $0.distance <= minimumDistance + contactTolerance }
                .map { project($0.vertex, ontoPlaneNormal: normal, planeOffset: offset) })
            let points = contactPoints.isEmpty
                ? [project(frame.supportPoint(along: -normal), ontoPlaneNormal: normal, planeOffset: offset)]
                : reduceContactPoints(contactPoints, maximumCount: 4)

            return PlaneContact(
                penetration: -minimumDistance,
                points: points,
                isStableRestingContact: isStableBoxPlaneRest(
                    normal: normal,
                    isAlignedWithSupport: isAlignedWithSupport,
                    contactPointCount: points.count
                )
            )

        case .capsule:
            return capsulePlaneContact(for: slot, normal: normal, offset: offset)

        case .plane, .compound, .triangleMesh:
            // A compound-vs-plane contact is expanded to per-child plane sub-contacts in
            // `emitPlaneConstraints` (via the child-frame `planeContact(for:normal:offset:)`), so the
            // whole-slot path never resolves a compound directly.
            return nil
        }
    }

    private func supportPoint(for slot: Int, against direction: Vector3) -> Vector3 {
        let center = colliderWorldCenter(slot)
        guard direction.length() > 0 else { return center }

        switch store.shape[slot] {
        case let .sphere(radius):
            return center + direction.normalized() * max(0, radius)
        case .box:
            guard let frame = boxFrame(slot) else {
                return center
            }
            return frame.supportPoint(along: direction)
        case let .convexHull(hull):
            return convexFrame(slot, hull: hull).supportPoint(along: direction)
        case .capsule:
            guard let core = worldRoundedCore(slot) else { return center }
            let unit = direction.normalized().simdVector
            let end = simd_dot(core.end, unit) > simd_dot(core.start, unit) ? core.end : core.start
            return (end + unit * core.radius).vector3
        case .plane, .compound, .triangleMesh:
            return center
        }
    }

    private func isStableBoxPlaneRest(
        normal: Vector3,
        isAlignedWithSupport: Bool,
        contactPointCount: Int
    ) -> Bool {
        normal.y > 0.5 && isAlignedWithSupport && contactPointCount >= 3
    }

    private func isBoxAlignedWithSupport(frame: BoxFrame, normal: Vector3) -> Bool {
        return frame.axes.contains { axis in
            abs(Vector3.dot(axis, normal)) >= settings.stableRestingAxisAlignment
        }
    }

    private func halfExtents(for shape: CollisionShape) -> Vector3 {
        switch shape {
        case let .sphere(radius):
            let safeRadius = max(0, radius)
            return Vector3(safeRadius, safeRadius, safeRadius)
        case let .box(size):
            return absVector(size) * 0.5
        case let .convexHull(hull):
            return convexLocalHalfExtents(hull)
        case let .capsule(radius, height):
            let safeRadius = max(0, radius)
            return Vector3(safeRadius, max(safeRadius, height * 0.5), safeRadius)
        case .plane, .compound, .triangleMesh:
            // A compound has no single half-extent; the AABB-fallback narrowphase never sees one (it is
            // expanded to per-child sub-pairs first).
            return .zero
        }
    }

    /// World-space hull frame (rotated vertices and face normals) for the slot's current transform.
    private func convexFrame(_ slot: Int, hull: ConvexHull) -> ConvexFrame {
        let center = colliderWorldCenter(slot)
        let axes = boxAxes(slot)
        let vertices = hull.vertices.map { vertex in
            center + axes.x * vertex.x + axes.y * vertex.y + axes.z * vertex.z
        }
        let faceNormals = hull.faces.map { face in
            nonZeroDirection(
                axes.x * face.normal.x + axes.y * face.normal.y + axes.z * face.normal.z,
                fallback: Vector3(0, 1, 0)
            )
        }
        return ConvexFrame(vertices: vertices, faceNormals: faceNormals)
    }

    /// Local-space AABB half-extents of a convex hull.
    private func convexLocalHalfExtents(_ hull: ConvexHull) -> Vector3 {
        guard var lo = hull.vertices.first else { return .zero }
        var hi = lo
        for vertex in hull.vertices {
            lo = Vector3(min(lo.x, vertex.x), min(lo.y, vertex.y), min(lo.z, vertex.z))
            hi = Vector3(max(hi.x, vertex.x), max(hi.y, vertex.y), max(hi.z, vertex.z))
        }
        return (hi - lo) * 0.5
    }

    private func rotatedLocalOffset(_ offset: Vector3, slot: Int) -> Vector3 {
        guard offset != .zero else { return .zero }
        let axes = boxAxes(slot)
        return axes.x * offset.x + axes.y * offset.y + axes.z * offset.z
    }

    private func boxFrame(_ slot: Int) -> BoxFrame? {
        guard case let .box(size) = store.shape[slot] else { return nil }

        let axes = boxAxes(slot)
        return BoxFrame(
            center: colliderWorldCenter(slot),
            halfExtents: absVector(size) * 0.5,
            xAxis: axes.x,
            yAxis: axes.y,
            zAxis: axes.z
        )
    }

    private func boxBoxContact(
        first: Int,
        second: Int
    ) -> BoxBoxContact? {
        guard let firstFrame = boxFrame(first),
              let secondFrame = boxFrame(second) else {
            return nil
        }
        return boxBoxContact(first: firstFrame, second: secondFrame)
    }

    /// Frame-based box/box SAT core, shared by the slot-keyed whole-body path and the compound
    /// per-child sub-pair path (which builds `BoxFrame`s from child world centres + body axes).
    private func boxBoxContact(
        first firstFrame: BoxFrame,
        second secondFrame: BoxFrame
    ) -> BoxBoxContact? {
        var bestNormal = Vector3.zero
        var bestPenetration = Float.greatestFiniteMagnitude
        let axes = boxBoxAxes(first: firstFrame, second: secondFrame)

        for axis in axes {
            guard let overlap = boxOverlap(first: firstFrame, second: secondFrame, rawAxis: axis) else {
                return nil
            }

            if overlap.penetration < bestPenetration {
                bestNormal = overlap.normal
                bestPenetration = overlap.penetration
            }
        }

        guard bestPenetration.isFinite, bestNormal.length() > 0 else { return nil }

        return BoxBoxContact(
            normal: bestNormal,
            penetration: bestPenetration,
            points: boxBoxContactPoints(first: firstFrame, second: secondFrame, normal: bestNormal)
        )
    }

    private func boxBoxContactPoints(first: BoxFrame, second: BoxFrame, normal: Vector3) -> [Vector3] {
        let fallback = (first.supportPoint(along: normal) + second.supportPoint(along: -normal)) * 0.5
        guard normal.length() > 0 else { return [fallback] }

        let firstSupport = Vector3.dot(first.supportPoint(along: normal), normal)
        let secondSupport = Vector3.dot(second.supportPoint(along: -normal), normal)
        let contactPlane = midpoint(firstSupport, secondSupport)
        var points: [Vector3] = []

        // Adaptive tolerance mirrors the box-plane path: a tight tolerance while the faces are not yet
        // flush keeps the manifold to the deepest edge (so the body keeps settling rather than being
        // parked tilted), and a wider tolerance once both faces are aligned gives a stable full-face
        // manifold that does not flicker frame to frame (which would otherwise jitter a resting stack).
        let aligned = isBoxAlignedWithSupport(frame: first, normal: normal)
            && isBoxAlignedWithSupport(frame: second, normal: normal)
        let tolerance = aligned ? settings.stableRestingContactTolerance : settings.activeContactTolerance

        for vertex in first.vertices where second.contains(vertex, tolerance: tolerance) {
            points.append(project(vertex, ontoPlaneNormal: normal, planeOffset: contactPlane))
        }

        for vertex in second.vertices where first.contains(vertex, tolerance: tolerance) {
            points.append(project(vertex, ontoPlaneNormal: normal, planeOffset: contactPlane))
        }

        let uniquePoints = uniqueContactPoints(points)
        guard !uniquePoints.isEmpty else { return [fallback] }
        return reduceContactPoints(uniquePoints, maximumCount: 4)
    }

    private func boxBoxAxes(first: BoxFrame, second: BoxFrame) -> [Vector3] {
        var axes = first.axes + second.axes

        for firstAxis in first.axes {
            for secondAxis in second.axes {
                let crossAxis = Vector3.cross(firstAxis, secondAxis)
                if crossAxis.length() > 0.0001 {
                    axes.append(crossAxis)
                }
            }
        }

        return axes
    }

    private func boxOverlap(
        first: BoxFrame,
        second: BoxFrame,
        rawAxis: Vector3
    ) -> (normal: Vector3, penetration: Float)? {
        let axisLength = rawAxis.length()
        guard axisLength > 0.0001 else {
            return (Vector3.zero, Float.greatestFiniteMagnitude)
        }

        let axis = rawAxis / axisLength
        let centerDistance = Vector3.dot(second.center - first.center, axis)
        let penetration = first.projectedRadius(along: axis) + second.projectedRadius(along: axis) - abs(centerDistance)
        guard penetration > 0 else { return nil }

        return (centerDistance >= 0 ? axis : -axis, penetration)
    }

    /// Per-step world rotation basis of a body slot, memoized on the store scratch. Rotation only
    /// changes during integration (before detection and positional correction), so this is valid for
    /// the whole step once refilled.
    ///
    /// Derived from the stored orientation through the same `Quaternion.matrix` path the scene graph's
    /// `Node.worldDirection` uses, so a rotated body's oriented SAT axes are bit-identical to the prior
    /// node-driven implementation (physics bodies are unparented and unit-scaled, so local orientation
    /// equals world rotation here).
    private func boxAxes(_ slot: Int) -> (x: Vector3, y: Vector3, z: Vector3) {
        if let cached = store.axes[slot] { return cached }
        let matrix = store.orientation[slot].matrix
        let axes = (
            x: nonZeroDirection(rotatedDirection(matrix, Vector3(1, 0, 0)), fallback: Vector3(1, 0, 0)),
            y: nonZeroDirection(rotatedDirection(matrix, Vector3(0, 1, 0)), fallback: Vector3(0, 1, 0)),
            z: nonZeroDirection(rotatedDirection(matrix, Vector3(0, 0, 1)), fallback: Vector3(0, 0, 1))
        )
        store.axes[slot] = axes
        return axes
    }

    /// A local direction transformed by `matrix` (translation ignored), matching `Node.worldDirection`
    /// before normalization.
    private func rotatedDirection(_ matrix: Matrix4x4, _ direction: Vector3) -> Vector3 {
        let transformed = matrix * Vector4(direction.x, direction.y, direction.z, 0)
        return Vector3(transformed.x, transformed.y, transformed.z)
    }

    private func isBox(_ shape: CollisionShape) -> Bool {
        if case .box = shape {
            return true
        }
        return false
    }

    private func isPolyhedron(_ shape: CollisionShape) -> Bool {
        switch shape {
        case .box, .convexHull: return true
        case .sphere, .plane, .compound, .capsule, .triangleMesh: return false
        }
    }

    /// World-space polyhedron frame (vertices, face planes, edge directions) for a box or convex-hull
    /// collider, for general convex-vs-convex SAT. Memoized per slot for the detection pass.
    private func polyhedronFrame(_ slot: Int) -> PolyhedronFrame? {
        if case let .some(cached) = store.polyhedronFrame[slot] { return cached }
        let frame = buildPolyhedronFrame(slot)
        store.polyhedronFrame[slot] = .some(frame)
        return frame
    }

    private func buildPolyhedronFrame(_ slot: Int) -> PolyhedronFrame? {
        let center = colliderWorldCenter(slot)
        let axes = boxAxes(slot)
        switch store.shape[slot] {
        case let .box(size):
            let half = absVector(size) * 0.5
            let frame = BoxFrame(center: center, halfExtents: half, xAxis: axes.x, yAxis: axes.y, zAxis: axes.z)
            return PolyhedronFrame(
                center: center,
                vertices: frame.vertices,
                faceNormals: [axes.x, -axes.x, axes.y, -axes.y, axes.z, -axes.z],
                facePoints: [
                    center + axes.x * half.x, center - axes.x * half.x,
                    center + axes.y * half.y, center - axes.y * half.y,
                    center + axes.z * half.z, center - axes.z * half.z
                ],
                edges: [axes.x, axes.y, axes.z]
            )
        case let .convexHull(hull):
            let vertices = hull.vertices.map { center + axes.x * $0.x + axes.y * $0.y + axes.z * $0.z }
            var faceNormals: [Vector3] = []
            var facePoints: [Vector3] = []
            var edges: [Vector3] = []
            for face in hull.faces {
                faceNormals.append(nonZeroDirection(
                    axes.x * face.normal.x + axes.y * face.normal.y + axes.z * face.normal.z,
                    fallback: Vector3(0, 1, 0)
                ))
                if let first = face.indices.first, first < vertices.count { facePoints.append(vertices[first]) }
                for index in face.indices.indices {
                    let start = face.indices[index]
                    let end = face.indices[(index + 1) % face.indices.count]
                    if start < vertices.count, end < vertices.count {
                        let edge = vertices[end] - vertices[start]
                        if edge.length() > 1e-5 { edges.append(edge) }
                    }
                }
            }
            guard faceNormals.count == facePoints.count, !vertices.isEmpty else { return nil }
            return PolyhedronFrame(
                center: center, vertices: vertices, faceNormals: faceNormals,
                facePoints: facePoints, edges: dedupedDirections(edges)
            )
        case .sphere, .plane, .compound, .capsule, .triangleMesh:
            // A compound is expanded to per-child frames in the narrowphase, never built as one hull.
            return nil
        }
    }

    /// Separating-axis test between two convex polyhedra. The returned normal points from `a` to `b`
    /// (matching the first→second convention), with the manifold built by clipping each hull's
    /// vertices that lie inside the other onto the contact plane.
    private func convexConvexContact(
        _ a: PolyhedronFrame,
        _ b: PolyhedronFrame
    ) -> (normal: Vector3, penetration: Float, points: [Vector3])? {
        var bestNormal = Vector3.zero
        var bestOverlap = Float.greatestFiniteMagnitude
        let centerDelta = b.center - a.center

        func separates(_ rawAxis: Vector3) -> Bool {
            let length = rawAxis.length()
            guard length > 1e-6 else { return false }
            let axis = rawAxis / length
            let supportA = a.support(along: axis)
            let supportB = b.support(along: axis)
            if supportA.max < supportB.min || supportB.max < supportA.min { return true }
            let overlap = min(supportA.max, supportB.max) - max(supportA.min, supportB.min)
            if overlap < bestOverlap {
                bestOverlap = overlap
                bestNormal = Vector3.dot(centerDelta, axis) >= 0 ? axis : -axis
            }
            return false
        }

        for normal in a.faceNormals where separates(normal) { return nil }
        for normal in b.faceNormals where separates(normal) { return nil }
        for edgeA in a.edges {
            for edgeB in b.edges where separates(Vector3.cross(edgeA, edgeB)) { return nil }
        }

        guard bestNormal.length() > 0, bestOverlap.isFinite else { return nil }
        return (bestNormal, bestOverlap, convexManifold(a, b, normal: bestNormal))
    }

    private func convexManifold(_ a: PolyhedronFrame, _ b: PolyhedronFrame, normal: Vector3) -> [Vector3] {
        let contactPlane = midpoint(a.support(along: normal).max, b.support(along: -normal).max * -1)
        let tolerance: Float = 0.01
        var points: [Vector3] = []
        for vertex in a.vertices where b.contains(vertex, tolerance: tolerance) {
            points.append(project(vertex, ontoPlaneNormal: normal, planeOffset: contactPlane))
        }
        for vertex in b.vertices where a.contains(vertex, tolerance: tolerance) {
            points.append(project(vertex, ontoPlaneNormal: normal, planeOffset: contactPlane))
        }
        let unique = uniqueContactPoints(points)
        guard !unique.isEmpty else {
            return [(a.support(along: normal).point + b.support(along: -normal).point) * 0.5]
        }
        return reduceContactPoints(unique, maximumCount: 4)
    }

    /// Collapses near-parallel direction vectors so SAT does not test redundant edge axes.
    private func dedupedDirections(_ directions: [Vector3]) -> [Vector3] {
        var result: [Vector3] = []
        for direction in directions {
            let normalized = direction.normalized()
            let isDuplicate = result.contains { Vector3.cross($0, normalized).length() < 1e-4 }
            if !isDuplicate { result.append(normalized) }
        }
        return result
    }

    private func clampVelocities(_ slot: Int) {
        store.linearVelocity[slot] = clamped(store.linearVelocity[slot], maximumLength: settings.maximumLinearSpeed)
        store.angularVelocity[slot] = clamped(store.angularVelocity[slot], maximumLength: settings.maximumAngularSpeed)
    }

    /// Sleep update (§7), paired with island-wide **wake** (`wakePreviousIslands`). Each dynamic body
    /// accrues quiet frames and parks under the same per-body gate as before (contacted + stable-resting
    /// + slow), so a resting stack settles by the same progressive cascade and every pre-0d single-body
    /// sleep test is unchanged.
    ///
    /// - Note (considered deviation, §7): the spec's "simplest form" gates the *counter increment* on
    ///   the whole contact island being below the velocity thresholds each frame, parking the island as
    ///   one unit. That form deadlocks this particular solver. A resting stack only fully converges once
    ///   its lower boxes sleep and become immovable, which stabilizes the boxes above them: until its
    ///   base is asleep a supported box keeps jittering by ~one gravity-step (≈0.16 m/s, above the 0.08
    ///   sleep floor). An island-wide velocity gate therefore prevents the base from ever parking, so
    ///   the stack never settles at all (verified: the top box oscillates indefinitely and nothing
    ///   sleeps). The group-correctness §9 actually asserts is on the **wake** side — knock the bottom of
    ///   a sleeping stack and every box wakes, and separate piles stay partitioned — which islands
    ///   deliver via `previousIslandForHandle`. Sleep therefore stays per-body (progressive, convergent),
    ///   while wake is island-wide; a 3-box stack still settles within a few frames and ends up wholly
    ///   asleep, matching the DoD sleep test.
    private func updateSleepState(
        _ slots: [Int],
        contactedSlots: Set<Int>,
        stableRestingSlots: Set<Int>,
        islands: inout IslandForest
    ) {
        for slot in slots {
            updateSleepState(
                slot,
                wasContacted: contactedSlots.contains(slot),
                hadStableRestingContact: stableRestingSlots.contains(slot)
            )
        }
    }

    /// Store-side per-body sleep-state update (baseline rule): a contacted, slow, stably-resting dynamic
    /// body accrues quiet frames and parks after the delay; anything else resets the counter.
    private func updateSleepState(_ slot: Int, wasContacted: Bool, hadStableRestingContact: Bool) {
        let flags = store.flags[slot]
        guard flags.contains(.dynamic), flags.contains(.simulationEnabled), !flags.contains(.manualTransform) else {
            store.flags[slot].remove(.sleeping)
            store.sleepCandidateFrames[slot] = 0
            return
        }
        if flags.contains(.sleeping) { return }

        guard wasContacted,
              hadStableRestingContact,
              store.linearVelocity[slot].length() <= settings.sleepLinearVelocityThreshold,
              store.angularVelocity[slot].length() <= settings.sleepAngularVelocityThreshold else {
            store.sleepCandidateFrames[slot] = 0
            return
        }

        store.linearVelocity[slot] = .zero
        store.angularVelocity[slot] = .zero
        store.sleepCandidateFrames[slot] += 1
        if store.sleepCandidateFrames[slot] >= max(1, settings.sleepDelayFrames) {
            store.flags[slot].insert(.sleeping)
            store.sleepCandidateFrames[slot] = 0
        }
    }

    /// Re-unions still-sleeping dynamic bodies that shared an island last step, so a fully parked pile
    /// keeps its island across steps for the wake path (§8). Two sleeping bodies produce no contact this
    /// step (the solver skips them), so without this their island would dissolve into singletons and a
    /// wake could not propagate to the whole pile. Only *sleeping* slots are re-unioned — an awake body
    /// re-earns its island edges through this step's confirmed contacts.
    private func preserveSleepingIslands(dynamicSlots: [Int], islands: inout IslandForest) {
        guard !previousIslandForHandle.isEmpty else { return }
        var representativeForPreviousIsland: [Int: Int] = [:]
        for slot in dynamicSlots {
            let flags = store.flags[slot]
            guard flags.contains(.dynamic), flags.contains(.sleeping),
                  let handle = store.handle(at: slot),
                  let previousIsland = previousIslandForHandle[handle] else { continue }
            if let representative = representativeForPreviousIsland[previousIsland] {
                islands.union(representative, slot)
            } else {
                representativeForPreviousIsland[previousIsland] = slot
            }
        }
    }

    /// Persists this step's island assignment as a handle→island-id map for next step's wake path (§8).
    /// The island id is the union-find root's *handle-encoded* value (stable across the map), and only
    /// dynamic slots are recorded (statics are anchors, never islanded).
    private func recordIslands(dynamicSlots: [Int], islands: inout IslandForest) {
        var map: [BodyHandle: Int] = [:]
        map.reserveCapacity(dynamicSlots.count)
        for slot in dynamicSlots {
            guard store.flags[slot].contains(.dynamic), let handle = store.handle(at: slot) else { continue }
            map[handle] = islands.find(slot)
        }
        previousIslandForHandle = map
    }

    private func markStableDynamicRestingContacts(
        _ first: Int,
        _ second: Int,
        contact: BoxBoxContact,
        stableRestingSlots: inout Set<Int>
    ) {
        guard contact.points.count >= 3 else { return }

        if contact.normal.y > 0.5 {
            stableRestingSlots.insert(second)
        } else if contact.normal.y < -0.5 {
            stableRestingSlots.insert(first)
        }
    }

    private func wakeSleepingBodiesForContact(
        _ first: Int,
        _ second: Int,
        contact: BoxBoxContact
    ) {
        let firstSleeping = store.flags[first].contains(.sleeping)
        let secondSleeping = store.flags[second].contains(.sleeping)
        guard firstSleeping || secondSleeping else { return }

        let relativeVelocity = store.linearVelocity[second] - store.linearVelocity[first]
        let normalSpeed = abs(Vector3.dot(relativeVelocity, contact.normal))
        guard normalSpeed >= settings.sleepWakeVelocityThreshold else { return }

        // Wake the impacted body, then propagate to its whole previous-step island (§8): the old
        // per-pair wake only woke the two contacting bodies, so the rest of a sleeping stack stayed
        // parked (e.g. hitting the bottom box left the top boxes asleep). Waking by island fixes that.
        var woken = Set<Int>()
        if firstSleeping { wake(first); woken.insert(first) }
        if secondSleeping { wake(second); woken.insert(second) }
        wakePreviousIslands(of: woken)
    }

    /// Wakes a sleeping slot mid-step: clears the flag and restores a solvable inverse mass/inertia so
    /// the impact it just received can move it (matching the prior mid-step `wakeUp()` on the
    /// component, whose `inverseMass(for:)`/`worldInverseInertia(_:)` then returned nonzero for the
    /// remaining constraint math). The velocity stays at zero — a body woken this step was not
    /// integrated, exactly as before; it integrates normally next step.
    private func wake(_ slot: Int) {
        store.flags[slot].remove(.sleeping)
        store.sleepCandidateFrames[slot] = 0
        store.inverseMass[slot] = 1 / max(store.mass[slot], 0.0001)
        store.localInverseInertiaDiagonal[slot] = localInverseInertia(mass: store.mass[slot], shape: store.shape[slot])
        let massProps = massProperties(
            mass: store.mass[slot], shape: store.shape[slot], colliderCenter: store.colliderCenterOffset[slot]
        )
        store.localInverseInertia[slot] = massProps.inverseInertia
        store.centerOfMassOffset[slot] = massProps.centerOfMassOffset
        store.worldInverseInertia[slot] = worldInverseInertia(
            local: store.localInverseInertia[slot],
            orientation: store.orientation[slot]
        )
    }

    private func localInverseInertia(mass: Float, shape: CollisionShape) -> Vector3 {
        let mass = max(mass, 0.0001)
        switch shape {
        case let .box(size):
            let safeSize = absVector(size)
            let xSquared = safeSize.x * safeSize.x
            let ySquared = safeSize.y * safeSize.y
            let zSquared = safeSize.z * safeSize.z
            return Vector3(
                safeInverse(mass * (ySquared + zSquared) / 12),
                safeInverse(mass * (xSquared + zSquared) / 12),
                safeInverse(mass * (xSquared + ySquared) / 12)
            )
        case let .sphere(radius):
            let safeRadius = max(0, radius)
            let moment = 0.4 * mass * safeRadius * safeRadius
            let inverseMoment = safeInverse(moment)
            return Vector3(inverseMoment, inverseMoment, inverseMoment)
        case let .convexHull(hull):
            // v0: approximate the chunk's inertia with its local AABB box. The collision is the real
            // convex hull; only the rotational mass is approximated. TODO: full polyhedron tensor.
            let safeSize = convexLocalHalfExtents(hull) * 2
            let xSquared = safeSize.x * safeSize.x
            let ySquared = safeSize.y * safeSize.y
            let zSquared = safeSize.z * safeSize.z
            return Vector3(
                safeInverse(mass * (ySquared + zSquared) / 12),
                safeInverse(mass * (xSquared + zSquared) / 12),
                safeInverse(mass * (xSquared + ySquared) / 12)
            )
        case let .capsule(radius, height):
            // Solid capsule: a cylinder plus two hemispheres, mass split by volume; the hemispheres'
            // moments about the center use the parallel-axis offset of their centroids.
            let r = max(0, radius)
            let cylinderHeight = max(0, height - 2 * r)
            let cylinderVolume = Float.pi * r * r * cylinderHeight
            let capsVolume = (4.0 / 3.0) * Float.pi * r * r * r
            let totalVolume = cylinderVolume + capsVolume
            guard totalVolume > 0 else { return .zero }
            let cylinderMass = mass * cylinderVolume / totalVolume
            let capsMass = mass * capsVolume / totalVolume
            let axial = cylinderMass * r * r * 0.5 + capsMass * r * r * 0.4
            let transverse = cylinderMass * (r * r / 4 + cylinderHeight * cylinderHeight / 12)
                + capsMass * (r * r * 0.4 + cylinderHeight * cylinderHeight / 4 + 3 * cylinderHeight * r / 8)
            return Vector3(safeInverse(transverse), safeInverse(axial), safeInverse(transverse))
        case .plane, .compound, .triangleMesh:
            // Compounds use the full-tensor `massProperties` path (their parallel-axis composition is
            // not diagonal); the diagonal is left zero for them. Planes and meshes have no inertia.
            return .zero
        }
    }

    // MARK: - Compound mass aggregation

    /// The body's aggregated mass properties in the collider's local frame: the **full** local inverse
    /// inertia tensor and the centre-of-mass offset relative to the node origin (i.e. relative to the
    /// collider's own `center`).
    ///
    /// - Simple shapes: the diagonal box/sphere/hull tensor about their own centre, no COM offset (the
    ///   node origin is the centre of mass), matching the prior behaviour bit-for-bit.
    /// - Compound: child volumes (sphere/box exact, hull via local-AABB volume) distribute `mass` by
    ///   volume share; each child's box-approx inertia about its own centre is parallel-axis shifted to
    ///   the volume-weighted compound COM and summed, then inverted. The returned COM offset is the
    ///   child-volume-weighted centre plus the collider `center`, expressed relative to the node origin.
    private func massProperties(
        mass: Float,
        shape: CollisionShape,
        colliderCenter: Vector3
    ) -> (inverseInertia: simd_float3x3, centerOfMassOffset: Vector3) {
        guard case let .compound(children) = shape else {
            let diagonal = localInverseInertia(mass: mass, shape: shape)
            return (simd_float3x3(diagonal: simd3(diagonal)), .zero)
        }
        return compoundMassProperties(mass: mass, children: children, colliderCenter: colliderCenter)
    }

    private func compoundMassProperties(
        mass: Float,
        children: [CompoundChild],
        colliderCenter: Vector3
    ) -> (inverseInertia: simd_float3x3, centerOfMassOffset: Vector3) {
        let bodyMass = max(mass, 0.0001)
        // Volume per child (nested compound / plane ignored). Zero-volume children are skipped.
        var volumes: [Float] = []
        volumes.reserveCapacity(children.count)
        var totalVolume: Float = 0
        for child in children {
            let volume = childVolume(child.shape)
            volumes.append(volume)
            totalVolume += volume
        }
        guard totalVolume > 0 else {
            // Degenerate compound (all children ignored/zero volume): fall back to a point mass.
            return (simd_float3x3(diagonal: simd_float3(0, 0, 0)), colliderCenter)
        }

        // Volume-weighted compound centre of mass in local (collider) space.
        var com = Vector3.zero
        for index in children.indices where volumes[index] > 0 {
            com = com + children[index].center * (volumes[index] / totalVolume)
        }

        // Sum each child's inertia tensor about the compound COM (parallel axis), mass-weighted by
        // volume share, into a full 3×3, then invert.
        var inertia = simd_float3x3(diagonal: simd_float3(0, 0, 0))
        for index in children.indices where volumes[index] > 0 {
            let childMass = bodyMass * (volumes[index] / totalVolume)
            let childInertia = childBoxApproxInertia(mass: childMass, shape: children[index].shape)
            let shift = children[index].center - com
            inertia += parallelAxisShifted(inertia: childInertia, mass: childMass, shift: shift)
        }

        let inverseInertia = invertSymmetric(inertia)
        return (inverseInertia, com + colliderCenter)
    }

    /// A child's volume for mass distribution: sphere/box exact, convex hull via its local-AABB volume
    /// (consistent with the existing hull-inertia AABB approximation). Nested compound and plane are
    /// ignored (zero volume).
    private func childVolume(_ shape: CollisionShape) -> Float {
        switch shape {
        case let .sphere(radius):
            let r = max(0, radius)
            return (4.0 / 3.0) * Float.pi * r * r * r
        case let .box(size):
            let s = absVector(size)
            return s.x * s.y * s.z
        case let .convexHull(hull):
            let s = convexLocalHalfExtents(hull) * 2
            return s.x * s.y * s.z
        case .plane, .compound, .capsule, .triangleMesh:
            return 0
        }
    }

    /// A child's inertia tensor (not inverted) about its own centre, as a diagonal 3×3. Box/hull use
    /// the solid-box formula; sphere uses the solid-sphere formula. This is the box-approx tensor the
    /// compound sums via parallel axis.
    private func childBoxApproxInertia(mass: Float, shape: CollisionShape) -> simd_float3x3 {
        let m = max(mass, 0.0001)
        switch shape {
        case let .sphere(radius):
            let r = max(0, radius)
            let moment = 0.4 * m * r * r
            return simd_float3x3(diagonal: simd_float3(moment, moment, moment))
        case let .box(size):
            return boxInertiaDiagonal(mass: m, size: absVector(size))
        case let .convexHull(hull):
            return boxInertiaDiagonal(mass: m, size: convexLocalHalfExtents(hull) * 2)
        case .plane, .compound, .capsule, .triangleMesh:
            return simd_float3x3(diagonal: simd_float3(0, 0, 0))
        }
    }

    private func boxInertiaDiagonal(mass: Float, size: Vector3) -> simd_float3x3 {
        let x2 = size.x * size.x
        let y2 = size.y * size.y
        let z2 = size.z * size.z
        return simd_float3x3(diagonal: simd_float3(
            mass * (y2 + z2) / 12,
            mass * (x2 + z2) / 12,
            mass * (x2 + y2) / 12
        ))
    }

    /// Parallel-axis theorem for a rigid body of `mass` whose inertia `inertia` is about its own
    /// centre: the inertia about a point offset by `shift` is `inertia + mass·(|d|²·E − d·dᵀ)`.
    private func parallelAxisShifted(inertia: simd_float3x3, mass: Float, shift d: Vector3) -> simd_float3x3 {
        let dSquared = Vector3.dot(d, d)
        let identity = simd_float3x3(diagonal: simd_float3(dSquared, dSquared, dSquared))
        let outer = simd_float3x3(
            simd_float3(d.x * d.x, d.y * d.x, d.z * d.x),
            simd_float3(d.x * d.y, d.y * d.y, d.z * d.y),
            simd_float3(d.x * d.z, d.y * d.z, d.z * d.z)
        )
        return inertia + (identity - outer) * mass
    }

    /// Inverts a symmetric positive-definite 3×3 inertia tensor. Falls back to a zero tensor for a
    /// singular/degenerate input (a compound collapsed onto a line/plane) so the body simply stops
    /// responding to torque rather than producing NaNs.
    private func invertSymmetric(_ matrix: simd_float3x3) -> simd_float3x3 {
        let determinant = matrix.determinant
        guard determinant.isFinite, abs(determinant) > 1e-12 else {
            return simd_float3x3(diagonal: simd_float3(0, 0, 0))
        }
        return matrix.inverse
    }

    private func hasVolume(_ halfExtents: Vector3) -> Bool {
        halfExtents.x > 0 && halfExtents.y > 0 && halfExtents.z > 0
    }

    private func contactPointBetweenAABBs(
        firstCenter: Vector3,
        firstHalf: Vector3,
        secondCenter: Vector3,
        secondHalf: Vector3,
        normal: Vector3
    ) -> Vector3 {
        let firstMin = firstCenter - firstHalf
        let firstMax = firstCenter + firstHalf
        let secondMin = secondCenter - secondHalf
        let secondMax = secondCenter + secondHalf

        var point = Vector3(
            midpoint(max(firstMin.x, secondMin.x), min(firstMax.x, secondMax.x)),
            midpoint(max(firstMin.y, secondMin.y), min(firstMax.y, secondMax.y)),
            midpoint(max(firstMin.z, secondMin.z), min(firstMax.z, secondMax.z))
        )

        if abs(normal.x) > 0 {
            point.x = firstCenter.x + normal.x * firstHalf.x
        } else if abs(normal.y) > 0 {
            point.y = firstCenter.y + normal.y * firstHalf.y
        } else if abs(normal.z) > 0 {
            point.z = firstCenter.z + normal.z * firstHalf.z
        }

        return point
    }

    private func minimumPenetrationContact(delta: Vector3, overlap: Vector3) -> (normal: Vector3, penetration: Float) {
        var normal = Vector3(delta.x >= 0 ? 1 : -1, 0, 0)
        var penetration = overlap.x

        if overlap.y < penetration {
            normal = Vector3(0, delta.y >= 0 ? 1 : -1, 0)
            penetration = overlap.y
        }

        if overlap.z < penetration {
            normal = Vector3(0, 0, delta.z >= 0 ? 1 : -1)
            penetration = overlap.z
        }

        return (normal, penetration)
    }

    private func handle(_ slot: Int) -> BodyHandle {
        store.handle(at: slot) ?? BodyHandle(index: Int32(slot), generation: -1)
    }
}

/// An ordered pair of body slots (`a < b`) used as the broadphase candidate key. `Hashable` so the
/// broadphase can dedupe a body that co-resides with the same neighbor across several cells.
private struct SlotPair: Hashable {
    let a: Int
    let b: Int
}

/// Path-compressed union-find over body slots, used to group this step's dynamic bodies into contact
/// islands (§6). Only dynamic-dynamic contacts union; the roots are consulted for island-granular
/// sleep and recorded for next step's island-wide wake.
///
/// Slots are used directly as element ids, so the parent array is sized to the store's slot count and
/// every dynamic slot starts as its own singleton root.
private struct IslandForest {
    private var parent: [Int]
    private var rank: [Int]

    /// Seeds a forest large enough to address every dynamic slot, each its own singleton.
    init(dynamicSlots: [Int]) {
        let capacity = (dynamicSlots.max() ?? -1) + 1
        parent = Array(0..<max(0, capacity))
        rank = Array(repeating: 0, count: max(0, capacity))
    }

    /// The representative root of `slot`'s island, with path compression. Slots outside the seeded
    /// range (should not occur for dynamic slots) are their own root.
    mutating func find(_ slot: Int) -> Int {
        guard slot >= 0, slot < parent.count else { return slot }
        var root = slot
        while parent[root] != root { root = parent[root] }
        var current = slot
        while parent[current] != root {
            let next = parent[current]
            parent[current] = root
            current = next
        }
        return root
    }

    /// Unions the islands of `a` and `b` (union by rank).
    mutating func union(_ a: Int, _ b: Int) {
        guard a >= 0, a < parent.count, b >= 0, b < parent.count else { return }
        let rootA = find(a)
        let rootB = find(b)
        guard rootA != rootB else { return }
        if rank[rootA] < rank[rootB] {
            parent[rootA] = rootB
        } else if rank[rootA] > rank[rootB] {
            parent[rootB] = rootA
        } else {
            parent[rootB] = rootA
            rank[rootA] += 1
        }
    }
}

/// A persistent (within a step) contact between dynamic body slot `a` and either a static support
/// (`b == nil`) or another dynamic body slot `b`. `normal` points toward `a` — the direction a
/// positive impulse pushes `a` out of the contact. Bodies are referenced by store slot; no `Node` is
/// held.
private struct ContactConstraint {
    /// How to recompute the current penetration during positional correction, without re-running
    /// collision detection — the contact pairing and normal are fixed for the step.
    enum Separation {
        case plane(offset: Float)
        /// Convex-vs-convex penetration recompute from both slots' projection intervals. Covers a
        /// dynamic pair (`other` is B) and a dynamic-vs-static polyhedron/AABB contact (`other` is the
        /// static slot, even though the constraint's `b` is nil so the static stays immovable).
        case pair(other: Int)
    }

    let a: Int
    let b: Int?
    let key: ContactKey
    let normal: Vector3
    let friction: Float
    let aInverseMass: Float
    let bInverseMass: Float
    let aInverseInertia: simd_float3x3
    let bInverseInertia: simd_float3x3
    /// Restitution coefficient for the final restitution pass (combined material bounciness).
    let restitution: Float
    /// Soft-constraint parameters (biasRate/massScale/impulseScale) for this contact; static contacts
    /// use the stiffer static softness.
    let softness: Softness
    var points: [ContactPointState]
    let separation: Separation
    /// The other participant's slot for the published event: the static collider for a static contact
    /// (where `b == nil`), or `b` for a dynamic pair. Mapped slot→node once at publish time.
    let eventOtherSlot: Int?
    let eventPoint: Vector3
    let eventPenetration: Float
}

/// Identifies a contact pair across frames for warm-starting: the dynamic body handle and either a
/// static collider handle or the other dynamic body handle. Uses generational body handles so a slot
/// reused by a different body does not inherit a stale warm-start.
///
/// For compound bodies the pair is a **sub-pair** — a specific child on each side — so `childA` and
/// `childB` carry the child indices (`-1` for a non-compound side, Phase B1 §5). Without them, every
/// sub-contact of one body pair would collide in the warm-start cache under a single key, and the
/// impulse of one child would seed another; a resting compound then jitters. They are part of the hash
/// so each sub-contact warm-starts from its own history.
private struct ContactKey: Hashable {
    let a: BodyHandle
    let b: BodyHandle
    let childA: Int32
    let childB: Int32

    init(a: BodyHandle, b: BodyHandle, childA: Int32 = -1, childB: Int32 = -1) {
        self.a = a
        self.b = b
        self.childA = childA
        self.childB = childB
    }
}

/// A contact point's accumulated impulses carried to the next frame, matched by proximity. Both
/// two-axis friction impulses are warm-started, not only along a single frozen
/// tangent.
private struct StoredImpulse {
    let point: Vector3
    let normalImpulse: Float
    let tangentImpulse1: Float
    let tangentImpulse2: Float
}

/// Soft-constraint parameters, Box2D v3's `b2MakeSoft(hertz, zeta, h)`. See `PhysicsWorld.makeSoft`.
private struct Softness {
    var biasRate: Float
    var massScale: Float
    var impulseScale: Float

    /// A rigid constraint (bias off): pure velocity solve, used by the relax pass.
    static let rigid = Softness(biasRate: 0, massScale: 1, impulseScale: 0)
}

/// Per-contact-point solver state for the TGS soft-constraint solve.
///
/// The anchors (`radiusA`/`radiusB`) are fixed at detection: the current separation each substep is
/// `baseSeparation + dot(deltaP + rotated(anchorB) − rotated(anchorA), normal)`, where the rotations
/// come from each body's accumulated substep `deltaRotation` (TGS: no re-detection). Friction is
/// two-axis (t1, t2) with a stable normal-derived basis, and both tangent impulses are warm-started
/// across steps. `relativeVelocity` is the pre-step approach speed recorded at detection, used by the
/// final restitution pass.
private struct ContactPointState {
    let point: Vector3
    let radiusA: Vector3
    let radiusB: Vector3
    /// Separation with the anchor term removed: `separation − dot(radiusB − radiusA, normal)`. Adding
    /// back the current (rotated) anchor projection recovers the live separation each substep.
    let baseSeparation: Float
    let normalMass: Float
    let tangent1: Vector3
    let tangent2: Vector3
    let tangentMass1: Float
    let tangentMass2: Float
    /// Pre-step normal approach speed at this point (negative when closing), for the restitution pass.
    let relativeVelocity: Float
    var normalImpulse: Float = 0
    var tangentImpulse1: Float = 0
    var tangentImpulse2: Float = 0
    /// Peak accumulated normal impulse across the substeps, used as the restitution budget (Box2D v3
    /// `totalNormalImpulse`) so a point that only touched briefly can still bounce.
    var totalNormalImpulse: Float = 0
}

private struct BoxFrame {
    let center: Vector3
    let halfExtents: Vector3
    let xAxis: Vector3
    let yAxis: Vector3
    let zAxis: Vector3

    var axes: [Vector3] {
        [xAxis, yAxis, zAxis]
    }

    var vertices: [Vector3] {
        var result: [Vector3] = []
        result.reserveCapacity(8)

        for xSign in [-1.0 as Float, 1.0 as Float] {
            for ySign in [-1.0 as Float, 1.0 as Float] {
                for zSign in [-1.0 as Float, 1.0 as Float] {
                    result.append(
                        center
                            + xAxis * (halfExtents.x * xSign)
                            + yAxis * (halfExtents.y * ySign)
                            + zAxis * (halfExtents.z * zSign)
                    )
                }
            }
        }

        return result
    }

    func supportPoint(along direction: Vector3) -> Vector3 {
        center
            + supportOffset(axis: xAxis, halfExtent: halfExtents.x, direction: direction)
            + supportOffset(axis: yAxis, halfExtent: halfExtents.y, direction: direction)
            + supportOffset(axis: zAxis, halfExtent: halfExtents.z, direction: direction)
    }

    func projectedRadius(along axis: Vector3) -> Float {
        abs(Vector3.dot(axis, xAxis)) * halfExtents.x
            + abs(Vector3.dot(axis, yAxis)) * halfExtents.y
            + abs(Vector3.dot(axis, zAxis)) * halfExtents.z
    }

    func contains(_ point: Vector3, tolerance: Float) -> Bool {
        let local = point - center
        return abs(Vector3.dot(local, xAxis)) <= halfExtents.x + tolerance
            && abs(Vector3.dot(local, yAxis)) <= halfExtents.y + tolerance
            && abs(Vector3.dot(local, zAxis)) <= halfExtents.z + tolerance
    }

    private func supportOffset(axis: Vector3, halfExtent: Float, direction: Vector3) -> Vector3 {
        let projection = Vector3.dot(axis, direction)
        guard abs(projection) > 0.000001 else { return .zero }
        return axis * (projection > 0 ? halfExtent : -halfExtent)
    }
}

private struct ConvexFrame {
    let vertices: [Vector3]
    let faceNormals: [Vector3]

    func supportPoint(along direction: Vector3) -> Vector3 {
        guard var best = vertices.first else { return .zero }
        var bestDot = Vector3.dot(best, direction)
        for vertex in vertices.dropFirst() {
            let dot = Vector3.dot(vertex, direction)
            if dot > bestDot {
                bestDot = dot
                best = vertex
            }
        }
        return best
    }
}

/// World-space convex polyhedron used for general SAT collision.
struct PolyhedronFrame {
    let center: Vector3
    let vertices: [Vector3]
    let faceNormals: [Vector3]
    let facePoints: [Vector3]
    let edges: [Vector3]

    /// Projection interval onto `axis`, plus the supporting vertex in the `+axis` direction.
    func support(along axis: Vector3) -> (min: Float, max: Float, point: Vector3) {
        var minimum = Float.greatestFiniteMagnitude
        var maximum = -Float.greatestFiniteMagnitude
        var maximumPoint = vertices.first ?? center
        for vertex in vertices {
            let distance = Vector3.dot(vertex, axis)
            if distance < minimum { minimum = distance }
            if distance > maximum { maximum = distance; maximumPoint = vertex }
        }
        return (minimum, maximum, maximumPoint)
    }

    /// Whether `point` is inside (or within `tolerance` of) every face half-space.
    func contains(_ point: Vector3, tolerance: Float) -> Bool {
        for index in faceNormals.indices {
            if Vector3.dot(point - facePoints[index], faceNormals[index]) > tolerance { return false }
        }
        return true
    }
}

private struct BoxBoxContact {
    let normal: Vector3
    let penetration: Float
    let points: [Vector3]

    var point: Vector3 {
        average(points)
    }
}

private struct PlaneContact {
    let penetration: Float
    let points: [Vector3]
    let isStableRestingContact: Bool

    var point: Vector3 {
        average(points)
    }
}

private func absVector(_ value: Vector3) -> Vector3 {
    Vector3(abs(value.x), abs(value.y), abs(value.z))
}

private func simd3(_ value: Vector3) -> simd_float3 {
    simd_float3(value.x, value.y, value.z)
}

private func vector3(_ value: simd_float3) -> Vector3 {
    Vector3(value.x, value.y, value.z)
}

/// The diagonal of a 3×3 as a ``Vector3`` (used to feed a full inverse-inertia tensor into the
/// component-wise `drainAccumulators` diagonal path for authored torque/angular impulse).
private func diagonalOf(_ matrix: simd_float3x3) -> Vector3 {
    Vector3(matrix[0][0], matrix[1][1], matrix[2][2])
}

private func average(_ points: [Vector3]) -> Vector3 {
    guard !points.isEmpty else { return .zero }
    let sum = points.reduce(Vector3.zero) { partial, point in
        partial + point
    }
    return sum / Float(points.count)
}

private func clamp(_ value: Float, _ lowerBound: Float, _ upperBound: Float) -> Float {
    min(max(value, lowerBound), upperBound)
}

private func clamped(_ value: Vector3, maximumLength: Float) -> Vector3 {
    guard maximumLength.isFinite, maximumLength > 0 else { return value }
    let length = value.length()
    guard length > maximumLength, length > 0 else { return value }
    return value * (maximumLength / length)
}

private func midpoint(_ first: Float, _ second: Float) -> Float {
    (first + second) * 0.5
}

private func nonZeroDirection(_ direction: Vector3, fallback: Vector3) -> Vector3 {
    direction.length() > 0 ? direction.normalized() : fallback
}

// MARK: - Orientation integration

/// Bridges ``Quaternion`` (the canonical `Node.orientation` type on `AtomicBase`) to `simd_quatf`
/// for solver math. `simd_quatf` stores `(ix, iy, iz, r)`; `Quaternion` stores `(x, y, z, w)`.
private func simdQuat(_ q: Quaternion) -> simd_quatf {
    simd_quatf(ix: q.x, iy: q.y, iz: q.z, r: q.w)
}

/// Bridges a `simd_quatf` back to ``Quaternion`` for writing `Node.orientation`.
private func quaternion(_ q: simd_quatf) -> Quaternion {
    Quaternion(q.imag.x, q.imag.y, q.imag.z, q.real)
}

/// Integrates a body's orientation quaternion by a world-frame angular velocity over `deltaTime`.
///
/// `Node.orientation` is the canonical rigid-body orientation (the solver is quaternion-
/// native and never round-trips through the Euler `Node.rotation` accessor, which would couple axes
/// near gimbal lock and accumulate conversion error). The incremental world-frame rotation is applied
/// on the left so the body rotates about the world axis its angular-velocity vector names.
private func integrateOrientation(orientation: Quaternion, angularVelocity: Vector3, deltaTime: Float) -> Quaternion {
    let speed = angularVelocity.length()
    let angle = speed * deltaTime
    guard angle > 1e-7 else { return orientation }

    let axis = simd_float3(angularVelocity.x, angularVelocity.y, angularVelocity.z) / speed
    let delta = simd_quatf(angle: angle, axis: axis)
    let updated = simd_normalize(delta * simdQuat(orientation)) // world-frame rotation on the left
    return quaternion(updated)
}

/// Rotates a vector by a quaternion (used to rotate a fixed contact anchor by a body's accumulated
/// substep `deltaRotation` when re-evaluating separation).
private func rotate(_ q: Quaternion, _ v: Vector3) -> Vector3 {
    let rotated = simdQuat(q).act(simd_float3(v.x, v.y, v.z))
    return Vector3(rotated.x, rotated.y, rotated.z)
}

/// Composes an incremental substep rotation onto a base orientation (delta on the left, world-frame),
/// normalized — mirrors `integrateOrientation`'s left-multiply convention.
private func normalizedComposition(_ delta: Quaternion, _ base: Quaternion) -> Quaternion {
    quaternion(simd_normalize(simdQuat(delta) * simdQuat(base)))
}

private func project(_ point: Vector3, ontoPlaneNormal normal: Vector3, planeOffset: Float) -> Vector3 {
    point + normal * (planeOffset - Vector3.dot(point, normal))
}

private func reduceContactPoints(_ points: [Vector3], maximumCount: Int) -> [Vector3] {
    guard points.count > maximumCount else { return points }

    let centroid = average(points)
    return Array(points
        .sorted { first, second in
            (first - centroid).length() > (second - centroid).length()
        }
        .prefix(maximumCount))
}

private func safeInverse(_ value: Float) -> Float {
    guard value.isFinite, abs(value) > 0.000001 else { return 0 }
    return 1 / value
}

private func uniqueContactPoints(_ points: [Vector3]) -> [Vector3] {
    var result: [Vector3] = []

    for point in points {
        let isDuplicate = result.contains { existing in
            (existing - point).length() < 0.001
        }
        if !isDuplicate {
            result.append(point)
        }
    }

    return result
}
