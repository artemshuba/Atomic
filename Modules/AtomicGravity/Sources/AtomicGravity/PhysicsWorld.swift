import Foundation
import simd
import AtomicBase

/// Tuning values for the reference physics world.
public struct PhysicsWorldSettings: Sendable, Equatable {
    /// Contact normal speed below which a resting contact is clamped instead of bouncing forever.
    public var restingVelocityThreshold: Float
    /// Number of accumulated-impulse velocity passes (and positional-correction passes) per step.
    /// Impulses persist across these passes, so more passes converge coupled stacks better — which is
    /// what removes the slow resting creep — at higher cost.
    public var solverIterations: Int
    /// Allowed overlap before positional correction starts.
    public var penetrationSlop: Float
    /// Maximum positional correction applied by one contact in one solver pass.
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
        solverIterations: Int = 8,
        penetrationSlop: Float = 0,
        maximumPositionCorrection: Float = 0.25,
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
        self.solverIterations = max(1, solverIterations)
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

    public init(
        gravity: Vector3 = Vector3(0, -9.81, 0),
        settings: PhysicsWorldSettings = PhysicsWorldSettings()
    ) {
        self.gravity = gravity
        self.settings = settings
    }

    /// Advances all supported rigid bodies in `scene` by one fixed step.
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

        var contactedSlots = Set<Int>()
        var stableRestingSlots = Set<Int>()
        // Union-find over dynamic slots, unioned by dynamic-dynamic contacts confirmed this step, so
        // sleeping/waking is group-correct (§6–9). Seeded to every dynamic slot as its own singleton.
        var islands = IslandForest(dynamicSlots: dynamicSlots)

        // Detect every contact once, then drive an accumulated-impulse velocity solve. Carrying the
        // impulses across iterations (warm-starting within the step) is what lets a coupled stack
        // converge each frame, which removes the residual velocity that otherwise leaks out as creep.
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

        // Seed each contact with last step's accumulated impulse and apply it up front, so a resting
        // contact starts already supporting the load and the iterations only refine it.
        for index in constraints.indices {
            seedWarmStart(&constraints[index])
            warmStart(constraints[index])
        }

        for _ in 0..<settings.solverIterations {
            for index in constraints.indices {
                solveVelocityConstraint(&constraints[index])
            }
            clampVelocities(dynamicSlots)
        }

        storeWarmStart(constraints)

        // Positional correction reuses the contacts found above (pairing + normal fixed for the step)
        // and only recomputes the current penetration from the corrected store positions — no
        // re-detection — so deep overlaps still resolve over several capped passes, cheaply.
        for _ in 0..<settings.solverIterations {
            for constraint in constraints {
                correctPosition(constraint)
            }
        }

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

        if let body, let collider, body.bodyType == .dynamic {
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

        store.shape[slot] = collider.shape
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

            // Integrate on the component (drains accumulators), then carry the resulting velocity and
            // integrated pose into the store. Order matches the prior `integrate(_:deltaTime:)`.
            body.integrateVelocity(gravity: gravity, inverseInertia: localDiagonal, deltaTime: deltaTime)
            let dampingFactor = max(0, 1 - body.linearDamping * deltaTime)
            let angularDampingFactor = max(0, 1 - body.angularDamping * deltaTime)
            body.linearVelocity = body.linearVelocity * dampingFactor
            body.angularVelocity = body.angularVelocity * angularDampingFactor
            body.linearVelocity = clamped(body.linearVelocity, maximumLength: settings.maximumLinearSpeed)
            body.angularVelocity = clamped(body.angularVelocity, maximumLength: settings.maximumAngularSpeed)

            store.linearVelocity[slot] = body.linearVelocity
            store.angularVelocity[slot] = body.angularVelocity
            store.worldPosition[slot] = node.position + body.linearVelocity * deltaTime
            store.orientation[slot] = integrateOrientation(
                orientation: node.orientation,
                angularVelocity: body.angularVelocity,
                deltaTime: deltaTime
            )
        } else {
            if body.isManualTransformActive {
                body.updateManualTransform()
            }
            store.inverseMass[slot] = 0
            store.localInverseInertiaDiagonal[slot] = .zero
            store.linearVelocity[slot] = body.linearVelocity
            store.angularVelocity[slot] = body.angularVelocity
            store.worldPosition[slot] = node.position
            store.orientation[slot] = node.orientation
        }

        store.worldInverseInertia[slot] = worldInverseInertia(
            localDiagonal: store.localInverseInertiaDiagonal[slot],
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
        store.shape[slot] = collider.shape
        store.colliderCenterOffset[slot] = collider.center
        store.material[slot] = collider.material
        store.linearVelocity[slot] = .zero
        store.angularVelocity[slot] = .zero
        store.inverseMass[slot] = 0
        store.localInverseInertiaDiagonal[slot] = .zero
        store.worldInverseInertia[slot] = zeroInertia
        return slot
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
            // can react without depending on the physics module.
            let impulse = constraint.points.reduce(Float(0)) { $0 + $1.normalImpulse }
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
                if let constraint = makePlaneConstraint(
                    slot, normal: planeNormal, offset: offset, staticSlot: staticSlot,
                    contactedSlots: &contactedSlots, stableRestingSlots: &stableRestingSlots
                ) {
                    constraints.append(constraint)
                }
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
        for slot in staticSlots where !isPlaneShape(store.shape[slot]) {
            store.worldAABB[slot] = worldBounds(slot)
            hashableSlots.append(slot)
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
            if let constraint = makeDynamicConstraint(
                first, second,
                contactedSlots: &contactedSlots, stableRestingSlots: &stableRestingSlots
            ) {
                // A confirmed dynamic-dynamic contact unions the two bodies into one island (§6).
                islands.union(first, second)
                constraints.append(constraint)
            }
        } else {
            // Exactly one side is dynamic (static-static pairs are dropped upstream). The dynamic slot
            // must be `a` so the static stays an immovable body B in the narrowphase.
            let dynamicSlot = firstDynamic ? first : second
            let staticSlot = firstDynamic ? second : first
            guard isSolvable(dynamicSlot), !store.flags[staticSlot].contains(.trigger) else { return }
            if let constraint = makeStaticConstraint(
                dynamicSlot, staticSlot,
                contactedSlots: &contactedSlots, stableRestingSlots: &stableRestingSlots
            ) {
                // Dynamic-vs-static does NOT union: the static is an anchor, not an island mate (§6).
                constraints.append(constraint)
            }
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

    /// World-space axis-aligned bounds of a collider, for broadphase culling.
    private func worldBounds(_ slot: Int) -> (min: Vector3, max: Vector3) {
        let center = colliderWorldCenter(slot)
        switch store.shape[slot] {
        case let .sphere(radius):
            let r = max(0, radius)
            return (center - Vector3(r, r, r), center + Vector3(r, r, r))
        case .box, .convexHull:
            var minimum = center
            var maximum = center
            var seeded = false
            for vertex in worldVertices(slot) {
                if !seeded { minimum = vertex; maximum = vertex; seeded = true; continue }
                minimum = Vector3(min(minimum.x, vertex.x), min(minimum.y, vertex.y), min(minimum.z, vertex.z))
                maximum = Vector3(max(maximum.x, vertex.x), max(maximum.y, vertex.y), max(maximum.z, vertex.z))
            }
            return (minimum, maximum)
        case .plane:
            return (center, center)
        }
    }

    private func boundsOverlap(_ a: (min: Vector3, max: Vector3), _ b: (min: Vector3, max: Vector3)) -> Bool {
        a.min.x <= b.max.x && a.max.x >= b.min.x
            && a.min.y <= b.max.y && a.max.y >= b.min.y
            && a.min.z <= b.max.z && a.max.z >= b.min.z
    }

    private func makePlaneConstraint(
        _ slot: Int,
        normal: Vector3,
        offset: Float,
        staticSlot: Int,
        contactedSlots: inout Set<Int>,
        stableRestingSlots: inout Set<Int>
    ) -> ContactConstraint? {
        guard normal.length() > 0,
              let contact = planeContact(for: slot, normal: normal, offset: offset) else { return nil }

        contactedSlots.insert(slot)
        if contact.isStableRestingContact {
            stableRestingSlots.insert(slot)
        }

        let inverseMassA = store.inverseMass[slot]
        let inverseInertiaA = store.worldInverseInertia[slot]
        let material = combinedMaterial(store.material[slot], store.material[staticSlot])
        let points = makePointStates(
            a: slot, b: nil, normal: normal, points: contact.points,
            aInverseMass: inverseMassA, bInverseMass: 0,
            aInverseInertia: inverseInertiaA, bInverseInertia: zeroInertia,
            restitution: material.restitution
        )
        return ContactConstraint(
            a: slot, b: nil,
            key: ContactKey(a: handle(slot), b: handle(staticSlot)),
            normal: normal, friction: material.friction,
            aInverseMass: inverseMassA, bInverseMass: 0,
            aInverseInertia: inverseInertiaA, bInverseInertia: zeroInertia,
            points: points, separation: .plane(offset: offset),
            eventOtherSlot: staticSlot,
            eventPoint: contact.point, eventPenetration: contact.penetration
        )
    }

    /// Precomputes the per-point solver data (radii, effective masses, friction tangent, restitution
    /// bias) for a manifold. `normal` points toward body A (the push-A-out direction); for static
    /// contacts `b` is nil and the second body is treated as immovable.
    private func makePointStates(
        a: Int,
        b: Int?,
        normal: Vector3,
        points: [Vector3],
        aInverseMass: Float,
        bInverseMass: Float,
        aInverseInertia: simd_float3x3,
        bInverseInertia: simd_float3x3,
        restitution: Float
    ) -> [ContactPointState] {
        let centerA = colliderWorldCenter(a)
        let centerB = b.map { colliderWorldCenter($0) }
        var states: [ContactPointState] = []
        states.reserveCapacity(points.count)

        for point in points {
            let radiusA = point - centerA
            let radiusB = centerB.map { point - $0 } ?? .zero
            let normalMass = aInverseMass + bInverseMass
                + angularContactMass(aInverseInertia, radius: radiusA, direction: normal)
                + angularContactMass(bInverseInertia, radius: radiusB, direction: normal)

            let velocityA = contactVelocity(a, radius: radiusA)
            let velocityB = b.map { contactVelocity($0, radius: radiusB) } ?? .zero
            let relative = velocityA - velocityB
            let approachSpeed = Vector3.dot(relative, normal)
            let effectiveRestitution = -approachSpeed > settings.restingVelocityThreshold ? restitution : 0

            let tangentVelocity = relative - normal * approachSpeed
            let tangentSpeed = tangentVelocity.length()
            let tangent = tangentSpeed > 1e-6 ? tangentVelocity / tangentSpeed : .zero
            let tangentMass = tangent == .zero ? 0 : aInverseMass + bInverseMass
                + angularContactMass(aInverseInertia, radius: radiusA, direction: tangent)
                + angularContactMass(bInverseInertia, radius: radiusB, direction: tangent)

            states.append(ContactPointState(
                point: point, radiusA: radiusA, radiusB: radiusB,
                normalMass: normalMass, tangent: tangent, tangentMass: tangentMass,
                restitutionBias: effectiveRestitution * approachSpeed
            ))
        }

        return states
    }

    /// Unified dynamic-vs-static-collider contact for box, convex-hull, and sphere statics. The static
    /// slot is treated as an infinite-mass body B (`bInverseMass`/inertia already zero in the store), so
    /// the contact routes through the very same narrowphase used for dynamic pairs and therefore hits
    /// from any direction (side hits included). The constraint keeps `b == nil` so the solver never
    /// tries to move the static; the static slot is carried in the separation and event fields for
    /// penetration recompute and contact publishing.
    private func makeStaticConstraint(
        _ slot: Int,
        _ staticSlot: Int,
        contactedSlots: inout Set<Int>,
        stableRestingSlots: inout Set<Int>
    ) -> ContactConstraint? {
        // `dynamicPairContact` returns a normal pointing from the first slot (A, dynamic) toward the
        // second (B, static).
        guard let contact = dynamicPairContact(slot, staticSlot) else { return nil }

        contactedSlots.insert(slot)
        // Unlike the old top-face-only path (which always parked the body as a stable rest), the unified
        // path only marks a support-like contact: the normal must push the body up, the box/hull must be
        // face-aligned with it, and there must be a real (≥3-point) manifold — a body scraping a wall
        // (normal.y ≈ 0) is contacted but never parked, so it stays awake.
        if isStableStaticRestingContact(slot: slot, firstToSecondNormal: contact.normal, points: contact.points) {
            stableRestingSlots.insert(slot)
        }

        let inverseMassA = store.inverseMass[slot]
        let inverseInertiaA = store.worldInverseInertia[slot]
        // `contact.normal` points A→B (dynamic→static); negate so the constraint normal pushes A out.
        let normal = -contact.normal
        let material = combinedMaterial(store.material[slot], store.material[staticSlot])
        let points = makePointStates(
            a: slot, b: nil, normal: normal, points: contact.points,
            aInverseMass: inverseMassA, bInverseMass: 0,
            aInverseInertia: inverseInertiaA, bInverseInertia: zeroInertia,
            restitution: material.restitution
        )
        return ContactConstraint(
            a: slot, b: nil,
            key: ContactKey(a: handle(slot), b: handle(staticSlot)),
            normal: normal, friction: material.friction,
            aInverseMass: inverseMassA, bInverseMass: 0,
            aInverseInertia: inverseInertiaA, bInverseInertia: zeroInertia,
            points: points, separation: .pair(other: staticSlot),
            eventOtherSlot: staticSlot,
            eventPoint: average(contact.points), eventPenetration: contact.penetration
        )
    }

    /// Support-like test for parking a dynamic body resting on a static collider, mirroring the
    /// box-plane/dynamic-pair criteria: the push-A-out normal points upward (`normal.y > 0.5`), the
    /// body is face-aligned with that normal, and the manifold has ≥3 points. `firstToSecondNormal`
    /// points from the dynamic body toward the static (A→B), so the push-A-out normal is its negation.
    private func isStableStaticRestingContact(
        slot: Int,
        firstToSecondNormal: Vector3,
        points: [Vector3]
    ) -> Bool {
        guard points.count >= 3 else { return false }
        let pushOutNormal = -firstToSecondNormal
        guard pushOutNormal.y > 0.5 else { return false }
        return isSlotAlignedWithSupport(slot, normal: pushOutNormal)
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
        case .sphere, .plane:
            return false
        }
    }

    private func makeDynamicConstraint(
        _ a: Int,
        _ b: Int,
        contactedSlots: inout Set<Int>,
        stableRestingSlots: inout Set<Int>
    ) -> ContactConstraint? {
        guard !store.flags[a].contains(.trigger), !store.flags[b].contains(.trigger) else { return nil }
        // Cheap pre-cull before the expensive narrowphase: two resting (sleeping/immovable) bodies can
        // neither move nor wake each other, so skip them entirely. A moving body vs a sleeper still
        // runs, so impacts continue to wake sleepers. This keeps a settled debris pile near-free.
        guard isSolvable(a) || isSolvable(b) else { return nil }
        guard let contact = dynamicPairContact(a, b) else { return nil }

        let wakeContact = BoxBoxContact(normal: contact.normal, penetration: contact.penetration, points: contact.points)
        wakeSleepingBodiesForContact(a, b, contact: wakeContact)

        let inverseMassA = store.inverseMass[a]
        let inverseMassB = store.inverseMass[b]
        guard inverseMassA + inverseMassB > 0 else { return nil }

        contactedSlots.insert(a)
        contactedSlots.insert(b)
        markStableDynamicRestingContacts(a, b, contact: wakeContact, stableRestingSlots: &stableRestingSlots)

        // `contact.normal` points first(A)→second(B); the constraint normal pushes A out, away from B.
        let normal = -contact.normal
        let material = combinedMaterial(store.material[a], store.material[b])
        let inverseInertiaA = store.worldInverseInertia[a]
        let inverseInertiaB = store.worldInverseInertia[b]
        let points = makePointStates(
            a: a, b: b, normal: normal, points: contact.points,
            aInverseMass: inverseMassA, bInverseMass: inverseMassB,
            aInverseInertia: inverseInertiaA, bInverseInertia: inverseInertiaB,
            restitution: material.restitution
        )
        return ContactConstraint(
            a: a, b: b,
            key: ContactKey(a: handle(a), b: handle(b)),
            normal: normal, friction: material.friction,
            aInverseMass: inverseMassA, bInverseMass: inverseMassB,
            aInverseInertia: inverseInertiaA, bInverseInertia: inverseInertiaB,
            points: points, separation: .pair(other: b),
            eventOtherSlot: b,
            eventPoint: average(contact.points), eventPenetration: contact.penetration
        )
    }

    /// Narrow-phase for a dynamic pair: oriented SAT for box/box, AABB fallback otherwise. The
    /// returned normal points first(A)→second(B).
    private func dynamicPairContact(
        _ a: Int,
        _ b: Int
    ) -> (normal: Vector3, penetration: Float, points: [Vector3])? {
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

    /// One accumulated sequential-impulse pass over a manifold: clamp the per-point normal impulse to
    /// stay non-negative, then bound friction by the Coulomb cone of the accumulated normal impulse.
    private func solveVelocityConstraint(_ constraint: inout ContactConstraint) {
        for index in constraint.points.indices where constraint.points[index].normalMass > 1e-9 {
            let point = constraint.points[index]
            let normalSpeed = Vector3.dot(relativeVelocity(constraint, point), constraint.normal)
            var delta = -(normalSpeed + point.restitutionBias) / point.normalMass
            let updated = max(0, point.normalImpulse + delta)
            delta = updated - point.normalImpulse
            constraint.points[index].normalImpulse = updated
            applyConstraintImpulse(constraint, point, constraint.normal * delta)
        }

        guard constraint.friction > 0 else { return }

        for index in constraint.points.indices where constraint.points[index].tangentMass > 1e-9 {
            let point = constraint.points[index]
            let tangentSpeed = Vector3.dot(relativeVelocity(constraint, point), point.tangent)
            var delta = -tangentSpeed / point.tangentMass
            let limit = constraint.friction * constraint.points[index].normalImpulse
            let updated = clamp(point.tangentImpulse + delta, -limit, limit)
            delta = updated - point.tangentImpulse
            constraint.points[index].tangentImpulse = updated
            applyConstraintImpulse(constraint, point, point.tangent * delta)
        }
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

    /// Seeds each contact point's accumulated normal impulse from the nearest point cached last step
    /// (matched by proximity). Only the normal impulse is warm-started: the friction tangent here is
    /// derived from the contact's instantaneous velocity, so it has no stable cross-frame direction to
    /// carry an impulse along. Unmatched points start cold at zero.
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
            }
        }
    }

    /// Applies a constraint's seeded normal impulses to the bodies before the iteration loop.
    private func warmStart(_ constraint: ContactConstraint) {
        for point in constraint.points where point.normalImpulse != 0 {
            applyConstraintImpulse(constraint, point, constraint.normal * point.normalImpulse)
        }
    }

    /// Caches this step's solved normal impulses for next step's warm start, dropping contacts that ended.
    private func storeWarmStart(_ constraints: [ContactConstraint]) {
        var cache: [ContactKey: [StoredImpulse]] = [:]
        cache.reserveCapacity(constraints.count)
        for constraint in constraints {
            cache[constraint.key] = constraint.points.map {
                StoredImpulse(point: $0.point, normalImpulse: $0.normalImpulse, tangentImpulse: 0)
            }
        }
        warmStartCache = cache
    }

    /// One positional-correction pass for a single contact: recompute the current penetration along
    /// the fixed normal and push the bodies apart, capped, weighted by inverse mass.
    ///
    /// - Important: correction mutates *store* positions, never `node.position`. Writing node
    ///   transforms from inside the correction loop was the audit's core Finding-1 cost (each write
    ///   invalidates world transforms); nodes are updated once at sync-out.
    private func correctPosition(_ constraint: ContactConstraint) {
        let inverseMassSum = constraint.aInverseMass + constraint.bInverseMass
        guard inverseMassSum > 0 else { return }

        let depth = positionalCorrectionDepth(for: currentPenetration(constraint))
        guard depth > 0 else { return }

        // `normal` points toward A (push-A-out): move A along it, B against it.
        let correction = constraint.normal * (depth / inverseMassSum)
        if constraint.aInverseMass > 0 {
            store.worldPosition[constraint.a] = store.worldPosition[constraint.a] + correction * constraint.aInverseMass
        }
        if let b = constraint.b, constraint.bInverseMass > 0 {
            store.worldPosition[b] = store.worldPosition[b] - correction * constraint.bInverseMass
        }
    }

    /// Current penetration of a contact from the live store transforms, without re-running detection.
    private func currentPenetration(_ constraint: ContactConstraint) -> Float {
        switch constraint.separation {
        case let .plane(offset):
            // Deepest vertex below the plane: penetration = offset − min(dot(vertex, normal)).
            return offset - projectionInterval(constraint.a, along: constraint.normal).min
        case let .pair(other):
            // `normal` points toward A (push-A-out); the first→second axis is its negation. A's max and
            // the other slot's min along that axis bound the overlap. The other slot may be a static
            // (immovable) or dynamic partner — either has a live store transform.
            let firstToSecond = -constraint.normal
            let aMax = projectionInterval(constraint.a, along: firstToSecond).max
            let otherMin = projectionInterval(other, along: firstToSecond).min
            return aMax - otherMin
        }
    }

    /// Projection interval `[min, max]` of a collider onto `axis` from its live store transform.
    private func projectionInterval(_ slot: Int, along axis: Vector3) -> (min: Float, max: Float) {
        let center = colliderWorldCenter(slot)
        switch store.shape[slot] {
        case let .sphere(radius):
            let centerDistance = Vector3.dot(center, axis)
            let safeRadius = max(0, radius)
            return (centerDistance - safeRadius, centerDistance + safeRadius)
        case .plane:
            let centerDistance = Vector3.dot(center, axis)
            return (centerDistance, centerDistance)
        case .box, .convexHull:
            var minimum = Float.greatestFiniteMagnitude
            var maximum = -Float.greatestFiniteMagnitude
            for vertex in worldVertices(slot) {
                let distance = Vector3.dot(vertex, axis)
                minimum = min(minimum, distance)
                maximum = max(maximum, distance)
            }
            return minimum <= maximum ? (minimum, maximum) : (Vector3.dot(center, axis), Vector3.dot(center, axis))
        }
    }

    /// World-space vertices of a box or convex-hull collider (empty for other shapes).
    private func worldVertices(_ slot: Int) -> [Vector3] {
        switch store.shape[slot] {
        case .box:
            return boxFrame(slot)?.vertices ?? []
        case let .convexHull(hull):
            return convexFrame(slot, hull: hull).vertices
        case .sphere, .plane:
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
        guard diagonal != .zero else { return simd_float3x3(diagonal: simd_float3(0, 0, 0)) }
        let rotation = simd_float3x3(simdQuat(orientation))
        let inverseLocal = simd_float3x3(diagonal: simd_float3(diagonal.x, diagonal.y, diagonal.z))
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

        case .plane:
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
        case .plane:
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
        case .plane:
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
        case .sphere, .plane: return false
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
        case .sphere, .plane:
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

    private func positionalCorrectionDepth(for penetration: Float) -> Float {
        let correctedDepth = max(0, penetration - settings.penetrationSlop)
        guard settings.maximumPositionCorrection > 0 else { return correctedDepth }
        return min(correctedDepth, settings.maximumPositionCorrection)
    }

    private func clampVelocities(_ slots: [Int]) {
        for slot in slots {
            clampVelocities(slot)
        }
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
        store.worldInverseInertia[slot] = worldInverseInertia(
            localDiagonal: store.localInverseInertiaDiagonal[slot],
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
        case .plane:
            return .zero
        }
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
private struct ContactKey: Hashable {
    let a: BodyHandle
    let b: BodyHandle
}

/// A contact point's accumulated impulses carried to the next frame, matched by proximity.
private struct StoredImpulse {
    let point: Vector3
    let normalImpulse: Float
    let tangentImpulse: Float
}

/// Per-contact-point solver state: cached radii/effective masses plus the accumulated impulses that
/// carry across solver iterations.
private struct ContactPointState {
    let point: Vector3
    let radiusA: Vector3
    let radiusB: Vector3
    let normalMass: Float
    let tangent: Vector3
    let tangentMass: Float
    let restitutionBias: Float
    var normalImpulse: Float = 0
    var tangentImpulse: Float = 0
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
