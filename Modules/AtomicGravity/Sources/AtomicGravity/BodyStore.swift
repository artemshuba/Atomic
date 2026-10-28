import Foundation
import simd
import AtomicBase

/// A generational handle to a body slot in ``BodyStore``.
///
/// The `index` addresses a dense slot; `generation` guards against stale references after a slot is
/// freed and reused. A handle is only valid while ``BodyStore/isValid(_:)`` returns `true`. Handles —
/// not `ObjectIdentifier` — are the keys used by warm-start caches and contact bookkeeping so the
/// solver hot path never hashes scene-graph object identities.
struct BodyHandle: Hashable {
    var index: Int32
    var generation: Int32
}

/// Per-body flags stored in the SoA body store.
///
/// These mirror the authoring state drained from ``RigidBodyComponent`` at sync-in so the solver can
/// decide participation without touching the component. `dynamic` is set only for bodies the solver
/// integrates and writes back; static/kinematic colliders get slots (with `inverseMass == 0`) but not
/// this flag.
struct BodyFlags: OptionSet {
    let rawValue: UInt8

    /// The body is a solver-owned dynamic body (integrated and written back to its node).
    static let dynamic = BodyFlags(rawValue: 1 << 0)
    /// The body is currently parked (resting) and skips integration and sync-out.
    static let sleeping = BodyFlags(rawValue: 1 << 1)
    /// Simulation is enabled for this body.
    static let simulationEnabled = BodyFlags(rawValue: 1 << 2)
    /// Host/editor transform editing owns this body's pose this step (solver leaves it alone).
    static let manualTransform = BodyFlags(rawValue: 1 << 3)
    /// The collider is an overlap-only trigger and produces no contact response.
    static let trigger = BodyFlags(rawValue: 1 << 4)
}

/// Flat structure-of-arrays store of per-body simulation state owned by ``PhysicsWorld``.
///
/// The solver reads and writes body pose, velocity, and mass/inertia through dense slot indices here;
/// it never touches `Node`, `RigidBodyComponent`, or `ObjectIdentifier` hash maps inside its
/// iterations. Node/component state is synced *into* the store once at step
/// start and written *back* once at step end.
///
/// - Important: All arrays are the same length and are addressed by the same slot `Int`. A slot is
///   live only while `generations[slot]` matches the handle that named it; freed slots are recycled
///   through `freeSlots` with a bumped generation, which invalidates any handle still holding the old
///   generation.
@MainActor
struct BodyStore {
    // Identity / lifetime.
    private(set) var generations: [Int32] = []
    private(set) var alive: [Bool] = []
    private var freeSlots: [Int] = []

    // Pose.
    var worldPosition: [Vector3] = []
    var orientation: [Quaternion] = []

    // Velocity.
    var linearVelocity: [Vector3] = []
    var angularVelocity: [Vector3] = []

    // TGS substep integration inputs (drained from the component once at sync-in, then applied per
    // substep). `linearAcceleration`/`angularAcceleration` are the continuous force/torque terms;
    // gravity is added separately at solve time (scaled per body). Damping is a per-step rate.
    var gravityScale: [Float] = []
    var linearAcceleration: [Vector3] = []
    var angularAcceleration: [Vector3] = []
    var linearDamping: [Float] = []
    var angularDamping: [Float] = []

    // TGS position deltas accumulated across substeps (Box2D v3 `deltaPosition`/`deltaRotation`).
    // Reset at the start of the solve; the contact anchors track separation against these so no
    // re-detection is needed mid-step. Composed back onto pose at sync-out.
    var basePosition: [Vector3] = []
    var baseOrientation: [Quaternion] = []
    var deltaPosition: [Vector3] = []
    var deltaRotation: [Quaternion] = []

    // Mass / inertia.
    var mass: [Float] = []
    var inverseMass: [Float] = []
    /// The body's local-space inverse inertia. For simple shapes this is a diagonal tensor (kept as a
    /// `Vector3` for the isotropic/box math); a compound body's parallel-axis-composed inverse inertia
    /// is a full symmetric 3×3 and lives in ``localInverseInertia`` instead — this diagonal is left
    /// zero for compounds and the full tensor is authoritative. Both feed ``worldInverseInertia``.
    var localInverseInertiaDiagonal: [Vector3] = []
    /// The body's local-space inverse inertia as a full 3×3, authoritative for every shape (simple
    /// shapes seed it from ``localInverseInertiaDiagonal``; compounds seed it from their parallel-axis
    /// composition). ``worldInverseInertia`` is `R · localInverseInertia · Rᵀ`.
    var localInverseInertia: [simd_float3x3] = []
    var worldInverseInertia: [simd_float3x3] = []
    /// Local-space centre-of-mass offset relative to the node origin (i.e. relative to the collider's
    /// own ``ColliderComponent/center`` offset). Nonzero only for asymmetric compounds; the body pose
    /// stays the node origin and this offset only participates in the inertia composition (documented
    /// approximation — rotation is about the node origin, not the COM).
    var centerOfMassOffset: [Vector3] = []

    // Shape / material.
    var shape: [CollisionShape] = []
    var colliderCenterOffset: [Vector3] = []
    var material: [PhysicsMaterial] = []
    var flags: [BodyFlags] = []

    // Sleep bookkeeping: quiet-frame counter persisted across steps, reconciled to the component's
    // sleep state at sync-out. Reset when a slot is freed.
    var sleepCandidateFrames: [Int] = []

    // Per-step scratch (cleared/refreshed each step, index-addressed).
    var worldAABB: [(min: Vector3, max: Vector3)] = []
    var axes: [(x: Vector3, y: Vector3, z: Vector3)?] = []
    var polyhedronFrame: [PolyhedronFrame??] = []

    var count: Int { generations.count }

    /// Whether `handle` still names a live slot at the current generation.
    func isValid(_ handle: BodyHandle) -> Bool {
        let slot = Int(handle.index)
        return slot >= 0 && slot < generations.count && alive[slot]
            && generations[slot] == handle.generation
    }

    /// Whether the slot at `index` is currently live.
    func isAlive(_ index: Int) -> Bool {
        index >= 0 && index < alive.count && alive[index]
    }

    /// The handle naming the live slot at `index`, or `nil` if the slot is free.
    func handle(at index: Int) -> BodyHandle? {
        guard isAlive(index) else { return nil }
        return BodyHandle(index: Int32(index), generation: generations[index])
    }

    /// Allocates a slot (reusing a freed one when available) and returns its handle.
    ///
    /// The returned handle's generation is the slot's current generation; callers write the body's
    /// state into the slot arrays immediately after allocation.
    mutating func allocate() -> BodyHandle {
        if let slot = freeSlots.popLast() {
            alive[slot] = true
            return BodyHandle(index: Int32(slot), generation: generations[slot])
        }

        let slot = generations.count
        generations.append(0)
        alive.append(true)
        worldPosition.append(.zero)
        orientation.append(.identity)
        linearVelocity.append(.zero)
        angularVelocity.append(.zero)
        gravityScale.append(1)
        linearAcceleration.append(.zero)
        angularAcceleration.append(.zero)
        linearDamping.append(0)
        angularDamping.append(0)
        basePosition.append(.zero)
        baseOrientation.append(.identity)
        deltaPosition.append(.zero)
        deltaRotation.append(.identity)
        mass.append(1)
        inverseMass.append(0)
        localInverseInertiaDiagonal.append(.zero)
        localInverseInertia.append(simd_float3x3(diagonal: simd_float3(0, 0, 0)))
        worldInverseInertia.append(simd_float3x3(diagonal: simd_float3(0, 0, 0)))
        centerOfMassOffset.append(.zero)
        shape.append(.plane())
        colliderCenterOffset.append(.zero)
        material.append(PhysicsMaterial())
        flags.append([])
        sleepCandidateFrames.append(0)
        worldAABB.append((.zero, .zero))
        axes.append(nil)
        polyhedronFrame.append(.none)
        return BodyHandle(index: Int32(slot), generation: 0)
    }

    /// Frees `slot`, bumping its generation so any lingering handle is invalidated on the next check.
    mutating func free(_ slot: Int) {
        guard isAlive(slot) else { return }
        alive[slot] = false
        generations[slot] &+= 1
        linearVelocity[slot] = .zero
        angularVelocity[slot] = .zero
        sleepCandidateFrames[slot] = 0
        axes[slot] = nil
        polyhedronFrame[slot] = .none
        freeSlots.append(slot)
    }

    /// Clears the per-step scratch caches (`axes`, `polyhedronFrame`) for every live slot.
    ///
    /// Called at step start: rotation only changes in integrate (before detection and correction),
    /// so the axes memo is valid for the whole step once refilled; polyhedron frames are refilled
    /// lazily during constraint building and consumed before positional correction moves bodies.
    mutating func clearStepScratch() {
        for index in axes.indices where alive[index] {
            axes[index] = nil
            polyhedronFrame[index] = .none
        }
    }
}
