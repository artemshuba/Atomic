import Foundation
import AtomicBase

/// How a rigid body participates in simulation.
public enum RigidBodyType: Sendable, Equatable {
    /// Immovable collision geometry. The node transform is authoritative.
    case `static`
    /// Simulated by the physics world. The body writes its node transform each fixed step.
    case dynamic
    /// Moved by host code through transforms or future kinematic target APIs.
    case kinematic
}

/// Simple material properties used by the reference rigid-body solver.
public struct PhysicsMaterial: Sendable, Equatable {
    /// Tangential friction coefficient used by the reference solver's contact impulses.
    public var friction: Float
    /// Bounce coefficient in `0...1`.
    public var restitution: Float
    /// Density used by future mass-from-shape helpers.
    public var density: Float

    public init(friction: Float = 0.6, restitution: Float = 0.1, density: Float = 1) {
        self.friction = max(0, friction)
        self.restitution = max(0, min(1, restitution))
        self.density = max(0, density)
    }
}

/// A convex polyhedron collision shape, in collider-local space (relative to ``ColliderComponent/center``).
///
/// Vertices define the shape; faces (outward unit normal + CCW vertex indices) are used for stable
/// resting detection and convex-vs-convex SAT. Fracture chunks produce these directly.
public struct ConvexHull: Sendable, Equatable {
    public struct Face: Sendable, Equatable {
        /// Outward unit normal in collider-local space.
        public var normal: Vector3
        /// Indices into ``ConvexHull/vertices``, counter-clockwise when viewed from outside.
        public var indices: [Int]

        public init(normal: Vector3, indices: [Int]) {
            self.normal = normal
            self.indices = indices
        }
    }

    /// Hull vertices in collider-local space.
    public var vertices: [Vector3]
    /// Hull faces.
    public var faces: [Face]

    public init(vertices: [Vector3], faces: [Face]) {
        self.vertices = vertices
        self.faces = faces
    }
}

/// One convex child of a ``CollisionShape/compound(children:)`` body.
///
/// A compound body is a single rigid body — one store slot, one pose, one velocity — whose collision
/// geometry is several convex shapes at fixed local offsets. Each child carries its own convex
/// ``shape`` and a ``center`` offset in the collider's local space (relative to
/// ``ColliderComponent/center``).
///
/// - Important: `shape` must be a **convex primitive** — `sphere`, `box`, or `convexHull`. A nested
///   `compound`, an infinite `plane`, a `capsule`, or a `triangleMesh` is unsupported and is
///   **ignored** (skipped) by mass aggregation, broadphase, narrowphase, and scene queries; do not
///   author them. This keeps the child set flat so
///   Phase B3 (bond-graph destruction) can reference children by a stable index.
/// - Note: There is **no per-child rotation** in this slice. Fracture chunks bake their orientation
///   into their hull vertices, so a child's orientation is the body's orientation and its only local
///   degree of freedom is the ``center`` translation. Per-child rotation is out of scope for B1.
public struct CompoundChild: Sendable, Equatable {
    /// The child's convex collision shape (`sphere` / `box` / `convexHull`). Nested `compound` and
    /// `plane` are ignored — see the type's discussion.
    public var shape: CollisionShape
    /// The child's local-space center, relative to ``ColliderComponent/center``.
    public var center: Vector3

    public init(shape: CollisionShape, center: Vector3 = .zero) {
        self.shape = shape
        self.center = center
    }
}

/// Collision geometry for the first rigid-body slice.
public enum CollisionShape: Sendable, Equatable {
    /// A sphere centered on the owning node plus ``ColliderComponent/center``.
    case sphere(radius: Float)
    /// A local-space box centered on the owning node plus ``ColliderComponent/center``.
    case box(size: Vector3)
    /// An infinite plane in collider-local space with equation `dot(normal, point) = offset`.
    /// The physics world transforms it by the owning node's pose at sync-in.
    case plane(normal: Vector3 = Vector3(0, 1, 0), offset: Float = 0)
    /// A convex polyhedron centered on the owning node plus ``ColliderComponent/center``.
    case convexHull(ConvexHull)
    /// A single rigid body whose geometry is **several convex children at local offsets** — one store
    /// slot, one pose, one velocity, and volume-weighted aggregated mass/inertia (Phase B1).
    ///
    /// This is the substrate for bonded destruction (Phase B3): a fractured-but-holding object is one
    /// compound body of chunk hulls, and children keep **stable indices** so B3 can reference them.
    ///
    /// Behaviour and approximations:
    /// - Broadphase bounds are the union of the children's world AABBs.
    /// - Narrowphase expands a compound to per-child sub-pairs (compound×simple → one sub-pair per
    ///   child; compound×compound → the cross product, each with an AABB pre-cull), and every colliding
    ///   sub-pair produces its own contact constraint distinguished in the warm-start cache by child
    ///   index.
    /// - Mass aggregation: child volumes (sphere/box exact, convex hull via its local AABB volume —
    ///   consistent with the existing hull-inertia approximation) distribute the authored body mass by
    ///   volume share; the inverse inertia is each child's box-approx tensor about its own center,
    ///   parallel-axis shifted to the compound centre of mass, summed. The body's pose is still the
    ///   node origin (rotation is about the node origin, not the centre of mass) — the COM only affects
    ///   the inertia composition; this is a documented approximation.
    /// - Children whose `shape` is a nested `compound`, a `plane`, a `capsule`, or a `triangleMesh`
    ///   are ignored.
    case compound(children: [CompoundChild])
    /// A capsule centered on the owning node plus ``ColliderComponent/center``: a segment along the
    /// collider's local +Y axis swept by `radius`. `height` is the total height including both
    /// hemispherical caps (a 1.8 m character is `height: 1.8`); a height at or below `2 * radius` is
    /// a sphere. Negative values are treated as zero.
    ///
    /// The reference solver gives capsules exact closest-feature contacts: a two-point manifold
    /// against planes, one deepest point against other colliders.
    case capsule(radius: Float, height: Float)
    /// A static triangle mesh in collider-local space, relative to ``ColliderComponent/center``.
    /// Triangles are two-sided surfaces with no inside; see ``TriangleMeshShape``.
    ///
    /// Static only: on a dynamic or kinematic body the solver treats the mesh as immovable. Dynamic
    /// bodies collide with each triangle under their bounds (boxes and hulls by a separating-axis
    /// test that prefers the face normal, spheres and capsules by closest features).
    case triangleMesh(TriangleMeshShape)
}

extension CollisionShape {
    /// The local-space core segment endpoints and radius of a sphere or capsule, or `nil`.
    var roundedCore: (start: SIMD3<Float>, end: SIMD3<Float>, radius: Float)? {
        switch self {
        case let .sphere(radius):
            return (.zero, .zero, max(0, radius))
        case let .capsule(radius, height):
            let safeRadius = max(0, radius)
            let halfSegment = max(0, height * 0.5 - safeRadius)
            return (SIMD3(0, -halfSegment, 0), SIMD3(0, halfSegment, 0), safeRadius)
        case .box, .plane, .convexHull, .compound, .triangleMesh:
            return nil
        }
    }
}

/// Attaches collision geometry to a scene node.
///
/// A collider is deliberately separate from ``MeshComponent``. Render meshes are visual geometry;
/// physics shapes should be simple, explicit approximations selected by the host/editor.
///
/// The solver and ``PhysicsQuery`` place a collider by its node's position and orientation and
/// ignore the node's `scale`: a scaled node needs a shape sized in world units. For boxes,
/// ``boxFittingMesh(of:material:isTrigger:)`` and ``boxFromMeshBounds(_:scale:material:isTrigger:)``
/// bake the scale in.
@MainActor
public final class ColliderComponent: Component {
    public weak var node: Node?
    /// Local-space center offset for sphere and box shapes.
    public var center: Vector3
    /// Shape used by the physics world.
    public var shape: CollisionShape
    /// Material used by simple contact response.
    public var material: PhysicsMaterial
    /// Trigger/sensor flag reserved for overlap-only colliders. The first reference solver ignores
    /// triggers for contact response.
    public var isTrigger: Bool

    public init(
        shape: CollisionShape,
        center: Vector3 = .zero,
        material: PhysicsMaterial = PhysicsMaterial(),
        isTrigger: Bool = false
    ) {
        self.shape = shape
        self.center = center
        self.material = material
        self.isTrigger = isTrigger
    }

    /// Creates a box collider from a mesh's local bounds.
    ///
    /// This is a convenience for demos and editor tooling; it still keeps collider authoring
    /// explicit instead of making every render mesh collide automatically.
    public static func boxFromMeshBounds(
        _ mesh: Mesh,
        material: PhysicsMaterial = PhysicsMaterial(),
        isTrigger: Bool = false
    ) -> ColliderComponent {
        boxFromMeshBounds(mesh, scale: Vector3(1, 1, 1), material: material, isTrigger: isTrigger)
    }

    /// Creates a box collider from a mesh's local bounds multiplied by `scale`, normally the scale of
    /// the node the collider goes on, which colliders otherwise ignore. Negative components mirror
    /// the center and keep the size positive.
    public static func boxFromMeshBounds(
        _ mesh: Mesh,
        scale: Vector3,
        material: PhysicsMaterial = PhysicsMaterial(),
        isTrigger: Bool = false
    ) -> ColliderComponent {
        guard let bounds = mesh.bounds else {
            return ColliderComponent(shape: .box(size: Vector3(0, 0, 0)), material: material, isTrigger: isTrigger)
        }

        let extent = bounds.max - bounds.min
        let size = Vector3(abs(extent.x * scale.x), abs(extent.y * scale.y), abs(extent.z * scale.z))
        let middle = (bounds.min + bounds.max) * 0.5
        let center = Vector3(middle.x * scale.x, middle.y * scale.y, middle.z * scale.z)
        return ColliderComponent(shape: .box(size: size), center: center, material: material, isTrigger: isTrigger)
    }

    /// A box collider fitting `node`'s mesh at the node's current `scale`, or `nil` when the node has
    /// no ``MeshComponent``. The size is baked in: changing the scale later does not resize the box.
    public static func boxFittingMesh(
        of node: Node,
        material: PhysicsMaterial = PhysicsMaterial(),
        isTrigger: Bool = false
    ) -> ColliderComponent? {
        guard let mesh = node.getComponent(MeshComponent.self)?.mesh else { return nil }
        return boxFromMeshBounds(mesh, scale: node.scale, material: material, isTrigger: isTrigger)
    }
}

/// A rigid body driven by ``PhysicsSystem``.
@MainActor
public final class RigidBodyComponent: Component {
    public weak var node: Node?
    /// Body participation mode.
    public var bodyType: RigidBodyType
    /// Body mass in kilograms. Dynamic bodies clamp this to a small positive value.
    public var mass: Float {
        didSet { mass = max(0.0001, mass) }
    }
    /// Linear velocity in scene units per second.
    public var linearVelocity: Vector3
    /// Angular velocity in radians per second applied to the node's Euler rotation components.
    public var angularVelocity: Vector3
    /// Linear damping coefficient applied each fixed step.
    public var linearDamping: Float {
        didSet { linearDamping = max(0, linearDamping) }
    }
    /// Angular damping coefficient applied each fixed step.
    public var angularDamping: Float {
        didSet { angularDamping = max(0, angularDamping) }
    }
    /// Multiplier for the world's gravity.
    public var gravityScale: Float
    /// Enables/disables simulation without removing the body.
    public var isSimulationEnabled: Bool
    /// Whether host/editor transform editing temporarily owns this body's pose.
    public private(set) var isManualTransformActive = false
    /// Whether this dynamic body is currently parked by the solver because it is resting in contact.
    public private(set) var isSleeping = false

    private var accumulatedForce: Vector3 = .zero
    private var accumulatedTorque: Vector3 = .zero
    private var accumulatedImpulse: Vector3 = .zero
    private var accumulatedAngularImpulse: Vector3 = .zero
    private var sleepCandidateFrameCount = 0

    public init(
        bodyType: RigidBodyType = .dynamic,
        mass: Float = 1,
        linearVelocity: Vector3 = .zero,
        angularVelocity: Vector3 = .zero,
        linearDamping: Float = 0.02,
        angularDamping: Float = 0.02,
        gravityScale: Float = 1,
        isSimulationEnabled: Bool = true
    ) {
        self.bodyType = bodyType
        self.mass = max(0.0001, mass)
        self.linearVelocity = linearVelocity
        self.angularVelocity = angularVelocity
        self.linearDamping = max(0, linearDamping)
        self.angularDamping = max(0, angularDamping)
        self.gravityScale = gravityScale
        self.isSimulationEnabled = isSimulationEnabled
    }

    /// Adds a continuous force for the next fixed step.
    public func addForce(_ force: Vector3) {
        wakeUpIfNeeded(for: force)
        accumulatedForce = accumulatedForce + force
    }

    /// Adds a continuous torque for the next fixed step.
    public func addTorque(_ torque: Vector3) {
        wakeUpIfNeeded(for: torque)
        accumulatedTorque = accumulatedTorque + torque
    }

    /// Adds an instantaneous impulse for the next fixed step.
    public func applyImpulse(_ impulse: Vector3) {
        wakeUpIfNeeded(for: impulse)
        accumulatedImpulse = accumulatedImpulse + impulse
    }

    /// Adds an instantaneous angular impulse for the next fixed step.
    public func applyAngularImpulse(_ impulse: Vector3) {
        wakeUpIfNeeded(for: impulse)
        accumulatedAngularImpulse = accumulatedAngularImpulse + impulse
    }

    /// Returns a sleeping body to active simulation.
    public func wakeUp() {
        isSleeping = false
        sleepCandidateFrameCount = 0
    }

    /// Parks the body until a future impulse, force, or editor transform wakes it.
    public func sleep() {
        resetTransientMotion()
        isSleeping = true
        sleepCandidateFrameCount = 0
    }

    /// Gives host/editor transform editing priority over solver integration.
    ///
    /// While active, ``PhysicsWorld`` leaves this body's node transform untouched. This lets gizmos or
    /// future play-mode tools move dynamic bodies without fighting the fixed-step solver.
    public func beginManualTransform(resetVelocity: Bool = true) {
        wakeUp()
        isManualTransformActive = true
        if resetVelocity {
            resetTransientMotion()
        }
    }

    /// Keeps a manual transform edit authoritative for the current fixed step.
    public func updateManualTransform(resetVelocity: Bool = true) {
        guard isManualTransformActive else { return }
        if resetVelocity {
            resetTransientMotion()
        }
    }

    /// Returns this body to solver ownership after a host/editor transform edit.
    public func endManualTransform(resetVelocity: Bool = true) {
        guard isManualTransformActive else { return }
        wakeUp()
        isManualTransformActive = false
        if resetVelocity {
            resetTransientMotion()
        }
    }

    func updateSleepState(
        wasContacted: Bool,
        hadStableRestingContact: Bool,
        linearVelocityThreshold: Float,
        angularVelocityThreshold: Float,
        delayFrames: Int
    ) {
        guard bodyType == .dynamic, isSimulationEnabled, !isManualTransformActive else {
            wakeUp()
            return
        }

        if isSleeping {
            return
        }

        guard wasContacted,
              hadStableRestingContact,
              linearVelocity.length() <= linearVelocityThreshold,
              angularVelocity.length() <= angularVelocityThreshold else {
            sleepCandidateFrameCount = 0
            return
        }

        linearVelocity = .zero
        angularVelocity = .zero
        sleepCandidateFrameCount += 1
        if sleepCandidateFrameCount >= max(1, delayFrames) {
            sleep()
        }
    }

    /// Drains the accumulated force/torque/impulse for this step and returns them, without integrating
    /// velocity. Used by the TGS solver, which applies the continuous force/torque per substep and the
    /// instantaneous impulses once. Gravity is added by the solver (scaled per body), so it is not
    /// included here.
    ///
    /// Returned tuple: `linearAcceleration` = force / mass; `angularAcceleration` = torque · I⁻¹;
    /// `linearImpulse` = impulse / mass (a one-shot velocity delta); `angularImpulse` = angular
    /// impulse · I⁻¹ (a one-shot angular-velocity delta).
    func drainAccumulators(inverseInertia: Vector3) -> (
        linearAcceleration: Vector3, angularAcceleration: Vector3,
        linearImpulse: Vector3, angularImpulse: Vector3
    ) {
        let linearAcceleration = accumulatedForce / mass
        let angularAcceleration = componentMultiply(accumulatedTorque, inverseInertia)
        let linearImpulse = accumulatedImpulse / mass
        let angularImpulse = componentMultiply(accumulatedAngularImpulse, inverseInertia)
        accumulatedForce = .zero
        accumulatedTorque = .zero
        accumulatedImpulse = .zero
        accumulatedAngularImpulse = .zero
        return (linearAcceleration, angularAcceleration, linearImpulse, angularImpulse)
    }

    func integrateVelocity(gravity: Vector3, inverseInertia: Vector3, deltaTime: Float) {
        let acceleration = gravity * gravityScale + accumulatedForce / mass
        linearVelocity = linearVelocity + acceleration * deltaTime + accumulatedImpulse / mass
        angularVelocity = angularVelocity
            + componentMultiply(accumulatedTorque, inverseInertia) * deltaTime
            + componentMultiply(accumulatedAngularImpulse, inverseInertia)
        accumulatedForce = .zero
        accumulatedTorque = .zero
        accumulatedImpulse = .zero
        accumulatedAngularImpulse = .zero
    }

    private func resetTransientMotion() {
        linearVelocity = .zero
        angularVelocity = .zero
        accumulatedForce = .zero
        accumulatedTorque = .zero
        accumulatedImpulse = .zero
        accumulatedAngularImpulse = .zero
    }

    private func wakeUpIfNeeded(for vector: Vector3) {
        if vector.length() > 0.000001 {
            wakeUp()
        }
    }
}

private func componentMultiply(_ lhs: Vector3, _ rhs: Vector3) -> Vector3 {
    Vector3(lhs.x * rhs.x, lhs.y * rhs.y, lhs.z * rhs.z)
}
