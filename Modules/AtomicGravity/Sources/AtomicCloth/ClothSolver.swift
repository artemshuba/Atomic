import Foundation
import simd
import AtomicBase

/// Tuning for the XPBD cloth solver.
public struct ClothSettings: Sendable, Equatable {
    /// Default sub-steps per fixed step. XPBD stays stable for typical cloth well below the old 12;
    /// fewer sub-steps cut solver cost almost linearly.
    public static let defaultSubsteps = 8
    /// Default max particle speed (m/s) under which the cloth is treated as at rest. See ``sleepThreshold``.
    public static let defaultSleepThreshold: Float = 0.05
    /// Default number of consecutive sub-threshold frames before the cloth sleeps.
    public static let defaultSleepFrameCount = 30

    /// Gravity acceleration.
    public var gravity: Vector3
    /// Sub-steps per fixed step. XPBD converges via many small steps with one constraint pass each
    /// (Macklin 2019), which is more stable than one big step with many iterations.
    public var substeps: Int
    /// XPBD compliance (m/N) of the stretch constraints; `0` = inextensible/stiff.
    public var stretchCompliance: Float
    /// XPBD compliance of the bending constraints; larger = floppier cloth.
    public var bendCompliance: Float
    /// Per-step velocity damping fraction (0…1).
    public var damping: Float
    /// Particle thickness used for collisions against ``ClothCollider``s.
    public var collisionRadius: Float
    /// Max particle speed (m/s) below which the cloth is considered at rest; the ``ClothSystem`` then
    /// stops solving it until it is woken. `0` disables sleeping.
    public var sleepThreshold: Float
    /// Consecutive sub-threshold frames required before sleeping (debounces brief lulls).
    public var sleepFrameCount: Int

    public init(
        gravity: Vector3 = Vector3(0, -9.81, 0),
        substeps: Int = ClothSettings.defaultSubsteps,
        stretchCompliance: Float = 0,
        bendCompliance: Float = 0.002,
        damping: Float = 0.01,
        collisionRadius: Float = 0.02,
        sleepThreshold: Float = ClothSettings.defaultSleepThreshold,
        sleepFrameCount: Int = ClothSettings.defaultSleepFrameCount
    ) {
        self.gravity = gravity
        self.substeps = max(1, substeps)
        self.stretchCompliance = max(0, stretchCompliance)
        self.bendCompliance = max(0, bendCompliance)
        self.damping = min(max(0, damping), 1)
        self.collisionRadius = max(0, collisionRadius)
        self.sleepThreshold = max(0, sleepThreshold)
        self.sleepFrameCount = max(1, sleepFrameCount)
    }
}

/// An analytic collider the cloth resolves against. Kept inside the cloth module so cloth depends only
/// on AtomicBase; coupling to rigid-body colliders is a later, shared-interface step.
public struct ClothCollider: Sendable, Equatable {
    public enum Shape: Sendable, Equatable {
        case plane(normal: Vector3, offset: Float)
        case sphere(center: Vector3, radius: Float)
    }
    public var shape: Shape
    public init(shape: Shape) { self.shape = shape }

    public static func plane(normal: Vector3 = Vector3(0, 1, 0), offset: Float = 0) -> ClothCollider {
        ClothCollider(shape: .plane(normal: normal.normalized(), offset: offset))
    }
    public static func sphere(center: Vector3, radius: Float) -> ClothCollider {
        ClothCollider(shape: .sphere(center: center, radius: max(0, radius)))
    }
}

/// A distance constraint between two particles (used for stretch, shear, and bending).
public struct ClothDistanceConstraint: Sendable, Equatable {
    public let a: Int
    public let b: Int
    public let restLength: Float
    public let compliance: Float
}

/// Mutable cloth state: particle positions/velocities, inverse masses (0 = pinned), and constraints.
public struct ClothState: Sendable {
    public var positions: [Vector3]
    public var velocities: [Vector3]
    public var inverseMass: [Float]
    public var constraints: [ClothDistanceConstraint]
    /// Set by ``ClothSolver/step(_:settings:colliders:deltaTime:)`` once the cloth has stayed below the
    /// sleep threshold long enough; the ``ClothSystem`` then skips solving/rebuilding it until woken.
    public var isAtRest = false
    /// Consecutive sub-threshold frames so far (internal to the sleep heuristic).
    public var restFrameCounter = 0

    public init(positions: [Vector3], velocities: [Vector3], inverseMass: [Float], constraints: [ClothDistanceConstraint]) {
        self.positions = positions
        self.velocities = velocities
        self.inverseMass = inverseMass
        self.constraints = constraints
    }

    /// Builds a rectangular cloth grid (row-major: index = row * columns + column) with structural,
    /// shear, and bending distance constraints. `origin` is the (row 0, column 0) corner; each step
    /// across columns adds `columnStep`, each step down rows adds `rowStep`.
    public static func grid(
        rows: Int,
        columns: Int,
        origin: Vector3,
        columnStep: Vector3,
        rowStep: Vector3,
        particleMass: Float,
        stretchCompliance: Float,
        bendCompliance: Float,
        isPinned: (_ row: Int, _ column: Int) -> Bool
    ) -> ClothState {
        precondition(rows >= 2 && columns >= 2, "cloth grid needs at least 2x2")
        var positions: [Vector3] = []
        var inverseMass: [Float] = []
        positions.reserveCapacity(rows * columns)
        inverseMass.reserveCapacity(rows * columns)
        let safeInverseMass = particleMass > 0 ? 1 / particleMass : 0

        for row in 0..<rows {
            for column in 0..<columns {
                positions.append(origin + columnStep * Float(column) + rowStep * Float(row))
                inverseMass.append(isPinned(row, column) ? 0 : safeInverseMass)
            }
        }

        func index(_ row: Int, _ column: Int) -> Int { row * columns + column }
        func rest(_ i: Int, _ j: Int) -> Float { (positions[i] - positions[j]).length() }

        var constraints: [ClothDistanceConstraint] = []
        for row in 0..<rows {
            for column in 0..<columns {
                let here = index(row, column)
                // Structural (right, down)
                if column + 1 < columns {
                    let other = index(row, column + 1)
                    constraints.append(.init(a: here, b: other, restLength: rest(here, other), compliance: stretchCompliance))
                }
                if row + 1 < rows {
                    let other = index(row + 1, column)
                    constraints.append(.init(a: here, b: other, restLength: rest(here, other), compliance: stretchCompliance))
                }
                // Shear (both diagonals of the cell)
                if row + 1 < rows && column + 1 < columns {
                    let d1a = here, d1b = index(row + 1, column + 1)
                    constraints.append(.init(a: d1a, b: d1b, restLength: rest(d1a, d1b), compliance: stretchCompliance))
                    let d2a = index(row + 1, column), d2b = index(row, column + 1)
                    constraints.append(.init(a: d2a, b: d2b, restLength: rest(d2a, d2b), compliance: stretchCompliance))
                }
                // Bending (skip-one neighbours)
                if column + 2 < columns {
                    let other = index(row, column + 2)
                    constraints.append(.init(a: here, b: other, restLength: rest(here, other), compliance: bendCompliance))
                }
                if row + 2 < rows {
                    let other = index(row + 2, column)
                    constraints.append(.init(a: here, b: other, restLength: rest(here, other), compliance: bendCompliance))
                }
            }
        }

        return ClothState(
            positions: positions,
            velocities: Array(repeating: .zero, count: rows * columns),
            inverseMass: inverseMass,
            constraints: constraints
        )
    }
}

/// Stateless XPBD cloth integrator (small-steps: substeps with one constraint pass each).
///
/// The hot loops run on `SIMD3<Float>` scratch buffers: the engine's `Vector3` is a scalar struct, so
/// the per-constraint vector math (subtract, length, normalize) only vectorizes when expressed in
/// `simd`. Positions/velocities are converted to and from `Vector3` once per step (O(n)), negligible
/// next to the O(substeps × constraints) inner loop, which keeps the public ``ClothState`` on `Vector3`.
public enum ClothSolver {
    public static func step(
        _ state: inout ClothState,
        settings: ClothSettings,
        colliders: [ClothCollider],
        deltaTime: Float,
        transform: Matrix4x4 = .identity()
    ) {
        guard deltaTime > 0, !state.positions.isEmpty else { return }
        let substeps = max(1, settings.substeps)
        let h = deltaTime / Float(substeps)
        let inverseH = 1 / h
        let count = state.positions.count
        let dampingScale = max(0, 1 - settings.damping)
        let inverseMass = state.inverseMass

        // Particles are stored in the cloth's local (node) frame. Bring world gravity and colliders
        // into that frame so moving or rotating the owning node makes the cloth fall and re-drape
        // correctly in its new pose, instead of carrying its own gravity/floor around rigidly.
        let worldToLocal = transform.inverse
        let gravityLocal = worldToLocal * Vector4(settings.gravity.x, settings.gravity.y, settings.gravity.z, 0)
        let gravity = SIMD3<Float>(gravityLocal.x, gravityLocal.y, gravityLocal.z)

        // SIMD scratch (converted back to `Vector3` at the end).
        var positions = [SIMD3<Float>](repeating: .zero, count: count)
        var velocities = [SIMD3<Float>](repeating: .zero, count: count)
        for i in 0..<count {
            positions[i] = SIMD3(state.positions[i].x, state.positions[i].y, state.positions[i].z)
            velocities[i] = SIMD3(state.velocities[i].x, state.velocities[i].y, state.velocities[i].z)
        }
        var previous = positions
        let simdColliders = colliders.map { SimdCollider($0, worldToLocal: worldToLocal) }
        var lambdas = [Float](repeating: 0, count: state.constraints.count)

        for _ in 0..<substeps {
            // Predict
            for i in 0..<count where inverseMass[i] > 0 {
                previous[i] = positions[i]
                velocities[i] += gravity * h
                positions[i] += velocities[i] * h
            }

            // One XPBD pass over the distance constraints.
            for k in lambdas.indices { lambdas[k] = 0 }
            for k in state.constraints.indices {
                let constraint = state.constraints[k]
                let wa = inverseMass[constraint.a]
                let wb = inverseMass[constraint.b]
                let w = wa + wb
                if w == 0 { continue }
                let delta = positions[constraint.a] - positions[constraint.b]
                let lengthSquared = simd_length_squared(delta)
                if lengthSquared < 1e-18 { continue }
                let length = lengthSquared.squareRoot()
                let direction = delta / length
                let error = length - constraint.restLength
                let alphaTilde = constraint.compliance * inverseH * inverseH
                let deltaLambda = (-error - alphaTilde * lambdas[k]) / (w + alphaTilde)
                lambdas[k] += deltaLambda
                let correction = direction * deltaLambda
                if wa > 0 { positions[constraint.a] += correction * wa }
                if wb > 0 { positions[constraint.b] -= correction * wb }
            }

            // Collisions (project positions out of colliders).
            if !simdColliders.isEmpty {
                for i in 0..<count where inverseMass[i] > 0 {
                    positions[i] = resolveCollisions(positions[i], colliders: simdColliders, radius: settings.collisionRadius)
                }
            }

            // Derive velocity from the position change and damp.
            for i in 0..<count where inverseMass[i] > 0 {
                velocities[i] = (positions[i] - previous[i]) * (inverseH * dampingScale)
            }
        }

        // Sleep heuristic: once the fastest particle stays under the threshold for enough consecutive
        // frames, mark the cloth at rest so ``ClothSystem`` can stop solving/rebuilding it. A `0`
        // threshold disables sleeping (it stays awake forever).
        if settings.sleepThreshold > 0 {
            var maxSpeedSquared: Float = 0
            for i in 0..<count where inverseMass[i] > 0 {
                maxSpeedSquared = max(maxSpeedSquared, simd_length_squared(velocities[i]))
            }
            if maxSpeedSquared < settings.sleepThreshold * settings.sleepThreshold {
                state.restFrameCounter += 1
                if state.restFrameCounter >= settings.sleepFrameCount { state.isAtRest = true }
            } else {
                state.restFrameCounter = 0
                state.isAtRest = false
            }
        }

        for i in 0..<count {
            state.positions[i] = Vector3(positions[i].x, positions[i].y, positions[i].z)
            state.velocities[i] = Vector3(velocities[i].x, velocities[i].y, velocities[i].z)
        }
    }

    /// Pre-converted `SIMD3` form of a ``ClothCollider`` so the per-particle collision loop doesn't
    /// re-read scalar `Vector3` fields each iteration.
    private struct SimdCollider {
        enum Shape {
            case plane(normal: SIMD3<Float>, offset: Float)
            case sphere(center: SIMD3<Float>, radius: Float)
        }
        let shape: Shape
        /// Converts the (world-space) collider into the cloth's local frame via `worldToLocal`.
        init(_ collider: ClothCollider, worldToLocal: Matrix4x4) {
            switch collider.shape {
            case let .plane(normal, offset):
                let normalDir = worldToLocal * Vector4(normal.x, normal.y, normal.z, 0)
                var localNormal = SIMD3<Float>(normalDir.x, normalDir.y, normalDir.z)
                let length = simd_length(localNormal)
                localNormal = length > 1e-6 ? localNormal / length : SIMD3(normal.x, normal.y, normal.z)
                // A point on the world plane, mapped to local, fixes the local offset (rigid-transform safe).
                let pointOnPlane = worldToLocal * Vector4(normal.x * offset, normal.y * offset, normal.z * offset, 1)
                let localOffset = simd_dot(localNormal, SIMD3<Float>(pointOnPlane.x, pointOnPlane.y, pointOnPlane.z))
                shape = .plane(normal: localNormal, offset: localOffset)
            case let .sphere(center, radius):
                let localCenter = worldToLocal * Vector4(center.x, center.y, center.z, 1)
                shape = .sphere(center: SIMD3(localCenter.x, localCenter.y, localCenter.z), radius: radius)
            }
        }
    }

    private static func resolveCollisions(_ position: SIMD3<Float>, colliders: [SimdCollider], radius: Float) -> SIMD3<Float> {
        var result = position
        for collider in colliders {
            switch collider.shape {
            case let .plane(normal, offset):
                let distance = simd_dot(normal, result) - offset
                if distance < radius { result += normal * (radius - distance) }
            case let .sphere(center, sphereRadius):
                let delta = result - center
                let length = simd_length(delta)
                let minimum = sphereRadius + radius
                if length < minimum {
                    result = length > 1e-9 ? center + delta * (minimum / length) : center + SIMD3<Float>(0, minimum, 0)
                }
            }
        }
        return result
    }
}
