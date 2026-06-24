import Foundation
import AtomicBase

/// Tuning for the XPBD cloth solver.
public struct ClothSettings: Sendable, Equatable {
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

    public init(
        gravity: Vector3 = Vector3(0, -9.81, 0),
        substeps: Int = 12,
        stretchCompliance: Float = 0,
        bendCompliance: Float = 0.002,
        damping: Float = 0.01,
        collisionRadius: Float = 0.02
    ) {
        self.gravity = gravity
        self.substeps = max(1, substeps)
        self.stretchCompliance = max(0, stretchCompliance)
        self.bendCompliance = max(0, bendCompliance)
        self.damping = min(max(0, damping), 1)
        self.collisionRadius = max(0, collisionRadius)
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
public enum ClothSolver {
    public static func step(_ state: inout ClothState, settings: ClothSettings, colliders: [ClothCollider], deltaTime: Float) {
        guard deltaTime > 0, !state.positions.isEmpty else { return }
        let substeps = max(1, settings.substeps)
        let h = deltaTime / Float(substeps)
        let inverseH = 1 / h
        let gravity = settings.gravity
        let count = state.positions.count
        let dampingScale = max(0, 1 - settings.damping)

        var previous = state.positions
        var lambdas = [Float](repeating: 0, count: state.constraints.count)

        for _ in 0..<substeps {
            // Predict
            for i in 0..<count where state.inverseMass[i] > 0 {
                previous[i] = state.positions[i]
                state.velocities[i] = state.velocities[i] + gravity * h
                state.positions[i] = state.positions[i] + state.velocities[i] * h
            }

            // One XPBD pass over the distance constraints.
            for k in lambdas.indices { lambdas[k] = 0 }
            for k in state.constraints.indices {
                let constraint = state.constraints[k]
                let wa = state.inverseMass[constraint.a]
                let wb = state.inverseMass[constraint.b]
                let w = wa + wb
                if w == 0 { continue }
                let delta = state.positions[constraint.a] - state.positions[constraint.b]
                let length = delta.length()
                if length < 1e-9 { continue }
                let direction = delta / length
                let error = length - constraint.restLength
                let alphaTilde = constraint.compliance * inverseH * inverseH
                let deltaLambda = (-error - alphaTilde * lambdas[k]) / (w + alphaTilde)
                lambdas[k] += deltaLambda
                let correction = direction * deltaLambda
                if wa > 0 { state.positions[constraint.a] = state.positions[constraint.a] + correction * wa }
                if wb > 0 { state.positions[constraint.b] = state.positions[constraint.b] - correction * wb }
            }

            // Collisions (project positions out of colliders).
            if !colliders.isEmpty {
                for i in 0..<count where state.inverseMass[i] > 0 {
                    state.positions[i] = resolveCollisions(state.positions[i], colliders: colliders, radius: settings.collisionRadius)
                }
            }

            // Derive velocity from the position change and damp.
            for i in 0..<count where state.inverseMass[i] > 0 {
                state.velocities[i] = (state.positions[i] - previous[i]) * (inverseH * dampingScale)
            }
        }
    }

    private static func resolveCollisions(_ position: Vector3, colliders: [ClothCollider], radius: Float) -> Vector3 {
        var result = position
        for collider in colliders {
            switch collider.shape {
            case let .plane(normal, offset):
                let distance = Vector3.dot(normal, result) - offset
                if distance < radius { result = result + normal * (radius - distance) }
            case let .sphere(center, sphereRadius):
                let delta = result - center
                let length = delta.length()
                let minimum = sphereRadius + radius
                if length < minimum {
                    result = length > 1e-9 ? center + delta * (minimum / length) : center + Vector3(0, minimum, 0)
                }
            }
        }
        return result
    }
}
