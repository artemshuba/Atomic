import Foundation
import AtomicBase

/// Marks a node as an XPBD cloth sheet. Holds the simulation state (in world space) plus the grid
/// topology needed to rebuild a render ``Mesh`` each step. The ``ClothSystem`` steps it and writes
/// the updated mesh into the node's ``MeshComponent``.
@MainActor
public final class ClothComponent: Component {
    public weak var node: Node?

    public var state: ClothState
    public let rows: Int
    public let columns: Int
    public var settings: ClothSettings
    public var colliders: [ClothCollider]
    public var color: Vector3

    /// Triangle indices (constant). Emitted double-sided so the sheet is visible from both faces.
    private let indices: [UInt32]

    public init(
        state: ClothState,
        rows: Int,
        columns: Int,
        settings: ClothSettings,
        colliders: [ClothCollider],
        color: Vector3
    ) {
        self.state = state
        self.rows = rows
        self.columns = columns
        self.settings = settings
        self.colliders = colliders
        self.color = color
        self.indices = ClothComponent.buildIndices(rows: rows, columns: columns)
    }

    /// Builds a rectangular cloth sheet. Particle positions are world-space, so the owning node should
    /// keep an identity transform.
    public static func grid(
        rows: Int,
        columns: Int,
        origin: Vector3,
        columnStep: Vector3,
        rowStep: Vector3,
        particleMass: Float = 1,
        settings: ClothSettings = ClothSettings(),
        colliders: [ClothCollider] = [],
        color: Vector3 = Vector3(0.6, 0.7, 0.9),
        isPinned: (_ row: Int, _ column: Int) -> Bool = { _, _ in false }
    ) -> ClothComponent {
        let state = ClothState.grid(
            rows: rows,
            columns: columns,
            origin: origin,
            columnStep: columnStep,
            rowStep: rowStep,
            particleMass: particleMass,
            stretchCompliance: settings.stretchCompliance,
            bendCompliance: settings.bendCompliance,
            isPinned: isPinned
        )
        return ClothComponent(state: state, rows: rows, columns: columns, settings: settings, colliders: colliders, color: color)
    }

    /// Wakes a sleeping cloth so the system resumes solving it. Call after perturbing it (dragging a
    /// pin, moving a collider, applying an impulse).
    public func wake() {
        state.isAtRest = false
        state.restFrameCounter = 0
    }

    /// A render mesh for the current particle positions, with smooth per-particle normals. A fresh
    /// mesh id forces the renderer to re-upload the changed vertices each frame.
    public func renderMesh() -> Mesh {
        var vertices: [Vertex] = []
        vertices.reserveCapacity(state.positions.count)
        for row in 0..<rows {
            for column in 0..<columns {
                let position = state.positions[index(row, column)]
                vertices.append(Vertex(position: position, color: color, normal: normal(row: row, column: column)))
            }
        }
        return Mesh(vertices: vertices, indices: indices)
    }

    // MARK: - Private

    private func index(_ row: Int, _ column: Int) -> Int { row * columns + column }

    /// Central-difference surface normal at a grid particle (one-sided at the edges).
    private func normal(row: Int, column: Int) -> Vector3 {
        let left = state.positions[index(row, max(0, column - 1))]
        let right = state.positions[index(row, min(columns - 1, column + 1))]
        let up = state.positions[index(max(0, row - 1), column)]
        let down = state.positions[index(min(rows - 1, row + 1), column)]
        let tangentU = right - left
        let tangentV = down - up
        let normal = Vector3.cross(tangentV, tangentU)
        let length = normal.length()
        return length > 1e-6 ? normal / length : Vector3(0, 0, 1)
    }

    private static func buildIndices(rows: Int, columns: Int) -> [UInt32] {
        var indices: [UInt32] = []
        indices.reserveCapacity((rows - 1) * (columns - 1) * 12)
        for row in 0..<(rows - 1) {
            for column in 0..<(columns - 1) {
                let topLeft = UInt32(row * columns + column)
                let topRight = topLeft + 1
                let bottomLeft = UInt32((row + 1) * columns + column)
                let bottomRight = bottomLeft + 1
                // Front faces
                indices.append(contentsOf: [topLeft, bottomLeft, topRight])
                indices.append(contentsOf: [topRight, bottomLeft, bottomRight])
                // Back faces (reversed winding) so the sheet renders from both sides.
                indices.append(contentsOf: [topLeft, topRight, bottomLeft])
                indices.append(contentsOf: [topRight, bottomRight, bottomLeft])
            }
        }
        return indices
    }
}
