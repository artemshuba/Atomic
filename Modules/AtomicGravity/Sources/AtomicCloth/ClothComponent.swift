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

    /// Persistent render mesh with a stable id; ``updateRenderMesh()`` mutates its vertices in place so
    /// the renderer re-uploads one GPU buffer instead of churning a new mesh every frame.
    public private(set) var mesh: Mesh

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
        self.mesh = Mesh(
            vertices: ClothComponent.buildVertices(state: state, rows: rows, columns: columns, color: color),
            indices: self.indices
        )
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

    // Last owning-node transform the cloth solved against; a change wakes it so a gizmo move/rotate
    // (the only interaction wired so far) re-drapes the cloth even from rest.
    private var lastNodePosition: Vector3?
    private var lastNodeOrientation: Quaternion?
    private var lastNodeScale: Vector3?

    /// Wakes the cloth if the owning `node`'s transform changed since the last step, so moving or
    /// rotating the node makes the sheet re-settle in its new pose. Particles live in the node's local
    /// frame, so the render follows the node automatically; this just re-arms the solver.
    ///
    /// Orientation is compared against ``Node/orientation`` (the canonical quaternion), not the derived
    /// Euler ``Node/rotation`` accessor, so equivalent poses near gimbal lock do not spuriously wake it.
    public func syncToNode(_ node: Node) {
        guard lastNodePosition != node.position
            || lastNodeOrientation != node.orientation
            || lastNodeScale != node.scale else { return }
        wake()
        lastNodePosition = node.position
        lastNodeOrientation = node.orientation
        lastNodeScale = node.scale
    }

    /// Rebuilds the persistent render mesh's vertices in place. Keeping a stable ``Mesh/id`` and only
    /// bumping ``Mesh/contentVersion`` lets the renderer re-upload the *same* GPU buffer each frame
    /// instead of allocating and freeing a brand-new one (which dominated the per-frame cost), without
    /// changing topology.
    public func updateRenderMesh() {
        mesh.vertices = ClothComponent.buildVertices(state: state, rows: rows, columns: columns, color: color)
    }

    // MARK: - Private

    /// Builds per-particle vertices (position + central-difference smooth normal) for `state`.
    private static func buildVertices(state: ClothState, rows: Int, columns: Int, color: Vector3) -> [Vertex] {
        func index(_ row: Int, _ column: Int) -> Int { row * columns + column }
        func normal(_ row: Int, _ column: Int) -> Vector3 {
            let left = state.positions[index(row, max(0, column - 1))]
            let right = state.positions[index(row, min(columns - 1, column + 1))]
            let up = state.positions[index(max(0, row - 1), column)]
            let down = state.positions[index(min(rows - 1, row + 1), column)]
            let n = Vector3.cross(down - up, right - left)
            let length = n.length()
            return length > 1e-6 ? n / length : Vector3(0, 0, 1)
        }
        var vertices: [Vertex] = []
        vertices.reserveCapacity(state.positions.count)
        for row in 0..<rows {
            for column in 0..<columns {
                vertices.append(Vertex(position: state.positions[index(row, column)], color: color, normal: normal(row, column)))
            }
        }
        return vertices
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
