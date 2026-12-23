import simd

/// Encloses a skinned mesh from its joints alone, without visiting its vertices for every pose.
///
/// A skinned vertex is a weighted mean of where each of its joints would carry it, so it lies in the box
/// around those joints' own vertices. The result is therefore safe for culling, and somewhat larger than the
/// smallest box.
public struct SkinJointBounds: Sendable {
    private struct Box {
        var low = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
        var high = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)

        var isEmpty: Bool { low.x > high.x }

        mutating func include(_ point: SIMD3<Float>) {
            low = simd_min(low, point)
            high = simd_max(high, point)
        }

        /// Includes `box` carried by `matrix`.
        mutating func include(_ box: Box, movedBy matrix: simd_float4x4) {
            let center = (box.low + box.high) / 2, extent = (box.high - box.low) / 2
            let c0 = matrix.columns.0, c1 = matrix.columns.1, c2 = matrix.columns.2
            let moved = matrix * SIMD4(center, 1)
            let reach = simd_abs(SIMD3(c0.x, c0.y, c0.z)) * extent.x + simd_abs(SIMD3(c1.x, c1.y, c1.z)) * extent.y
                + simd_abs(SIMD3(c2.x, c2.y, c2.z)) * extent.z
            include(SIMD3(moved.x, moved.y, moved.z) - reach)
            include(SIMD3(moved.x, moved.y, moved.z) + reach)
        }
    }

    /// The rest vertices each skin joint moves, in mesh space.
    private var jointBoxes: [Box]
    /// The rest vertices no joint moves.
    private var fixedBox = Box()

    /// Measures `positions`, the rest positions `skin` binds.
    /// - Performance: O(influences), once per mesh.
    public init(positions: [SIMD3<Float>], skin: Skin) {
        let binding = skin.binding
        precondition(positions.count == binding.vertexCount, "the skin binds another vertex count")
        jointBoxes = Array(repeating: Box(), count: skin.jointNames.count)
        for (vertex, position) in positions.enumerated() {
            let influences = Int(binding.offsets[vertex])..<Int(binding.offsets[vertex + 1])
            if influences.isEmpty { fixedBox.include(position) }
            for influence in influences { jointBoxes[Int(binding.joints[influence])].include(position) }
        }
    }

    /// A box around the mesh skinned with `palette` (a matrix per skin joint, mesh space to model space), or
    /// `nil` for a mesh without vertices.
    /// - Performance: O(joints).
    public func enclosing(palette: [simd_float4x4]) -> (min: SIMD3<Float>, max: SIMD3<Float>)? {
        precondition(palette.count == jointBoxes.count, "a palette of another skin")
        var result = fixedBox
        for (box, matrix) in zip(jointBoxes, palette) where !box.isEmpty { result.include(box, movedBy: matrix) }
        return result.isEmpty ? nil : (result.low, result.high)
    }
}
