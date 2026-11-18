import simd

/// Deforms one ``SkinnedGeometry`` on the CPU: morph targets, then linear blend skinning.
///
/// The geometry is resolved against a skeleton once (joint names to joint indices, morph channels to
/// pose weights). Each ``update(modelTransforms:morphWeights:)`` then rewrites ``positions`` and
/// ``normals`` (and ``tangents``) in place and the axis-aligned ``bounds`` of the result.
///
/// Positions are in the skeleton's model space. Normals and tangents are transformed by the blended
/// matrix's linear part and renormalised, which is exact for rotations and uniform scale. Morph targets
/// leave tangents alone; shading makes them orthogonal to the morphed normal.
public final class SkinDeformer {
    /// Morph channels the skeleton does not have; their targets are ignored.
    public let unmatchedMorphChannels: [String]
    public private(set) var positions: [SIMD3<Float>]
    public private(set) var normals: [SIMD3<Float>]
    /// Deformed tangents (xyz, with the rest bitangent sign in w), or empty when the geometry has none.
    public private(set) var tangents: [SIMD4<Float>]
    /// The smallest box around ``positions``, or `nil` for an empty mesh.
    public private(set) var bounds: (min: SIMD3<Float>, max: SIMD3<Float>)?

    private let skeleton: Skeleton
    private let restPositions: [SIMD3<Float>]
    private let restNormals: [SIMD3<Float>]
    private let restTangents: [SIMD4<Float>]
    private let binding: SkinBinding
    /// Skeleton joint index for each skin joint.
    private let skeletonJoints: [Int]
    private let inverseBindMatrices: [simd_float4x4]
    private let morphs: [(weight: Int, target: MorphTarget)]
    private var palette: [simd_float4x4]
    private var morphedPositions: [SIMD3<Float>]
    private var morphedNormals: [SIMD3<Float>]
    private var modelTransforms: [simd_float4x4] = []

    /// - Throws: ``Skin/BindingError/missingJoint(_:)`` when the skin names a joint the skeleton lacks.
    public init(geometry: SkinnedGeometry, skeleton: Skeleton) throws {
        self.skeleton = skeleton
        skeletonJoints = try geometry.skin.jointNames.map { name in
            guard let index = skeleton.index(of: name) else { throw Skin.BindingError.missingJoint(name) }
            return index
        }
        var unmatched: [String] = []
        var morphs: [(Int, MorphTarget)] = []
        for target in geometry.morphs {
            if let channel = skeleton.morphChannelIndex(of: target.channel) {
                morphs.append((channel, target))
            } else if !unmatched.contains(target.channel) {
                unmatched.append(target.channel)
            }
        }
        unmatchedMorphChannels = unmatched
        self.morphs = morphs
        restPositions = geometry.positions
        restNormals = geometry.normals
        restTangents = geometry.tangents
        binding = geometry.skin.binding
        inverseBindMatrices = geometry.skin.inverseBindMatrices
        palette = [simd_float4x4](repeating: matrix_identity_float4x4, count: skeletonJoints.count)
        morphedPositions = geometry.positions
        morphedNormals = geometry.normals
        positions = geometry.positions
        normals = geometry.normals
        tangents = geometry.tangents
        update(pose: skeleton.bindPose)
    }

    /// Deforms for `pose`, a pose of the skeleton this deformer was built with.
    public func update(pose: SkeletonPose) {
        skeleton.modelTransforms(for: pose, into: &modelTransforms)
        update(modelTransforms: modelTransforms, morphWeights: pose.morphWeights)
    }

    /// Deforms for joint model transforms (``Skeleton/modelTransforms(for:into:)``) and morph weights
    /// (one per skeleton morph channel) computed by the caller, so several meshes share one evaluation.
    ///
    /// - Performance: Allocation-free; O(influences + morph deltas).
    public func update(modelTransforms: [simd_float4x4], morphWeights: [Float]) {
        precondition(modelTransforms.count == skeleton.joints.count, "transforms of another skeleton")
        for index in palette.indices {
            palette[index] = modelTransforms[skeletonJoints[index]] * inverseBindMatrices[index]
        }
        let morphed = applyMorphs(morphWeights)
        let sourcePositions = morphed ? morphedPositions : restPositions
        let sourceNormals = morphed ? morphedNormals : restNormals
        var low = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
        var high = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)
        binding.offsets.withUnsafeBufferPointer { offsets in
        binding.joints.withUnsafeBufferPointer { joints in
        binding.weights.withUnsafeBufferPointer { weights in
        palette.withUnsafeBufferPointer { palette in
        sourcePositions.withUnsafeBufferPointer { rest in
        sourceNormals.withUnsafeBufferPointer { restNormals in
        positions.withUnsafeMutableBufferPointer { out in
        normals.withUnsafeMutableBufferPointer { outNormals in
        restTangents.withUnsafeBufferPointer { restTangents in
        tangents.withUnsafeMutableBufferPointer { outTangents in
            let hasTangents = !outTangents.isEmpty
            for vertex in 0..<out.count {
                let start = Int(offsets[vertex]), end = Int(offsets[vertex + 1])
                guard start < end else {
                    out[vertex] = rest[vertex]
                    outNormals[vertex] = restNormals[vertex]
                    if hasTangents { outTangents[vertex] = restTangents[vertex] }
                    low = simd_min(low, rest[vertex])
                    high = simd_max(high, rest[vertex])
                    continue
                }
                var c0 = SIMD4<Float>.zero, c1 = SIMD4<Float>.zero, c2 = SIMD4<Float>.zero, c3 = SIMD4<Float>.zero
                for influence in start..<end {
                    let matrix = palette[Int(joints[influence])], weight = weights[influence]
                    c0 += matrix.columns.0 * weight
                    c1 += matrix.columns.1 * weight
                    c2 += matrix.columns.2 * weight
                    c3 += matrix.columns.3 * weight
                }
                let p = rest[vertex], n = restNormals[vertex]
                let position = SIMD3(c0.x, c0.y, c0.z) * p.x + SIMD3(c1.x, c1.y, c1.z) * p.y
                    + SIMD3(c2.x, c2.y, c2.z) * p.z + SIMD3(c3.x, c3.y, c3.z)
                let normal = SIMD3(c0.x, c0.y, c0.z) * n.x + SIMD3(c1.x, c1.y, c1.z) * n.y + SIMD3(c2.x, c2.y, c2.z) * n.z
                let length = simd_length(normal)
                out[vertex] = position
                outNormals[vertex] = length > 0 ? normal / length : n
                low = simd_min(low, position)
                high = simd_max(high, position)

                if hasTangents {
                    let t = restTangents[vertex]
                    let tangent = SIMD3(c0.x, c0.y, c0.z) * t.x + SIMD3(c1.x, c1.y, c1.z) * t.y
                        + SIMD3(c2.x, c2.y, c2.z) * t.z
                    let tangentLength = simd_length(tangent)
                    outTangents[vertex] = tangentLength > 0 ? SIMD4(tangent / tangentLength, t.w) : t
                }
            }
        }
        }
        }
        }
        }
        }
        }
        }
        }
        }
        bounds = positions.isEmpty ? nil : (low, high)
    }

    /// Writes rest + Σ weight × delta into the morph buffers. Returns whether any morph applied.
    private func applyMorphs(_ weights: [Float]) -> Bool {
        guard morphs.contains(where: { $0.weight < weights.count && weights[$0.weight] != 0 }) else { return false }
        for index in morphedPositions.indices {
            morphedPositions[index] = restPositions[index]
            morphedNormals[index] = restNormals[index]
        }
        for (channel, target) in morphs where channel < weights.count && weights[channel] != 0 {
            let weight = weights[channel]
            for (index, vertex) in target.vertices.enumerated() {
                morphedPositions[Int(vertex)] += target.positionDeltas[index] * weight
                if !target.normalDeltas.isEmpty { morphedNormals[Int(vertex)] += target.normalDeltas[index] * weight }
            }
        }
        return true
    }
}
