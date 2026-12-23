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
    /// The smallest box around ``positions``, or `nil` for an empty mesh.
    public private(set) var bounds: (min: SIMD3<Float>, max: SIMD3<Float>)?

    public var positions: [SIMD3<Float>] { deformed.positions }
    public var normals: [SIMD3<Float>] { deformed.normals }
    /// Deformed tangents (xyz, with the rest bitangent sign in w), or empty when the geometry has none.
    public var tangents: [SIMD4<Float>] { deformed.tangents }

    /// The result as one value, for publishing it without copying the arrays.
    package private(set) var deformed: SkinnedAttributes

    private let skeleton: Skeleton
    private let rest: SkinnedAttributes
    private let binding: SkinBinding
    /// Skeleton joint index for each skin joint.
    private let skeletonJoints: [Int]
    private let inverseBindMatrices: [simd_float4x4]
    private let morphs: [(weight: Int, target: MorphTarget)]
    private var palette: [simd_float4x4]
    /// ``rest`` with the pose's morphs added; its tangents stay those of ``rest``.
    private var morphed: SkinnedAttributes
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
        rest = SkinnedAttributes(positions: geometry.positions, normals: geometry.normals,
                                 tangents: geometry.tangents)
        binding = geometry.skin.binding
        inverseBindMatrices = geometry.skin.inverseBindMatrices
        palette = [simd_float4x4](repeating: matrix_identity_float4x4, count: skeletonJoints.count)
        morphed = rest
        deformed = rest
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
        let hasMorphs = applyMorphs(morphWeights)
        bounds = binding.blend(hasMorphs ? morphed : rest, palette: palette, into: &deformed)
    }

    /// Writes rest + Σ weight × delta into the morph buffers. Returns whether any morph applied.
    private func applyMorphs(_ weights: [Float]) -> Bool {
        guard morphs.contains(where: { $0.weight < weights.count && weights[$0.weight] != 0 }) else { return false }
        for index in morphed.positions.indices {
            morphed.positions[index] = rest.positions[index]
            morphed.normals[index] = rest.normals[index]
        }
        for (channel, target) in morphs where channel < weights.count && weights[channel] != 0 {
            let weight = weights[channel]
            for (index, vertex) in target.vertices.enumerated() {
                morphed.positions[Int(vertex)] += target.positionDeltas[index] * weight
                if !target.normalDeltas.isEmpty { morphed.normals[Int(vertex)] += target.normalDeltas[index] * weight }
            }
        }
        return true
    }
}
