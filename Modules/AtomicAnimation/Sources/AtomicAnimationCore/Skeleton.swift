import simd

/// A named joint hierarchy with its bind pose, plus the names of the morph weights a pose carries.
///
/// Joints are ordered so that every parent comes before its children; evaluating a pose is then one
/// forward pass. Names are unique and are how clips, skins and attachments find joints, so content
/// from different sources meets on one skeleton without agreeing on indices.
public struct Skeleton: Sendable, Equatable {
    public struct Joint: Sendable, Equatable {
        public var name: String
        /// Index of the parent joint, or `nil` for a root.
        public var parent: Int?
        /// The joint's bind (rest) transform relative to its parent.
        public var bindTransform: JointTransform

        public init(name: String, parent: Int?, bindTransform: JointTransform) {
            self.name = name
            self.parent = parent
            self.bindTransform = bindTransform
        }
    }

    public enum ValidationError: Error, Equatable, CustomStringConvertible {
        /// The joint at `joint` names a parent at or after itself.
        case parentNotBeforeChild(joint: Int)
        case duplicateJointName(String)
        case duplicateMorphChannel(String)

        public var description: String {
            switch self {
            case .parentNotBeforeChild(let joint): "joint \(joint) names a parent that does not precede it"
            case .duplicateJointName(let name): "two joints are named \(name)"
            case .duplicateMorphChannel(let name): "two morph channels are named \(name)"
            }
        }
    }

    public let joints: [Joint]
    /// Names of the morph weights in ``SkeletonPose/morphWeights``, in order.
    public let morphChannels: [String]
    private let jointIndices: [String: Int]
    private let morphIndices: [String: Int]

    /// - Throws: ``ValidationError`` when a parent does not precede its child or a name repeats.
    public init(joints: [Joint], morphChannels: [String] = []) throws {
        var jointIndices = [String: Int](minimumCapacity: joints.count)
        for (index, joint) in joints.enumerated() {
            if let parent = joint.parent, parent < 0 || parent >= index {
                throw ValidationError.parentNotBeforeChild(joint: index)
            }
            guard jointIndices.updateValue(index, forKey: joint.name) == nil else {
                throw ValidationError.duplicateJointName(joint.name)
            }
        }
        var morphIndices = [String: Int](minimumCapacity: morphChannels.count)
        for (index, name) in morphChannels.enumerated() {
            guard morphIndices.updateValue(index, forKey: name) == nil else {
                throw ValidationError.duplicateMorphChannel(name)
            }
        }
        self.joints = joints
        self.morphChannels = morphChannels
        self.jointIndices = jointIndices
        self.morphIndices = morphIndices
    }

    public static func == (lhs: Skeleton, rhs: Skeleton) -> Bool {
        lhs.joints == rhs.joints && lhs.morphChannels == rhs.morphChannels
    }

    public func index(of jointName: String) -> Int? { jointIndices[jointName] }

    public func morphChannelIndex(of name: String) -> Int? { morphIndices[name] }

    /// Every joint at its bind transform, every morph weight at zero.
    public var bindPose: SkeletonPose {
        SkeletonPose(localTransforms: joints.map(\.bindTransform),
                     morphWeights: [Float](repeating: 0, count: morphChannels.count))
    }

    /// Fills `transforms` with each joint's transform relative to the skeleton's root space
    /// ("model space") for `pose`.
    ///
    /// - Performance: Allocation-free when `transforms` already holds `joints.count` matrices.
    public func modelTransforms(for pose: SkeletonPose, into transforms: inout [simd_float4x4]) {
        precondition(pose.localTransforms.count == joints.count, "the pose belongs to another skeleton")
        if transforms.count != joints.count {
            transforms = [simd_float4x4](repeating: matrix_identity_float4x4, count: joints.count)
        }
        joints.withUnsafeBufferPointer { joints in
            pose.localTransforms.withUnsafeBufferPointer { local in
                transforms.withUnsafeMutableBufferPointer { model in
                    for index in 0..<joints.count {
                        let matrix = local[index].matrix
                        if let parent = joints[index].parent {
                            model[index] = model[parent] * matrix
                        } else {
                            model[index] = matrix
                        }
                    }
                }
            }
        }
    }

    /// The model-space transform of every joint in the bind pose.
    public var bindModelTransforms: [simd_float4x4] {
        var transforms: [simd_float4x4] = []
        modelTransforms(for: bindPose, into: &transforms)
        return transforms
    }
}

/// One pose of a ``Skeleton``: a local transform per joint and a weight per morph channel.
public struct SkeletonPose: Sendable, Equatable {
    public var localTransforms: [JointTransform]
    public var morphWeights: [Float]

    public init(localTransforms: [JointTransform], morphWeights: [Float] = []) {
        self.localTransforms = localTransforms
        self.morphWeights = morphWeights
    }

    /// This pose moved `weight` of the way toward `other`, per joint and per morph weight.
    ///
    /// - Parameter mask: Optional per-joint multipliers of `weight` (for example 1 for the upper body
    ///   and 0 for the legs); joints past the end of the mask use 1. Morph weights use `weight`.
    public func blended(with other: SkeletonPose, weight: Float, mask: [Float]? = nil) -> SkeletonPose {
        var result = self
        result.blend(with: other, weight: weight, mask: mask)
        return result
    }

    /// In-place form of ``blended(with:weight:mask:)``.
    public mutating func blend(with other: SkeletonPose, weight: Float, mask: [Float]? = nil) {
        precondition(other.localTransforms.count == localTransforms.count
                     && other.morphWeights.count == morphWeights.count, "poses of different skeletons")
        guard weight != 0 else { return }
        for index in localTransforms.indices {
            let w = weight * (mask.flatMap { index < $0.count ? $0[index] : nil } ?? 1)
            if w != 0 {
                localTransforms[index] = localTransforms[index].interpolated(to: other.localTransforms[index], w)
            }
        }
        for index in morphWeights.indices {
            morphWeights[index] += (other.morphWeights[index] - morphWeights[index]) * weight
        }
    }
}
