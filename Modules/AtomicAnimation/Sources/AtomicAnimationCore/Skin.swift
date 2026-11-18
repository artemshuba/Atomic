import simd

/// Which joints move each vertex, and how much: a sparse list of influences per vertex.
///
/// Vertices may have any number of influences, so content authored without a four-joint limit loses
/// nothing. Joint numbers index the owning ``Skin``'s ``Skin/jointNames``.
public struct SkinBinding: Sendable, Equatable {
    public struct Influence: Sendable, Equatable {
        public var vertex: Int
        public var joint: Int
        public var weight: Float

        public init(vertex: Int, joint: Int, weight: Float) {
            self.vertex = vertex
            self.joint = joint
            self.weight = weight
        }
    }

    public let vertexCount: Int
    /// Vertex `v`'s influences are `joints[offsets[v]..<offsets[v + 1]]` with matching `weights`.
    public let offsets: [Int32]
    public let joints: [Int32]
    public let weights: [Float]

    /// Influences below `threshold` are dropped and each vertex's remaining weights are normalised to
    /// sum to 1. A vertex left with no influence stays where its rest position puts it.
    public init(vertexCount: Int, influences: [Influence], threshold: Float = 1e-4) {
        var perVertex = [[(joint: Int32, weight: Float)]](repeating: [], count: vertexCount)
        for influence in influences where influence.weight >= threshold {
            precondition(influence.vertex >= 0 && influence.vertex < vertexCount, "influence on a missing vertex")
            precondition(influence.joint >= 0, "negative joint number")
            perVertex[influence.vertex].append((Int32(influence.joint), influence.weight))
        }
        var offsets: [Int32] = [0]
        offsets.reserveCapacity(vertexCount + 1)
        var joints: [Int32] = []
        var weights: [Float] = []
        for list in perVertex {
            let total = list.reduce(Float(0)) { $0 + $1.weight }
            for entry in list.sorted(by: { $0.joint < $1.joint }) {
                joints.append(entry.joint)
                weights.append(total > 0 ? entry.weight / total : 0)
            }
            offsets.append(Int32(joints.count))
        }
        self.vertexCount = vertexCount
        self.offsets = offsets
        self.joints = joints
        self.weights = weights
    }
}

/// A skin: the joints a ``SkinBinding`` refers to, by name, and where each sat when the mesh was
/// bound (its inverse bind matrix, mesh space to joint space).
public struct Skin: Sendable, Equatable {
    public enum BindingError: Error, Equatable, CustomStringConvertible {
        case missingJoint(String)
        case jointOutOfRange(Int)

        public var description: String {
            switch self {
            case .missingJoint(let name): "the skeleton has no joint named \(name)"
            case .jointOutOfRange(let joint): "the binding refers to joint \(joint), past the skin's joint list"
            }
        }
    }

    public let jointNames: [String]
    public let inverseBindMatrices: [simd_float4x4]
    public let binding: SkinBinding

    /// A skin with authored inverse bind matrices (as glTF stores them).
    public init(jointNames: [String], inverseBindMatrices: [simd_float4x4], binding: SkinBinding) throws {
        precondition(jointNames.count == inverseBindMatrices.count, "one inverse bind matrix per joint")
        if let highest = binding.joints.max(), Int(highest) >= jointNames.count {
            throw BindingError.jointOutOfRange(Int(highest))
        }
        self.jointNames = jointNames
        self.inverseBindMatrices = inverseBindMatrices
        self.binding = binding
    }

    /// A skin bound in `skeleton`'s bind pose: each inverse bind matrix is the inverse of the joint's
    /// bind model transform.
    public init(jointNames: [String], binding: SkinBinding, boundTo skeleton: Skeleton) throws {
        let bind = skeleton.bindModelTransforms
        let inverses = try jointNames.map { name -> simd_float4x4 in
            guard let index = skeleton.index(of: name) else { throw BindingError.missingJoint(name) }
            return bind[index].inverse
        }
        try self.init(jointNames: jointNames, inverseBindMatrices: inverses, binding: binding)
    }
}

/// Sparse per-vertex offsets for one named morph channel, added to the rest mesh before skinning.
public struct MorphTarget: Sendable, Equatable {
    public var channel: String
    public var vertices: [UInt32]
    public var positionDeltas: [SIMD3<Float>]
    /// Normal offsets for the same vertices, or empty when the target does not change normals.
    public var normalDeltas: [SIMD3<Float>]

    public init(channel: String, vertices: [UInt32], positionDeltas: [SIMD3<Float>],
                normalDeltas: [SIMD3<Float>] = []) {
        precondition(vertices.count == positionDeltas.count, "one position delta per vertex")
        precondition(normalDeltas.isEmpty || normalDeltas.count == vertices.count, "one normal delta per vertex")
        self.channel = channel
        self.vertices = vertices
        self.positionDeltas = positionDeltas
        self.normalDeltas = normalDeltas
    }
}

/// Everything needed to deform one mesh, in engine-neutral terms. Importers fill this in.
public struct SkinnedGeometry: Sendable, Equatable {
    /// Rest positions and normals in the skin's mesh space.
    public var positions: [SIMD3<Float>]
    public var normals: [SIMD3<Float>]
    /// Rest tangents (xyz along +u, w the bitangent's sign), one per position, or empty when the mesh
    /// has none.
    public var tangents: [SIMD4<Float>]
    public var skin: Skin
    public var morphs: [MorphTarget]

    public init(positions: [SIMD3<Float>], normals: [SIMD3<Float>], tangents: [SIMD4<Float>] = [], skin: Skin,
                morphs: [MorphTarget] = []) {
        precondition(positions.count == normals.count, "one normal per position")
        precondition(tangents.isEmpty || tangents.count == positions.count, "one tangent per position, or none")
        precondition(skin.binding.vertexCount == positions.count, "the skin binds another vertex count")
        self.positions = positions
        self.normals = normals
        self.tangents = tangents
        self.skin = skin
        self.morphs = morphs
    }
}
