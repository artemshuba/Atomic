import Foundation

public enum AtomicCollisionEvidenceError: Error, Equatable, LocalizedError, Sendable {
    case malformedJSON(String)
    case contract(path: String, reason: String)
    case invalidContactTolerance(String)
    case collisionQuery(preset: String, reason: String)
    case requiredSeparationFailed(
        preset: String,
        firstSemantic: String,
        secondSemantic: String,
        lowerBound: Double,
        tolerance: Float
    )
    case inputRead(path: String, reason: String)
    case reportEncoding(String)
    case outputWrite(path: String, reason: String)

    public var errorDescription: String? {
        switch self {
        case .malformedJSON(let reason):
            return "malformed producer JSON: \(reason)"
        case .contract(let path, let reason):
            return "producer contract violation at \(path): \(reason)"
        case .invalidContactTolerance(let reason):
            return "invalid contact tolerance: \(reason)"
        case .collisionQuery(let preset, let reason):
            return "AtomicCollision query failed for \(preset): \(reason)"
        case .requiredSeparationFailed(
            let preset,
            let firstSemantic,
            let secondSemantic,
            let lowerBound,
            let tolerance
        ):
            return "required separation failed for \(preset) \(firstSemantic)/\(secondSemantic): lowerBound=\(lowerBound), tolerance=\(tolerance)"
        case .inputRead(let path, let reason):
            return "could not read input \(path): \(reason)"
        case .reportEncoding(let reason):
            return "could not encode deterministic report: \(reason)"
        case .outputWrite(let path, let reason):
            return "could not atomically write report \(path): \(reason)"
        }
    }
}

public struct AtomicCollisionEvidenceOptions: Equatable, Sendable {
    public static let `default` = AtomicCollisionEvidenceOptions(
        validatedContactTolerance: 0,
        requireSeparated: false
    )

    public let contactTolerance: Float
    public let requireSeparated: Bool

    public init(contactTolerance: Float = 0, requireSeparated: Bool = false) throws {
        guard contactTolerance.isFinite, contactTolerance >= 0 else {
            throw AtomicCollisionEvidenceError.invalidContactTolerance(
                "must be finite, nonnegative, and representable as Float"
            )
        }
        self.contactTolerance = contactTolerance
        self.requireSeparated = requireSeparated
    }

    private init(validatedContactTolerance: Float, requireSeparated: Bool) {
        contactTolerance = validatedContactTolerance
        self.requireSeparated = requireSeparated
    }
}

struct FloatEvidence: Codable, Equatable, Sendable {
    let value: Float
    let bitPattern: UInt32

    init(_ value: Float) {
        self.value = value
        bitPattern = value.bitPattern
    }

    init(value: Float, bitPattern: UInt32) {
        self.value = value
        self.bitPattern = bitPattern
    }
}

struct DoubleEvidence: Codable, Equatable, Sendable {
    let value: Double
    let bitPattern: UInt64

    init(_ value: Double) {
        self.value = value
        bitPattern = value.bitPattern
    }

    init(value: Double, bitPattern: UInt64) {
        self.value = value
        self.bitPattern = bitPattern
    }
}

struct VectorEvidence: Codable, Equatable, Sendable {
    let values: [Float]
    let bitPatterns: [UInt32]

    init(values: [Float]) {
        self.values = values
        bitPatterns = values.map(\.bitPattern)
    }

    init(values: [Float], bitPatterns: [UInt32]) {
        self.values = values
        self.bitPatterns = bitPatterns
    }
}

struct SourceScopeClaims: Codable, Equatable, Sendable {
    let atomicCollisionQueryValidated: Bool
    let collisionFreeSeparationValidated: Bool
    let responseOrProjectionValidated: Bool
    let meshOrGlobalCoverageValidated: Bool
}

struct SourceScope: Codable, Equatable, Sendable {
    let bindProfileValidated: Bool
    let posedBindRealizationValidated: Bool
    let candidatePairEnumerationValidated: Bool
    let claims: SourceScopeClaims
}

struct SourceConfiguration: Codable, Equatable, Sendable {
    let radiusMargin: FloatEvidence
    let coverageQuantile: DoubleEvidence
    let minimumSampleCount: Int
}

struct SourceEndpoint: Codable, Equatable, Sendable {
    let anchorJoint: String
    let anchorJointIndex: Int
    let jointLocalOffset: VectorEvidence
}

struct SourceProvenance: Codable, Equatable, Sendable {
    let kind: String
    let joint: String?
    let segmentStart: String?
    let segmentEnd: String?
    let wrist: String?
}

struct SourceRadiusEvidence: Codable, Equatable, Sendable {
    let provenance: SourceProvenance
    let sampleCount: Int
    let coverageQuantile: DoubleEvidence
    let quantileRank: Int
    let quantileDistanceUpperBound: FloatEvidence
    let maximumSampleDistanceUpperBound: FloatEvidence
    let radiusMargin: FloatEvidence
}

struct SourceDescriptor: Codable, Equatable, Sendable {
    let semantic: String
    let start: SourceEndpoint
    let end: SourceEndpoint
    let radius: FloatEvidence
    let radiusEvidence: SourceRadiusEvidence
}

struct SourceProfile: Codable, Equatable, Sendable {
    let configuration: SourceConfiguration
    let descriptors: [SourceDescriptor]
}

struct SourceRigidHandVertexCount: Codable, Equatable, Sendable {
    let wrist: String
    let vertexCount: Int
}

struct SourceJointTransform: Codable, Equatable, Sendable {
    let joint: String
    let jointIndex: Int
    let worldPosition: VectorEvidence
    let worldOrientation: VectorEvidence
}

struct SourcePosedCapsule: Codable, Equatable, Sendable {
    let semantic: String
    let worldStart: VectorEvidence
    let worldEnd: VectorEvidence
    let radius: FloatEvidence
}

struct SourcePosedBind: Codable, Equatable, Sendable {
    let orientationUnitLengthTolerance: FloatEvidence
    let jointTransforms: [SourceJointTransform]
    let capsules: [SourcePosedCapsule]
}

struct SourcePreset: Codable, Equatable, Sendable {
    let preset: String
    let recipeID: String
    let bindVertexCount: Int
    let rigidHandVertexCounts: [SourceRigidHandVertexCount]
    let q1: SourceProfile
    let p99: SourceProfile
    let posedBindQ1: SourcePosedBind
}

struct SourcePresetRadius: Codable, Equatable, Sendable {
    let preset: String
    let radius: FloatEvidence
}

struct SourceMorphSeries: Codable, Equatable, Sendable {
    let semantic: String
    let values: [SourcePresetRadius]
    let delta: FloatEvidence
}

struct SourceMorphEvidence: Codable, Equatable, Sendable {
    let threshold: FloatEvidence
    let torso: SourceMorphSeries
    let limb: SourceMorphSeries
}

struct SourceCandidateRule: Codable, Equatable, Sendable {
    let firstSemantic: String
    let secondSemantic: String
    let decision: String
    let skipReason: String?
}

struct SourceCandidatePolicy: Codable, Equatable, Sendable {
    let schemaVersion: Int
    let orderedSemantics: [String]
    let rules: [SourceCandidateRule]
    let totalPairCount: Int
    let testPairCount: Int
    let skipPairCount: Int
}

struct SourceEvidenceDocument: Codable, Equatable, Sendable {
    let schemaVersion: Int
    let scope: SourceScope
    let presets: [SourcePreset]
    let morphEvidence: SourceMorphEvidence
    let candidatePairPolicy: SourceCandidatePolicy
}

public struct AtomicCollisionEvidenceScope: Codable, Equatable, Sendable {
    public let atomicCollisionQueriesExecuted: Bool
    public let collisionFree: Bool
    public let response: Bool
    public let projection: Bool
    public let meshWide: Bool
    public let globalNonpenetration: Bool

    init() {
        atomicCollisionQueriesExecuted = true
        collisionFree = false
        response = false
        projection = false
        meshWide = false
        globalNonpenetration = false
    }
}

public struct AtomicCollisionEvidencePairCounts: Codable, Equatable, Sendable {
    public let total: Int
    public let tested: Int
    public let skipped: Int
}

public struct AtomicCollisionEvidenceClassificationCounts: Codable, Equatable, Sendable {
    public let overlap: Int
    public let contact: Int
    public let safe: Int
    public let uncertainty: Int

    public var total: Int { overlap + contact + safe + uncertainty }
}

struct ReportCapsuleSnapshot: Codable, Equatable, Sendable {
    let semantic: String
    let semanticID: UInt32
    let start: VectorEvidence
    let end: VectorEvidence
    let radius: FloatEvidence
}

struct ReportSeparationBounds: Codable, Equatable, Sendable {
    let lowerBound: DoubleEvidence
    let upperBound: DoubleEvidence
}

struct ReportDiagnosticQuery: Codable, Equatable, Sendable {
    let signedSeparation: FloatEvidence
    let closestAxisPointOnFirst: VectorEvidence
    let closestAxisPointOnSecond: VectorEvidence
    let surfacePointOnFirst: VectorEvidence
    let surfacePointOnSecond: VectorEvidence
    let normal: VectorEvidence
}

struct ReportTestEvidence: Codable, Equatable, Sendable {
    let separationBounds: ReportSeparationBounds
    let diagnosticQuery: ReportDiagnosticQuery
    let classification: String
}

struct ReportPairEntry: Codable, Equatable, Sendable {
    let firstSemantic: String
    let secondSemantic: String
    let decision: String
    let skipReason: String?
    let testEvidence: ReportTestEvidence?
}

public struct AtomicCollisionEvidencePresetReport: Codable, Equatable, Sendable {
    public let preset: String
    let capsuleSnapshot: [ReportCapsuleSnapshot]
    let entries: [ReportPairEntry]
    public let pairCounts: AtomicCollisionEvidencePairCounts
    public let classificationCounts: AtomicCollisionEvidenceClassificationCounts
}

public struct AtomicCollisionEvidenceAggregateCounts: Codable, Equatable, Sendable {
    public let presets: Int
    public let pairs: AtomicCollisionEvidencePairCounts
    public let classifications: AtomicCollisionEvidenceClassificationCounts
}

public struct AtomicCollisionEvidenceReport: Codable, Equatable, Sendable {
    public let schemaVersion: Int
    /// Absent only on toolchains where CryptoKit cannot be imported.
    public let inputSHA256: String?
    let producerSchemaVersion: Int
    let contactTolerance: FloatEvidence
    public let requireSeparated: Bool
    public let scope: AtomicCollisionEvidenceScope
    let sourceSnapshots: [SourcePreset]
    let sourceCandidatePairPolicy: SourceCandidatePolicy
    public let presets: [AtomicCollisionEvidencePresetReport]
    public let aggregateCounts: AtomicCollisionEvidenceAggregateCounts
}
