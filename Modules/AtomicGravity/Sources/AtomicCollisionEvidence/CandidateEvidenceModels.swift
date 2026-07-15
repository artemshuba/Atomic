import Foundation

public enum AtomicCollisionGeometryEvidenceError: Error, Equatable, LocalizedError, Sendable {
    case baselineRejected(String)
    case malformedCandidateJSON(String)
    case candidateContract(path: String, reason: String)
    case invalidContactTolerance(String)
    case collisionQuery(preset: String, quantile: String, sectionCount: Int, reason: String)
    case requiredBindSeparationFailed(
        preset: String,
        quantile: String,
        sectionCount: Int,
        firstSemantic: String,
        secondSemantic: String,
        classification: String
    )
    case inputRead(kind: String, path: String, reason: String)
    case reportEncoding(String)
    case outputWrite(path: String, reason: String)
    case sha256Unavailable

    public var errorDescription: String? {
        switch self {
        case .baselineRejected(let reason):
            return "baseline legacy evidence rejected: \(reason)"
        case .malformedCandidateJSON(let reason):
            return "malformed geometry candidate JSON: \(reason)"
        case .candidateContract(let path, let reason):
            return "geometry candidate contract violation at \(path): \(reason)"
        case .invalidContactTolerance(let reason):
            return "invalid contact tolerance: \(reason)"
        case .collisionQuery(let preset, let quantile, let sectionCount, let reason):
            return "AtomicCollision bind query failed for \(preset) \(quantile) N=\(sectionCount): \(reason)"
        case .requiredBindSeparationFailed(
            let preset,
            let quantile,
            let sectionCount,
            let firstSemantic,
            let secondSemantic,
            let classification
        ):
            return "required bind separation failed for \(preset) \(quantile) N=\(sectionCount) \(firstSemantic)/\(secondSemantic): \(classification)"
        case .inputRead(let kind, let path, let reason):
            return "could not read \(kind) input \(path): \(reason)"
        case .reportEncoding(let reason):
            return "could not encode deterministic geometry report: \(reason)"
        case .outputWrite(let path, let reason):
            return "could not atomically write geometry report \(path): \(reason)"
        case .sha256Unavailable:
            return "SHA-256 is unavailable on this toolchain"
        }
    }
}

struct DoubleVectorEvidence: Codable, Equatable, Sendable {
    let values: [Double]
    let bitPatterns: [UInt64]
}

struct CandidateSourceScopeClaims: Codable, Equatable, Sendable {
    let atomicCollisionQueryValidated: Bool
    let candidatePairPolicyModified: Bool
    let collisionFreeSeparationValidated: Bool
    let continuousCollisionDetectionValidated: Bool
    let globalCoverageValidated: Bool
    let meshCoverageValidated: Bool
    let posedBindRealizationValidated: Bool
    let posedMotionValidated: Bool
    let projectionValidated: Bool
    let responseOrProjectionValidated: Bool
    let responseValidated: Bool
    let winnerSelected: Bool
}

struct CandidateSourceScope: Codable, Equatable, Sendable {
    let bindPiecewiseProfilesValidated: Bool
    let deterministicMembershipValidated: Bool
    let uniformAxialBoundsValidated: Bool
    let claims: CandidateSourceScopeClaims
}

struct CandidateRequestedExperiments: Codable, Equatable, Sendable {
    let assignmentRule: String
    let minimumSampleCountPerSection: Int
    let outputOrder: String
    let p99CoverageQuantile: DoubleEvidence
    let q1CoverageQuantile: DoubleEvidence
    let radiusMargin: FloatEvidence
    let sectionCounts: [Int]
}

struct CandidateRigidHand: Codable, Equatable, Sendable {
    let sampleVertexIndices: [Int]
    let wrist: String
}

struct CandidateSourceRadiusEvidence: Codable, Equatable, Sendable {
    let baseProvenance: SourceProvenance
    let coverageQuantile: DoubleEvidence
    let maximumSampleDistanceUpperBound: FloatEvidence
    let quantileDistanceUpperBound: FloatEvidence
    let quantileRank: Int
    let radiusMargin: FloatEvidence
    let sampleCount: Int
}

struct CandidateSourceSingleCapsule: Codable, Equatable, Sendable {
    let end: SourceEndpoint
    let radius: FloatEvidence
    let radiusEvidence: CandidateSourceRadiusEvidence
    let semantic: String
    let start: SourceEndpoint
}

struct CandidateSectionRadiusEvidence: Codable, Equatable, Sendable {
    let coverageQuantile: DoubleEvidence
    let maximumSampleDistanceUpperBound: FloatEvidence
    let quantileDistanceUpperBound: FloatEvidence
    let quantileRank: Int
    let radius: FloatEvidence
    let radiusDeltaFromSourceSingle: DoubleEvidence
    let radiusMargin: FloatEvidence
    let sampleCount: Int
}

struct CandidateBindSection: Codable, Equatable, Sendable {
    let baseProvenance: SourceProvenance
    let bindEnd: DoubleVectorEvidence
    let bindStart: DoubleVectorEvidence
    let end: SourceEndpoint
    let normalizedEnd: DoubleEvidence
    let normalizedStart: DoubleEvidence
    let p99: CandidateSectionRadiusEvidence
    let partitionVersion: Int
    let q1: CandidateSectionRadiusEvidence
    let sampleVertexIndices: [Int]
    let sectionCount: Int
    let sectionIndex: Int
    let semantic: String
    let start: SourceEndpoint
}

struct CandidateExperiment: Codable, Equatable, Sendable {
    let bindSections: [CandidateBindSection]
    let p99SourceSingleCapsules: [CandidateSourceSingleCapsule]
    let q1SourceSingleCapsules: [CandidateSourceSingleCapsule]
    let sectionCount: Int
}

struct CandidatePreset: Codable, Equatable, Sendable {
    let bindVertexCount: Int
    let experiments: [CandidateExperiment]
    let preset: String
    let recipeID: String
    let rigidHands: [CandidateRigidHand]
}

struct CandidateSourceDocument: Codable, Equatable, Sendable {
    let orderedPresets: [String]
    let orderedSemantics: [String]
    let presets: [CandidatePreset]
    let requestedExperiments: CandidateRequestedExperiments
    let schemaVersion: Int
    let scope: CandidateSourceScope
}

public struct AtomicCollisionGeometryEvidenceOptions: Equatable, Sendable {
    public static let `default` = AtomicCollisionGeometryEvidenceOptions(
        validatedContactTolerance: 0,
        requireSeparated: false
    )

    public let contactTolerance: Float
    public let requireSeparated: Bool

    public init(contactTolerance: Float = 0, requireSeparated: Bool = false) throws {
        guard contactTolerance.isFinite, contactTolerance >= 0 else {
            throw AtomicCollisionGeometryEvidenceError.invalidContactTolerance(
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

public struct AtomicCollisionGeometryEvidenceScope: Codable, Equatable, Sendable {
    public let bindProxyQueriesExecuted: Bool
    public let posedQueriesExecuted: Bool
    public let continuousCollisionDetectionExecuted: Bool
    public let collisionFreeSeparationValidated: Bool
    public let responseExecuted: Bool
    public let projectionExecuted: Bool
    public let meshCoverageValidated: Bool
    public let globalCoverageValidated: Bool
    public let winnerSelected: Bool

    init() {
        bindProxyQueriesExecuted = true
        posedQueriesExecuted = false
        continuousCollisionDetectionExecuted = false
        collisionFreeSeparationValidated = false
        responseExecuted = false
        projectionExecuted = false
        meshCoverageValidated = false
        globalCoverageValidated = false
        winnerSelected = false
    }
}

struct CandidateReportCapsuleSnapshot: Codable, Equatable, Sendable {
    let semantic: String
    let semanticID: UInt32
    let sectionCount: Int
    let sectionIndex: Int
    let start: VectorEvidence
    let end: VectorEvidence
    let radius: FloatEvidence
}

struct CandidateReportPieceQuery: Codable, Equatable, Sendable {
    let firstSectionIndex: Int
    let secondSectionIndex: Int
    let testEvidence: ReportTestEvidence
}

struct CandidateReportSemanticEntry: Codable, Equatable, Sendable {
    let firstSemantic: String
    let secondSemantic: String
    let decision: String
    let skipReason: String?
    let aggregateClassification: String?
    let pieceQueries: [CandidateReportPieceQuery]?
}

public struct AtomicCollisionGeometryEvidenceOverlapPair: Codable, Equatable, Sendable {
    public let firstSemantic: String
    public let secondSemantic: String
}

public struct AtomicCollisionGeometryEvidenceRawSkipBasisCounts: Codable, Equatable, Sendable {
    public let semanticPolicy: Int
    public let intraSemantic: Int

    public var total: Int { semanticPolicy + intraSemantic }
}

public struct AtomicCollisionGeometryEvidenceVariantReport: Codable, Equatable, Sendable {
    public let sectionCount: Int
    let capsuleSnapshot: [CandidateReportCapsuleSnapshot]
    let entries: [CandidateReportSemanticEntry]
    public let pairCounts: AtomicCollisionEvidencePairCounts
    public let rawBatchPairCounts: AtomicCollisionEvidencePairCounts
    public let rawSkipBasisCounts: AtomicCollisionGeometryEvidenceRawSkipBasisCounts
    public let pieceQueryCount: Int
    public let pieceClassificationCounts: AtomicCollisionEvidenceClassificationCounts
    public let semanticClassificationCounts: AtomicCollisionEvidenceClassificationCounts
    public let overlapPairs: [AtomicCollisionGeometryEvidenceOverlapPair]
}

public struct AtomicCollisionGeometryEvidenceQuantileReport: Codable, Equatable, Sendable {
    public let quantile: String
    public let variants: [AtomicCollisionGeometryEvidenceVariantReport]
}

public struct AtomicCollisionGeometryEvidencePresetReport: Codable, Equatable, Sendable {
    public let preset: String
    public let quantiles: [AtomicCollisionGeometryEvidenceQuantileReport]
}

public struct AtomicCollisionGeometryEvidenceAggregateCounts: Codable, Equatable, Sendable {
    public let presets: Int
    public let presetQuantileGroups: Int
    public let variants: Int
    public let batchCount: Int
    public let semanticPairs: AtomicCollisionEvidencePairCounts
    public let rawBatchPairs: AtomicCollisionEvidencePairCounts
    public let rawSkipBasisCounts: AtomicCollisionGeometryEvidenceRawSkipBasisCounts
    public let pieceQueries: Int
    public let pieceClassifications: AtomicCollisionEvidenceClassificationCounts
    public let semanticClassifications: AtomicCollisionEvidenceClassificationCounts
}

public struct AtomicCollisionGeometryEvidenceReport: Codable, Equatable, Sendable {
    public let schemaVersion: Int
    public let baselineInputSHA256: String
    public let candidateInputSHA256: String
    let contactTolerance: FloatEvidence
    public let requireSeparated: Bool
    public let rawSkipEntriesSerialized: Bool
    public let scope: AtomicCollisionGeometryEvidenceScope
    let baselineSourceSnapshots: [SourcePreset]
    let sourceCandidatePairPolicy: SourceCandidatePolicy
    let candidateSourceSnapshot: CandidateSourceDocument
    public let presets: [AtomicCollisionGeometryEvidencePresetReport]
    public let aggregateCounts: AtomicCollisionGeometryEvidenceAggregateCounts
}
