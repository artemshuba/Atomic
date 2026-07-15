import Foundation

public enum AtomicCollisionGlobalMeshEvidenceError:
    Error, Equatable, LocalizedError, Sendable
{
    case meshInputRejected(String)
    case inputRead(path: String, reason: String)
    case collisionQuery(preset: String, reason: String)
    case requiredSeparationFailed(preset: String, classification: String)
    case staleOutputRemoval(path: String, reason: String)
    case reportEncoding(String)
    case outputWrite(path: String, reason: String)
    case sha256Unavailable

    public var errorDescription: String? {
        switch self {
        case .meshInputRejected(let reason):
            return "global bind-mesh producer evidence rejected: \(reason)"
        case let .inputRead(path, reason):
            return "could not read global bind-mesh input \(path): \(reason)"
        case let .collisionQuery(preset, reason):
            return "global bind-surface query failed for \(preset): \(reason)"
        case let .requiredSeparationFailed(preset, classification):
            return "required global bind-surface separation failed for \(preset): \(classification)"
        case let .staleOutputRemoval(path, reason):
            return "could not remove stale global bind-mesh report \(path): \(reason)"
        case .reportEncoding(let reason):
            return "could not encode deterministic global bind-mesh report: \(reason)"
        case let .outputWrite(path, reason):
            return "could not atomically write global bind-mesh report \(path): \(reason)"
        case .sha256Unavailable:
            return "SHA-256 is unavailable on this toolchain"
        }
    }
}

public struct AtomicCollisionGlobalMeshEvidenceOptions: Equatable, Sendable {
    public static let `default` = AtomicCollisionGlobalMeshEvidenceOptions(
        requireSeparated: false
    )

    public let requireSeparated: Bool

    public init(requireSeparated: Bool = false) {
        self.requireSeparated = requireSeparated
    }
}

public enum AtomicCollisionGlobalMeshClassification: String, Codable, Sendable {
    case separated
    case intersectingOrTouching
    case uncertainty
}

public enum AtomicCollisionGlobalMeshSeparationBasis: String, Codable, Sendable {
    case boundsSeparated
    case exactTestedSeparated
}

public struct AtomicCollisionGlobalMeshEvidenceScope: Codable, Equatable, Sendable {
    public let allNonSourceAdjacentDifferentTrianglePairsStaticallyClassified: Bool
    public let allNonSourceAdjacentDifferentTrianglePairsNonintersectionValidated: Bool
    public let eligibleTrianglePairRule: String
    public let semanticEligibilityRule: String
    public let globalBroadphaseExecuted: Bool
    public let exactStaticTriangleQueriesExecuted: Bool
    public let sourceAdjacentPairsExcludedFromGeometricCandidates: Bool
    public let sourceAdjacentFoldoverValidated: Bool
    public let intraSemanticPairsIncluded: Bool
    public let legacyPolicySkippedPairsIncluded: Bool
    public let mappedUnmappedPairsIncluded: Bool
    public let allUnmappedPairsIncluded: Bool
    public let producerResourceMetadataCrossValidated: Bool
    public let externalResourceBytesRehashed: Bool
    public let capsuleCoverageValidated: Bool
    public let positiveClearanceValidated: Bool
    public let triangleDistanceValidated: Bool
    public let posedDeformationValidated: Bool
    public let continuousCollisionDetectionValidated: Bool
    public let responseValidated: Bool
    public let projectionValidated: Bool
    public let garmentGuaranteeValidated: Bool
    public let runtimeSafetyValidated: Bool
    public let winnerSelected: Bool

    init(
        truthValidated: Bool,
        nonintersectionValidated: Bool,
        exactStaticTriangleQueriesExecuted: Bool
    ) {
        allNonSourceAdjacentDifferentTrianglePairsStaticallyClassified = truthValidated
        allNonSourceAdjacentDifferentTrianglePairsNonintersectionValidated =
            nonintersectionValidated
        eligibleTrianglePairRule =
            "different-triangle-ordinals-sharing-zero-source-vertices"
        semanticEligibilityRule =
            "semantic-labels-and-legacy-policy-do-not-filter-global-eligibility"
        globalBroadphaseExecuted = true
        self.exactStaticTriangleQueriesExecuted = exactStaticTriangleQueriesExecuted
        sourceAdjacentPairsExcludedFromGeometricCandidates = true
        sourceAdjacentFoldoverValidated = false
        intraSemanticPairsIncluded = true
        legacyPolicySkippedPairsIncluded = true
        mappedUnmappedPairsIncluded = true
        allUnmappedPairsIncluded = true
        producerResourceMetadataCrossValidated = true
        externalResourceBytesRehashed = false
        capsuleCoverageValidated = false
        positiveClearanceValidated = false
        triangleDistanceValidated = false
        posedDeformationValidated = false
        continuousCollisionDetectionValidated = false
        responseValidated = false
        projectionValidated = false
        garmentGuaranteeValidated = false
        runtimeSafetyValidated = false
        winnerSelected = false
    }
}

public struct AtomicCollisionGlobalMeshPairUniverse: Codable, Equatable, Sendable {
    public let totalUniquePairsIncludingDiagonal: Int
    public let differentTrianglePairs: Int
    public let sameTrianglePairs: Int
    public let sharedSourceEdgePairs: Int
    public let sharedSourceVertexPairs: Int
    public let eligibleDifferentTrianglePairs: Int
}

public struct AtomicCollisionGlobalMeshRawAABBPartition: Codable, Equatable, Sendable {
    public let sameTriangle: Int
    public let sharedSourceEdge: Int
    public let sharedSourceVertex: Int
    public let eligible: Int

    public var total: Int {
        sameTriangle + sharedSourceEdge + sharedSourceVertex + eligible
    }
}

public struct AtomicCollisionGlobalMeshClassificationCounts:
    Codable, Equatable, Sendable
{
    public let separated: Int
    public let intersectingOrTouching: Int
    public let uncertainty: Int

    public var total: Int { separated + intersectingOrTouching + uncertainty }
}

public struct AtomicCollisionGlobalMeshNonSeparatedRecord:
    Codable, Equatable, Sendable
{
    public let firstTriangleOrdinal: Int
    public let secondTriangleOrdinal: Int
    public let classification: AtomicCollisionGlobalMeshClassification
    public let firstPrimitiveDimension: String?
    public let secondPrimitiveDimension: String?
    public let contactWitness: AtomicCollisionMeshContactWitnessEvidence?
    public let uncertaintyPredicate: String?
    public let predicateTotals: AtomicCollisionMeshPredicateTotals
}

public struct AtomicCollisionGlobalMeshPresetReport: Codable, Equatable, Sendable {
    public let preset: String
    public let assetID: String
    public let recipeID: String
    public let rawAABBCandidateCount: Int
    public let rawAABBPartition: AtomicCollisionGlobalMeshRawAABBPartition
    public let rawAABBCandidateTranscript: AtomicCollisionMeshTranscriptDigest
    public let eligibleAABBCandidateCount: Int
    public let boundsDisjointEligiblePairCount: Int
    public let exactQueryCount: Int
    public let exactResultTranscript: AtomicCollisionMeshTranscriptDigest
    public let exactClassifications: AtomicCollisionGlobalMeshClassificationCounts
    public let eligiblePairClassifications: AtomicCollisionGlobalMeshClassificationCounts
    public let predicateTotals: AtomicCollisionMeshPredicateTotals
    public let classification: AtomicCollisionGlobalMeshClassification
    public let separationBasis: AtomicCollisionGlobalMeshSeparationBasis?
    public let nonSeparatedRecords: [AtomicCollisionGlobalMeshNonSeparatedRecord]
}

public struct AtomicCollisionGlobalMeshAggregateCounts: Codable, Equatable, Sendable {
    public let presets: Int
    public let pairUniverseInstances: Int
    public let totalUniquePairsIncludingDiagonal: Int
    public let eligibleDifferentTrianglePairs: Int
    public let rawAABBCandidateCount: Int
    public let eligibleAABBCandidateCount: Int
    public let boundsDisjointEligiblePairCount: Int
    public let exactQueryCount: Int
    public let exactClassifications: AtomicCollisionGlobalMeshClassificationCounts
    public let eligiblePairClassifications: AtomicCollisionGlobalMeshClassificationCounts
    public let predicateTotals: AtomicCollisionMeshPredicateTotals
    public let surfaceClassifications: AtomicCollisionGlobalMeshClassificationCounts
    public let nonSeparatedRecordCount: Int
    public let boundsSeparatedSurfaceCount: Int
    public let exactTestedSeparatedSurfaceCount: Int
}

public struct AtomicCollisionGlobalMeshEvidenceReport: Codable, Equatable, Sendable {
    public let schemaVersion: Int
    public let meshInput: AtomicCollisionMeshInputIdentity
    public let requireSeparated: Bool
    public let scope: AtomicCollisionGlobalMeshEvidenceScope
    public let resources: [AtomicCollisionMeshResourceIdentity]
    public let topology: AtomicCollisionMeshTopologySummary
    public let triangleMembershipPartition: AtomicCollisionMeshTrianglePartitionSummary
    public let pairUniverse: AtomicCollisionGlobalMeshPairUniverse
    public let presets: [AtomicCollisionGlobalMeshPresetReport]
    public let aggregateCounts: AtomicCollisionGlobalMeshAggregateCounts
}
