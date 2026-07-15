import Foundation

public enum AtomicCollisionMeshEvidenceError: Error, Equatable, LocalizedError, Sendable {
    case meshInputRejected(String)
    case legacyInputRejected(String)
    case inputRead(kind: String, path: String, reason: String)
    case collisionQuery(preset: String, firstSemantic: String, secondSemantic: String, reason: String)
    case requiredSeparationFailed(
        preset: String,
        firstSemantic: String,
        secondSemantic: String,
        classification: String
    )
    case staleOutputRemoval(path: String, reason: String)
    case reportEncoding(String)
    case outputWrite(path: String, reason: String)
    case sha256Unavailable

    public var errorDescription: String? {
        switch self {
        case .meshInputRejected(let reason):
            return "bind-mesh producer evidence rejected: \(reason)"
        case .legacyInputRejected(let reason):
            return "legacy policy producer evidence rejected: \(reason)"
        case let .inputRead(kind, path, reason):
            return "could not read \(kind) input \(path): \(reason)"
        case let .collisionQuery(preset, firstSemantic, secondSemantic, reason):
            return "bind-mesh query failed for \(preset) \(firstSemantic)/\(secondSemantic): \(reason)"
        case let .requiredSeparationFailed(
            preset,
            firstSemantic,
            secondSemantic,
            classification
        ):
            return "required bind-mesh separation failed for \(preset) \(firstSemantic)/\(secondSemantic): \(classification)"
        case let .staleOutputRemoval(path, reason):
            return "could not remove stale bind-mesh report \(path): \(reason)"
        case .reportEncoding(let reason):
            return "could not encode deterministic bind-mesh report: \(reason)"
        case let .outputWrite(path, reason):
            return "could not atomically write bind-mesh report \(path): \(reason)"
        case .sha256Unavailable:
            return "SHA-256 is unavailable on this toolchain"
        }
    }
}

public struct AtomicCollisionMeshEvidenceOptions: Equatable, Sendable {
    public static let `default` = AtomicCollisionMeshEvidenceOptions(requireSeparated: false)

    public let requireSeparated: Bool

    public init(requireSeparated: Bool = false) {
        self.requireSeparated = requireSeparated
    }
}

public struct AtomicCollisionMeshInputIdentity: Codable, Equatable, Sendable {
    public let byteCount: Int
    public let sha256: String
}

public struct AtomicCollisionMeshResourceIdentity: Codable, Equatable, Sendable {
    public let logicalID: String
    public let fileName: String
    public let byteCount: Int
    public let sha256: String
}

public struct AtomicCollisionMeshEvidenceScope: Codable, Equatable, Sendable {
    public let enabledPolicyMappedRegionalBindSurfaceStaticBooleanTruthValidated: Bool
    public let mappedRegionTriangleRule: String
    public let eligibleTrianglePairRule: String
    public let regionalBroadphaseExecuted: Bool
    public let exactStaticTriangleQueriesExecuted: Bool
    public let sourceAwareRegionsValidated: Bool
    public let producerResourceMetadataCrossValidated: Bool
    public let externalResourceBytesRehashed: Bool
    public let allUnmappedCoverageValidated: Bool
    public let intraSemanticEligiblePairsValidated: Bool
    public let globalCoverageValidated: Bool
    public let positiveClearanceValidated: Bool
    public let triangleDistanceValidated: Bool
    public let posedDeformationValidated: Bool
    public let continuousCollisionDetectionValidated: Bool
    public let responseValidated: Bool
    public let projectionValidated: Bool
    public let garmentGuaranteeValidated: Bool
    public let capsuleCoverageValidated: Bool
    public let winnerSelected: Bool

    init(
        enabledPolicyMappedRegionalBindSurfaceStaticBooleanTruthValidated: Bool,
        exactStaticTriangleQueriesExecuted: Bool
    ) {
        self.enabledPolicyMappedRegionalBindSurfaceStaticBooleanTruthValidated =
            enabledPolicyMappedRegionalBindSurfaceStaticBooleanTruthValidated
        mappedRegionTriangleRule =
            "triangle-incident-to-at-least-one-render-vertex-assigned-semantic"
        eligibleTrianglePairRule =
            "different-triangle-ordinals-sharing-zero-source-vertices"
        regionalBroadphaseExecuted = true
        self.exactStaticTriangleQueriesExecuted = exactStaticTriangleQueriesExecuted
        sourceAwareRegionsValidated = true
        producerResourceMetadataCrossValidated = true
        externalResourceBytesRehashed = false
        allUnmappedCoverageValidated = false
        intraSemanticEligiblePairsValidated = false
        globalCoverageValidated = false
        positiveClearanceValidated = false
        triangleDistanceValidated = false
        posedDeformationValidated = false
        continuousCollisionDetectionValidated = false
        responseValidated = false
        projectionValidated = false
        garmentGuaranteeValidated = false
        capsuleCoverageValidated = false
        winnerSelected = false
    }
}

public enum AtomicCollisionMeshPairDecision: String, Codable, Sendable {
    case test
    case skip
}

public struct AtomicCollisionMeshTopologySummary: Codable, Equatable, Sendable {
    public let topologyID: String
    public let renderVertexCount: Int
    public let sourceVertexCount: Int
    public let triangleCount: Int
    public let renderTriangleIndexCount: Int
    public let distinctReferencedSourceVertexCount: Int
    public let extraRenderAliasCount: Int
    public let sourceAliasGroupCount: Int
    public let renderIncidenceOneEdgeCount: Int
    public let canonicalSourceEdgeCount: Int
    public let sourceEdgeIncidenceTwoCount: Int
}

public struct AtomicCollisionMeshRegionReport: Codable, Equatable, Sendable {
    public let semantic: String
    public let mappedRenderVertexCount: Int
    public let incidentTriangleCount: Int
}

public enum AtomicCollisionMeshSemanticClassification: String, Codable, Sendable {
    case separated
    case intersectingOrTouching
    case uncertainty
}

public enum AtomicCollisionMeshSeparationBasis: String, Codable, Sendable {
    /// Every eligible regional pair was rejected by conservative triangle AABBs.
    case boundsSeparated
    /// All surviving AABB candidates were exactly tested and classified separated.
    case exactTestedSeparated
}

public struct AtomicCollisionMeshPairPartitionCounts: Codable, Equatable, Sendable {
    public let totalUniqueRegionalPairs: Int
    public let sameTrianglePairs: Int
    public let sharedSourceEdgePairs: Int
    public let sharedSourceVertexPairs: Int
    public let eligibleRegionalPairs: Int
}

public struct AtomicCollisionMeshRawAABBExclusionCounts: Codable, Equatable, Sendable {
    public let sameTriangle: Int
    public let sharedSourceEdge: Int
    public let sharedSourceVertex: Int
    public let eligible: Int

    public var total: Int {
        sameTriangle + sharedSourceEdge + sharedSourceVertex + eligible
    }
}

public struct AtomicCollisionMeshTranscriptDigest: Codable, Equatable, Sendable {
    public let encoding: String
    public let recordCount: Int
    public let sha256: String
}

public struct AtomicCollisionMeshClassificationCounts: Codable, Equatable, Sendable {
    public let separated: Int
    public let intersectingOrTouching: Int
    public let uncertainty: Int

    public var total: Int { separated + intersectingOrTouching + uncertainty }
}

public struct AtomicCollisionMeshPredicateTotals: Codable, Equatable, Sendable {
    public let evaluations: Int
    public let fastFilters: Int
    public let exactFallbacks: Int
}

public struct AtomicCollisionMeshFeatureEvidence: Codable, Equatable, Sendable {
    public let triangleOrdinal: Int
    public let kind: String
    public let firstCorner: Int?
    public let secondCorner: Int?
}

public struct AtomicCollisionMeshContactWitnessEvidence: Codable, Equatable, Sendable {
    public let kind: String
    public let firstFeature: AtomicCollisionMeshFeatureEvidence
    public let secondFeature: AtomicCollisionMeshFeatureEvidence
}

public struct AtomicCollisionMeshNonSeparatedRecord: Codable, Equatable, Sendable {
    public let firstTriangleOrdinal: Int
    public let secondTriangleOrdinal: Int
    public let classification: AtomicCollisionMeshSemanticClassification
    public let firstPrimitiveDimension: String?
    public let secondPrimitiveDimension: String?
    public let contactWitness: AtomicCollisionMeshContactWitnessEvidence?
    public let uncertaintyPredicate: String?
    public let predicateTotals: AtomicCollisionMeshPredicateTotals
}

public struct AtomicCollisionMeshTestEvidence: Codable, Equatable, Sendable {
    public let firstRegionTriangleCount: Int
    public let secondRegionTriangleCount: Int
    public let pairPartition: AtomicCollisionMeshPairPartitionCounts
    public let rawAABBCandidateCount: Int
    public let rawAABBCandidateTranscript: AtomicCollisionMeshTranscriptDigest
    public let rawAABBExclusions: AtomicCollisionMeshRawAABBExclusionCounts
    public let eligibleAABBCandidateCount: Int
    public let boundsDisjointEligiblePairCount: Int
    public let exactQueryCount: Int
    public let exactResultTranscript: AtomicCollisionMeshTranscriptDigest
    public let exactClassifications: AtomicCollisionMeshClassificationCounts
    public let predicateTotals: AtomicCollisionMeshPredicateTotals
    public let semanticClassification: AtomicCollisionMeshSemanticClassification
    public let separationBasis: AtomicCollisionMeshSeparationBasis?
    public let nonSeparatedRecords: [AtomicCollisionMeshNonSeparatedRecord]
}

public struct AtomicCollisionMeshTrianglePartitionSummary: Codable, Equatable, Sendable {
    public let singleSemanticCore: Int
    public let multiSemanticBoundary: Int
    public let mappedUnmappedBoundary: Int
    public let allUnmapped: Int
    public let total: Int
}

public struct AtomicCollisionMeshPairEntry: Codable, Equatable, Sendable {
    public let firstSemantic: String
    public let secondSemantic: String
    public let decision: AtomicCollisionMeshPairDecision
    public let skipReason: String?
    public let testEvidence: AtomicCollisionMeshTestEvidence?
}

public struct AtomicCollisionMeshPresetReport: Codable, Equatable, Sendable {
    public let preset: String
    public let assetID: String
    public let recipeID: String
    public let regions: [AtomicCollisionMeshRegionReport]
    public let entries: [AtomicCollisionMeshPairEntry]
    public let pairPolicyCounts: AtomicCollisionEvidencePairCounts
    public let semanticClassifications: AtomicCollisionMeshClassificationCounts
    public let rawAABBCandidateCount: Int
    public let eligibleAABBCandidateCount: Int
    public let exactQueryCount: Int
    public let predicateTotals: AtomicCollisionMeshPredicateTotals
}

public struct AtomicCollisionMeshAggregateCounts: Codable, Equatable, Sendable {
    public let presets: Int
    public let semanticPolicies: AtomicCollisionEvidencePairCounts
    public let semanticClassifications: AtomicCollisionMeshClassificationCounts
    public let rawAABBCandidateCount: Int
    public let eligibleAABBCandidateCount: Int
    public let exactQueryCount: Int
    public let exactClassifications: AtomicCollisionMeshClassificationCounts
    public let predicateTotals: AtomicCollisionMeshPredicateTotals
    public let nonSeparatedRecordCount: Int
    public let boundsSeparatedSemanticPairCount: Int
    public let exactTestedSeparatedSemanticPairCount: Int
}

public struct AtomicCollisionMeshEvidenceReport: Codable, Equatable, Sendable {
    public let schemaVersion: Int
    public let meshInput: AtomicCollisionMeshInputIdentity
    public let legacyPolicyInput: AtomicCollisionMeshInputIdentity
    public let sourcePolicyEncoding: String
    public let sourcePolicySHA256: String
    public let requireSeparated: Bool
    public let scope: AtomicCollisionMeshEvidenceScope
    public let resources: [AtomicCollisionMeshResourceIdentity]
    public let topology: AtomicCollisionMeshTopologySummary
    public let triangleMembershipPartition: AtomicCollisionMeshTrianglePartitionSummary
    public let presets: [AtomicCollisionMeshPresetReport]
    public let aggregateCounts: AtomicCollisionMeshAggregateCounts
}
