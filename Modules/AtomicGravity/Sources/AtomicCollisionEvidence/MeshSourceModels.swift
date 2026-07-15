import AtomicCollision
import Foundation

struct MeshSourceResource: Equatable, Sendable {
    let logicalID: String
    let fileName: String
    let byteCount: Int
    let sha256: String
}

struct MeshSourceTopology: Equatable, Sendable {
    let topologyID: String
    let renderVertexCount: Int
    let renderTriangleIndexCount: Int
    let triangleCount: Int
    let sourceVertexCount: Int
    let distinctReferencedSourceVertexCount: Int
    let extraRenderAliasCount: Int
    let sourceAliasGroupCount: Int
    let renderIncidenceOneEdgeCount: Int
    let canonicalSourceEdgeCount: Int
    let sourceEdgeIncidenceTwoCount: Int
    let indexElementType: String
    let renderTriangleIndices: [Int]
    let renderVertexSourceIDs: [Int]
}

struct MeshSourceSemanticMembershipEntry: Equatable, Sendable {
    let semantic: String
    let renderVertexIndices: [Int]
}

struct MeshSourceSemanticMembership: Equatable, Sendable {
    let assignmentRule: String
    let outputOrder: String
    let sourceAliasRule: String
    let sourceAliasConsistencyValidated: Bool
    let renderVertexCount: Int
    let mappedRenderVertexCount: Int
    let unmappedRenderVertexCount: Int
    let entries: [MeshSourceSemanticMembershipEntry]
    let unmappedRenderVertexIndices: [Int]

    /// Canonical semantic index for each render vertex, or `nil` for the exact unmapped complement.
    let semanticIndexByRenderVertex: [Int?]
}

enum MeshSourceTriangleMembershipCategory: String, CaseIterable, Equatable, Sendable {
    case singleSemanticCore
    case multiSemanticBoundary
    case mappedUnmappedBoundary
    case allUnmapped
}

struct MeshSourceTriangleCategoryDefinition: Equatable, Sendable {
    let category: MeshSourceTriangleMembershipCategory
    let rule: String
}

struct MeshSourceTrianglePartitionCounts: Equatable, Sendable {
    let singleSemanticCore: Int
    let multiSemanticBoundary: Int
    let mappedUnmappedBoundary: Int
    let allUnmapped: Int
    let total: Int

    func count(for category: MeshSourceTriangleMembershipCategory) -> Int {
        switch category {
        case .singleSemanticCore: return singleSemanticCore
        case .multiSemanticBoundary: return multiSemanticBoundary
        case .mappedUnmappedBoundary: return mappedUnmappedBoundary
        case .allUnmapped: return allUnmapped
        }
    }
}

struct MeshSourceTriangleMembershipPartition: Equatable, Sendable {
    let definitions: [MeshSourceTriangleCategoryDefinition]
    let categoryByTriangle: [MeshSourceTriangleMembershipCategory]
    let counts: MeshSourceTrianglePartitionCounts
}

struct MeshSourceScopeClaims: Equatable, Sendable {
    let triangleIntersectionValidated: Bool
    let triangleDistanceValidated: Bool
    let meshNonintersectionValidated: Bool
    let capsuleCoverageValidated: Bool
    let posedDeformationValidated: Bool
    let continuousCollisionDetectionValidated: Bool
    let responseValidated: Bool
    let projectionValidated: Bool
    let globalGuaranteeValidated: Bool
    let garmentGuaranteeValidated: Bool
    let winnerSelected: Bool
}

struct MeshSourceScope: Equatable, Sendable {
    let bindPositionsValidated: Bool
    let deterministicResourceIdentityValidated: Bool
    let deterministicTopologyProvenanceValidated: Bool
    let deterministicSemanticMembershipValidated: Bool
    let exhaustiveTriangleMembershipPartitionValidated: Bool
    let claims: MeshSourceScopeClaims
}

struct MeshSourcePreset: Equatable, Sendable {
    let preset: String
    let assetID: String
    let recipeID: String
    let bindVertexCount: Int
    let bindPositions: [VectorEvidence]

    var positions: [SIMD3<Float>] {
        bindPositions.map {
            SIMD3<Float>($0.values[0], $0.values[1], $0.values[2])
        }
    }
}

struct MeshSourceIndexedSurface: Equatable, Sendable {
    let preset: String
    let assetID: String
    let recipeID: String
    let surface: IndexedTriangleSurface
}

struct MeshSourceDocument: Equatable, Sendable {
    let schemaVersion: Int
    let orderedPresets: [String]
    let orderedSemantics: [String]
    let scope: MeshSourceScope
    let resources: [MeshSourceResource]
    let sharedTopology: MeshSourceTopology
    let semanticMembership: MeshSourceSemanticMembership
    let triangleMembershipPartition: MeshSourceTriangleMembershipPartition
    let presets: [MeshSourcePreset]

    /// Builds one immutable surface per preset while preserving canonical preset order.
    func indexedSurfaces() throws -> [MeshSourceIndexedSurface] {
        try presets.map { preset in
            MeshSourceIndexedSurface(
                preset: preset.preset,
                assetID: preset.assetID,
                recipeID: preset.recipeID,
                surface: try IndexedTriangleSurface(
                    positions: preset.positions,
                    triangleVertexIndices: sharedTopology.renderTriangleIndices,
                    renderVertexSourceIDs: sharedTopology.renderVertexSourceIDs,
                    sourceVertexCount: sharedTopology.sourceVertexCount
                )
            )
        }
    }
}
