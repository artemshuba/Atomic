import AtomicCollision
import Foundation
import XCTest
@testable import AtomicCollisionEvidence

final class AtomicCollisionMeshEvidenceTests: XCTestCase {
    private var meshURL: URL {
        URL(fileURLWithPath:
            ProcessInfo.processInfo.environment["ATOMIC_COLLISION_C5_MESH_FIXTURE"]
                ?? "/private/tmp/atomic-humanoid-phase6c3-mesh-a.json")
    }
    private var legacyURL: URL {
        URL(fileURLWithPath:
            ProcessInfo.processInfo.environment["ATOMIC_COLLISION_C5_LEGACY_FIXTURE"]
                ?? "/private/tmp/atomic-humanoid-phase6c3-legacy-final.json")
    }

    func testRealArtifactReplayPinsRegionsPolicyScopeAndDeterministicReport() throws {
        let inputs = try realInputs()
        let strict = AtomicCollisionMeshEvidenceOptions(requireSeparated: true)
        let report = try AtomicCollisionMeshEvidenceConsumer.replay(
            meshData: inputs.mesh,
            legacyData: inputs.legacy,
            options: strict
        )
        let repeatedReport = try AtomicCollisionMeshEvidenceConsumer.replay(
            meshData: inputs.mesh,
            legacyData: inputs.legacy,
            options: strict
        )

        XCTAssertEqual(report.schemaVersion, 1)
        XCTAssertEqual(
            report.meshInput.sha256,
            "6c5f413f3f340fe85ddaf2593bddcfacab92d7a1ce9d3c069898de9943468abe"
        )
        XCTAssertEqual(
            report.legacyPolicyInput.sha256,
            "0bddb2570ec1f4f04234070514bc31e0dff9acf23593e1dda1aaf141231d4f29"
        )
        XCTAssertEqual(
            report.sourcePolicyEncoding,
            "json-utf8-sorted-object-keys-no-whitespace-one-trailing-lf-v1"
        )
        XCTAssertEqual(
            report.sourcePolicySHA256,
            "ec3d02c8b3fec54c0cf54161e2deac0ee63bd5a15f3840260557c7dfa3cedef1"
        )
        XCTAssertEqual(report.presets.map(\.preset), ["balanced", "athletic", "statuesque"])
        XCTAssertEqual(report.aggregateCounts.presets, 3)
        XCTAssertEqual(report.aggregateCounts.semanticPolicies, AtomicCollisionEvidencePairCounts(
            total: 234,
            tested: 189,
            skipped: 45
        ))
        XCTAssertEqual(report.aggregateCounts.semanticClassifications.total, 189)
        XCTAssertEqual(report.aggregateCounts.semanticClassifications.separated, 189)
        XCTAssertEqual(report.aggregateCounts.semanticClassifications.intersectingOrTouching, 0)
        XCTAssertEqual(report.aggregateCounts.semanticClassifications.uncertainty, 0)
        XCTAssertEqual(report.aggregateCounts.rawAABBCandidateCount, 0)
        XCTAssertEqual(report.aggregateCounts.eligibleAABBCandidateCount, 0)
        XCTAssertEqual(report.aggregateCounts.exactQueryCount, 0)
        XCTAssertEqual(report.aggregateCounts.boundsSeparatedSemanticPairCount, 189)
        XCTAssertEqual(report.aggregateCounts.exactTestedSeparatedSemanticPairCount, 0)
        XCTAssertEqual(report.aggregateCounts.exactClassifications.total,
                       report.aggregateCounts.exactQueryCount)
        XCTAssertEqual(report.aggregateCounts.eligibleAABBCandidateCount,
                       report.aggregateCounts.exactQueryCount)

        XCTAssertTrue(report.scope.regionalBroadphaseExecuted)
        XCTAssertEqual(
            report.scope.exactStaticTriangleQueriesExecuted,
            report.aggregateCounts.exactQueryCount > 0
        )
        XCTAssertEqual(
            report.scope.enabledPolicyMappedRegionalBindSurfaceStaticBooleanTruthValidated,
            report.aggregateCounts.exactClassifications.uncertainty == 0
        )
        XCTAssertEqual(
            report.scope.mappedRegionTriangleRule,
            "triangle-incident-to-at-least-one-render-vertex-assigned-semantic"
        )
        XCTAssertEqual(
            report.scope.eligibleTrianglePairRule,
            "different-triangle-ordinals-sharing-zero-source-vertices"
        )
        XCTAssertTrue(report.scope.sourceAwareRegionsValidated)
        XCTAssertTrue(report.scope.producerResourceMetadataCrossValidated)
        XCTAssertFalse(report.scope.externalResourceBytesRehashed)
        XCTAssertFalse(report.scope.allUnmappedCoverageValidated)
        XCTAssertFalse(report.scope.intraSemanticEligiblePairsValidated)
        XCTAssertFalse(report.scope.globalCoverageValidated)
        XCTAssertFalse(report.scope.positiveClearanceValidated)
        XCTAssertFalse(report.scope.triangleDistanceValidated)
        XCTAssertFalse(report.scope.posedDeformationValidated)
        XCTAssertFalse(report.scope.continuousCollisionDetectionValidated)
        XCTAssertFalse(report.scope.responseValidated)
        XCTAssertFalse(report.scope.projectionValidated)
        XCTAssertFalse(report.scope.garmentGuaranteeValidated)
        XCTAssertFalse(report.scope.capsuleCoverageValidated)
        XCTAssertFalse(report.scope.winnerSelected)

        XCTAssertEqual(report.topology.topologyID, "c7736a2709d864f2")
        XCTAssertEqual(report.topology.renderVertexCount, 14_517)
        XCTAssertEqual(report.topology.sourceVertexCount, 19_158)
        XCTAssertEqual(report.topology.triangleCount, 26_756)
        XCTAssertEqual(report.topology.renderTriangleIndexCount, 80_268)
        XCTAssertEqual(report.topology.distinctReferencedSourceVertexCount, 13_380)
        XCTAssertEqual(report.topology.extraRenderAliasCount, 1_137)
        XCTAssertEqual(report.topology.sourceAliasGroupCount, 1_122)
        XCTAssertEqual(report.topology.renderIncidenceOneEdgeCount, 2_266)
        XCTAssertEqual(report.topology.canonicalSourceEdgeCount, 40_134)
        XCTAssertEqual(report.topology.sourceEdgeIncidenceTwoCount, 40_134)
        XCTAssertEqual(
            report.triangleMembershipPartition,
            AtomicCollisionMeshTrianglePartitionSummary(
                singleSemanticCore: 12_852,
                multiSemanticBoundary: 590,
                mappedUnmappedBoundary: 364,
                allUnmapped: 12_950,
                total: 26_756
            )
        )

        let expectedRenderCounts = [
            428, 469, 626, 327, 276, 1_751, 327, 276, 1_751, 351, 254, 351, 254
        ]
        let expectedRegionCounts = [
            914, 1_042, 1_334, 677, 545, 3_111, 677, 545, 3_111, 722, 502, 722, 502
        ]
        for preset in report.presets {
            XCTAssertEqual(preset.regions.map(\.mappedRenderVertexCount), expectedRenderCounts)
            XCTAssertEqual(preset.regions.map(\.incidentTriangleCount), expectedRegionCounts)
            XCTAssertEqual(preset.entries.count, 78)
            XCTAssertEqual(preset.entries.count { $0.decision == .test }, 63)
            XCTAssertEqual(preset.entries.count { $0.decision == .skip }, 15)
            for (index, entry) in preset.entries.enumerated() {
                let expectedRule = ProducerSchemaV1.expectedRules[index]
                XCTAssertEqual(entry.firstSemantic, expectedRule.first)
                XCTAssertEqual(entry.secondSemantic, expectedRule.second)
                XCTAssertEqual(entry.decision.rawValue, expectedRule.decision)
                XCTAssertEqual(entry.skipReason, expectedRule.skipReason)
                if let evidence = entry.testEvidence {
                    XCTAssertEqual(
                        evidence.rawAABBCandidateTranscript.recordCount,
                        evidence.rawAABBCandidateCount
                    )
                    XCTAssertEqual(
                        evidence.exactResultTranscript.recordCount,
                        evidence.exactQueryCount
                    )
                    XCTAssertEqual(
                        evidence.rawAABBCandidateTranscript.encoding,
                        "atomic-collision-mesh/raw-aabb-pair-transcript-v1-le-u64"
                    )
                    XCTAssertEqual(
                        evidence.exactResultTranscript.encoding,
                        "atomic-collision-mesh/exact-result-transcript-v1-le-u64-u8"
                    )
                    XCTAssertEqual(
                        evidence.rawAABBCandidateTranscript.sha256,
                        "11123d7f0e873bee14b14e378d2d5f59221ce5b1430afe0b493492697f131f2c"
                    )
                    XCTAssertEqual(
                        evidence.exactResultTranscript.sha256,
                        "f8261763de3dd599459a5bb2c94296b80f2496c0db39ea773a304d3d27d752ee"
                    )
                    XCTAssertEqual(evidence.rawAABBExclusions.total,
                                   evidence.rawAABBCandidateCount)
                } else {
                    XCTAssertEqual(entry.decision, .skip)
                }
            }
        }

        let parsed = try MeshSchemaV1.parse(inputs.mesh)
        let triangleOrdinal = 2_327
        let offset = triangleOrdinal * 3
        let renderVertices = Array(parsed.sharedTopology.renderTriangleIndices[offset..<(offset + 3)])
        let assignments = renderVertices.map {
            parsed.semanticMembership.semanticIndexByRenderVertex[$0]
        }
        XCTAssertEqual(Set(assignments.compactMap { $0 }), Set([2, 6]))
        XCTAssertEqual(assignments.count { $0 == nil }, 1)

        let firstBytes = try AtomicCollisionMeshEvidenceConsumer.deterministicReportData(report)
        let secondBytes = try AtomicCollisionMeshEvidenceConsumer.deterministicReportData(
            repeatedReport
        )
        XCTAssertEqual(firstBytes, secondBytes)
        XCTAssertEqual(firstBytes.count, 232_647)
        XCTAssertEqual(
            AtomicCollisionEvidenceConsumer.sha256(firstBytes),
            "e04bddb528bf867f47f46efd951726d683a58bde11e7a6c978930860444eb795"
        )
        XCTAssertEqual(firstBytes.last, 0x0A)
        XCTAssertFalse(firstBytes.dropLast().contains(0x0A))
        XCTAssertTrue(
            AtomicCollisionMeshEvidenceConsumer.humanSummary(report).contains(
                "MAPPED REGIONAL BIND-SURFACE SEPARATION PASS"
            )
        )
    }

    func testStrictParserRejectsDuplicateUnknownMissingSignedZeroAndBitAttacks() throws {
        let inputs = try realInputs()
        let text = try XCTUnwrap(String(data: inputs.mesh, encoding: .utf8))

        try assertMeshRejected(
            Data(("{\"schemaVersion\":1," + text.dropFirst()).utf8),
            containing: "duplicate JSON object member"
        )
        try assertMeshRejected(
            Data(("{\"unexpected\":false," + text.dropFirst()).utf8),
            containing: "unknown field"
        )
        try assertMeshRejected(replacingFirst(
            in: inputs.mesh,
            "\"schemaVersion\":1,",
            with: ""
        ), containing: "schemaVersion")
        try assertMeshRejected(replacingFirst(
            in: inputs.mesh,
            "\"values\":[-0,",
            with: "\"values\":[0,"
        ), containing: "signed zero")
        try assertMeshRejected(replacingFirst(
            in: inputs.mesh,
            "\"bitPatterns\":[2147483648,",
            with: "\"bitPatterns\":[0,"
        ), containing: "signed zero")
        try assertMeshRejected(replacingFirst(
            in: inputs.mesh,
            "\"bitPatterns\":[1009768394,1070260120,3171862969],\"values\":[0.0107326,1.5849485,-0.034860346]",
            with: "\"bitPatterns\":[1009768394,1070260120,3171862969],\"values\":[0.010732601,1.5849485,-0.034860346]"
        ), containing: "does not match its UInt32 bit pattern")
    }

    func testStrictParserRejectsTopologyProvenanceAliasPartitionScopeAndResourceAttacks() throws {
        let inputs = try realInputs()
        try assertMeshRejected(replacingFirst(
            in: inputs.mesh,
            "\"renderTriangleIndices\":[0,1,2,",
            with: "\"renderTriangleIndices\":[0,2,1,"
        ), containing: "FNV-1a")
        try assertMeshRejected(replacingFirst(
            in: inputs.mesh,
            "528,532,531,529,530,535,552",
            with: "528,532,531,529,530,13380,552"
        ), containing: "13,380 distinct source vertices")
        try assertMeshRejected(replacingFirst(
            in: inputs.mesh,
            "\"entries\":[{\"renderVertexIndices\":[4584,4589,4590,",
            with: "\"entries\":[{\"renderVertexIndices\":[4589,4584,4590,"
        ), containing: "strictly increasing")
        try assertMeshRejected(replacingFirst(
            in: inputs.mesh,
            "\"unmappedRenderVertexIndices\":[0,1,2,",
            with: "\"unmappedRenderVertexIndices\":[0,2,1,"
        ), containing: "strictly increasing")
        try assertMeshRejected(replacingFirst(
            in: inputs.mesh,
            "{\"bitPatterns\":[1009768394,1070260120,3171862969],\"values\":[0.0107326,1.5849485,-0.034860346]}",
            with: "{\"bitPatterns\":[1009768395,1070260120,3171862969],\"values\":[0.010732601,1.5849485,-0.034860346]}"
        ), containing: "bit-match bind position")
        try assertMeshRejected(replacingFirst(
            in: inputs.mesh,
            "\"categoryByTriangle\":[\"allUnmapped\"",
            with: "\"categoryByTriangle\":[\"singleSemanticCore\""
        ), containing: "recomputed corner assignment category")
        try assertMeshRejected(replacingFirst(
            in: inputs.mesh,
            "all-three-render-vertices-mapped-to-one-semantic",
            with: "trust-the-serialized-category"
        ), containing: "unexpected category rule")
        try assertMeshRejected(replacingFirst(
            in: inputs.mesh,
            "\"triangleIntersectionValidated\":false",
            with: "\"triangleIntersectionValidated\":true"
        ), containing: "must be explicitly false")
        try assertMeshRejected(replacingFirst(
            in: inputs.mesh,
            "8e761e6624b8f54536409135d1636da63b32486a90d4897f84e121d144f6fb4c",
            with: "9e761e6624b8f54536409135d1636da63b32486a90d4897f84e121d144f6fb4c"
        ), containing: "unexpected resource SHA-256")
        try assertMeshRejected(replacingFirst(
            in: inputs.mesh,
            "\"preset\":\"balanced\",\"recipeID\":\"df134ef78534bcc3\"",
            with: "\"preset\":\"balanced\",\"recipeID\":\"0000000000000000\""
        ), containing: "unexpected canonical recipe identity")
    }

    func testTinyEvaluatorPartitionsAllAdjacencyBucketsAndPreservesContactEvidence() throws {
        let identical = [
            SIMD3<Float>(0, 0, 0), SIMD3<Float>(2, 0, 0), SIMD3<Float>(0, 2, 0)
        ]
        let report = try evaluate([
            TinyTriangle(positions: identical, sourceIDs: [0, 1, 2], semantics: [0, 1, nil]),
            TinyTriangle(positions: identical, sourceIDs: [1, 0, 3], semantics: [1, nil, nil]),
            TinyTriangle(positions: identical, sourceIDs: [2, 4, 5], semantics: [1, nil, nil]),
            TinyTriangle(positions: identical, sourceIDs: [6, 7, 8], semantics: [1, nil, nil])
        ])
        let evidence = try onlyEvidence(report)

        XCTAssertEqual(evidence.pairPartition, AtomicCollisionMeshPairPartitionCounts(
            totalUniqueRegionalPairs: 4,
            sameTrianglePairs: 1,
            sharedSourceEdgePairs: 1,
            sharedSourceVertexPairs: 1,
            eligibleRegionalPairs: 1
        ))
        XCTAssertEqual(evidence.rawAABBCandidateCount, 4)
        XCTAssertEqual(evidence.rawAABBExclusions, AtomicCollisionMeshRawAABBExclusionCounts(
            sameTriangle: 1,
            sharedSourceEdge: 1,
            sharedSourceVertex: 1,
            eligible: 1
        ))
        XCTAssertEqual(evidence.eligibleAABBCandidateCount, 1)
        XCTAssertEqual(evidence.exactQueryCount, 1)
        XCTAssertEqual(evidence.semanticClassification, .intersectingOrTouching)
        XCTAssertNil(evidence.separationBasis)
        XCTAssertEqual(evidence.nonSeparatedRecords.count, 1)
        XCTAssertEqual(evidence.nonSeparatedRecords[0].firstTriangleOrdinal, 0)
        XCTAssertEqual(evidence.nonSeparatedRecords[0].secondTriangleOrdinal, 3)
        XCTAssertNotNil(evidence.nonSeparatedRecords[0].contactWitness)
        XCTAssertEqual(evidence.rawAABBCandidateTranscript.recordCount, 4)
        XCTAssertEqual(evidence.exactResultTranscript.recordCount, 1)
        XCTAssertEqual(
            evidence.rawAABBCandidateTranscript.sha256,
            "53fd88cb9b2ff5f894bc7001c8cde1988f048cb9f9231b9b1d500c4e45de502a"
        )
        XCTAssertEqual(
            evidence.exactResultTranscript.sha256,
            "ac3fbd1dbcc672774163ff58eaf508223e43e8a7b5cf603c6b9a4fb6d4c86e9e"
        )

        XCTAssertThrowsError(
            try AtomicCollisionMeshEvidenceConsumer.enforceRequiredSeparation([report])
        ) { error in
            guard case AtomicCollisionMeshEvidenceError.requiredSeparationFailed = error else {
                return XCTFail("expected requiredSeparationFailed, found \(error)")
            }
        }
    }

    func testTinyEvaluatorDistinguishesBoundsAndExactTestedSeparation() throws {
        let first = [
            SIMD3<Float>(0, 0, 0), SIMD3<Float>(2, 0, 0), SIMD3<Float>(0, 2, 0)
        ]
        let exactSeparated = try evaluate([
            TinyTriangle(positions: first, sourceIDs: [0, 1, 2], semantics: [0, nil, nil]),
            TinyTriangle(
                positions: [
                    SIMD3<Float>(2, 2, 0), SIMD3<Float>(3, 2, 0), SIMD3<Float>(2, 3, 0)
                ],
                sourceIDs: [3, 4, 5],
                semantics: [1, nil, nil]
            )
        ])
        let exactEvidence = try onlyEvidence(exactSeparated)
        XCTAssertEqual(exactEvidence.rawAABBCandidateCount, 1)
        XCTAssertEqual(exactEvidence.exactQueryCount, 1)
        XCTAssertEqual(exactEvidence.exactClassifications.separated, 1)
        XCTAssertEqual(exactEvidence.semanticClassification, .separated)
        XCTAssertEqual(exactEvidence.separationBasis, .exactTestedSeparated)
        XCTAssertNoThrow(
            try AtomicCollisionMeshEvidenceConsumer.enforceRequiredSeparation([exactSeparated])
        )

        let boundsSeparated = try evaluate([
            TinyTriangle(positions: first, sourceIDs: [0, 1, 2], semantics: [0, nil, nil]),
            TinyTriangle(
                positions: [
                    SIMD3<Float>(10, 10, 0), SIMD3<Float>(11, 10, 0),
                    SIMD3<Float>(10, 11, 0)
                ],
                sourceIDs: [3, 4, 5],
                semantics: [1, nil, nil]
            )
        ])
        let boundsEvidence = try onlyEvidence(boundsSeparated)
        XCTAssertEqual(boundsEvidence.rawAABBCandidateCount, 0)
        XCTAssertEqual(boundsEvidence.exactQueryCount, 0)
        XCTAssertEqual(boundsEvidence.boundsDisjointEligiblePairCount, 1)
        XCTAssertEqual(boundsEvidence.semanticClassification, .separated)
        XCTAssertEqual(boundsEvidence.separationBasis, .boundsSeparated)
    }

    func testTinyEvaluatorConvertsPointSegmentAndAreaContacts() throws {
        let report = try evaluate([
            TinyTriangle(
                positions: [
                    SIMD3<Float>(0, 0, 0), SIMD3<Float>(2, 0, 0), SIMD3<Float>(0, 2, 0)
                ],
                sourceIDs: [0, 1, 2],
                semantics: [0, nil, nil]
            ),
            TinyTriangle(
                positions: Array(repeating: SIMD3<Float>(0, 0, 0), count: 3),
                sourceIDs: [3, 4, 5],
                semantics: [1, nil, nil]
            ),
            TinyTriangle(
                positions: [
                    SIMD3<Float>(0, 0, 0), SIMD3<Float>(2, 0, 0), SIMD3<Float>(1, 0, 0)
                ],
                sourceIDs: [6, 7, 8],
                semantics: [1, nil, nil]
            ),
            TinyTriangle(
                positions: [
                    SIMD3<Float>(0.5, -1, 0), SIMD3<Float>(0.5, 1, 0),
                    SIMD3<Float>(1.5, 0, 0)
                ],
                sourceIDs: [9, 10, 11],
                semantics: [1, nil, nil]
            )
        ])
        let evidence = try onlyEvidence(report)
        XCTAssertEqual(evidence.exactQueryCount, 3)
        XCTAssertEqual(evidence.exactClassifications.intersectingOrTouching, 3)
        XCTAssertEqual(evidence.nonSeparatedRecords.count, 3)
        XCTAssertEqual(
            Set(evidence.nonSeparatedRecords.compactMap(\.secondPrimitiveDimension)),
            Set(["point", "segment", "area"])
        )
        XCTAssertTrue(evidence.nonSeparatedRecords.allSatisfy { $0.contactWitness != nil })
    }

    func testTranscriptChangesWhenCandidateIdentityChangesAtSameCount() throws {
        let positions = [
            SIMD3<Float>(0, 0, 0), SIMD3<Float>(1, 0, 0), SIMD3<Float>(0, 1, 0)
        ]
        let first = try evaluate([
            TinyTriangle(positions: positions, sourceIDs: [0, 1, 2], semantics: [0, nil, nil]),
            TinyTriangle(positions: positions, sourceIDs: [3, 4, 5], semantics: [1, nil, nil]),
            TinyTriangle(positions: positions, sourceIDs: [6, 7, 8], semantics: [nil, nil, nil])
        ])
        let second = try evaluate([
            TinyTriangle(positions: positions, sourceIDs: [0, 1, 2], semantics: [0, nil, nil]),
            TinyTriangle(positions: positions, sourceIDs: [3, 4, 5], semantics: [nil, nil, nil]),
            TinyTriangle(positions: positions, sourceIDs: [6, 7, 8], semantics: [1, nil, nil])
        ])
        let firstEvidence = try onlyEvidence(first)
        let secondEvidence = try onlyEvidence(second)
        XCTAssertEqual(firstEvidence.rawAABBCandidateCount, 1)
        XCTAssertEqual(secondEvidence.rawAABBCandidateCount, 1)
        XCTAssertEqual(firstEvidence.exactQueryCount, 1)
        XCTAssertEqual(secondEvidence.exactQueryCount, 1)
        XCTAssertNotEqual(
            firstEvidence.rawAABBCandidateTranscript.sha256,
            secondEvidence.rawAABBCandidateTranscript.sha256
        )
        XCTAssertNotEqual(
            firstEvidence.exactResultTranscript.sha256,
            secondEvidence.exactResultTranscript.sha256
        )
    }

    func testReducerPrecedenceAndScopeTruthTreatUncertaintyFailClosed() {
        XCTAssertEqual(
            AtomicCollisionMeshEvidenceConsumer.semanticClassification(
                AtomicCollisionMeshClassificationCounts(
                    separated: 5,
                    intersectingOrTouching: 1,
                    uncertainty: 2
                )
            ),
            .intersectingOrTouching
        )
        XCTAssertEqual(
            AtomicCollisionMeshEvidenceConsumer.semanticClassification(
                AtomicCollisionMeshClassificationCounts(
                    separated: 5,
                    intersectingOrTouching: 0,
                    uncertainty: 2
                )
            ),
            .uncertainty
        )
        XCTAssertEqual(
            AtomicCollisionMeshEvidenceConsumer.semanticClassification(
                AtomicCollisionMeshClassificationCounts(
                    separated: 0,
                    intersectingOrTouching: 0,
                    uncertainty: 0
                )
            ),
            .separated
        )
        let uncertainScope = AtomicCollisionMeshEvidenceConsumer.scope(
            exactQueryCount: 2,
            exactClassifications: AtomicCollisionMeshClassificationCounts(
                separated: 1,
                intersectingOrTouching: 0,
                uncertainty: 1
            )
        )
        XCTAssertTrue(uncertainScope.exactStaticTriangleQueriesExecuted)
        XCTAssertFalse(
            uncertainScope.enabledPolicyMappedRegionalBindSurfaceStaticBooleanTruthValidated
        )
        let boundsOnlyScope = AtomicCollisionMeshEvidenceConsumer.scope(
            exactQueryCount: 0,
            exactClassifications: AtomicCollisionMeshClassificationCounts(
                separated: 0,
                intersectingOrTouching: 0,
                uncertainty: 0
            )
        )
        XCTAssertFalse(boundsOnlyScope.exactStaticTriangleQueriesExecuted)
        XCTAssertTrue(
            boundsOnlyScope.enabledPolicyMappedRegionalBindSurfaceStaticBooleanTruthValidated
        )
    }

    func testRunRejectsDirectoriesAndInputAliasesWithoutDeletingAnything() throws {
        let directory = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let mesh = directory.appendingPathComponent("mesh.json")
        let legacy = directory.appendingPathComponent("legacy.json")
        let meshBytes = Data("mesh sentinel".utf8)
        let legacyBytes = Data("legacy sentinel".utf8)
        try meshBytes.write(to: mesh)
        try legacyBytes.write(to: legacy)

        let outputDirectory = directory.appendingPathComponent("output", isDirectory: true)
        try FileManager.default.createDirectory(at: outputDirectory, withIntermediateDirectories: true)
        let child = outputDirectory.appendingPathComponent("child.sentinel")
        try Data("child".utf8).write(to: child)
        XCTAssertThrowsError(try AtomicCollisionMeshEvidenceConsumer.run(
            meshURL: mesh,
            legacyURL: legacy,
            outputURL: outputDirectory
        ))
        XCTAssertEqual(try Data(contentsOf: child), Data("child".utf8))

        let directoryLink = directory.appendingPathComponent("output-link")
        try FileManager.default.createSymbolicLink(
            at: directoryLink,
            withDestinationURL: outputDirectory
        )
        XCTAssertThrowsError(try AtomicCollisionMeshEvidenceConsumer.run(
            meshURL: mesh,
            legacyURL: legacy,
            outputURL: directoryLink
        ))
        XCTAssertTrue(FileManager.default.fileExists(atPath: directoryLink.path))
        XCTAssertEqual(try Data(contentsOf: child), Data("child".utf8))

        XCTAssertThrowsError(try AtomicCollisionMeshEvidenceConsumer.run(
            meshURL: mesh,
            legacyURL: legacy,
            outputURL: mesh
        ))
        XCTAssertEqual(try Data(contentsOf: mesh), meshBytes)

        let subdirectory = directory.appendingPathComponent("sub", isDirectory: true)
        try FileManager.default.createDirectory(at: subdirectory, withIntermediateDirectories: true)
        let normalizedAlias = directory.appendingPathComponent("sub/../mesh.json")
        XCTAssertThrowsError(try AtomicCollisionMeshEvidenceConsumer.run(
            meshURL: mesh,
            legacyURL: legacy,
            outputURL: normalizedAlias
        ))
        XCTAssertEqual(try Data(contentsOf: mesh), meshBytes)

        let meshSymlink = directory.appendingPathComponent("mesh-symlink.json")
        try FileManager.default.createSymbolicLink(at: meshSymlink, withDestinationURL: mesh)
        XCTAssertThrowsError(try AtomicCollisionMeshEvidenceConsumer.run(
            meshURL: mesh,
            legacyURL: legacy,
            outputURL: meshSymlink
        ))
        XCTAssertTrue(FileManager.default.fileExists(atPath: meshSymlink.path))
        XCTAssertEqual(try Data(contentsOf: mesh), meshBytes)

        let hardLink = directory.appendingPathComponent("mesh-hardlink.json")
        try FileManager.default.linkItem(at: mesh, to: hardLink)
        XCTAssertThrowsError(try AtomicCollisionMeshEvidenceConsumer.run(
            meshURL: mesh,
            legacyURL: legacy,
            outputURL: hardLink
        ))
        XCTAssertEqual(try Data(contentsOf: mesh), meshBytes)
        XCTAssertEqual(try Data(contentsOf: hardLink), meshBytes)
        XCTAssertEqual(try Data(contentsOf: legacy), legacyBytes)
    }

    func testStrictContactFailureRemovesStaleOutput() throws {
        let positions = [
            SIMD3<Float>(0, 0, 0), SIMD3<Float>(1, 0, 0), SIMD3<Float>(0, 1, 0)
        ]
        let contact = try evaluate([
            TinyTriangle(positions: positions, sourceIDs: [0, 1, 2], semantics: [0, nil, nil]),
            TinyTriangle(positions: positions, sourceIDs: [3, 4, 5], semantics: [1, nil, nil])
        ])
        let directory = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let output = directory.appendingPathComponent("report.json")
        try Data("stale report".utf8).write(to: output)

        XCTAssertThrowsError(try AtomicCollisionMeshEvidenceConsumer.runPrepared(
            outputURL: output,
            protectedInputs: []
        ) {
            try AtomicCollisionMeshEvidenceConsumer.enforceRequiredSeparation([contact])
            throw AtomicCollisionMeshEvidenceError.reportEncoding(
                "strict separation unexpectedly accepted contact"
            )
        }) { error in
            guard case AtomicCollisionMeshEvidenceError.requiredSeparationFailed = error else {
                return XCTFail("expected requiredSeparationFailed, found \(error)")
            }
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: output.path))
    }

    private struct TinyTriangle {
        let positions: [SIMD3<Float>]
        let sourceIDs: [Int]
        let semantics: [Int?]
    }

    private func evaluate(
        _ triangles: [TinyTriangle]
    ) throws -> AtomicCollisionMeshPresetReport {
        var positions: [SIMD3<Float>] = []
        var indices: [Int] = []
        var sourceIDs: [Int] = []
        var assignments: [Int?] = []
        for triangle in triangles {
            XCTAssertEqual(triangle.positions.count, 3)
            XCTAssertEqual(triangle.sourceIDs.count, 3)
            XCTAssertEqual(triangle.semantics.count, 3)
            let first = positions.count
            positions.append(contentsOf: triangle.positions)
            indices.append(contentsOf: [first, first + 1, first + 2])
            sourceIDs.append(contentsOf: triangle.sourceIDs)
            assignments.append(contentsOf: triangle.semantics)
        }
        let surface = try IndexedTriangleSurface(
            positions: positions,
            triangleVertexIndices: indices,
            renderVertexSourceIDs: sourceIDs,
            sourceVertexCount: (sourceIDs.max() ?? -1) + 1
        )
        let semantics = ["first", "second"]
        let policy = SourceCandidatePolicy(
            schemaVersion: 1,
            orderedSemantics: semantics,
            rules: [SourceCandidateRule(
                firstSemantic: "first",
                secondSemantic: "second",
                decision: "test",
                skipReason: nil
            )],
            totalPairCount: 1,
            testPairCount: 1,
            skipPairCount: 0
        )
        return try AtomicCollisionMeshEvidenceConsumer.evaluatePreset(
            preset: "tiny",
            assetID: "tiny-asset",
            recipeID: "tiny-recipe",
            surface: surface,
            orderedSemantics: semantics,
            semanticIndexByRenderVertex: assignments,
            mappedRenderVertexCounts: semantics.indices.map { semantic in
                assignments.count { $0 == semantic }
            },
            policy: policy
        )
    }

    private func onlyEvidence(
        _ report: AtomicCollisionMeshPresetReport
    ) throws -> AtomicCollisionMeshTestEvidence {
        XCTAssertEqual(report.entries.count, 1)
        return try XCTUnwrap(report.entries.first?.testEvidence)
    }

    private func realInputs() throws -> (mesh: Data, legacy: Data) {
        guard FileManager.default.fileExists(atPath: meshURL.path),
              FileManager.default.fileExists(atPath: legacyURL.path) else {
            if ProcessInfo.processInfo.environment[
                "ATOMIC_COLLISION_REQUIRE_REAL_C5_FIXTURES"
            ] == "1" {
                throw NSError(
                    domain: "AtomicCollisionMeshEvidenceTests",
                    code: 1,
                    userInfo: [NSLocalizedDescriptionKey:
                        "required real C5 fixtures are absent: \(meshURL.path), \(legacyURL.path)"]
                )
            }
            throw XCTSkip("Phase 6C.3 real fixture paths are unavailable")
        }
        return (try Data(contentsOf: meshURL), try Data(contentsOf: legacyURL))
    }

    private func assertMeshRejected(
        _ data: Data,
        containing expected: String,
        file: StaticString = #filePath,
        line: UInt = #line
    ) throws {
        XCTAssertThrowsError(try MeshSchemaV1.parse(data), file: file, line: line) { error in
            guard let typed = error as? AtomicCollisionEvidenceError else {
                return XCTFail(
                    "expected AtomicCollisionEvidenceError, found \(error)",
                    file: file,
                    line: line
                )
            }
            switch typed {
            case .malformedJSON, .contract:
                break
            default:
                XCTFail(
                    "expected malformedJSON/contract, found \(typed)",
                    file: file,
                    line: line
                )
            }
            XCTAssertTrue(
                typed.localizedDescription.contains(expected),
                "expected error containing '\(expected)', found '\(typed.localizedDescription)'",
                file: file,
                line: line
            )
        }
    }

    private func replacingFirst(
        in data: Data,
        _ needle: String,
        with replacement: String
    ) throws -> Data {
        var text = try XCTUnwrap(String(data: data, encoding: .utf8))
        let range = try XCTUnwrap(text.range(of: needle), "missing fixture token: \(needle)")
        text.replaceSubrange(range, with: replacement)
        return Data(text.utf8)
    }

    private func temporaryDirectory() -> URL {
        FileManager.default.temporaryDirectory
            .appendingPathComponent("AtomicCollisionMeshEvidence-\(UUID().uuidString)")
    }
}
