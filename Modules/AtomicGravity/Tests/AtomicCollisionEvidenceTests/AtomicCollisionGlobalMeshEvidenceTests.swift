import AtomicCollision
import Foundation
import XCTest
@testable import AtomicCollisionEvidence

final class AtomicCollisionGlobalMeshEvidenceTests: XCTestCase {
    private enum TestFailure: Error {
        case unexpectedlySeparated
    }

    func testTinyEvaluatorCoversGlobalBucketsAndIgnoresNongeometricLabels() throws {
        let surface = try allBucketsSurface()
        let conceptualLabels = [
            "intraSemantic", "legacyPolicySkipped", "mappedUnmapped", "allUnmapped"
        ]
        let globalBounds = try TriangleAABBQueryIndex(surface: surface).globalReport()
        XCTAssertEqual(
            globalBounds.eligibleAABBCandidates.map { pair in
                "\(conceptualLabels[pair.low])->\(conceptualLabels[pair.high])"
            },
            [
                "intraSemantic->allUnmapped",
                "legacyPolicySkipped->allUnmapped",
                "mappedUnmapped->allUnmapped"
            ]
        )
        let evaluated = try AtomicCollisionGlobalMeshEvidenceConsumer.evaluatePreset(
            preset: "intra-semantic-and-legacy-skipped",
            assetID: "mapped-unmapped",
            recipeID: "all-unmapped",
            surface: surface
        )
        let relabeled = try AtomicCollisionGlobalMeshEvidenceConsumer.evaluatePreset(
            preset: "different-labels",
            assetID: "different-asset",
            recipeID: "different-recipe",
            surface: surface
        )

        XCTAssertEqual(evaluated.universe, AtomicCollisionGlobalMeshPairUniverse(
            totalUniquePairsIncludingDiagonal: 10,
            differentTrianglePairs: 6,
            sameTrianglePairs: 4,
            sharedSourceEdgePairs: 1,
            sharedSourceVertexPairs: 2,
            eligibleDifferentTrianglePairs: 3
        ))
        XCTAssertEqual(evaluated.report.rawAABBPartition,
                       AtomicCollisionGlobalMeshRawAABBPartition(
                           sameTriangle: 4,
                           sharedSourceEdge: 1,
                           sharedSourceVertex: 2,
                           eligible: 3
                       ))
        XCTAssertEqual(evaluated.report.exactClassifications,
                       AtomicCollisionGlobalMeshClassificationCounts(
                           separated: 0,
                           intersectingOrTouching: 3,
                           uncertainty: 0
                       ))
        XCTAssertEqual(evaluated.report.classification, .intersectingOrTouching)
        XCTAssertEqual(evaluated.report.nonSeparatedRecords.count, 3)
        XCTAssertEqual(evaluated.report.rawAABBCandidateTranscript,
                       relabeled.report.rawAABBCandidateTranscript)
        XCTAssertEqual(evaluated.report.exactResultTranscript,
                       relabeled.report.exactResultTranscript)
        XCTAssertEqual(evaluated.report.exactClassifications,
                       relabeled.report.exactClassifications)

        XCTAssertEqual(
            AtomicCollisionGlobalMeshEvidenceConsumer.classification(
                AtomicCollisionGlobalMeshClassificationCounts(
                    separated: 7,
                    intersectingOrTouching: 1,
                    uncertainty: 2
                )
            ),
            .intersectingOrTouching
        )
        XCTAssertEqual(
            AtomicCollisionGlobalMeshEvidenceConsumer.classification(
                AtomicCollisionGlobalMeshClassificationCounts(
                    separated: 7,
                    intersectingOrTouching: 0,
                    uncertainty: 2
                )
            ),
            .uncertainty
        )
        XCTAssertEqual(
            AtomicCollisionGlobalMeshEvidenceConsumer.classification(
                AtomicCollisionGlobalMeshClassificationCounts(
                    separated: 7,
                    intersectingOrTouching: 0,
                    uncertainty: 0
                )
            ),
            .separated
        )

        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(
            at: directory,
            withIntermediateDirectories: true
        )
        defer { try? FileManager.default.removeItem(at: directory) }
        let output = directory.appendingPathComponent("global-report.json")
        try Data("stale".utf8).write(to: output)
        XCTAssertThrowsError(
            try AtomicCollisionGlobalMeshEvidenceConsumer.runPrepared(
                outputURL: output,
                protectedInputs: []
            ) {
                try AtomicCollisionGlobalMeshEvidenceConsumer.enforceRequiredSeparation(
                    [evaluated.report]
                )
                throw TestFailure.unexpectedlySeparated
            }
        ) { error in
            XCTAssertEqual(
                error as? AtomicCollisionGlobalMeshEvidenceError,
                .requiredSeparationFailed(
                    preset: "intra-semantic-and-legacy-skipped",
                    classification: "intersectingOrTouching"
                )
            )
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: output.path))
    }

    func testMissingKnownSourceAdjacentBoundsPairFailsClosed() throws {
        let surface = try IndexedTriangleSurface(
            positions: [
                SIMD3<Float>(0, 0, 0), SIMD3<Float>(1, 0, 0),
                SIMD3<Float>(0, 1, 0), SIMD3<Float>(10, 0, 0),
                SIMD3<Float>(11, 0, 0), SIMD3<Float>(10, 1, 0)
            ],
            triangleVertexIndices: Array(0..<6),
            renderVertexSourceIDs: [0, 1, 2, 0, 3, 4],
            sourceVertexCount: 5
        )

        XCTAssertThrowsError(
            try AtomicCollisionGlobalMeshEvidenceConsumer.evaluatePreset(
                preset: "alias-drift",
                assetID: "tiny",
                recipeID: "tiny",
                surface: surface
            )
        ) { error in
            guard case let AtomicCollisionGlobalMeshEvidenceError.collisionQuery(
                preset,
                reason
            ) = error else {
                return XCTFail("unexpected error: \(error)")
            }
            XCTAssertEqual(preset, "alias-drift")
            XCTAssertTrue(reason.contains("omit a same/source-adjacent pair"))
        }
    }

    func testRealArtifactGlobalReplay() throws {
        let meshURL = URL(fileURLWithPath:
            ProcessInfo.processInfo.environment["ATOMIC_COLLISION_C6_MESH_FIXTURE"]
                ?? "/private/tmp/atomic-humanoid-phase6c3-mesh-a.json")
        guard FileManager.default.fileExists(atPath: meshURL.path) else {
            if ProcessInfo.processInfo.environment[
                "ATOMIC_COLLISION_REQUIRE_REAL_C6_FIXTURES"
            ] == "1" {
                throw NSError(
                    domain: "AtomicCollisionGlobalMeshEvidenceTests",
                    code: 1,
                    userInfo: [NSLocalizedDescriptionKey:
                        "required real C6 fixture is absent: \(meshURL.path)"]
                )
            }
            throw XCTSkip("required real C6 fixture is absent: \(meshURL.path)")
        }

        let report = try AtomicCollisionGlobalMeshEvidenceConsumer.replay(
            meshURL: meshURL
        )

        XCTAssertEqual(report.presets.map(\.preset), ["balanced", "athletic", "statuesque"])
        XCTAssertEqual(report.meshInput.sha256,
                       "6c5f413f3f340fe85ddaf2593bddcfacab92d7a1ce9d3c069898de9943468abe")
        XCTAssertEqual(report.pairUniverse, AtomicCollisionGlobalMeshPairUniverse(
            totalUniquePairsIncludingDiagonal: 357_955_146,
            differentTrianglePairs: 357_928_390,
            sameTrianglePairs: 26_756,
            sharedSourceEdgePairs: 40_134,
            sharedSourceVertexPairs: 121_686,
            eligibleDifferentTrianglePairs: 357_766_570
        ))
        XCTAssertEqual(report.presets.map(\.rawAABBCandidateCount),
                       [204_488, 203_905, 204_369])
        XCTAssertEqual(report.presets.map(\.eligibleAABBCandidateCount),
                       [15_912, 15_329, 15_793])
        XCTAssertEqual(report.presets.map(\.exactClassifications.separated),
                       [15_882, 15_263, 15_665])
        XCTAssertEqual(report.presets.map(\.exactClassifications.intersectingOrTouching),
                       [30, 66, 128])
        XCTAssertEqual(report.presets.map(\.exactClassifications.uncertainty),
                       [0, 0, 0])
        XCTAssertEqual(report.aggregateCounts.rawAABBCandidateCount, 612_762)
        XCTAssertEqual(report.aggregateCounts.exactQueryCount, 47_034)
        XCTAssertEqual(report.aggregateCounts.exactClassifications,
                       AtomicCollisionGlobalMeshClassificationCounts(
                           separated: 46_810,
                           intersectingOrTouching: 224,
                           uncertainty: 0
                       ))
        XCTAssertEqual(report.aggregateCounts.eligiblePairClassifications,
                       AtomicCollisionGlobalMeshClassificationCounts(
                           separated: 1_073_299_486,
                           intersectingOrTouching: 224,
                           uncertainty: 0
                       ))
        XCTAssertTrue(report.scope.allNonSourceAdjacentDifferentTrianglePairsStaticallyClassified)
        XCTAssertFalse(
            report.scope
                .allNonSourceAdjacentDifferentTrianglePairsNonintersectionValidated
        )
        XCTAssertFalse(report.scope.sourceAdjacentFoldoverValidated)
        XCTAssertFalse(report.scope.capsuleCoverageValidated)
        XCTAssertFalse(report.scope.positiveClearanceValidated)
        XCTAssertFalse(report.scope.posedDeformationValidated)
        XCTAssertEqual(
            report.aggregateCounts.exactClassifications.total,
            report.aggregateCounts.exactQueryCount
        )
        XCTAssertEqual(
            report.aggregateCounts.eligiblePairClassifications.total,
            report.aggregateCounts.eligibleDifferentTrianglePairs
        )

        let firstContacts = try report.presets.map { preset -> (Int, Int, String) in
            let contact = try XCTUnwrap(preset.nonSeparatedRecords.first)
            return (
                contact.firstTriangleOrdinal,
                contact.secondTriangleOrdinal,
                try XCTUnwrap(contact.contactWitness).kind
            )
        }
        XCTAssertEqual(firstContacts.map(\.0), [674, 679, 530])
        XCTAssertEqual(firstContacts.map(\.1), [861, 6_561, 561])
        XCTAssertEqual(firstContacts.map(\.2),
                       ["segmentThroughArea", "segmentThroughArea", "segmentThroughArea"])

        let encoded = try AtomicCollisionGlobalMeshEvidenceConsumer.deterministicReportData(report)
        XCTAssertEqual(encoded.last, 0x0A)
        XCTAssertFalse(encoded.dropLast().contains(0x0A))
        XCTAssertEqual(
            AtomicCollisionEvidenceConsumer.sha256(encoded),
            "19d6783a6d081428f0fad30ffcd2ac69242b3470953b65aad2c584a42e52e10d"
        )
        XCTAssertEqual(
            encoded,
            try AtomicCollisionGlobalMeshEvidenceConsumer.deterministicReportData(report)
        )

        XCTAssertThrowsError(
            try AtomicCollisionGlobalMeshEvidenceConsumer.enforceRequiredSeparation(
                report.presets
            )
        ) { error in
            XCTAssertEqual(
                error as? AtomicCollisionGlobalMeshEvidenceError,
                .requiredSeparationFailed(
                    preset: "balanced",
                    classification: "intersectingOrTouching"
                )
            )
        }
    }

    private func allBucketsSurface() throws -> IndexedTriangleSurface {
        let triangle = [
            SIMD3<Float>(0, 0, 0),
            SIMD3<Float>(1, 0, 0),
            SIMD3<Float>(0, 1, 0)
        ]
        return try IndexedTriangleSurface(
            positions: triangle + triangle + triangle + triangle,
            triangleVertexIndices: Array(0..<12),
            renderVertexSourceIDs: [
                0, 1, 2,
                0, 1, 3,
                0, 4, 5,
                6, 7, 8
            ],
            sourceVertexCount: 9
        )
    }
}
