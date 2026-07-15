import Foundation
import XCTest
@testable import AtomicCollisionEvidence

final class AtomicCollisionEvidenceTests: XCTestCase {
    func testValidReplayExecutesThreeCompleteBatchQueriesWithoutOverclaiming() throws {
        let report = try AtomicCollisionEvidenceConsumer.replay(data: makeEvidenceData())

        XCTAssertEqual(report.schemaVersion, 1)
        XCTAssertEqual(report.presets.map(\.preset), ["balanced", "athletic", "statuesque"])
        XCTAssertEqual(report.aggregateCounts.presets, 3)
        XCTAssertEqual(report.aggregateCounts.pairs, AtomicCollisionEvidencePairCounts(
            total: 3 * 78,
            tested: 3 * 63,
            skipped: 3 * 15
        ))
        XCTAssertEqual(report.aggregateCounts.classifications.total, 3 * 63)
        XCTAssertTrue(report.scope.atomicCollisionQueriesExecuted)
        XCTAssertFalse(report.scope.collisionFree)
        XCTAssertFalse(report.scope.response)
        XCTAssertFalse(report.scope.projection)
        XCTAssertFalse(report.scope.meshWide)
        XCTAssertFalse(report.scope.globalNonpenetration)
        for preset in report.presets {
            XCTAssertEqual(preset.capsuleSnapshot.count, 13)
            XCTAssertEqual(preset.entries.count, 78)
            XCTAssertEqual(preset.pairCounts.total, 78)
            XCTAssertEqual(preset.pairCounts.tested, 63)
            XCTAssertEqual(preset.pairCounts.skipped, 15)
            XCTAssertEqual(preset.classificationCounts.total, 63)
            XCTAssertEqual(preset.entries.count { $0.decision == "skip" }, 15)
            XCTAssertEqual(preset.entries.count { $0.decision == "test" }, 63)
        }
        let summary = AtomicCollisionEvidenceConsumer.humanSummary(report)
        XCTAssertTrue(summary.contains("REPLAY COMPLETE"))
        XCTAssertFalse(summary.contains("evidence PASS"))
    }

    func testReportBytesAreDeterministicAndAtomicReplacementReplacesStaleOutput() throws {
        let input = makeEvidenceData()
        let first = try AtomicCollisionEvidenceConsumer.replay(data: input)
        let second = try AtomicCollisionEvidenceConsumer.replay(data: input)
        let firstBytes = try AtomicCollisionEvidenceConsumer.deterministicReportData(first)
        let secondBytes = try AtomicCollisionEvidenceConsumer.deterministicReportData(second)
        XCTAssertEqual(firstBytes, secondBytes)
        XCTAssertEqual(firstBytes.last, 0x0A)
        XCTAssertEqual(first.inputSHA256?.count, 64)

        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        let output = directory.appendingPathComponent("report.json")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try Data("stale".utf8).write(to: output)
        defer { try? FileManager.default.removeItem(at: directory) }
        try AtomicCollisionEvidenceConsumer.writeAtomically(first, to: output)
        XCTAssertEqual(try Data(contentsOf: output), firstBytes)
        try AtomicCollisionEvidenceConsumer.writeAtomically(second, to: output)
        XCTAssertEqual(try Data(contentsOf: output), secondBytes)
    }

    func testPresetPermutationDuplicateAndMissingIdentityAreRejected() throws {
        try assertContractFailure(mutating: { root in
            let presets = try self.presetArray(root)
            presets.exchangeObject(at: 0, withObjectAt: 1)
        })
        try assertContractFailure(mutating: { root in
            let presets = try self.presetArray(root)
            presets[1] = presets[0]
        })
        try assertContractFailure(mutating: { root in
            let presets = try self.presetArray(root)
            presets.removeLastObject()
        })
    }

    func testDescriptorPermutationDuplicateAndMissingSemanticAreRejected() throws {
        try assertContractFailure(mutating: { root in
            let descriptors = try self.descriptors(root, preset: 0, profile: "q1")
            descriptors.exchangeObject(at: 3, withObjectAt: 4)
        })
        try assertContractFailure(mutating: { root in
            let descriptors = try self.descriptors(root, preset: 0, profile: "q1")
            let first = try XCTUnwrap(descriptors[0] as? NSMutableDictionary)
            let second = try XCTUnwrap(descriptors[1] as? NSMutableDictionary)
            second["semantic"] = first["semantic"]
        })
        try assertContractFailure(mutating: { root in
            let descriptors = try self.descriptors(root, preset: 0, profile: "q1")
            descriptors.removeLastObject()
        })
    }

    func testPolicyPermutationDuplicateMissingUnknownDecisionAndReasonAreRejected() throws {
        try assertContractFailure(mutating: { root in
            let rules = try self.policyRules(root)
            rules.exchangeObject(at: 0, withObjectAt: 1)
        })
        try assertContractFailure(mutating: { root in
            let rules = try self.policyRules(root)
            rules[1] = rules[0]
        })
        try assertContractFailure(mutating: { root in
            let rules = try self.policyRules(root)
            rules.removeLastObject()
        })
        try assertContractFailure(mutating: { root in
            let rules = try self.policyRules(root)
            let rule = try XCTUnwrap(rules[10] as? NSMutableDictionary)
            rule["decision"] = "maybe"
        })
        try assertContractFailure(mutating: { root in
            let rules = try self.policyRules(root)
            let skipped = try XCTUnwrap(rules.firstObject(where: { value in
                (value as? NSDictionary)?["decision"] as? String == "skip"
            }) as? NSMutableDictionary)
            skipped["skipReason"] = "unknownReason"
        })
    }

    func testBitPatternMismatchAndNonfiniteNumericJSONAreRejected() throws {
        try assertContractFailure(mutating: { root in
            let descriptors = try self.descriptors(root, preset: 0, profile: "q1")
            let descriptor = try XCTUnwrap(descriptors[0] as? NSMutableDictionary)
            let radius = try XCTUnwrap(descriptor["radius"] as? NSMutableDictionary)
            let bits = try XCTUnwrap(radius["bitPattern"] as? NSNumber).uint32Value
            radius["bitPattern"] = NSNumber(value: bits &+ 1)
        })

        let text = try XCTUnwrap(String(data: makeEvidenceData(), encoding: .utf8))
        let attacked = text.replacingOccurrences(
            of: "\"value\":0.1",
            with: "\"value\":1e400",
            options: [],
            range: text.range(of: "\"value\":0.1")
        )
        XCTAssertNotEqual(attacked, text)
        XCTAssertThrowsError(try AtomicCollisionEvidenceConsumer.replay(data: Data(attacked.utf8)))
    }

    func testForbiddenMissingAndUnknownClaimFlagsAreRejected() throws {
        try assertContractFailure(mutating: { root in
            let claims = try self.claims(root)
            claims["collisionFreeSeparationValidated"] = true
        })
        try assertContractFailure(mutating: { root in
            let claims = try self.claims(root)
            claims.removeObject(forKey: "responseOrProjectionValidated")
        })
        try assertContractFailure(mutating: { root in
            let claims = try self.claims(root)
            claims["skinIsPerfect"] = false
        })
        try assertContractFailure(mutating: { root in
            let claims = try self.claims(root)
            claims["meshOrGlobalCoverageValidated"] = 0
        })

        let validText = try XCTUnwrap(String(data: makeEvidenceData(), encoding: .utf8))
        XCTAssertTrue(validText.hasPrefix("{"))
        try assertContractFailure(data: Data(
            ("{\"schemaVersion\":1," + validText.dropFirst()).utf8
        ))
        try assertContractFailure(data: Data(
            ("{\"schema\\u0056ersion\":1," + validText.dropFirst()).utf8
        ))
        let nestedDuplicate = validText.replacingOccurrences(
            of: "\"claims\":{",
            with: "\"claims\":{\"responseOrProjectionValidated\":false,"
        )
        XCTAssertNotEqual(nestedDuplicate, validText)
        try assertContractFailure(data: Data(nestedDuplicate.utf8))
    }

    func testQ1CoverageRankUpperBoundAndRadiusAttacksAreRejected() throws {
        try assertContractFailure(mutating: { root in
            let profile = try self.profile(root, preset: 0, named: "q1")
            let configuration = try XCTUnwrap(profile["configuration"] as? NSMutableDictionary)
            self.setDoubleEvidence(configuration, key: "coverageQuantile", value: 0.99)
        })
        try assertContractFailure(mutating: { root in
            let evidence = try self.radiusEvidence(root, preset: 0, profile: "q1", semantic: 0)
            evidence["quantileRank"] = 9
        })
        try assertContractFailure(mutating: { root in
            let evidence = try self.radiusEvidence(root, preset: 0, profile: "q1", semantic: 0)
            self.setFloatEvidence(evidence, key: "quantileDistanceUpperBound", value: 0.04)
        })
        try assertContractFailure(mutating: { root in
            let descriptors = try self.descriptors(root, preset: 0, profile: "q1")
            let descriptor = try XCTUnwrap(descriptors[0] as? NSMutableDictionary)
            self.setFloatEvidence(descriptor, key: "radius", value: 0.05)
        })
    }

    func testAnchorProvenancePosedEndpointQuaternionAndHandCountAttacksAreRejected() throws {
        try assertContractFailure(mutating: { root in
            let descriptors = try self.descriptors(root, preset: 0, profile: "q1")
            let descriptor = try XCTUnwrap(descriptors[0] as? NSMutableDictionary)
            let start = try XCTUnwrap(descriptor["start"] as? NSMutableDictionary)
            start["anchorJoint"] = "spine"
            start["anchorJointIndex"] = 1
        })
        try assertContractFailure(mutating: { root in
            let evidence = try self.radiusEvidence(root, preset: 0, profile: "q1", semantic: 0)
            let provenance = try XCTUnwrap(evidence["provenance"] as? NSMutableDictionary)
            provenance["joint"] = "spine"
        })
        try assertContractFailure(mutating: { root in
            let capsule = try self.posedCapsule(root, preset: 0, semantic: 0)
            self.setVectorEvidence(capsule, key: "worldStart", values: [1, 0, 0])
        })
        try assertContractFailure(mutating: { root in
            let transform = try self.jointTransform(root, preset: 0, joint: 0)
            self.setVectorEvidence(transform, key: "worldOrientation", values: [0, 0, 0, 2])
        })
        try assertContractFailure(mutating: { root in
            let presets = try self.presetArray(root)
            let preset = try XCTUnwrap(presets[0] as? NSMutableDictionary)
            let counts = try XCTUnwrap(preset["rigidHandVertexCounts"] as? NSMutableArray)
            let left = try XCTUnwrap(counts[0] as? NSMutableDictionary)
            left["vertexCount"] = 11
        })
    }

    func testDefaultOverlapReportsButRequireSeparatedFailsAnythingNotCertifiedSafe() throws {
        let overlapping = makeEvidenceData(overlappingTestPair: true)
        let defaultReport = try AtomicCollisionEvidenceConsumer.replay(data: overlapping)
        XCTAssertGreaterThan(defaultReport.aggregateCounts.classifications.overlap, 0)
        XCTAssertTrue(
            AtomicCollisionEvidenceConsumer.humanSummary(defaultReport).contains("REPLAY COMPLETE")
        )

        let strictOptions = try AtomicCollisionEvidenceOptions(requireSeparated: true)
        XCTAssertThrowsError(try AtomicCollisionEvidenceConsumer.replay(
            data: overlapping,
            options: strictOptions
        )) { error in
            guard case AtomicCollisionEvidenceError.requiredSeparationFailed = error else {
                return XCTFail("expected requiredSeparationFailed, found \(error)")
            }
        }

        let separated = try AtomicCollisionEvidenceConsumer.replay(
            data: makeEvidenceData(),
            options: strictOptions
        )
        XCTAssertTrue(
            AtomicCollisionEvidenceConsumer.humanSummary(separated)
                .contains("CANDIDATE-PAIR SEPARATION PASS")
        )
    }

    func testInvalidContactTolerancesAreTypedFailures() {
        for value in [Float.nan, -.infinity, -0.001, .infinity] {
            XCTAssertThrowsError(try AtomicCollisionEvidenceOptions(contactTolerance: value)) {
                XCTAssertEqual(
                    $0 as? AtomicCollisionEvidenceError,
                    .invalidContactTolerance(
                        "must be finite, nonnegative, and representable as Float"
                    )
                )
            }
        }
    }

    func testGeometryReplayRetainsEveryTestedPieceAndExactPhase6BTotals() throws {
        let baselineData = makeEvidenceData()
        let report = try AtomicCollisionGeometryEvidenceConsumer.replay(
            baselineData: baselineData,
            candidatesData: makeGeometryCandidateData()
        )
        XCTAssertEqual(report.schemaVersion, 1)
        XCTAssertEqual(report.presets.map(\.preset), fixturePresets)
        XCTAssertEqual(report.aggregateCounts.presets, 3)
        XCTAssertEqual(report.aggregateCounts.presetQuantileGroups, 6)
        XCTAssertEqual(report.aggregateCounts.variants, 24)
        XCTAssertEqual(report.aggregateCounts.batchCount, 24)
        XCTAssertEqual(report.aggregateCounts.semanticPairs, AtomicCollisionEvidencePairCounts(
            total: 1_872,
            tested: 1_512,
            skipped: 360
        ))
        XCTAssertEqual(report.aggregateCounts.rawBatchPairs, AtomicCollisionEvidencePairCounts(
            total: 14_820,
            tested: 11_340,
            skipped: 3_480
        ))
        XCTAssertEqual(report.aggregateCounts.rawSkipBasisCounts,
            AtomicCollisionGeometryEvidenceRawSkipBasisCounts(
                semanticPolicy: 2_700,
                intraSemantic: 780
            ))
        XCTAssertEqual(report.aggregateCounts.pieceQueries, 11_340)
        XCTAssertEqual(report.aggregateCounts.pieceClassifications.total, 11_340)
        XCTAssertEqual(report.aggregateCounts.semanticClassifications.total, 1_512)
        XCTAssertFalse(report.rawSkipEntriesSerialized)
        XCTAssertTrue(report.scope.bindProxyQueriesExecuted)
        XCTAssertFalse(report.scope.posedQueriesExecuted)
        XCTAssertFalse(report.scope.continuousCollisionDetectionExecuted)
        XCTAssertFalse(report.scope.collisionFreeSeparationValidated)
        XCTAssertFalse(report.scope.responseExecuted)
        XCTAssertFalse(report.scope.projectionExecuted)
        XCTAssertFalse(report.scope.meshCoverageValidated)
        XCTAssertFalse(report.scope.globalCoverageValidated)
        XCTAssertFalse(report.scope.winnerSelected)

        for preset in report.presets {
            XCTAssertEqual(preset.quantiles.map(\.quantile), ["q1", "p99"])
            for quantile in preset.quantiles {
                XCTAssertEqual(quantile.variants.map(\.sectionCount), [1, 2, 3, 4])
                for variant in quantile.variants {
                    let n = variant.sectionCount
                    let capsules = 13 * n
                    let rawTotal = capsules * (capsules - 1) / 2
                    let tested = 63 * n * n
                    XCTAssertEqual(variant.pairCounts, AtomicCollisionEvidencePairCounts(
                        total: 78,
                        tested: 63,
                        skipped: 15
                    ))
                    XCTAssertEqual(variant.rawBatchPairCounts, AtomicCollisionEvidencePairCounts(
                        total: rawTotal,
                        tested: tested,
                        skipped: rawTotal - tested
                    ))
                    XCTAssertEqual(variant.rawSkipBasisCounts,
                        AtomicCollisionGeometryEvidenceRawSkipBasisCounts(
                            semanticPolicy: 15 * n * n,
                            intraSemantic: 13 * n * (n - 1) / 2
                        ))
                    XCTAssertEqual(variant.pieceQueryCount, tested)
                    XCTAssertEqual(variant.pieceClassificationCounts.total, tested)
                    XCTAssertEqual(variant.semanticClassificationCounts.total, 63)
                    XCTAssertEqual(variant.capsuleSnapshot.count, capsules)
                    XCTAssertEqual(variant.entries.count, 78)
                    XCTAssertEqual(
                        variant.entries.compactMap(\.pieceQueries).flatMap { $0 }.count,
                        tested
                    )
                    for entry in variant.entries where entry.decision == "skip" {
                        XCTAssertNotNil(entry.skipReason)
                        XCTAssertNil(entry.aggregateClassification)
                        XCTAssertNil(entry.pieceQueries)
                    }
                    for entry in variant.entries where entry.decision == "test" {
                        XCTAssertNil(entry.skipReason)
                        XCTAssertNotNil(entry.aggregateClassification)
                        XCTAssertEqual(entry.pieceQueries?.count, n * n)
                    }
                }
            }
        }

        let legacy = try AtomicCollisionEvidenceConsumer.replay(data: baselineData)
        let candidateN1 = try XCTUnwrap(
            report.presets[0].quantiles[0].variants.first(where: { $0.sectionCount == 1 })
        )
        let retained = try XCTUnwrap(candidateN1.entries.first(where: {
            $0.firstSemantic == "torsoPelvisToSpine" && $0.secondSemantic == "upperArmL"
        }))
        let legacyEntry = try XCTUnwrap(legacy.presets[0].entries.first(where: {
            $0.firstSemantic == "torsoPelvisToSpine" && $0.secondSemantic == "upperArmL"
        }))
        XCTAssertEqual(retained.pieceQueries?.count, 1)
        XCTAssertEqual(retained.pieceQueries?.first?.testEvidence, legacyEntry.testEvidence)
    }

    func testGeometrySemanticReductionUsesMandatedClassificationPrecedence() {
        let reduce = AtomicCollisionGeometryEvidenceConsumer.aggregateClassification
        XCTAssertEqual(reduce("safe", "safe"), "safe")
        XCTAssertEqual(reduce("safe", "uncertainty"), "uncertainty")
        XCTAssertEqual(reduce("uncertainty", "safe"), "uncertainty")
        XCTAssertEqual(reduce("uncertainty", "contact"), "contact")
        XCTAssertEqual(reduce("contact", "uncertainty"), "contact")
        XCTAssertEqual(reduce("contact", "overlap"), "overlap")
        XCTAssertEqual(reduce("overlap", "contact"), "overlap")
        XCTAssertEqual(reduce("overlap", "safe"), "overlap")
    }

    func testGeometryReportIsDeterministicAtomicAndStrictSafeFixturePasses() throws {
        let options = try AtomicCollisionGeometryEvidenceOptions(requireSeparated: true)
        let first = try AtomicCollisionGeometryEvidenceConsumer.replay(
            baselineData: makeEvidenceData(),
            candidatesData: makeGeometryCandidateData(),
            options: options
        )
        let second = try AtomicCollisionGeometryEvidenceConsumer.replay(
            baselineData: makeEvidenceData(),
            candidatesData: makeGeometryCandidateData(),
            options: options
        )
        let firstData = try AtomicCollisionGeometryEvidenceConsumer.deterministicReportData(first)
        let secondData = try AtomicCollisionGeometryEvidenceConsumer.deterministicReportData(second)
        XCTAssertEqual(firstData, secondData)
        XCTAssertEqual(firstData.last, 0x0A)
        XCTAssertEqual(first.baselineInputSHA256.count, 64)
        XCTAssertEqual(first.candidateInputSHA256.count, 64)
        XCTAssertTrue(
            AtomicCollisionGeometryEvidenceConsumer.humanSummary(first)
                .contains("BIND CANDIDATE-PAIR SEPARATION PASS")
        )

        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        let output = directory.appendingPathComponent("geometry.json")
        defer { try? FileManager.default.removeItem(at: directory) }
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try Data("stale".utf8).write(to: output)
        try AtomicCollisionGeometryEvidenceConsumer.writeAtomically(first, to: output)
        XCTAssertEqual(try Data(contentsOf: output), firstData)
    }

    func testGeometryDefaultReportsOverlapButStrictModeRejectsIt() throws {
        let baseline = makeEvidenceData(overlappingTestPair: true)
        let candidates = makeGeometryCandidateData(overlappingTestPair: true)
        let report = try AtomicCollisionGeometryEvidenceConsumer.replay(
            baselineData: baseline,
            candidatesData: candidates
        )
        XCTAssertGreaterThan(report.aggregateCounts.semanticClassifications.overlap, 0)
        XCTAssertTrue(
            AtomicCollisionGeometryEvidenceConsumer.humanSummary(report)
                .contains("REPLAY COMPLETE")
        )
        let strict = try AtomicCollisionGeometryEvidenceOptions(requireSeparated: true)
        XCTAssertThrowsError(try AtomicCollisionGeometryEvidenceConsumer.replay(
            baselineData: baseline,
            candidatesData: candidates,
            options: strict
        )) { error in
            guard case AtomicCollisionGeometryEvidenceError.requiredBindSeparationFailed = error else {
                return XCTFail("expected typed bind separation failure, found \(error)")
            }
        }
    }

    func testGeometryOrderMembershipNumericScopeAndCrossInputAttacksAreRejected() throws {
        try assertGeometryContractFailure { root in
            let presets = try XCTUnwrap(root["presets"] as? NSMutableArray)
            presets.exchangeObject(at: 0, withObjectAt: 1)
        }
        try assertGeometryContractFailure { root in
            let experiments = try self.geometryExperiments(root, preset: 0)
            experiments.exchangeObject(at: 0, withObjectAt: 1)
        }
        try assertGeometryContractFailure { root in
            let sections = try self.geometrySections(root, preset: 0, experiment: 0)
            sections.exchangeObject(at: 0, withObjectAt: 1)
        }
        try assertGeometryContractFailure { root in
            let section = try XCTUnwrap(
                try self.geometrySections(root, preset: 0, experiment: 0)[0]
                    as? NSMutableDictionary
            )
            let membership = try XCTUnwrap(section["sampleVertexIndices"] as? NSMutableArray)
            membership[1] = membership[0]
        }
        try assertGeometryContractFailure { root in
            let section = try XCTUnwrap(
                try self.geometrySections(root, preset: 0, experiment: 0)[0]
                    as? NSMutableDictionary
            )
            let p99 = try XCTUnwrap(section["p99"] as? NSMutableDictionary)
            let delta = try XCTUnwrap(p99["radiusDeltaFromSourceSingle"] as? NSMutableDictionary)
            let bits = try XCTUnwrap(delta["bitPattern"] as? NSNumber).uint64Value
            delta["bitPattern"] = NSNumber(value: bits &+ 1)
        }
        try assertGeometryContractFailure { root in
            let scope = try XCTUnwrap(root["scope"] as? NSMutableDictionary)
            let claims = try XCTUnwrap(scope["claims"] as? NSMutableDictionary)
            claims["winnerSelected"] = true
        }
        try assertGeometryContractFailure { root in
            let scope = try XCTUnwrap(root["scope"] as? NSMutableDictionary)
            scope["looksGood"] = false
        }
        try assertGeometryContractFailure { root in
            let presets = try XCTUnwrap(root["presets"] as? NSMutableArray)
            let preset = try XCTUnwrap(presets[0] as? NSMutableDictionary)
            preset["recipeID"] = "drifted"
        }
    }

    func testGeometryUniformBoundaryReplayRejectsConsistentButNonuniformDrift() throws {
        try assertGeometryContractFailure { root in
            let sections = try self.geometrySections(root, preset: 0, experiment: 0)
            let first = try XCTUnwrap(sections[0] as? NSMutableDictionary)
            let second = try XCTUnwrap(sections[1] as? NSMutableDictionary)
            let movedEndpoint = endpointEvidence(joint: "pelvis", offset: [0, 0.6, 0])
            let movedBind = doubleVectorEvidence([0, 0.6, 0])
            first["end"] = movedEndpoint
            first["bindEnd"] = movedBind
            second["start"] = movedEndpoint
            second["bindStart"] = movedBind
        }
    }

    func testGeometryDuplicateKeysAndSignedZeroValueBitMismatchesAreRejected() throws {
        let baseline = makeEvidenceData()
        let candidates = makeGeometryCandidateData()
        let text = try XCTUnwrap(String(data: candidates, encoding: .utf8))
        try assertGeometryContractFailure(
            data: Data(("{\"schemaVersion\":1," + text.dropFirst()).utf8),
            baseline: baseline
        )
        try assertGeometryContractFailure(
            data: Data(("{\"schema\\u0056ersion\":1," + text.dropFirst()).utf8),
            baseline: baseline
        )

        let validNegativeZero = try candidateWithFirstBindStartSignedZero(
            candidates,
            negativeValue: true,
            negativeBits: true
        )
        XCTAssertNoThrow(try AtomicCollisionGeometryEvidenceConsumer.replay(
            baselineData: baseline,
            candidatesData: validNegativeZero
        ))
        try assertGeometryContractFailure(
            data: try candidateWithFirstBindStartSignedZero(
                candidates,
                negativeValue: false,
                negativeBits: true
            ),
            baseline: baseline
        )
        try assertGeometryContractFailure(
            data: try candidateWithFirstBindStartSignedZero(
                candidates,
                negativeValue: true,
                negativeBits: false
            ),
            baseline: baseline
        )
    }

    func testGeometryInvalidContactTolerancesUseIndependentTypedError() {
        for value in [Float.nan, -.infinity, -0.001, .infinity] {
            XCTAssertThrowsError(
                try AtomicCollisionGeometryEvidenceOptions(contactTolerance: value)
            ) { error in
                XCTAssertEqual(
                    error as? AtomicCollisionGeometryEvidenceError,
                    .invalidContactTolerance(
                        "must be finite, nonnegative, and representable as Float"
                    )
                )
            }
        }
    }

    private func assertContractFailure(
        mutating mutation: (NSMutableDictionary) throws -> Void,
        file: StaticString = #filePath,
        line: UInt = #line
    ) throws {
        let root = try mutableRoot(makeEvidenceData())
        try mutation(root)
        let data = try JSONSerialization.data(withJSONObject: root, options: [.sortedKeys])
        try assertContractFailure(data: data, file: file, line: line)
    }

    private func assertGeometryContractFailure(
        mutating mutation: (NSMutableDictionary) throws -> Void,
        file: StaticString = #filePath,
        line: UInt = #line
    ) throws {
        let root = try mutableRoot(makeGeometryCandidateData())
        try mutation(root)
        let data = try JSONSerialization.data(withJSONObject: root, options: [.sortedKeys])
        try assertGeometryContractFailure(data: data, baseline: makeEvidenceData(), file: file, line: line)
    }

    private func assertGeometryContractFailure(
        data: Data,
        baseline: Data,
        file: StaticString = #filePath,
        line: UInt = #line
    ) throws {
        XCTAssertThrowsError(
            try AtomicCollisionGeometryEvidenceConsumer.replay(
                baselineData: baseline,
                candidatesData: data
            ),
            file: file,
            line: line
        ) { error in
            guard case AtomicCollisionGeometryEvidenceError.candidateContract = error else {
                return XCTFail("expected typed geometry contract failure, found \(error)", file: file, line: line)
            }
        }
    }

    private func geometryExperiments(
        _ root: NSMutableDictionary,
        preset index: Int
    ) throws -> NSMutableArray {
        let presets = try XCTUnwrap(root["presets"] as? NSMutableArray)
        let preset = try XCTUnwrap(presets[index] as? NSMutableDictionary)
        return try XCTUnwrap(preset["experiments"] as? NSMutableArray)
    }

    private func geometrySections(
        _ root: NSMutableDictionary,
        preset: Int,
        experiment: Int
    ) throws -> NSMutableArray {
        let experiments = try geometryExperiments(root, preset: preset)
        let value = try XCTUnwrap(experiments[experiment] as? NSMutableDictionary)
        return try XCTUnwrap(value["bindSections"] as? NSMutableArray)
    }

    private func assertContractFailure(
        data: Data,
        file: StaticString = #filePath,
        line: UInt = #line
    ) throws {
        XCTAssertThrowsError(
            try AtomicCollisionEvidenceConsumer.replay(data: data),
            file: file,
            line: line
        ) { error in
            guard case AtomicCollisionEvidenceError.contract = error else {
                return XCTFail("expected typed contract failure, found \(error)", file: file, line: line)
            }
        }
    }

    private func mutableRoot(_ data: Data) throws -> NSMutableDictionary {
        try XCTUnwrap(
            JSONSerialization.jsonObject(with: data, options: [.mutableContainers])
                as? NSMutableDictionary
        )
    }

    private func presetArray(_ root: NSMutableDictionary) throws -> NSMutableArray {
        try XCTUnwrap(root["presets"] as? NSMutableArray)
    }

    private func profile(
        _ root: NSMutableDictionary,
        preset index: Int,
        named name: String
    ) throws -> NSMutableDictionary {
        let presets = try presetArray(root)
        let preset = try XCTUnwrap(presets[index] as? NSMutableDictionary)
        return try XCTUnwrap(preset[name] as? NSMutableDictionary)
    }

    private func descriptors(
        _ root: NSMutableDictionary,
        preset: Int,
        profile name: String
    ) throws -> NSMutableArray {
        let profile = try profile(root, preset: preset, named: name)
        return try XCTUnwrap(profile["descriptors"] as? NSMutableArray)
    }

    private func radiusEvidence(
        _ root: NSMutableDictionary,
        preset: Int,
        profile: String,
        semantic: Int
    ) throws -> NSMutableDictionary {
        let descriptors = try descriptors(root, preset: preset, profile: profile)
        let descriptor = try XCTUnwrap(descriptors[semantic] as? NSMutableDictionary)
        return try XCTUnwrap(descriptor["radiusEvidence"] as? NSMutableDictionary)
    }

    private func policyRules(_ root: NSMutableDictionary) throws -> NSMutableArray {
        let policy = try XCTUnwrap(root["candidatePairPolicy"] as? NSMutableDictionary)
        return try XCTUnwrap(policy["rules"] as? NSMutableArray)
    }

    private func claims(_ root: NSMutableDictionary) throws -> NSMutableDictionary {
        let scope = try XCTUnwrap(root["scope"] as? NSMutableDictionary)
        return try XCTUnwrap(scope["claims"] as? NSMutableDictionary)
    }

    private func posedCapsule(
        _ root: NSMutableDictionary,
        preset index: Int,
        semantic: Int
    ) throws -> NSMutableDictionary {
        let presets = try presetArray(root)
        let preset = try XCTUnwrap(presets[index] as? NSMutableDictionary)
        let posed = try XCTUnwrap(preset["posedBindQ1"] as? NSMutableDictionary)
        let capsules = try XCTUnwrap(posed["capsules"] as? NSMutableArray)
        return try XCTUnwrap(capsules[semantic] as? NSMutableDictionary)
    }

    private func jointTransform(
        _ root: NSMutableDictionary,
        preset index: Int,
        joint: Int
    ) throws -> NSMutableDictionary {
        let presets = try presetArray(root)
        let preset = try XCTUnwrap(presets[index] as? NSMutableDictionary)
        let posed = try XCTUnwrap(preset["posedBindQ1"] as? NSMutableDictionary)
        let transforms = try XCTUnwrap(posed["jointTransforms"] as? NSMutableArray)
        return try XCTUnwrap(transforms[joint] as? NSMutableDictionary)
    }

    private func setFloatEvidence(
        _ object: NSMutableDictionary,
        key: String,
        value: Float
    ) {
        object[key] = floatEvidence(value)
    }

    private func setDoubleEvidence(
        _ object: NSMutableDictionary,
        key: String,
        value: Double
    ) {
        object[key] = doubleEvidence(value)
    }

    private func setVectorEvidence(
        _ object: NSMutableDictionary,
        key: String,
        values: [Float]
    ) {
        object[key] = vectorEvidence(values)
    }
}

private struct FixtureSemantic {
    let semantic: String
    let startJoint: String
    let endJoint: String
    let representative: String?
    let wrist: String?
}

private let fixturePresets = ["balanced", "athletic", "statuesque"]
private let fixtureJoints = [
    "pelvis", "spine", "chest", "neck", "head",
    "clavicleL", "shoulderL", "elbowL", "wristL",
    "clavicleR", "shoulderR", "elbowR", "wristR",
    "hipL", "kneeL", "ankleL", "toeL",
    "hipR", "kneeR", "ankleR", "toeR"
]
private let fixtureSemantics = [
    FixtureSemantic(semantic: "torsoPelvisToSpine", startJoint: "pelvis", endJoint: "spine", representative: "pelvis", wrist: nil),
    FixtureSemantic(semantic: "torsoSpineToChest", startJoint: "spine", endJoint: "chest", representative: "spine", wrist: nil),
    FixtureSemantic(semantic: "torsoChestToNeck", startJoint: "chest", endJoint: "neck", representative: "chest", wrist: nil),
    FixtureSemantic(semantic: "upperArmL", startJoint: "shoulderL", endJoint: "elbowL", representative: "shoulderL", wrist: nil),
    FixtureSemantic(semantic: "lowerArmL", startJoint: "elbowL", endJoint: "wristL", representative: "elbowL", wrist: nil),
    FixtureSemantic(semantic: "handL", startJoint: "wristL", endJoint: "wristL", representative: nil, wrist: "wristL"),
    FixtureSemantic(semantic: "upperArmR", startJoint: "shoulderR", endJoint: "elbowR", representative: "shoulderR", wrist: nil),
    FixtureSemantic(semantic: "lowerArmR", startJoint: "elbowR", endJoint: "wristR", representative: "elbowR", wrist: nil),
    FixtureSemantic(semantic: "handR", startJoint: "wristR", endJoint: "wristR", representative: nil, wrist: "wristR"),
    FixtureSemantic(semantic: "thighL", startJoint: "hipL", endJoint: "kneeL", representative: "hipL", wrist: nil),
    FixtureSemantic(semantic: "calfL", startJoint: "kneeL", endJoint: "ankleL", representative: "kneeL", wrist: nil),
    FixtureSemantic(semantic: "thighR", startJoint: "hipR", endJoint: "kneeR", representative: "hipR", wrist: nil),
    FixtureSemantic(semantic: "calfR", startJoint: "kneeR", endJoint: "ankleR", representative: "kneeR", wrist: nil)
]

private func makeEvidenceData(overlappingTestPair: Bool = false) -> Data {
    let radii = fixturePresets.indices.map { Float(0.1) + Float($0) * Float(0.01) }
    let presets: [[String: Any]] = fixturePresets.enumerated().map { index, preset in
        let radius = radii[index]
        let transforms: [[String: Any]] = fixtureJoints.enumerated().map { jointIndex, joint in
            [
                "joint": joint,
                "jointIndex": jointIndex,
                "worldPosition": vectorEvidence(
                    fixtureJointPosition(joint, overlappingTestPair: overlappingTestPair)
                ),
                "worldOrientation": vectorEvidence([0, 0, 0, 1])
            ]
        }
        let posedCapsules: [[String: Any]] = fixtureSemantics.map { specification in
            let start = fixtureJointPosition(
                specification.startJoint,
                overlappingTestPair: overlappingTestPair
            )
            var end = fixtureJointPosition(
                specification.endJoint,
                overlappingTestPair: overlappingTestPair
            )
            if specification.wrist != nil {
                end[1] += 1
            }
            return [
                "semantic": specification.semantic,
                "worldStart": vectorEvidence(start),
                "worldEnd": vectorEvidence(end),
                "radius": floatEvidence(radius)
            ]
        }
        return [
            "preset": preset,
            "recipeID": "fixture-\(preset)",
            "bindVertexCount": 300,
            "rigidHandVertexCounts": [
                ["wrist": "wristL", "vertexCount": 16],
                ["wrist": "wristR", "vertexCount": 16]
            ],
            "q1": profileEvidence(coverage: 1, radius: radius),
            "p99": profileEvidence(coverage: 0.99, radius: radius),
            "posedBindQ1": [
                "orientationUnitLengthTolerance": floatEvidence(0.000_1),
                "jointTransforms": transforms,
                "capsules": posedCapsules
            ]
        ]
    }
    let delta = (radii.max() ?? 0) - (radii.min() ?? 0)
    let morphValues: [[String: Any]] = fixturePresets.enumerated().map { index, preset in
        ["preset": preset, "radius": floatEvidence(radii[index])]
    }
    let document: [String: Any] = [
        "schemaVersion": 1,
        "scope": [
            "bindProfileValidated": true,
            "posedBindRealizationValidated": true,
            "candidatePairEnumerationValidated": true,
            "claims": [
                "atomicCollisionQueryValidated": false,
                "collisionFreeSeparationValidated": false,
                "responseOrProjectionValidated": false,
                "meshOrGlobalCoverageValidated": false
            ]
        ],
        "presets": presets,
        "morphEvidence": [
            "threshold": floatEvidence(0.000_1),
            "torso": [
                "semantic": fixtureSemantics[0].semantic,
                "values": morphValues,
                "delta": floatEvidence(delta)
            ],
            "limb": [
                "semantic": fixtureSemantics[3].semantic,
                "values": morphValues,
                "delta": floatEvidence(delta)
            ]
        ],
        "candidatePairPolicy": candidatePolicyEvidence()
    ]
    return (try? JSONSerialization.data(withJSONObject: document, options: [.sortedKeys])) ?? Data()
}

private func makeGeometryCandidateData(overlappingTestPair: Bool = false) -> Data {
    let radii = fixturePresets.indices.map { Float(0.1) + Float($0) * Float(0.01) }
    let presets: [[String: Any]] = fixturePresets.enumerated().map { presetIndex, preset in
        let radius = radii[presetIndex]
        let rigidHands: [[String: Any]] = [
            [
                "wrist": "wristL",
                "sampleVertexIndices": geometryMembership(semanticIndex: 5)
            ],
            [
                "wrist": "wristR",
                "sampleVertexIndices": geometryMembership(semanticIndex: 8)
            ]
        ]
        let experiments: [[String: Any]] = [2, 3, 4].map { sectionCount in
            var sections: [[String: Any]] = []
            for (semanticIndex, specification) in fixtureSemantics.enumerated() {
                let fullMembership = geometryMembership(semanticIndex: semanticIndex)
                for sectionIndex in 0..<sectionCount {
                    let lower = sectionIndex * fullMembership.count / sectionCount
                    let upper = (sectionIndex + 1) * fullMembership.count / sectionCount
                    let membership = Array(fullMembership[lower..<upper])
                    let startBoundary = geometryBoundary(
                        specification,
                        boundaryIndex: sectionIndex,
                        sectionCount: sectionCount,
                        overlappingTestPair: overlappingTestPair
                    )
                    let endBoundary = geometryBoundary(
                        specification,
                        boundaryIndex: sectionIndex + 1,
                        sectionCount: sectionCount,
                        overlappingTestPair: overlappingTestPair
                    )
                    sections.append([
                        "baseProvenance": geometryProvenance(specification),
                        "bindEnd": endBoundary.bind,
                        "bindStart": startBoundary.bind,
                        "end": endBoundary.endpoint,
                        "normalizedEnd": doubleEvidence(
                            Double(sectionIndex + 1) / Double(sectionCount)
                        ),
                        "normalizedStart": doubleEvidence(
                            Double(sectionIndex) / Double(sectionCount)
                        ),
                        "p99": geometrySectionRadiusEvidence(
                            coverage: 0.99,
                            sampleCount: membership.count,
                            sourceRadius: radius
                        ),
                        "partitionVersion": 1,
                        "q1": geometrySectionRadiusEvidence(
                            coverage: 1,
                            sampleCount: membership.count,
                            sourceRadius: radius
                        ),
                        "sampleVertexIndices": membership,
                        "sectionCount": sectionCount,
                        "sectionIndex": sectionIndex,
                        "semantic": specification.semantic,
                        "start": startBoundary.endpoint
                    ])
                }
            }
            return [
                "bindSections": sections,
                "p99SourceSingleCapsules": fixtureSemantics.map {
                    geometrySourceSingle($0, coverage: 0.99, radius: radius)
                },
                "q1SourceSingleCapsules": fixtureSemantics.map {
                    geometrySourceSingle($0, coverage: 1, radius: radius)
                },
                "sectionCount": sectionCount
            ]
        }
        return [
            "bindVertexCount": 300,
            "experiments": experiments,
            "preset": preset,
            "recipeID": "fixture-\(preset)",
            "rigidHands": rigidHands
        ]
    }
    let document: [String: Any] = [
        "orderedPresets": fixturePresets,
        "orderedSemantics": fixtureSemantics.map(\.semantic),
        "presets": presets,
        "requestedExperiments": [
            "assignmentRule": "project-full-axis-clamp-0-1-floor-tN-v1",
            "minimumSampleCountPerSection": 3,
            "outputOrder": "HumanoidCollisionCapsuleSemantic.allCases-then-sectionIndex",
            "p99CoverageQuantile": doubleEvidence(0.99),
            "q1CoverageQuantile": doubleEvidence(1),
            "radiusMargin": floatEvidence(0.005),
            "sectionCounts": [2, 3, 4]
        ],
        "schemaVersion": 1,
        "scope": [
            "bindPiecewiseProfilesValidated": true,
            "claims": [
                "atomicCollisionQueryValidated": false,
                "candidatePairPolicyModified": false,
                "collisionFreeSeparationValidated": false,
                "continuousCollisionDetectionValidated": false,
                "globalCoverageValidated": false,
                "meshCoverageValidated": false,
                "posedBindRealizationValidated": false,
                "posedMotionValidated": false,
                "projectionValidated": false,
                "responseOrProjectionValidated": false,
                "responseValidated": false,
                "winnerSelected": false
            ],
            "deterministicMembershipValidated": true,
            "uniformAxialBoundsValidated": true
        ]
    ]
    return (try? JSONSerialization.data(withJSONObject: document, options: [.sortedKeys])) ?? Data()
}

private func geometrySourceSingle(
    _ specification: FixtureSemantic,
    coverage: Double,
    radius: Float
) -> [String: Any] {
    let endOffset: [Float] = specification.wrist == nil ? [0, 0, 0] : [0, 1, 0]
    return [
        "end": endpointEvidence(joint: specification.endJoint, offset: endOffset),
        "radius": floatEvidence(radius),
        "radiusEvidence": [
            "baseProvenance": geometryProvenance(specification),
            "coverageQuantile": doubleEvidence(coverage),
            "maximumSampleDistanceUpperBound": floatEvidence(0.05),
            "quantileDistanceUpperBound": floatEvidence(0.05),
            "quantileRank": Int(ceil(coverage * 16)),
            "radiusMargin": floatEvidence(0.005),
            "sampleCount": 16
        ],
        "semantic": specification.semantic,
        "start": endpointEvidence(joint: specification.startJoint, offset: [0, 0, 0])
    ]
}

private func geometrySectionRadiusEvidence(
    coverage: Double,
    sampleCount: Int,
    sourceRadius: Float
) -> [String: Any] {
    let selected: Float = 0.02
    let margin: Float = 0.005
    let radius = minimalFixtureEnvelopeRadius(selected: selected, margin: margin)
    return [
        "coverageQuantile": doubleEvidence(coverage),
        "maximumSampleDistanceUpperBound": floatEvidence(selected),
        "quantileDistanceUpperBound": floatEvidence(selected),
        "quantileRank": Int(ceil(coverage * Double(sampleCount))),
        "radius": floatEvidence(radius),
        "radiusDeltaFromSourceSingle": doubleEvidence(
            Double(radius) - Double(sourceRadius)
        ),
        "radiusMargin": floatEvidence(margin),
        "sampleCount": sampleCount
    ]
}

private func geometryProvenance(_ specification: FixtureSemantic) -> [String: Any] {
    if let wrist = specification.wrist {
        return ["kind": "rigidHandVertexIndices", "wrist": wrist]
    }
    return [
        "joint": specification.representative ?? "",
        "kind": "representativeJoint",
        "segmentEnd": specification.endJoint,
        "segmentStart": specification.startJoint
    ]
}

private func geometryBoundary(
    _ specification: FixtureSemantic,
    boundaryIndex: Int,
    sectionCount: Int,
    overlappingTestPair: Bool
) -> (endpoint: [String: Any], bind: [String: Any]) {
    let worldStart = fixtureJointPosition(
        specification.startJoint,
        overlappingTestPair: overlappingTestPair
    )
    var worldEnd = fixtureJointPosition(
        specification.endJoint,
        overlappingTestPair: overlappingTestPair
    )
    if specification.wrist != nil { worldEnd[1] += 1 }
    if boundaryIndex == 0 {
        return (
            endpointEvidence(joint: specification.startJoint, offset: [0, 0, 0]),
            doubleVectorEvidence(worldStart)
        )
    }
    if boundaryIndex == sectionCount {
        let endOffset: [Float] = specification.wrist == nil ? [0, 0, 0] : [0, 1, 0]
        return (
            endpointEvidence(joint: specification.endJoint, offset: endOffset),
            doubleVectorEvidence(worldEnd)
        )
    }
    let axis = zip(worldEnd, worldStart).map { pair in pair.0 - pair.1 }
    let normalized = Float(Double(boundaryIndex) / Double(sectionCount))
    let offset = axis.map { $0 * normalized }
    let represented = zip(worldStart, offset).map { pair in pair.0 + pair.1 }
    return (
        endpointEvidence(joint: specification.startJoint, offset: offset),
        doubleVectorEvidence(represented)
    )
}

private func geometryMembership(semanticIndex: Int) -> [Int] {
    Array((semanticIndex * 16)..<(semanticIndex * 16 + 16))
}

private func minimalFixtureEnvelopeRadius(selected: Float, margin: Float) -> Float {
    let lowerBound = Double(selected) + Double(margin)
    var value = Float(lowerBound)
    if Double(value) < lowerBound { value = value.nextUp }
    return value
}

private func doubleVectorEvidence(_ values: [Float]) -> [String: Any] {
    let doubles = values.map(Double.init)
    return [
        "bitPatterns": doubles.map { NSNumber(value: $0.bitPattern) },
        "values": doubles.map { NSNumber(value: $0) }
    ]
}

private func candidateWithFirstBindStartSignedZero(
    _ data: Data,
    negativeValue: Bool,
    negativeBits: Bool
) throws -> Data {
    var text = try XCTUnwrap(String(data: data, encoding: .utf8))
    let marker = "\"bindStart\":{\"bitPatterns\":[0,"
    guard let markerRange = text.range(of: marker),
          let valuesRange = text.range(
              of: "\"values\":[0,",
              range: markerRange.upperBound..<text.endIndex
          ) else {
        throw NSError(domain: "GeometryFixture", code: 1)
    }
    if negativeValue {
        text.replaceSubrange(valuesRange, with: "\"values\":[-0,")
    }
    if negativeBits, let currentMarker = text.range(of: marker) {
        text.replaceSubrange(
            currentMarker,
            with: "\"bindStart\":{\"bitPatterns\":[9223372036854775808,"
        )
    }
    return Data(text.utf8)
}

private func profileEvidence(coverage: Double, radius: Float) -> [String: Any] {
    [
        "configuration": [
            "radiusMargin": floatEvidence(0.005),
            "coverageQuantile": doubleEvidence(coverage),
            "minimumSampleCount": 3
        ],
        "descriptors": fixtureSemantics.map { specification in
            let startOffset: [Float] = [0, 0, 0]
            let endOffset: [Float] = specification.wrist == nil ? [0, 0, 0] : [0, 1, 0]
            let provenance: [String: Any]
            if let wrist = specification.wrist {
                provenance = ["kind": "rigidHandVertexIndices", "wrist": wrist]
            } else {
                provenance = [
                    "kind": "representativeJoint",
                    "joint": specification.representative ?? "",
                    "segmentStart": specification.startJoint,
                    "segmentEnd": specification.endJoint
                ]
            }
            return [
                "semantic": specification.semantic,
                "start": endpointEvidence(joint: specification.startJoint, offset: startOffset),
                "end": endpointEvidence(joint: specification.endJoint, offset: endOffset),
                "radius": floatEvidence(radius),
                "radiusEvidence": [
                    "provenance": provenance,
                    "sampleCount": 16,
                    "coverageQuantile": doubleEvidence(coverage),
                    "quantileRank": 16,
                    "quantileDistanceUpperBound": floatEvidence(0.05),
                    "maximumSampleDistanceUpperBound": floatEvidence(0.05),
                    "radiusMargin": floatEvidence(0.005)
                ]
            ]
        }
    ]
}

private func endpointEvidence(joint: String, offset: [Float]) -> [String: Any] {
    [
        "anchorJoint": joint,
        "anchorJointIndex": fixtureJoints.firstIndex(of: joint) ?? -1,
        "jointLocalOffset": vectorEvidence(offset)
    ]
}

private func candidatePolicyEvidence() -> [String: Any] {
    var rules: [[String: Any]] = []
    for firstIndex in fixtureSemantics.indices {
        for secondIndex in fixtureSemantics.indices where secondIndex > firstIndex {
            let first = fixtureSemantics[firstIndex].semantic
            let second = fixtureSemantics[secondIndex].semantic
            if let reason = fixtureSkipReason(first, second) {
                rules.append([
                    "firstSemantic": first,
                    "secondSemantic": second,
                    "decision": "skip",
                    "skipReason": reason
                ])
            } else {
                rules.append([
                    "firstSemantic": first,
                    "secondSemantic": second,
                    "decision": "test"
                ])
            }
        }
    }
    return [
        "schemaVersion": 1,
        "orderedSemantics": fixtureSemantics.map(\.semantic),
        "rules": rules,
        "totalPairCount": 78,
        "testPairCount": 63,
        "skipPairCount": 15
    ]
}

private func fixtureSkipReason(_ first: String, _ second: String) -> String? {
    switch (first, second) {
    case ("torsoPelvisToSpine", "torsoSpineToChest"),
         ("torsoPelvisToSpine", "torsoChestToNeck"),
         ("torsoSpineToChest", "torsoChestToNeck"):
        return "compoundTorsoChain"
    case ("upperArmL", "lowerArmL"), ("lowerArmL", "handL"),
         ("upperArmR", "lowerArmR"), ("lowerArmR", "handR"),
         ("thighL", "calfL"), ("thighR", "calfR"):
        return "consecutiveLimbJointVolume"
    case ("torsoSpineToChest", "upperArmL"),
         ("torsoSpineToChest", "upperArmR"),
         ("torsoChestToNeck", "upperArmL"),
         ("torsoChestToNeck", "upperArmR"):
        return "shoulderGirdleBridge"
    case ("torsoPelvisToSpine", "thighL"),
         ("torsoPelvisToSpine", "thighR"):
        return "hipGirdleBridge"
    default:
        return nil
    }
}

private func fixtureJointPosition(
    _ joint: String,
    overlappingTestPair: Bool
) -> [Float] {
    switch joint {
    case "pelvis": return [0, 0, 0]
    case "spine": return [0, 1, 0]
    case "chest": return [0, 2, 0]
    case "neck": return [0, 3, 0]
    case "head": return [0, 4, 0]
    case "clavicleL": return [10, -1, 0]
    case "shoulderL": return overlappingTestPair ? [0, 0, 0] : [10, 0, 0]
    case "elbowL": return overlappingTestPair ? [0, 1, 0] : [10, 1, 0]
    case "wristL": return [10, 2, 0]
    case "clavicleR": return [20, -1, 0]
    case "shoulderR": return [20, 0, 0]
    case "elbowR": return [20, 1, 0]
    case "wristR": return [20, 2, 0]
    case "hipL": return [30, 0, 0]
    case "kneeL": return [30, 1, 0]
    case "ankleL": return [30, 2, 0]
    case "toeL": return [30, 3, 0]
    case "hipR": return [40, 0, 0]
    case "kneeR": return [40, 1, 0]
    case "ankleR": return [40, 2, 0]
    case "toeR": return [40, 3, 0]
    default: return [100, 100, 100]
    }
}

private func floatEvidence(_ value: Float) -> [String: Any] {
    ["value": NSNumber(value: value), "bitPattern": NSNumber(value: value.bitPattern)]
}

private func doubleEvidence(_ value: Double) -> [String: Any] {
    ["value": NSNumber(value: value), "bitPattern": NSNumber(value: value.bitPattern)]
}

private func vectorEvidence(_ values: [Float]) -> [String: Any] {
    [
        "values": values.map { NSNumber(value: $0) },
        "bitPatterns": values.map { NSNumber(value: $0.bitPattern) }
    ]
}

private extension NSMutableArray {
    func firstObject(where predicate: (Any) -> Bool) -> Any? {
        for value in self where predicate(value) { return value }
        return nil
    }
}
