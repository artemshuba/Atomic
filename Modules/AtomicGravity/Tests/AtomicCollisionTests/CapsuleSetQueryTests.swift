import AtomicBase
import AtomicCollision
import XCTest

final class CapsuleSetQueryTests: XCTestCase {
    func testEmptyAndSingletonSetsEnumerateNoPairs() throws {
        let settings = sweptSettings()
        let singletonCapsule = semanticCapsule(7, x: 2)
        let staticReports = try [
            CollisionQueries.capsuleSet([]),
            CollisionQueries.capsuleSet([singletonCapsule])
        ]
        XCTAssertEqual(staticReports[0].capsules, [])
        XCTAssertEqual(staticReports[1].capsules, [singletonCapsule])
        XCTAssertNotEqual(staticReports[0], staticReports[1])
        for report in staticReports {
            XCTAssertTrue(report.entries.isEmpty)
            XCTAssertEqual(report.totalPairCount, 0)
            XCTAssertEqual(report.testedPairCount, 0)
            XCTAssertEqual(report.skippedPairCount, 0)
            XCTAssertEqual(report.classificationCounts.total, 0)
        }

        let singletonMotion = stationarySemanticMotion(7, x: 2)
        let sweptReports = try [
            CollisionQueries.sweptCapsuleSet([], settings: settings),
            CollisionQueries.sweptCapsuleSet([singletonMotion], settings: settings)
        ]
        XCTAssertEqual(sweptReports[0].motions, [])
        XCTAssertEqual(sweptReports[1].motions, [singletonMotion])
        XCTAssertNotEqual(sweptReports[0], sweptReports[1])
        for report in sweptReports {
            XCTAssertTrue(report.entries.isEmpty)
            XCTAssertEqual(report.totalPairCount, 0)
            XCTAssertEqual(report.testedPairCount, 0)
            XCTAssertEqual(report.skippedPairCount, 0)
            XCTAssertEqual(report.outcomeCounts.total, 0)
        }
    }

    func testThirteenCapsulesEnumerateAllSeventyEightPairsWithFifteenExplicitSkips() throws {
        let rawIDs = Array(UInt32(0)...UInt32(11)) + [UInt32.max]
        let canonicalPairs = unorderedPairs(rawIDs.map(id))
        XCTAssertEqual(canonicalPairs.count, 78)

        let skippedPairs = Array(canonicalPairs.prefix(15))
        let filter = CollisionSemanticFilter(
            overrides: Dictionary(uniqueKeysWithValues: skippedPairs.map { ($0, .skip) })
        )
        let capsules = rawIDs.enumerated().map { index, rawValue in
            semanticCapsule(rawValue, x: Float(index * 3))
        }.reversed()
        let report = try CollisionQueries.capsuleSet(Array(capsules), filter: filter)

        XCTAssertEqual(report.capsules.map(\.semanticID), rawIDs.map(id))
        XCTAssertEqual(report.entries.map(\.pair), canonicalPairs)
        XCTAssertEqual(Set(report.entries.map(\.pair)).count, 78)
        XCTAssertEqual(report.pairCounts.total, 78)
        XCTAssertEqual(report.pairCounts.tested, 63)
        XCTAssertEqual(report.pairCounts.skipped, 15)
        XCTAssertEqual(report.classificationCounts.total, 63)
        for entry in report.entries {
            let expected = filter.decision(for: entry.pair.low, and: entry.pair.high)
            XCTAssertEqual(entry.decision, expected)
            XCTAssertEqual(entry.wasTested, expected == .test)
        }
    }

    func testCanonicalPairOrderAndFilterDefaultsIncludeZeroAndMaximumID() throws {
        let zero = id(0)
        let middle = id(7)
        let maximum = id(.max)
        let testedBoundary = CollisionSemanticPair(zero, maximum)
        let filter = CollisionSemanticFilter(
            defaultDecision: .skip,
            overrides: [testedBoundary: .test]
        )
        let report = try CollisionQueries.capsuleSet(
            [
                semanticCapsule(.max, x: 6),
                semanticCapsule(7, x: 3),
                semanticCapsule(0, x: 0)
            ],
            filter: filter
        )

        XCTAssertEqual(report.entries.map(\.pair), [
            CollisionSemanticPair(zero, middle),
            CollisionSemanticPair(zero, maximum),
            CollisionSemanticPair(middle, maximum)
        ])
        XCTAssertEqual(report.entries.map(\.decision), [.skip, .test, .skip])
        XCTAssertNil(report.entries[0].testEvidence)
        XCTAssertNotNil(report.entries[1].testEvidence)
        XCTAssertNil(report.entries[2].testEvidence)
        XCTAssertEqual(report.pairCounts.tested, 1)
        XCTAssertEqual(report.pairCounts.skipped, 2)
    }

    func testPermutationAndReplayAreValueIdenticalForStaticAndSweptReports() throws {
        let staticValues = [
            semanticCapsule(9, x: 4, radius: 0.25),
            semanticCapsule(0, x: -2, radius: 0.5),
            semanticCapsule(.max, x: 7, radius: 0),
            semanticCapsule(1, x: 0, radius: 0.5)
        ]
        let filter = CollisionSemanticFilter(overrides: [
            CollisionSemanticPair(id(1), id(9)): .skip
        ])
        let firstStatic = try CollisionQueries.capsuleSet(
            staticValues,
            filter: filter,
            contactTolerance: 0.125
        )
        let permutedStatic = try CollisionQueries.capsuleSet(
            [staticValues[2], staticValues[0], staticValues[3], staticValues[1]],
            filter: filter,
            contactTolerance: 0.125
        )
        XCTAssertEqual(firstStatic.capsules, staticValues.sorted {
            $0.semanticID.rawValue < $1.semanticID.rawValue
        })
        XCTAssertEqual(firstStatic, permutedStatic)
        XCTAssertEqual(firstStatic, try CollisionQueries.capsuleSet(
            staticValues,
            filter: filter,
            contactTolerance: 0.125
        ))

        let motions = staticValues.map {
            SemanticCapsuleLinearMotion(
                semanticID: $0.semanticID,
                motion: CapsuleLinearMotion(initial: $0.capsule, final: $0.capsule)!
            )
        }
        let settings = sweptSettings()
        let firstSwept = try CollisionQueries.sweptCapsuleSet(
            motions,
            filter: filter,
            settings: settings
        )
        let permutedSwept = try CollisionQueries.sweptCapsuleSet(
            [motions[3], motions[1], motions[0], motions[2]],
            filter: filter,
            settings: settings
        )
        XCTAssertEqual(firstSwept.motions, motions.sorted {
            $0.semanticID.rawValue < $1.semanticID.rawValue
        })
        XCTAssertEqual(firstSwept, permutedSwept)
        XCTAssertEqual(firstSwept, try CollisionQueries.sweptCapsuleSet(
            motions,
            filter: filter,
            settings: settings
        ))
    }

    func testDuplicateStaticAndMotionIDsFailWithTypedDeterministicError() throws {
        let duplicate = id(7)
        XCTAssertThrowsError(try CollisionQueries.capsuleSet([
            semanticCapsule(7, x: 0),
            semanticCapsule(9, x: 2),
            semanticCapsule(7, x: 4)
        ])) { error in
            XCTAssertEqual(error as? CapsuleSetQueryError, .duplicateSemanticID(duplicate))
        }

        XCTAssertThrowsError(try CollisionQueries.sweptCapsuleSet(
            [
                stationarySemanticMotion(7, x: 0),
                stationarySemanticMotion(9, x: 2),
                stationarySemanticMotion(7, x: 4)
            ],
            settings: sweptSettings()
        )) { error in
            XCTAssertEqual(error as? CapsuleSetQueryError, .duplicateSemanticID(duplicate))
        }
    }

    func testInvalidStaticContactToleranceFailsWithTypedErrorEvenForEmptySet() {
        for tolerance: Float in [-1, .infinity, -.infinity, .nan] {
            XCTAssertThrowsError(try CollisionQueries.capsuleSet([], contactTolerance: tolerance)) {
                error in
                XCTAssertEqual(
                    error as? CapsuleSetQueryError,
                    .invalidStaticContactTolerance
                )
            }
        }
    }

    func testStaticClassificationUsesCertifiedBoundsWithRequiredPrecedence() throws {
        let overlap = try onlyStaticEvidence(
            semanticCapsule(0, x: 0, radius: 1),
            semanticCapsule(1, x: 1, radius: 1),
            contactTolerance: 100
        )
        XCTAssertLessThan(overlap.separationBounds.upperBound, 0)
        XCTAssertEqual(overlap.classification, .overlap)

        let contact = try onlyStaticEvidence(
            semanticCapsule(0, x: 0, radius: 1),
            semanticCapsule(1, x: 2.25, radius: 1),
            contactTolerance: 0.5
        )
        XCTAssertGreaterThanOrEqual(contact.separationBounds.upperBound, 0)
        XCTAssertLessThanOrEqual(contact.separationBounds.upperBound, 0.5)
        XCTAssertEqual(contact.classification, .contact)

        let safe = try onlyStaticEvidence(
            semanticCapsule(0, x: 0, radius: 1),
            semanticCapsule(1, x: 3, radius: 1),
            contactTolerance: 0.5
        )
        XCTAssertGreaterThan(safe.separationBounds.lowerBound, 0.5)
        XCTAssertEqual(safe.classification, .safe)

        let tangent = try onlyStaticEvidence(
            semanticCapsule(0, x: 0, radius: 1),
            semanticCapsule(1, x: 2, radius: 1),
            contactTolerance: 0
        )
        XCTAssertLessThanOrEqual(tangent.separationBounds.lowerBound, 0)
        XCTAssertGreaterThan(tangent.separationBounds.upperBound, 0)
        XCTAssertEqual(tangent.diagnosticQuery.signedSeparation, 0)
        XCTAssertEqual(tangent.classification, .uncertainty)
    }

    func testFloatExtremeDiagnosticCannotSubstituteForFiniteCertifiedSafeBounds() throws {
        let maximum = Float.greatestFiniteMagnitude
        let evidence = try onlyStaticEvidence(
            semanticCapsule(0, x: -maximum),
            semanticCapsule(.max, x: maximum),
            contactTolerance: 0
        )

        XCTAssertTrue(evidence.separationBounds.lowerBound.isFinite)
        XCTAssertTrue(evidence.separationBounds.upperBound.isFinite)
        XCTAssertGreaterThan(evidence.separationBounds.lowerBound, Double(maximum))
        XCTAssertEqual(evidence.classification, .safe)
        XCTAssertEqual(evidence.diagnosticQuery.signedSeparation, .infinity)

        // Mutation counter: a diagnostic-only classifier has no finite scalar to classify here,
        // while the certified bounds still prove safety. Replacing the bounds path would fail this.
        XCTAssertNil(diagnosticOnlyClassification(
            evidence.diagnosticQuery,
            contactTolerance: 0
        ))
    }

    func testSweptSetPreservesFastHitNoHitGrazingAndBudgetResultsVerbatim() throws {
        let crossing = movingSemanticPoint(
            0,
            fromX: -2,
            toX: 2,
            radius: 0.5
        )
        let fixed = stationarySemanticMotion(1, x: 0, radius: 0.5)
        let crossingSettings = sweptSettings(timeTolerance: 1.0 / 4096)
        let initialBounds = CollisionQueries.capsuleCapsuleSeparationBounds(
            crossing.motion.initial,
            fixed.motion.initial
        )
        let finalBounds = CollisionQueries.capsuleCapsuleSeparationBounds(
            crossing.motion.final,
            fixed.motion.final
        )
        XCTAssertGreaterThan(initialBounds.lowerBound, 0)
        XCTAssertGreaterThan(finalBounds.lowerBound, 0)
        let hitReport = try CollisionQueries.sweptCapsuleSet(
            [fixed, crossing],
            settings: crossingSettings
        )
        let directHit = CollisionQueries.sweptCapsuleCapsule(
            crossing.motion,
            fixed.motion,
            settings: crossingSettings
        )
        XCTAssertEqual(try XCTUnwrap(hitReport.entries.first?.result), directHit)
        guard case .hit = directHit else { return XCTFail("Expected fast swept hit") }
        XCTAssertEqual(hitReport.outcomeCounts.hit, 1)

        let separatedFirst = stationarySemanticMotion(0, x: -2, radius: 0.5)
        let separatedSecond = stationarySemanticMotion(1, x: 2, radius: 0.5)
        let noHitReport = try CollisionQueries.sweptCapsuleSet(
            [separatedSecond, separatedFirst],
            settings: sweptSettings()
        )
        let directNoHit = CollisionQueries.sweptCapsuleCapsule(
            separatedFirst.motion,
            separatedSecond.motion,
            settings: sweptSettings()
        )
        XCTAssertEqual(try XCTUnwrap(noHitReport.entries.first?.result), directNoHit)
        guard case .noHit = directNoHit else { return XCTFail("Expected certified noHit") }
        XCTAssertEqual(noHitReport.outcomeCounts.noHit, 1)

        let grazing = movingSemanticPoint(
            0,
            from: Vector3(-1, 1, 0),
            to: Vector3(2, 1, 0),
            radius: 0.5
        )
        let grazingSettings = sweptSettings(timeTolerance: 1.0 / 128)
        let grazingReport = try CollisionQueries.sweptCapsuleSet(
            [grazing, fixed],
            settings: grazingSettings
        )
        let grazingResult = try XCTUnwrap(grazingReport.entries.first?.result)
        XCTAssertEqual(grazingResult, CollisionQueries.sweptCapsuleCapsule(
            grazing.motion,
            fixed.motion,
            settings: grazingSettings
        ))
        guard case let .inconclusive(value) = grazingResult else {
            return XCTFail("Exact non-dyadic grazing must remain inconclusive")
        }
        XCTAssertEqual(value.reason, .ambiguousGrazing)
        XCTAssertEqual(grazingReport.outcomeCounts.inconclusive, 1)

        let budgetSettings = sweptSettings(maxIntervalEvaluations: 1)
        let budgetReport = try CollisionQueries.sweptCapsuleSet(
            [crossing, fixed],
            settings: budgetSettings
        )
        XCTAssertEqual(budgetReport.settings, budgetSettings)
        let budgetResult = try XCTUnwrap(budgetReport.entries.first?.result)
        XCTAssertEqual(budgetResult, CollisionQueries.sweptCapsuleCapsule(
            crossing.motion,
            fixed.motion,
            settings: budgetSettings
        ))
        guard case let .inconclusive(value) = budgetResult else {
            return XCTFail("Exhausted per-pair budget must remain inconclusive")
        }
        XCTAssertEqual(value.reason, .intervalEvaluationLimit)
        XCTAssertEqual(value.evaluations, 1)
    }

    func testSweptFilterSkipRemainsExplicitAndHasNoEvaluationResult() throws {
        let crossing = movingSemanticPoint(0, fromX: -2, toX: 2, radius: 0.5)
        let fixed = stationarySemanticMotion(.max, x: 0, radius: 0.5)
        let settings = sweptSettings(maxIntervalEvaluations: 1)
        let filter = CollisionSemanticFilter(defaultDecision: .skip)
        let report = try CollisionQueries.sweptCapsuleSet(
            [fixed, crossing],
            filter: filter,
            settings: settings
        )

        XCTAssertEqual(report.entries.count, 1)
        XCTAssertEqual(report.entries[0].pair, CollisionSemanticPair(id(0), id(.max)))
        XCTAssertEqual(report.entries[0].decision, .skip)
        XCTAssertNil(report.entries[0].result)
        XCTAssertFalse(report.entries[0].wasTested)
        XCTAssertEqual(report.pairCounts.total, 1)
        XCTAssertEqual(report.pairCounts.tested, 0)
        XCTAssertEqual(report.pairCounts.skipped, 1)
        XCTAssertEqual(report.outcomeCounts.total, 0)
    }

    func testStaticAndSweptSetQueriesRunFromDetachedTasks() async throws {
        let staticValues = [
            semanticCapsule(0, x: -2, radius: 0.5),
            semanticCapsule(.max, x: 2, radius: 0.5)
        ]
        let staticReport = try await Task.detached {
            try CollisionQueries.capsuleSet(staticValues)
        }.value
        XCTAssertEqual(staticReport.totalPairCount, 1)
        XCTAssertEqual(staticReport.classificationCounts.safe, 1)

        let motions = [
            stationarySemanticMotion(0, x: -2, radius: 0.5),
            stationarySemanticMotion(.max, x: 2, radius: 0.5)
        ]
        let settings = sweptSettings()
        let sweptReport = try await Task.detached {
            try CollisionQueries.sweptCapsuleSet(motions, settings: settings)
        }.value
        XCTAssertEqual(sweptReport.totalPairCount, 1)
        XCTAssertEqual(sweptReport.outcomeCounts.noHit, 1)
    }

    private func onlyStaticEvidence(
        _ first: SemanticCapsule3,
        _ second: SemanticCapsule3,
        contactTolerance: Float,
        file: StaticString = #filePath,
        line: UInt = #line
    ) throws -> StaticCapsulePairTestEvidence {
        let report = try CollisionQueries.capsuleSet(
            [second, first],
            contactTolerance: contactTolerance
        )
        XCTAssertEqual(report.entries.count, 1, file: file, line: line)
        XCTAssertEqual(report.testedPairCount, 1, file: file, line: line)
        return try XCTUnwrap(report.entries.first?.testEvidence, file: file, line: line)
    }

    private func diagnosticOnlyClassification(
        _ query: CapsulePairQueryResult,
        contactTolerance: Float
    ) -> StaticCapsulePairClassification? {
        guard query.signedSeparation.isFinite else { return nil }
        if query.signedSeparation < 0 { return .overlap }
        if query.signedSeparation <= contactTolerance { return .contact }
        return .safe
    }

    private func unorderedPairs(
        _ canonicalIDs: [CollisionSemanticID]
    ) -> [CollisionSemanticPair] {
        var result: [CollisionSemanticPair] = []
        for firstIndex in canonicalIDs.indices {
            for secondIndex in (firstIndex + 1)..<canonicalIDs.endIndex {
                result.append(CollisionSemanticPair(
                    canonicalIDs[firstIndex],
                    canonicalIDs[secondIndex]
                ))
            }
        }
        return result
    }

    private func id(_ rawValue: UInt32) -> CollisionSemanticID {
        CollisionSemanticID(rawValue: rawValue)
    }

    private func semanticCapsule(
        _ rawValue: UInt32,
        x: Float,
        radius: Float = 0
    ) -> SemanticCapsule3 {
        SemanticCapsule3(
            semanticID: id(rawValue),
            capsule: pointCapsule(Vector3(x, 0, 0), radius: radius)
        )
    }

    private func stationarySemanticMotion(
        _ rawValue: UInt32,
        x: Float,
        radius: Float = 0
    ) -> SemanticCapsuleLinearMotion {
        let capsule = pointCapsule(Vector3(x, 0, 0), radius: radius)
        return SemanticCapsuleLinearMotion(
            semanticID: id(rawValue),
            motion: CapsuleLinearMotion(initial: capsule, final: capsule)!
        )
    }

    private func movingSemanticPoint(
        _ rawValue: UInt32,
        fromX: Float,
        toX: Float,
        radius: Float
    ) -> SemanticCapsuleLinearMotion {
        movingSemanticPoint(
            rawValue,
            from: Vector3(fromX, 0, 0),
            to: Vector3(toX, 0, 0),
            radius: radius
        )
    }

    private func movingSemanticPoint(
        _ rawValue: UInt32,
        from: Vector3,
        to: Vector3,
        radius: Float
    ) -> SemanticCapsuleLinearMotion {
        let initial = pointCapsule(from, radius: radius)
        let final = pointCapsule(to, radius: radius)
        return SemanticCapsuleLinearMotion(
            semanticID: id(rawValue),
            motion: CapsuleLinearMotion(initial: initial, final: final)!
        )
    }

    private func pointCapsule(_ point: Vector3, radius: Float) -> Capsule3 {
        Capsule3(start: point, end: point, radius: radius)!
    }

    private func sweptSettings(
        timeTolerance: Double = 1.0 / 1024,
        maxIntervalEvaluations: Int = 4_096
    ) -> SweptCapsuleQuerySettings {
        SweptCapsuleQuerySettings(
            contactTolerance: 0,
            timeTolerance: timeTolerance,
            maxAdvancementIterations: 64,
            maxSubdivisionDepth: 32,
            maxIntervalEvaluations: maxIntervalEvaluations
        )!
    }
}
