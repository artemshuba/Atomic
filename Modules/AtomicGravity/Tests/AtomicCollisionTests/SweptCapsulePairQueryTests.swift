import AtomicBase
@testable import AtomicCollision
import XCTest

final class SweptCapsulePairQueryTests: XCTestCase {
    func testMotionValidationSamplingAndSettingsValidation() throws {
        let initial = capsule((-2, -1, 0), (-2, 1, 0), radius: 0.25)
        let final = capsule((0, -2, 0), (0, 2, 0), radius: 0.25)
        let motion = try XCTUnwrap(CapsuleLinearMotion(initial: initial, final: final))
        XCTAssertEqual(motion.capsule(at: 0), initial)
        XCTAssertEqual(motion.capsule(at: 1), final)
        XCTAssertEqual(motion.certifiedCapsule(at: 0), DirectedCapsule3(exact: initial))
        XCTAssertEqual(motion.certifiedCapsule(at: 1), DirectedCapsule3(exact: final))
        let middle = try XCTUnwrap(motion.capsule(at: 0.5))
        let certifiedMiddle = try XCTUnwrap(motion.certifiedCapsule(at: 0.5))
        XCTAssertEqual(middle.start, Vector3(-1, -1.5, 0))
        XCTAssertEqual(middle.end, Vector3(-1, 1.5, 0))
        assertContains(certifiedMiddle.start.x, -1)
        assertContains(certifiedMiddle.start.y, -1.5)
        assertContains(certifiedMiddle.end.x, -1)
        assertContains(certifiedMiddle.end.y, 1.5)
        XCTAssertNil(motion.capsule(at: -.leastNonzeroMagnitude))
        XCTAssertNil(motion.certifiedCapsule(at: -.leastNonzeroMagnitude))
        XCTAssertNil(motion.capsule(at: 1.000_001))
        XCTAssertNil(motion.certifiedCapsule(at: 1.000_001))
        XCTAssertNil(motion.capsule(at: .nan))
        XCTAssertNil(motion.certifiedCapsule(at: .nan))
        XCTAssertNil(CapsuleLinearMotion(
            initial: initial,
            final: capsule((0, -2, 0), (0, 2, 0), radius: 0.5)
        ))

        let maximum = Float.greatestFiniteMagnitude
        let constantExtreme = pointMotion(
            from: Vector3(maximum, 0, 0),
            to: Vector3(maximum, 0, 0)
        )
        let diagnosticExtreme = try XCTUnwrap(constantExtreme.capsule(at: 0.1))
        XCTAssertEqual(diagnosticExtreme.start.x, maximum)
        XCTAssertTrue(diagnosticExtreme.start.x.isFinite)
        let certifiedExtreme = try XCTUnwrap(constantExtreme.certifiedCapsule(at: 0.1))
        assertContains(certifiedExtreme.start.x, Double(maximum))

        XCTAssertNotNil(settings())
        XCTAssertNil(settings(contactTolerance: -.leastNonzeroMagnitude))
        XCTAssertNil(settings(contactTolerance: .infinity))
        XCTAssertNil(settings(timeTolerance: 0))
        XCTAssertNil(settings(timeTolerance: 1.000_001))
        XCTAssertNil(settings(maxAdvance: 0))
        XCTAssertNil(settings(maxDepth: 0))
        XCTAssertNil(settings(maxEvaluations: 0))
    }

    func testIntrinsicCertificatesIgnoreNonfiniteDiagnosticAtFloatExtremes() {
        let separated = requireNoHit(query(
            stationary(point: (0, 0, 0), radius: 0.5),
            stationary(point: (2, 0, 0), radius: 0.5),
            settings: settings()!
        ))
        XCTAssertGreaterThan(separated.minimumSeparationLowerBound, 0)

        let maximum = Float.greatestFiniteMagnitude
        let extremeFirst = capsule((-maximum, 0, 0), (-maximum, 0, 0))
        let extremeSecond = capsule((maximum, 0, 0), (maximum, 0, 0))
        XCTAssertTrue(
            CollisionQueries.capsuleCapsule(extremeFirst, extremeSecond)
                .signedSeparation.isInfinite
        )
        let extreme = requireNoHit(query(
            motion(initial: extremeFirst, final: extremeFirst),
            motion(initial: extremeSecond, final: extremeSecond),
            settings: settings()!
        ))
        XCTAssertTrue(extreme.minimumSeparationLowerBound.isFinite)
        XCTAssertGreaterThan(extreme.minimumSeparationLowerBound, Double(maximum))
    }

    func testInitialOverlapToleranceAndCertifiedTangencyUncertainty() {
        let overlap = query(
            stationary(point: (0, 0, 0), radius: 1),
            stationary(point: (0, 0, 0), radius: 1),
            settings: fixtureSettings()
        )
        guard case let .initialOverlap(sample) = overlap else {
            return XCTFail("Expected certified initial overlap, got \(overlap)")
        }
        XCTAssertLessThan(sample.separationBounds.upperBound, 0)

        let tangent = query(
            stationary(point: (0, 0, 0), radius: 1),
            stationary(point: (2, 0, 0), radius: 1),
            settings: fixtureSettings()
        )
        guard case let .inconclusive(value) = tangent else {
            return XCTFail("Exact tangency must remain honestly uncertain, got \(tangent)")
        }
        XCTAssertEqual(value.reason, .distanceUncertainty)
        let tangentSample = value.closestSample
        XCTAssertEqual(tangentSample.query.signedSeparation, 0)
        XCTAssertLessThanOrEqual(tangentSample.separationBounds.lowerBound, 0)
        XCTAssertGreaterThan(tangentSample.separationBounds.upperBound, 0)

        let toleranceContact = query(
            stationary(point: (0, 0, 0), radius: 1),
            stationary(point: (2.1, 0, 0), radius: 1),
            settings: settings(contactTolerance: 0.2)!
        )
        guard case .initialContact = toleranceContact else {
            return XCTFail("Contact band must classify the initial sample")
        }

        let threshold = query(
            stationary(point: (0, 0, 0), radius: 1),
            stationary(point: (2.5, 0, 0), radius: 1),
            settings: settings(contactTolerance: 0.5)!
        )
        assertInconclusive(threshold, reason: .distanceUncertainty)
    }

    func testCertifiedClassificationAtOneFloatULPAroundTolerance() {
        let fixed = stationary(point: (0, 0, 0))
        let tolerance: Float = 0.5
        let inside = query(
            fixed,
            stationary(point: (tolerance.nextDown, 0, 0)),
            settings: settings(contactTolerance: tolerance)!
        )
        guard case let .initialContact(insideSample) = inside else {
            return XCTFail("One Float ULP inside the band must certify contact")
        }
        XCTAssertLessThanOrEqual(insideSample.separationBounds.upperBound, Double(tolerance))

        let threshold = query(
            fixed,
            stationary(point: (tolerance, 0, 0)),
            settings: settings(contactTolerance: tolerance)!
        )
        assertInconclusive(threshold, reason: .distanceUncertainty)

        let outside = query(
            fixed,
            stationary(point: (tolerance.nextUp, 0, 0)),
            settings: settings(contactTolerance: tolerance)!
        )
        XCTAssertGreaterThan(requireNoHit(outside).minimumSeparationLowerBound, Double(tolerance))
    }

    func testStaticAndCommonTranslationProduceCertifiedNoHitCertificates() {
        let staticResult = query(
            stationary(point: (0, 0, 0), radius: 0.5),
            stationary(point: (3, 0, 0), radius: 0.5),
            settings: settings()!
        )
        let staticCertificate = requireNoHit(staticResult)
        XCTAssertEqual(staticCertificate.normalizedTimeRange, 0...1)
        XCTAssertGreaterThan(staticCertificate.minimumSeparationLowerBound, 0)
        XCTAssertEqual(staticCertificate.lipschitzBound, 0)

        let translation = Vector3(1, 2, 3)
        let first = pointMotion(from: Vector3.zero, to: translation, radius: 0.5)
        let second = pointMotion(
            from: Vector3(3, 0, 0),
            to: Vector3(3, 0, 0) + translation,
            radius: 0.5
        )
        let common = requireNoHit(query(first, second, settings: fixtureSettings()))
        XCTAssertEqual(common.lipschitzBound, 0)
        XCTAssertGreaterThan(common.minimumSeparationLowerBound, 0)
    }

    func testFastCrossingWithSeparatedFrameEndpointsReturnsEarliestBracket() {
        let moving = pointMotion(from: Vector3(-2, 0, 0), to: Vector3(2, 0, 0), radius: 0.5)
        let fixed = stationary(point: (0, 0, 0), radius: 0.5)
        let result = query(moving, fixed, settings: fixtureSettings(timeTolerance: 1.0 / 4096))
        let hit = requireHit(result)
        XCTAssertLessThanOrEqual(hit.timeBracket.upperBound - hit.timeBracket.lowerBound, 1.0 / 4096)
        XCTAssertTrue(hit.timeBracket.contains(0.25))
        XCTAssertTrue(hit.timeBracket.contains(hit.contactSample.normalizedTime))
        XCTAssertLessThanOrEqual(hit.contactSample.separationBounds.upperBound, 0)
    }

    func testNonDyadicOrdinaryCrossingDefersUnresolvedPrefixUntilCertifiedContact() {
        let start = Float(-1.7)
        let end = Float(2.3)
        let moving = pointMotion(
            from: Vector3(start, 0, 0),
            to: Vector3(end, 0, 0),
            radius: 0.5
        )
        let fixed = stationary(point: (0, 0, 0), radius: 0.5)
        let exactEntry = (-1 - Double(start)) / (Double(end) - Double(start))
        for tolerance in [1.0 / 4096, 0.0003] {
            let hit = requireHit(query(
                moving,
                fixed,
                settings: fixtureSettings(timeTolerance: tolerance)
            ))
            XCTAssertTrue(hit.timeBracket.contains(exactEntry))
            let roundedWidth = hit.timeBracket.upperBound - hit.timeBracket.lowerBound
            XCTAssertLessThanOrEqual(roundedWidth.nextUp, tolerance)
            XCTAssertLessThanOrEqual(hit.contactSample.separationBounds.upperBound, 0)
        }
    }

    func testNearEndpointAndUnequalRadiusCrossings() {
        let nearStart = query(
            pointMotion(from: Vector3(-1.001, 0, 0), to: Vector3(2, 0, 0), radius: 0.5),
            stationary(point: (0, 0, 0), radius: 0.5),
            settings: fixtureSettings(timeTolerance: 1.0 / 8192)
        )
        XCTAssertLessThan(requireHit(nearStart).timeBracket.upperBound, 0.001)

        let nearEnd = query(
            pointMotion(from: Vector3(-3, 0, 0), to: Vector3(-1, 0, 0), radius: 0.5),
            stationary(point: (0, 0, 0), radius: 0.5),
            settings: fixtureSettings(
                contactTolerance: Float.ulpOfOne,
                timeTolerance: 1.0 / 4096
            )
        )
        XCTAssertGreaterThan(requireHit(nearEnd).timeBracket.lowerBound, 0.999)

        let unequal = query(
            pointMotion(from: Vector3(-3, 0, 0), to: Vector3(3, 0, 0), radius: 0.25),
            stationary(point: (0, 0, 0), radius: 0.75),
            settings: fixtureSettings(timeTolerance: 1.0 / 4096)
        )
        XCTAssertTrue(requireHit(unequal).timeBracket.contains(1.0 / 3.0))
    }

    func testRotatingStretchingAndShrinkingAxesDetectContact() {
        let fixed = stationary(point: (0, 0, 0), radius: 0.25)
        let motions = [
            motion(
                initial: capsule((-2, -1, 0), (-2, 1, 0), radius: 0.25),
                final: capsule((-1, 0, 0), (1, 0, 0), radius: 0.25)
            ),
            motion(
                initial: capsule((-2, 0, 0), (-1, 0, 0), radius: 0.25),
                final: capsule((0, 0, 0), (0, 0, 0), radius: 0.25)
            ),
            motion(
                initial: capsule((-2, -1, 0), (-2, 1, 0), radius: 0.25),
                final: capsule((-1, -1, 0), (1, 1, 0), radius: 0.25)
            )
        ]
        for candidate in motions {
            let result = query(
                candidate,
                fixed,
                settings: fixtureSettings(timeTolerance: 1.0 / 1024)
            )
            guard case .hit = result else {
                XCTFail("Expected swept contact for rotating/stretching fixture, got \(result)")
                continue
            }
        }
    }

    func testTwoDisjointContactWindowsReportTheEarlierOne() {
        // Random-search-derived adversarial fixture with two separated contact windows.
        let first = motion(
            initial: capsule((1.253523, -1.301442, 0), (-0.762470, -0.798935, 0), radius: 0.09),
            final: capsule((-1.806037, 1.557410, 0), (1.131897, 0.861594, 0), radius: 0.09)
        )
        let second = motion(
            initial: capsule((-1.974602, 1.377730, 0), (0.980750, -0.138938, 0), radius: 0.09),
            final: capsule((0.967020, -0.190051, 0), (-1.096206, -1.578873, 0), radius: 0.09)
        )
        let hit = requireHit(query(
            first,
            second,
            settings: fixtureSettings(timeTolerance: 1.0 / 4096)
        ))
        XCTAssertGreaterThan(hit.timeBracket.lowerBound, 0.20)
        XCTAssertLessThan(hit.timeBracket.upperBound, 0.42)
        XCTAssertLessThan(hit.contactSample.normalizedTime, 0.45)
    }

    func testNonDyadicExactGrazingIsInconclusiveNeverNoHit() {
        // The exact tangent occurs at t=1/3, never at a dyadic sample.
        let grazing = pointMotion(
            from: Vector3(-1, 1, 0),
            to: Vector3(2, 1, 0),
            radius: 0.5
        )
        let result = query(
            grazing,
            stationary(point: (0, 0, 0), radius: 0.5),
            settings: fixtureSettings(timeTolerance: 1.0 / 128)
        )
        assertInconclusive(result, reason: .ambiguousGrazing)
    }

    func testEveryForcedBudgetExhaustionIsInconclusive() {
        let crossing = pointMotion(from: Vector3(-2, 0, 0), to: Vector3(2, 0, 0), radius: 0.5)
        let fixed = stationary(point: (0, 0, 0), radius: 0.5)

        let evaluationLimit = query(
            crossing,
            fixed,
            settings: fixtureSettings(maxEvaluations: 1)
        )
        assertInconclusive(evaluationLimit, reason: .intervalEvaluationLimit)

        let advancementFixture = pointMotion(
            from: Vector3(-2, 1.5, 0),
            to: Vector3(2, 1.5, 0),
            radius: 0.5
        )
        let advancementLimit = query(
            advancementFixture,
            fixed,
            settings: fixtureSettings(timeTolerance: 1e-8, maxAdvance: 1)
        )
        assertInconclusive(advancementLimit, reason: .advancementIterationLimit)

        let depthFixture = pointMotion(
            from: Vector3(2, 0, 0),
            to: Vector3(0, 0, 0),
            radius: 0.5
        )
        let depthLimit = query(
            depthFixture,
            fixed,
            settings: settings(
                timeTolerance: 1.0 / 1024,
                maxDepth: 1
            )!
        )
        assertInconclusive(depthLimit, reason: .subdivisionDepthLimit)

        for result in [evaluationLimit, advancementLimit, depthLimit] {
            if case .noHit = result { XCTFail("Budget exhaustion must never become noHit") }
        }
    }

    func testCertifiedMovingNoHitRecordsStrictLowerBound() {
        // Parallel relative motion remains two metres outside the combined radii.
        let first = pointMotion(from: Vector3(-2, 0, 0), to: Vector3(2, 0, 0), radius: 0.5)
        let second = pointMotion(from: Vector3(-2, 3, 0), to: Vector3(2, 3, 0), radius: 0.5)
        let certificate = requireNoHit(query(first, second, settings: settings()!))
        XCTAssertGreaterThan(certificate.minimumSeparationLowerBound, 0)
        XCTAssertEqual(certificate.normalizedTimeRange, 0...1)
    }

    func testSwapEndpointReversalTranslationScaleAndReplayInvariants() {
        let first = motion(
            initial: capsule((-2, -0.5, 0), (-2, 0.5, 0), radius: 0.4),
            final: capsule((2, -0.5, 0), (2, 0.5, 0), radius: 0.4)
        )
        let second = stationary(point: (0, 0, 0), radius: 0.6)
        let chosenSettings = fixtureSettings(timeTolerance: 1.0 / 2048)
        let baseline = query(first, second, settings: chosenSettings)
        XCTAssertEqual(baseline, query(first, second, settings: chosenSettings))

        let baseHit = requireHit(baseline)
        let swappedHit = requireHit(query(second, first, settings: chosenSettings))
        XCTAssertEqual(swappedHit.timeBracket, baseHit.timeBracket)
        XCTAssertEqual(swappedHit.lipschitzBound, baseHit.lipschitzBound)
        assertVector(swappedHit.contactSample.query.normal, -baseHit.contactSample.query.normal)
        assertVector(
            swappedHit.contactSample.query.closestAxisPointOnFirst,
            baseHit.contactSample.query.closestAxisPointOnSecond
        )

        let reversed = reverseEndpoints(first)
        XCTAssertEqual(requireHit(query(reversed, second, settings: chosenSettings)).timeBracket, baseHit.timeBracket)

        let offset = Vector3(10, -3, 7)
        let translatedHit = requireHit(query(
            translate(first, by: offset),
            translate(second, by: offset),
            settings: chosenSettings
        ))
        XCTAssertEqual(translatedHit.timeBracket, baseHit.timeBracket)

        let scale: Float = 8
        let scaledHit = requireHit(query(
            scaleMotion(first, by: scale),
            scaleMotion(second, by: scale),
            settings: settings(
                contactTolerance: chosenSettings.contactTolerance * scale,
                timeTolerance: chosenSettings.timeTolerance
            )!
        ))
        XCTAssertEqual(scaledHit.timeBracket, baseHit.timeBracket)
    }

    func testUniqueInstantTangencyIsHonestlyInconclusiveAndTimeReversalStable() {
        // Zero-radius point crossing at t=1/2 has only an exact tangent sample. Its outward interval
        // has positive width, so zero tolerance must not turn the diagnostic Float zero into a hit.
        let fixed = stationary(point: (0, 0, 0))
        let forward = pointMotion(from: Vector3(-1, 0, 0), to: Vector3(1, 0, 0))
        let reverse = pointMotion(from: Vector3(1, 0, 0), to: Vector3(-1, 0, 0))
        let chosenSettings = fixtureSettings(timeTolerance: 1.0 / 4096)
        let forwardResult = query(forward, fixed, settings: chosenSettings)
        let reverseResult = query(reverse, fixed, settings: chosenSettings)
        guard case let .inconclusive(forwardValue) = forwardResult,
              case let .inconclusive(reverseValue) = reverseResult else {
            return XCTFail("Unique exact tangency must remain inconclusive in both directions")
        }
        XCTAssertEqual(forwardValue.reason, .ambiguousGrazing)
        XCTAssertEqual(reverseValue.reason, .ambiguousGrazing)
        XCTAssertEqual(reverseValue.unresolvedTimeRange, forwardValue.unresolvedTimeRange)
        XCTAssertEqual(forwardValue.closestSample.normalizedTime, 0.5)
        XCTAssertEqual(forwardValue.closestSample.query.signedSeparation, 0)
        XCTAssertGreaterThan(forwardValue.closestSample.separationBounds.upperBound, 0)
    }

    func testDetachedTaskRequiresNoWorldOrActor() async {
        let first = pointMotion(from: Vector3(-2, 0, 0), to: Vector3(2, 0, 0), radius: 0.5)
        let second = stationary(point: (0, 0, 0), radius: 0.5)
        let chosenSettings = fixtureSettings(timeTolerance: 1.0 / 1024)
        let result = await Task.detached {
            CollisionQueries.sweptCapsuleCapsule(first, second, settings: chosenSettings)
        }.value
        guard case .hit = result else { return XCTFail("Detached query must detect the crossing") }
    }

    private func query(
        _ first: CapsuleLinearMotion,
        _ second: CapsuleLinearMotion,
        settings: SweptCapsuleQuerySettings
    ) -> SweptCapsulePairResult {
        CollisionQueries.sweptCapsuleCapsule(first, second, settings: settings)
    }

    private func fixtureSettings(
        contactTolerance: Float = 0,
        timeTolerance: Double = 1.0 / 1024,
        maxAdvance: Int = 64,
        maxDepth: Int = 32,
        maxEvaluations: Int = 4_096
    ) -> SweptCapsuleQuerySettings {
        settings(
            contactTolerance: contactTolerance,
            timeTolerance: timeTolerance,
            maxAdvance: maxAdvance,
            maxDepth: maxDepth,
            maxEvaluations: maxEvaluations
        )!
    }

    private func settings(
        contactTolerance: Float = 0,
        timeTolerance: Double = 1.0 / 1024,
        maxAdvance: Int = 64,
        maxDepth: Int = 32,
        maxEvaluations: Int = 4_096
    ) -> SweptCapsuleQuerySettings? {
        SweptCapsuleQuerySettings(
            contactTolerance: contactTolerance,
            timeTolerance: timeTolerance,
            maxAdvancementIterations: maxAdvance,
            maxSubdivisionDepth: maxDepth,
            maxIntervalEvaluations: maxEvaluations
        )
    }

    private func capsule(
        _ start: (Float, Float, Float),
        _ end: (Float, Float, Float),
        radius: Float = 0
    ) -> Capsule3 {
        Capsule3(
            start: Vector3(start.0, start.1, start.2),
            end: Vector3(end.0, end.1, end.2),
            radius: radius
        )!
    }

    private func stationary(
        point: (Float, Float, Float),
        radius: Float = 0
    ) -> CapsuleLinearMotion {
        let value = capsule(point, point, radius: radius)
        return motion(initial: value, final: value)
    }

    private func pointMotion(
        from initial: Vector3,
        to final: Vector3,
        radius: Float = 0
    ) -> CapsuleLinearMotion {
        motion(
            initial: Capsule3(start: initial, end: initial, radius: radius)!,
            final: Capsule3(start: final, end: final, radius: radius)!
        )
    }

    private func motion(initial: Capsule3, final: Capsule3) -> CapsuleLinearMotion {
        CapsuleLinearMotion(initial: initial, final: final)!
    }

    private func reverseEndpoints(_ motion: CapsuleLinearMotion) -> CapsuleLinearMotion {
        self.motion(
            initial: Capsule3(
                start: motion.initial.end,
                end: motion.initial.start,
                radius: motion.initial.radius
            )!,
            final: Capsule3(
                start: motion.final.end,
                end: motion.final.start,
                radius: motion.final.radius
            )!
        )
    }

    private func translate(_ motion: CapsuleLinearMotion, by offset: Vector3) -> CapsuleLinearMotion {
        self.motion(
            initial: Capsule3(
                start: motion.initial.start + offset,
                end: motion.initial.end + offset,
                radius: motion.initial.radius
            )!,
            final: Capsule3(
                start: motion.final.start + offset,
                end: motion.final.end + offset,
                radius: motion.final.radius
            )!
        )
    }

    private func scaleMotion(_ motion: CapsuleLinearMotion, by scale: Float) -> CapsuleLinearMotion {
        self.motion(
            initial: Capsule3(
                start: motion.initial.start * scale,
                end: motion.initial.end * scale,
                radius: motion.initial.radius * scale
            )!,
            final: Capsule3(
                start: motion.final.start * scale,
                end: motion.final.end * scale,
                radius: motion.final.radius * scale
            )!
        )
    }

    private func requireHit(
        _ result: SweptCapsulePairResult,
        file: StaticString = #filePath,
        line: UInt = #line
    ) -> SweptCapsuleHit {
        guard case let .hit(hit) = result else {
            XCTFail("Expected hit, got \(result)", file: file, line: line)
            return SweptCapsuleHit(
                timeBracket: 0...0,
                contactSample: dummySample(),
                evaluations: 0,
                lipschitzBound: 0
            )
        }
        return hit
    }

    private func requireNoHit(
        _ result: SweptCapsulePairResult,
        file: StaticString = #filePath,
        line: UInt = #line
    ) -> SweptCapsuleNoHitCertificate {
        guard case let .noHit(certificate) = result else {
            XCTFail("Expected noHit, got \(result)", file: file, line: line)
            return SweptCapsuleNoHitCertificate(
                normalizedTimeRange: 0...1,
                minimumSeparationLowerBound: 1,
                contactTolerance: 0,
                evaluations: 0,
                lipschitzBound: 0
            )
        }
        return certificate
    }

    private func assertInconclusive(
        _ result: SweptCapsulePairResult,
        reason: SweptCapsuleInconclusiveReason,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        guard case let .inconclusive(value) = result else {
            return XCTFail("Expected inconclusive(\(reason)), got \(result)", file: file, line: line)
        }
        XCTAssertEqual(value.reason, reason, file: file, line: line)
    }

    private func assertVector(
        _ actual: Vector3,
        _ expected: Vector3,
        accuracy: Float = 0.000_01,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        XCTAssertEqual(actual.x, expected.x, accuracy: accuracy, file: file, line: line)
        XCTAssertEqual(actual.y, expected.y, accuracy: accuracy, file: file, line: line)
        XCTAssertEqual(actual.z, expected.z, accuracy: accuracy, file: file, line: line)
    }

    private func assertContains(
        _ interval: DirectedInterval,
        _ value: Double,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        XCTAssertLessThanOrEqual(interval.lower, value, file: file, line: line)
        XCTAssertGreaterThanOrEqual(interval.upper, value, file: file, line: line)
    }

    private func dummySample() -> SweptCapsuleContactSample {
        let point = Capsule3(start: .zero, end: .zero, radius: 0)!
        return SweptCapsuleContactSample(
            normalizedTime: 0,
            separationBounds: CollisionQueries.capsuleCapsuleSeparationBounds(point, point),
            query: CollisionQueries.capsuleCapsule(point, point)
        )
    }
}
