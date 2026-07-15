import AtomicBase
import AtomicCollision
import Foundation
#if canImport(CryptoKit)
import CryptoKit
#endif

public enum AtomicCollisionEvidenceConsumer {
    public static func replay(
        data: Data,
        options: AtomicCollisionEvidenceOptions = .default
    ) throws -> AtomicCollisionEvidenceReport {
        guard options.contactTolerance.isFinite, options.contactTolerance >= 0 else {
            throw AtomicCollisionEvidenceError.invalidContactTolerance(
                "must be finite, nonnegative, and representable as Float"
            )
        }
        let source = try ProducerSchemaV1.parse(data)
        let filter = try makeFilter(source.candidatePairPolicy)
        var presetReports: [AtomicCollisionEvidencePresetReport] = []
        presetReports.reserveCapacity(source.presets.count)

        for sourcePreset in source.presets {
            let capsules = try makeCapsules(sourcePreset)
            let queryReport: StaticCapsuleSetQueryReport
            do {
                queryReport = try CollisionQueries.capsuleSet(
                    capsules,
                    filter: filter,
                    contactTolerance: options.contactTolerance
                )
            } catch {
                throw AtomicCollisionEvidenceError.collisionQuery(
                    preset: sourcePreset.preset,
                    reason: String(describing: error)
                )
            }
            let report = try makePresetReport(
                sourcePreset: sourcePreset,
                sourcePolicy: source.candidatePairPolicy,
                queryReport: queryReport
            )
            presetReports.append(report)
        }

        let aggregate = aggregateCounts(presetReports)
        let report = AtomicCollisionEvidenceReport(
            schemaVersion: 1,
            inputSHA256: sha256(data),
            producerSchemaVersion: source.schemaVersion,
            contactTolerance: FloatEvidence(options.contactTolerance),
            requireSeparated: options.requireSeparated,
            scope: AtomicCollisionEvidenceScope(),
            sourceSnapshots: source.presets,
            sourceCandidatePairPolicy: source.candidatePairPolicy,
            presets: presetReports,
            aggregateCounts: aggregate
        )
        if options.requireSeparated {
            try enforceRequiredSeparation(report, tolerance: options.contactTolerance)
        }
        return report
    }

    public static func replay(
        inputURL: URL,
        options: AtomicCollisionEvidenceOptions = .default
    ) throws -> AtomicCollisionEvidenceReport {
        let data: Data
        do {
            data = try Data(contentsOf: inputURL)
        } catch {
            throw AtomicCollisionEvidenceError.inputRead(
                path: inputURL.path,
                reason: error.localizedDescription
            )
        }
        return try replay(data: data, options: options)
    }

    public static func deterministicReportData(
        _ report: AtomicCollisionEvidenceReport
    ) throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        do {
            var data = try encoder.encode(report)
            data.append(0x0A)
            return data
        } catch {
            throw AtomicCollisionEvidenceError.reportEncoding(error.localizedDescription)
        }
    }

    public static func writeAtomically(
        _ report: AtomicCollisionEvidenceReport,
        to outputURL: URL
    ) throws {
        guard !outputURL.lastPathComponent.isEmpty else {
            throw AtomicCollisionEvidenceError.outputWrite(
                path: outputURL.path,
                reason: "destination has no file name"
            )
        }
        let data = try deterministicReportData(report)
        do {
            try FileManager.default.createDirectory(
                at: outputURL.deletingLastPathComponent(),
                withIntermediateDirectories: true
            )
            try data.write(to: outputURL, options: .atomic)
        } catch {
            throw AtomicCollisionEvidenceError.outputWrite(
                path: outputURL.path,
                reason: error.localizedDescription
            )
        }
    }

    public static func humanSummary(_ report: AtomicCollisionEvidenceReport) -> String {
        let aggregate = report.aggregateCounts
        let classifications = aggregate.classifications
        let status = report.requireSeparated
            ? "CANDIDATE-PAIR SEPARATION PASS"
            : "REPLAY COMPLETE"
        return "AtomicCollision evidence \(status) · presets=\(aggregate.presets) · pairs=\(aggregate.pairs.total) tested=\(aggregate.pairs.tested) skipped=\(aggregate.pairs.skipped) · overlap=\(classifications.overlap) contact=\(classifications.contact) safe=\(classifications.safe) uncertainty=\(classifications.uncertainty)"
    }

    private static func makeFilter(
        _ policy: SourceCandidatePolicy
    ) throws -> CollisionSemanticFilter {
        var semanticIDs: [String: CollisionSemanticID] = [:]
        for (index, semantic) in ProducerSchemaV1.semantics.enumerated() {
            guard let rawValue = UInt32(exactly: index) else {
                throw AtomicCollisionEvidenceError.contract(
                    path: "$.candidatePairPolicy.orderedSemantics",
                    reason: "semantic index exceeds UInt32"
                )
            }
            semanticIDs[semantic] = CollisionSemanticID(rawValue: rawValue)
        }
        var overrides: [CollisionSemanticPair: CollisionPairDecision] = [:]
        for (index, rule) in policy.rules.enumerated() where rule.decision == "skip" {
            guard let first = semanticIDs[rule.firstSemantic],
                  let second = semanticIDs[rule.secondSemantic] else {
                throw AtomicCollisionEvidenceError.contract(
                    path: "$.candidatePairPolicy.rules[\(index)]",
                    reason: "unknown semantic in accepted rule"
                )
            }
            overrides[CollisionSemanticPair(first, second)] = .skip
        }
        guard overrides.count == 15 else {
            throw AtomicCollisionEvidenceError.contract(
                path: "$.candidatePairPolicy.rules",
                reason: "expected exactly 15 unique skip overrides"
            )
        }
        return CollisionSemanticFilter(defaultDecision: .test, overrides: overrides)
    }

    private static func makeCapsules(_ sourcePreset: SourcePreset) throws -> [SemanticCapsule3] {
        var result: [SemanticCapsule3] = []
        result.reserveCapacity(ProducerSchemaV1.semantics.count)
        for (index, posed) in sourcePreset.posedBindQ1.capsules.enumerated() {
            guard index < ProducerSchemaV1.semantics.count,
                  let rawID = UInt32(exactly: index) else {
                throw AtomicCollisionEvidenceError.contract(
                    path: "$.presets[\(sourcePreset.preset)].posedBindQ1.capsules",
                    reason: "capsule index cannot be represented as a schema-v1 semantic ID"
                )
            }
            let path = "$.presets[\(sourcePreset.preset)].posedBindQ1.capsules[\(index)]"
            let start = try vector3(posed.worldStart, path: path + ".worldStart")
            let end = try vector3(posed.worldEnd, path: path + ".worldEnd")
            guard let capsule = Capsule3(start: start, end: end, radius: posed.radius.value) else {
                throw AtomicCollisionEvidenceError.contract(
                    path: path,
                    reason: "cannot construct a finite nonnegative Capsule3"
                )
            }
            result.append(SemanticCapsule3(
                semanticID: CollisionSemanticID(rawValue: rawID),
                capsule: capsule
            ))
        }
        guard result.count == 13 else {
            throw AtomicCollisionEvidenceError.contract(
                path: "$.presets[\(sourcePreset.preset)].posedBindQ1.capsules",
                reason: "expected exactly 13 capsules"
            )
        }
        return result
    }

    private static func vector3(_ evidence: VectorEvidence, path: String) throws -> Vector3 {
        guard evidence.values.count == 3 else {
            throw AtomicCollisionEvidenceError.contract(path: path, reason: "expected three components")
        }
        return Vector3(evidence.values[0], evidence.values[1], evidence.values[2])
    }

    private static func makePresetReport(
        sourcePreset: SourcePreset,
        sourcePolicy: SourceCandidatePolicy,
        queryReport: StaticCapsuleSetQueryReport
    ) throws -> AtomicCollisionEvidencePresetReport {
        guard queryReport.capsules.count == 13,
              queryReport.entries.count == 78,
              queryReport.pairCounts.total == 78,
              queryReport.pairCounts.tested == 63,
              queryReport.pairCounts.skipped == 15,
              queryReport.classificationCounts.total == 63 else {
            throw AtomicCollisionEvidenceError.collisionQuery(
                preset: sourcePreset.preset,
                reason: "batch report counts violate the accepted 13/78/63/15 contract"
            )
        }

        var snapshots: [ReportCapsuleSnapshot] = []
        snapshots.reserveCapacity(13)
        for (index, semanticCapsule) in queryReport.capsules.enumerated() {
            guard index < ProducerSchemaV1.semantics.count else {
                throw AtomicCollisionEvidenceError.collisionQuery(
                    preset: sourcePreset.preset,
                    reason: "batch report returned an out-of-contract capsule"
                )
            }
            let semantic = ProducerSchemaV1.semantics[index]
            guard semanticCapsule.semanticID.rawValue == UInt32(index) else {
                throw AtomicCollisionEvidenceError.collisionQuery(
                    preset: sourcePreset.preset,
                    reason: "batch report changed canonical semantic ID order"
                )
            }
            snapshots.append(ReportCapsuleSnapshot(
                semantic: semantic,
                semanticID: semanticCapsule.semanticID.rawValue,
                start: vectorEvidence(semanticCapsule.capsule.start),
                end: vectorEvidence(semanticCapsule.capsule.end),
                radius: FloatEvidence(semanticCapsule.capsule.radius)
            ))
        }

        guard queryReport.entries.count == sourcePolicy.rules.count else {
            throw AtomicCollisionEvidenceError.collisionQuery(
                preset: sourcePreset.preset,
                reason: "batch pair count differs from accepted source policy"
            )
        }
        var entries: [ReportPairEntry] = []
        entries.reserveCapacity(78)
        for index in queryReport.entries.indices {
            let sourceRule = sourcePolicy.rules[index]
            let queryEntry = queryReport.entries[index]
            guard let expectedLow = ProducerSchemaV1.semantics.firstIndex(of: sourceRule.firstSemantic),
                  let expectedHigh = ProducerSchemaV1.semantics.firstIndex(of: sourceRule.secondSemantic),
                  queryEntry.pair.low.rawValue == UInt32(expectedLow),
                  queryEntry.pair.high.rawValue == UInt32(expectedHigh) else {
                throw AtomicCollisionEvidenceError.collisionQuery(
                    preset: sourcePreset.preset,
                    reason: "batch pair order differs from accepted source policy at index \(index)"
                )
            }
            let decision: String
            switch queryEntry.decision {
            case .test:
                decision = "test"
            case .skip:
                decision = "skip"
            }
            guard decision == sourceRule.decision else {
                throw AtomicCollisionEvidenceError.collisionQuery(
                    preset: sourcePreset.preset,
                    reason: "batch decision differs from accepted source policy at index \(index)"
                )
            }
            let testEvidence: ReportTestEvidence?
            if let queryEvidence = queryEntry.testEvidence {
                testEvidence = try reportTestEvidence(
                    queryEvidence,
                    preset: sourcePreset.preset,
                    pair: sourceRule.firstSemantic + "/" + sourceRule.secondSemantic
                )
            } else {
                testEvidence = nil
            }
            guard (decision == "test") == (testEvidence != nil) else {
                throw AtomicCollisionEvidenceError.collisionQuery(
                    preset: sourcePreset.preset,
                    reason: "batch evidence presence contradicts decision at index \(index)"
                )
            }
            entries.append(ReportPairEntry(
                firstSemantic: sourceRule.firstSemantic,
                secondSemantic: sourceRule.secondSemantic,
                decision: decision,
                skipReason: sourceRule.skipReason,
                testEvidence: testEvidence
            ))
        }
        let pairCounts = queryReport.pairCounts
        let classificationCounts = queryReport.classificationCounts
        return AtomicCollisionEvidencePresetReport(
            preset: sourcePreset.preset,
            capsuleSnapshot: snapshots,
            entries: entries,
            pairCounts: AtomicCollisionEvidencePairCounts(
                total: pairCounts.total,
                tested: pairCounts.tested,
                skipped: pairCounts.skipped
            ),
            classificationCounts: AtomicCollisionEvidenceClassificationCounts(
                overlap: classificationCounts.overlap,
                contact: classificationCounts.contact,
                safe: classificationCounts.safe,
                uncertainty: classificationCounts.uncertainty
            )
        )
    }

    static func reportTestEvidence(
        _ evidence: StaticCapsulePairTestEvidence,
        preset: String,
        pair: String
    ) throws -> ReportTestEvidence {
        let query = evidence.diagnosticQuery
        let diagnosticScalars = [
            query.signedSeparation,
            query.closestAxisPointOnFirst.x,
            query.closestAxisPointOnFirst.y,
            query.closestAxisPointOnFirst.z,
            query.closestAxisPointOnSecond.x,
            query.closestAxisPointOnSecond.y,
            query.closestAxisPointOnSecond.z,
            query.surfacePointOnFirst.x,
            query.surfacePointOnFirst.y,
            query.surfacePointOnFirst.z,
            query.surfacePointOnSecond.x,
            query.surfacePointOnSecond.y,
            query.surfacePointOnSecond.z,
            query.normal.x,
            query.normal.y,
            query.normal.z
        ]
        guard diagnosticScalars.allSatisfy(\.isFinite),
              evidence.separationBounds.lowerBound.isFinite,
              evidence.separationBounds.upperBound.isFinite else {
            throw AtomicCollisionEvidenceError.collisionQuery(
                preset: preset,
                reason: "nonfinite static evidence for \(pair) cannot be represented in schema-v1 JSON"
            )
        }
        let classification: String
        switch evidence.classification {
        case .overlap:
            classification = "overlap"
        case .contact:
            classification = "contact"
        case .safe:
            classification = "safe"
        case .uncertainty:
            classification = "uncertainty"
        }
        return ReportTestEvidence(
            separationBounds: ReportSeparationBounds(
                lowerBound: DoubleEvidence(evidence.separationBounds.lowerBound),
                upperBound: DoubleEvidence(evidence.separationBounds.upperBound)
            ),
            diagnosticQuery: ReportDiagnosticQuery(
                signedSeparation: FloatEvidence(query.signedSeparation),
                closestAxisPointOnFirst: vectorEvidence(query.closestAxisPointOnFirst),
                closestAxisPointOnSecond: vectorEvidence(query.closestAxisPointOnSecond),
                surfacePointOnFirst: vectorEvidence(query.surfacePointOnFirst),
                surfacePointOnSecond: vectorEvidence(query.surfacePointOnSecond),
                normal: vectorEvidence(query.normal)
            ),
            classification: classification
        )
    }

    static func vectorEvidence(_ value: Vector3) -> VectorEvidence {
        VectorEvidence(values: [value.x, value.y, value.z])
    }

    private static func aggregateCounts(
        _ reports: [AtomicCollisionEvidencePresetReport]
    ) -> AtomicCollisionEvidenceAggregateCounts {
        var pairTotal = 0
        var tested = 0
        var skipped = 0
        var overlap = 0
        var contact = 0
        var safe = 0
        var uncertainty = 0
        for report in reports {
            pairTotal += report.pairCounts.total
            tested += report.pairCounts.tested
            skipped += report.pairCounts.skipped
            overlap += report.classificationCounts.overlap
            contact += report.classificationCounts.contact
            safe += report.classificationCounts.safe
            uncertainty += report.classificationCounts.uncertainty
        }
        return AtomicCollisionEvidenceAggregateCounts(
            presets: reports.count,
            pairs: AtomicCollisionEvidencePairCounts(
                total: pairTotal,
                tested: tested,
                skipped: skipped
            ),
            classifications: AtomicCollisionEvidenceClassificationCounts(
                overlap: overlap,
                contact: contact,
                safe: safe,
                uncertainty: uncertainty
            )
        )
    }

    private static func enforceRequiredSeparation(
        _ report: AtomicCollisionEvidenceReport,
        tolerance: Float
    ) throws {
        for preset in report.presets {
            for entry in preset.entries {
                guard let evidence = entry.testEvidence else { continue }
                if !(evidence.separationBounds.lowerBound.value > Double(tolerance)) {
                    throw AtomicCollisionEvidenceError.requiredSeparationFailed(
                        preset: preset.preset,
                        firstSemantic: entry.firstSemantic,
                        secondSemantic: entry.secondSemantic,
                        lowerBound: evidence.separationBounds.lowerBound.value,
                        tolerance: tolerance
                    )
                }
            }
        }
    }

    static func sha256(_ data: Data) -> String? {
        #if canImport(CryptoKit)
        let digest = SHA256.hash(data: data)
        return digest.map { String(format: "%02x", $0) }.joined()
        #else
        // The report intentionally omits inputSHA256 when the standard CryptoKit module is absent.
        return nil
        #endif
    }
}
