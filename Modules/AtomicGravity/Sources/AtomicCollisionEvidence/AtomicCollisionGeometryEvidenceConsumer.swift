import AtomicBase
import AtomicCollision
import Foundation

public enum AtomicCollisionGeometryEvidenceConsumer {
    private enum Quantile: String, CaseIterable {
        case q1
        case p99
    }

    public static func replay(
        baselineData: Data,
        candidatesData: Data,
        options: AtomicCollisionGeometryEvidenceOptions = .default
    ) throws -> AtomicCollisionGeometryEvidenceReport {
        guard options.contactTolerance.isFinite, options.contactTolerance >= 0 else {
            throw AtomicCollisionGeometryEvidenceError.invalidContactTolerance(
                "must be finite, nonnegative, and representable as Float"
            )
        }
        let baseline: SourceEvidenceDocument
        do {
            baseline = try ProducerSchemaV1.parse(baselineData)
        } catch {
            throw AtomicCollisionGeometryEvidenceError.baselineRejected(
                (error as? LocalizedError)?.errorDescription ?? String(describing: error)
            )
        }
        let candidates: CandidateSourceDocument
        do {
            candidates = try CandidateSchemaV1.parse(candidatesData, baseline: baseline)
        } catch let error as AtomicCollisionEvidenceError {
            switch error {
            case .malformedJSON(let reason):
                throw AtomicCollisionGeometryEvidenceError.malformedCandidateJSON(reason)
            case .contract(let path, let reason):
                throw AtomicCollisionGeometryEvidenceError.candidateContract(path: path, reason: reason)
            default:
                throw AtomicCollisionGeometryEvidenceError.candidateContract(
                    path: "$",
                    reason: error.localizedDescription
                )
            }
        } catch {
            throw AtomicCollisionGeometryEvidenceError.candidateContract(
                path: "$",
                reason: String(describing: error)
            )
        }

        var presetReports: [AtomicCollisionGeometryEvidencePresetReport] = []
        presetReports.reserveCapacity(3)
        for presetIndex in candidates.presets.indices {
            let candidatePreset = candidates.presets[presetIndex]
            let baselinePreset = baseline.presets[presetIndex]
            var quantileReports: [AtomicCollisionGeometryEvidenceQuantileReport] = []
            for quantile in Quantile.allCases {
                var variants: [AtomicCollisionGeometryEvidenceVariantReport] = []
                for sectionCount in 1...4 {
                    let capsules = try makeCapsules(
                        baseline: baselinePreset,
                        candidate: candidatePreset,
                        quantile: quantile,
                        sectionCount: sectionCount
                    )
                    let filter = try makeExpandedFilter(
                        baseline.candidatePairPolicy,
                        sectionCount: sectionCount
                    )
                    let queryReport: StaticCapsuleSetQueryReport
                    do {
                        queryReport = try CollisionQueries.capsuleSet(
                            capsules,
                            filter: filter,
                            contactTolerance: options.contactTolerance
                        )
                    } catch {
                        throw AtomicCollisionGeometryEvidenceError.collisionQuery(
                            preset: candidatePreset.preset,
                            quantile: quantile.rawValue,
                            sectionCount: sectionCount,
                            reason: String(describing: error)
                        )
                    }
                    variants.append(try makeVariantReport(
                        preset: candidatePreset.preset,
                        quantile: quantile,
                        sectionCount: sectionCount,
                        sourcePolicy: baseline.candidatePairPolicy,
                        queryReport: queryReport
                    ))
                }
                quantileReports.append(AtomicCollisionGeometryEvidenceQuantileReport(
                    quantile: quantile.rawValue,
                    variants: variants
                ))
            }
            presetReports.append(AtomicCollisionGeometryEvidencePresetReport(
                preset: candidatePreset.preset,
                quantiles: quantileReports
            ))
        }
        guard let baselineSHA = AtomicCollisionEvidenceConsumer.sha256(baselineData),
              let candidateSHA = AtomicCollisionEvidenceConsumer.sha256(candidatesData) else {
            throw AtomicCollisionGeometryEvidenceError.sha256Unavailable
        }
        let report = AtomicCollisionGeometryEvidenceReport(
            schemaVersion: 1,
            baselineInputSHA256: baselineSHA,
            candidateInputSHA256: candidateSHA,
            contactTolerance: FloatEvidence(options.contactTolerance),
            requireSeparated: options.requireSeparated,
            rawSkipEntriesSerialized: false,
            scope: AtomicCollisionGeometryEvidenceScope(),
            baselineSourceSnapshots: baseline.presets,
            sourceCandidatePairPolicy: baseline.candidatePairPolicy,
            candidateSourceSnapshot: candidates,
            presets: presetReports,
            aggregateCounts: aggregateCounts(presetReports)
        )
        try validateFinalTotals(report)
        if options.requireSeparated {
            try enforceRequiredSeparation(report)
        }
        return report
    }

    public static func replay(
        baselineURL: URL,
        candidatesURL: URL,
        options: AtomicCollisionGeometryEvidenceOptions = .default
    ) throws -> AtomicCollisionGeometryEvidenceReport {
        let baselineData = try read(url: baselineURL, kind: "baseline")
        let candidatesData = try read(url: candidatesURL, kind: "candidates")
        return try replay(
            baselineData: baselineData,
            candidatesData: candidatesData,
            options: options
        )
    }

    public static func deterministicReportData(
        _ report: AtomicCollisionGeometryEvidenceReport
    ) throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        do {
            var data = try encoder.encode(report)
            data.append(0x0A)
            return data
        } catch {
            throw AtomicCollisionGeometryEvidenceError.reportEncoding(error.localizedDescription)
        }
    }

    public static func writeAtomically(
        _ report: AtomicCollisionGeometryEvidenceReport,
        to outputURL: URL
    ) throws {
        guard !outputURL.lastPathComponent.isEmpty else {
            throw AtomicCollisionGeometryEvidenceError.outputWrite(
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
            throw AtomicCollisionGeometryEvidenceError.outputWrite(
                path: outputURL.path,
                reason: error.localizedDescription
            )
        }
    }

    public static func humanSummary(_ report: AtomicCollisionGeometryEvidenceReport) -> String {
        let counts = report.aggregateCounts
        let status = report.requireSeparated
            ? "BIND CANDIDATE-PAIR SEPARATION PASS"
            : "REPLAY COMPLETE"
        var lines = [
            "AtomicCollision bind geometry \(status) · batches=\(counts.batchCount) · semantic=\(counts.semanticPairs.total) tested=\(counts.semanticPairs.tested) skipped=\(counts.semanticPairs.skipped) · raw=\(counts.rawBatchPairs.total) queried=\(counts.pieceQueries) rawSkipped=\(counts.rawBatchPairs.skipped) (basis/counts only; raw skip entries not serialized: semanticPolicy=\(counts.rawSkipBasisCounts.semanticPolicy) intraSemantic=\(counts.rawSkipBasisCounts.intraSemantic)) · aggregate overlap=\(counts.semanticClassifications.overlap) contact=\(counts.semanticClassifications.contact) safe=\(counts.semanticClassifications.safe) uncertainty=\(counts.semanticClassifications.uncertainty)"
        ]
        for preset in report.presets {
            for quantile in preset.quantiles {
                for variant in quantile.variants {
                    let classes = variant.semanticClassificationCounts
                    let overlapPairs = variant.overlapPairs.isEmpty
                        ? "none"
                        : variant.overlapPairs.map { $0.firstSemantic + "/" + $0.secondSemantic }.joined(separator: ",")
                    lines.append(
                        "\(preset.preset) \(quantile.quantile) N=\(variant.sectionCount): tested=\(variant.pairCounts.tested) pieces=\(variant.pieceQueryCount) overlap=\(classes.overlap) contact=\(classes.contact) safe=\(classes.safe) uncertainty=\(classes.uncertainty) overlapPairs=\(overlapPairs)"
                    )
                }
            }
        }
        return lines.joined(separator: "\n")
    }

    private static func read(url: URL, kind: String) throws -> Data {
        do {
            return try Data(contentsOf: url)
        } catch {
            throw AtomicCollisionGeometryEvidenceError.inputRead(
                kind: kind,
                path: url.path,
                reason: error.localizedDescription
            )
        }
    }

    private static func makeCapsules(
        baseline: SourcePreset,
        candidate: CandidatePreset,
        quantile: Quantile,
        sectionCount: Int
    ) throws -> [SemanticCapsule3] {
        var result: [SemanticCapsule3] = []
        result.reserveCapacity(ProducerSchemaV1.semantics.count * sectionCount)
        if sectionCount == 1 {
            let profile = quantile == .q1 ? baseline.q1 : baseline.p99
            for semanticIndex in ProducerSchemaV1.semantics.indices {
                let posed = baseline.posedBindQ1.capsules[semanticIndex]
                let radius = profile.descriptors[semanticIndex].radius.value
                let capsule = try capsule(
                    start: posed.worldStart.values,
                    end: posed.worldEnd.values,
                    radius: radius,
                    path: "baseline.\(baseline.preset).\(quantile.rawValue)[\(semanticIndex)]"
                )
                result.append(SemanticCapsule3(
                    semanticID: pieceID(semanticIndex: semanticIndex, sectionIndex: 0),
                    capsule: capsule
                ))
            }
            return result
        }
        guard let experiment = candidate.experiments.first(where: {
            $0.sectionCount == sectionCount
        }) else {
            throw AtomicCollisionGeometryEvidenceError.candidateContract(
                path: "$.presets[\(candidate.preset)].experiments",
                reason: "missing accepted N=\(sectionCount) experiment"
            )
        }
        for semanticIndex in ProducerSchemaV1.semantics.indices {
            for sectionIndex in 0..<sectionCount {
                let flatIndex = semanticIndex * sectionCount + sectionIndex
                let section = experiment.bindSections[flatIndex]
                let evidence = quantile == .q1 ? section.q1 : section.p99
                let capsule = try capsule(
                    start: section.bindStart.values.map(Float.init),
                    end: section.bindEnd.values.map(Float.init),
                    radius: evidence.radius.value,
                    path: "candidate.\(candidate.preset).\(quantile.rawValue).N\(sectionCount)[\(flatIndex)]"
                )
                result.append(SemanticCapsule3(
                    semanticID: pieceID(semanticIndex: semanticIndex, sectionIndex: sectionIndex),
                    capsule: capsule
                ))
            }
        }
        return result
    }

    private static func capsule(
        start: [Float],
        end: [Float],
        radius: Float,
        path: String
    ) throws -> Capsule3 {
        guard start.count == 3, end.count == 3,
              let value = Capsule3(
                  start: Vector3(start[0], start[1], start[2]),
                  end: Vector3(end[0], end[1], end[2]),
                  radius: radius
              ) else {
            throw AtomicCollisionGeometryEvidenceError.candidateContract(
                path: path,
                reason: "cannot construct finite nonnegative Capsule3"
            )
        }
        return value
    }

    private static func makeExpandedFilter(
        _ sourcePolicy: SourceCandidatePolicy,
        sectionCount: Int
    ) throws -> CollisionSemanticFilter {
        var overrides: [CollisionSemanticPair: CollisionPairDecision] = [:]
        for semanticIndex in ProducerSchemaV1.semantics.indices where sectionCount > 1 {
            for firstSection in 0..<sectionCount {
                for secondSection in (firstSection + 1)..<sectionCount {
                    overrides[CollisionSemanticPair(
                        pieceID(semanticIndex: semanticIndex, sectionIndex: firstSection),
                        pieceID(semanticIndex: semanticIndex, sectionIndex: secondSection)
                    )] = .skip
                }
            }
        }
        for rule in sourcePolicy.rules where rule.decision == "skip" {
            guard let firstSemantic = ProducerSchemaV1.semantics.firstIndex(of: rule.firstSemantic),
                  let secondSemantic = ProducerSchemaV1.semantics.firstIndex(of: rule.secondSemantic) else {
                throw AtomicCollisionGeometryEvidenceError.candidateContract(
                    path: "baseline.candidatePairPolicy",
                    reason: "accepted policy semantic cannot be mapped"
                )
            }
            for firstSection in 0..<sectionCount {
                for secondSection in 0..<sectionCount {
                    overrides[CollisionSemanticPair(
                        pieceID(semanticIndex: firstSemantic, sectionIndex: firstSection),
                        pieceID(semanticIndex: secondSemantic, sectionIndex: secondSection)
                    )] = .skip
                }
            }
        }
        let expected = ProducerSchemaV1.semantics.count * sectionCount * (sectionCount - 1) / 2
            + sourcePolicy.skipPairCount * sectionCount * sectionCount
        guard overrides.count == expected else {
            throw AtomicCollisionGeometryEvidenceError.candidateContract(
                path: "baseline.candidatePairPolicy",
                reason: "expanded piece skip filter is not unique/complete"
            )
        }
        return CollisionSemanticFilter(defaultDecision: .test, overrides: overrides)
    }

    private static func makeVariantReport(
        preset: String,
        quantile: Quantile,
        sectionCount: Int,
        sourcePolicy: SourceCandidatePolicy,
        queryReport: StaticCapsuleSetQueryReport
    ) throws -> AtomicCollisionGeometryEvidenceVariantReport {
        let expectedCapsules = ProducerSchemaV1.semantics.count * sectionCount
        let expectedTested = sourcePolicy.testPairCount * sectionCount * sectionCount
        let expectedTotal = expectedCapsules * (expectedCapsules - 1) / 2
        let expectedSkipped = expectedTotal - expectedTested
        guard queryReport.capsules.count == expectedCapsules,
              queryReport.pairCounts.total == expectedTotal,
              queryReport.pairCounts.tested == expectedTested,
              queryReport.pairCounts.skipped == expectedSkipped,
              queryReport.classificationCounts.total == expectedTested else {
            throw AtomicCollisionGeometryEvidenceError.collisionQuery(
                preset: preset,
                quantile: quantile.rawValue,
                sectionCount: sectionCount,
                reason: "batch counts violate accepted piece expansion contract"
            )
        }
        var snapshots: [CandidateReportCapsuleSnapshot] = []
        for item in queryReport.capsules {
            let rawID = Int(item.semanticID.rawValue)
            let semanticIndex = rawID / 4
            let sectionIndex = rawID % 4
            guard ProducerSchemaV1.semantics.indices.contains(semanticIndex),
                  sectionIndex < sectionCount else {
                throw AtomicCollisionGeometryEvidenceError.collisionQuery(
                    preset: preset,
                    quantile: quantile.rawValue,
                    sectionCount: sectionCount,
                    reason: "batch snapshot returned an invalid composite piece ID"
                )
            }
            snapshots.append(CandidateReportCapsuleSnapshot(
                semantic: ProducerSchemaV1.semantics[semanticIndex],
                semanticID: item.semanticID.rawValue,
                sectionCount: sectionCount,
                sectionIndex: sectionIndex,
                start: AtomicCollisionEvidenceConsumer.vectorEvidence(item.capsule.start),
                end: AtomicCollisionEvidenceConsumer.vectorEvidence(item.capsule.end),
                radius: FloatEvidence(item.capsule.radius)
            ))
        }
        var rawEntries: [CollisionSemanticPair: StaticCapsuleSetPairEvidence] = [:]
        for rawEntry in queryReport.entries {
            guard rawEntries.updateValue(rawEntry, forKey: rawEntry.pair) == nil else {
                throw AtomicCollisionGeometryEvidenceError.collisionQuery(
                    preset: preset,
                    quantile: quantile.rawValue,
                    sectionCount: sectionCount,
                    reason: "batch report repeated a canonical raw pair"
                )
            }
        }
        var entries: [CandidateReportSemanticEntry] = []
        var semanticCounts = MutableClassificationCounts()
        var overlapPairs: [AtomicCollisionGeometryEvidenceOverlapPair] = []
        var retainedPieceQueries = 0
        var consumedTestPairs: Set<CollisionSemanticPair> = []
        for rule in sourcePolicy.rules {
            if rule.decision == "skip" {
                entries.append(CandidateReportSemanticEntry(
                    firstSemantic: rule.firstSemantic,
                    secondSemantic: rule.secondSemantic,
                    decision: rule.decision,
                    skipReason: rule.skipReason,
                    aggregateClassification: nil,
                    pieceQueries: nil
                ))
                continue
            }
            guard let firstSemantic = ProducerSchemaV1.semantics.firstIndex(of: rule.firstSemantic),
                  let secondSemantic = ProducerSchemaV1.semantics.firstIndex(of: rule.secondSemantic) else {
                throw AtomicCollisionGeometryEvidenceError.collisionQuery(
                    preset: preset,
                    quantile: quantile.rawValue,
                    sectionCount: sectionCount,
                    reason: "cannot map accepted semantic rule"
                )
            }
            var pieceQueries: [CandidateReportPieceQuery] = []
            var aggregate = "safe"
            for firstSection in 0..<sectionCount {
                for secondSection in 0..<sectionCount {
                    let pair = CollisionSemanticPair(
                        pieceID(semanticIndex: firstSemantic, sectionIndex: firstSection),
                        pieceID(semanticIndex: secondSemantic, sectionIndex: secondSection)
                    )
                    guard let rawEntry = rawEntries[pair],
                          rawEntry.decision == .test,
                          let rawEvidence = rawEntry.testEvidence,
                          consumedTestPairs.insert(pair).inserted else {
                        throw AtomicCollisionGeometryEvidenceError.collisionQuery(
                            preset: preset,
                            quantile: quantile.rawValue,
                            sectionCount: sectionCount,
                            reason: "missing tested raw evidence for \(rule.firstSemantic)/\(rule.secondSemantic) piece \(firstSection)/\(secondSection)"
                        )
                    }
                    let evidence = try reportTestEvidence(
                        rawEvidence,
                        preset: preset,
                        quantile: quantile,
                        sectionCount: sectionCount,
                        pair: "\(rule.firstSemantic)[\(firstSection)]/\(rule.secondSemantic)[\(secondSection)]"
                    )
                    aggregate = aggregateClassification(aggregate, evidence.classification)
                    pieceQueries.append(CandidateReportPieceQuery(
                        firstSectionIndex: firstSection,
                        secondSectionIndex: secondSection,
                        testEvidence: evidence
                    ))
                }
            }
            retainedPieceQueries += pieceQueries.count
            guard semanticCounts.add(aggregate) else {
                throw AtomicCollisionGeometryEvidenceError.collisionQuery(
                    preset: preset,
                    quantile: quantile.rawValue,
                    sectionCount: sectionCount,
                    reason: "semantic aggregation produced an unknown classification"
                )
            }
            if aggregate == "overlap" {
                overlapPairs.append(AtomicCollisionGeometryEvidenceOverlapPair(
                    firstSemantic: rule.firstSemantic,
                    secondSemantic: rule.secondSemantic
                ))
            }
            entries.append(CandidateReportSemanticEntry(
                firstSemantic: rule.firstSemantic,
                secondSemantic: rule.secondSemantic,
                decision: rule.decision,
                skipReason: nil,
                aggregateClassification: aggregate,
                pieceQueries: pieceQueries
            ))
        }
        guard entries.count == 78,
              entries.count(where: { $0.decision == "test" }) == 63,
              entries.count(where: { $0.decision == "skip" }) == 15,
              retainedPieceQueries == expectedTested,
              consumedTestPairs.count == expectedTested,
              semanticCounts.total == 63 else {
            throw AtomicCollisionGeometryEvidenceError.collisionQuery(
                preset: preset,
                quantile: quantile.rawValue,
                sectionCount: sectionCount,
                reason: "semantic aggregation counts violate 78/63/15 and N² contract"
            )
        }
        return AtomicCollisionGeometryEvidenceVariantReport(
            sectionCount: sectionCount,
            capsuleSnapshot: snapshots,
            entries: entries,
            pairCounts: AtomicCollisionEvidencePairCounts(total: 78, tested: 63, skipped: 15),
            rawBatchPairCounts: AtomicCollisionEvidencePairCounts(
                total: expectedTotal,
                tested: expectedTested,
                skipped: expectedSkipped
            ),
            rawSkipBasisCounts: AtomicCollisionGeometryEvidenceRawSkipBasisCounts(
                semanticPolicy: sourcePolicy.skipPairCount * sectionCount * sectionCount,
                intraSemantic: ProducerSchemaV1.semantics.count
                    * sectionCount * (sectionCount - 1) / 2
            ),
            pieceQueryCount: retainedPieceQueries,
            pieceClassificationCounts: AtomicCollisionEvidenceClassificationCounts(
                overlap: queryReport.classificationCounts.overlap,
                contact: queryReport.classificationCounts.contact,
                safe: queryReport.classificationCounts.safe,
                uncertainty: queryReport.classificationCounts.uncertainty
            ),
            semanticClassificationCounts: semanticCounts.value,
            overlapPairs: overlapPairs
        )
    }

    static func aggregateClassification(_ first: String, _ second: String) -> String {
        let rank = ["safe": 0, "uncertainty": 1, "contact": 2, "overlap": 3]
        return (rank[second, default: -1] > rank[first, default: -1]) ? second : first
    }

    private static func reportTestEvidence(
        _ evidence: StaticCapsulePairTestEvidence,
        preset: String,
        quantile: Quantile,
        sectionCount: Int,
        pair: String
    ) throws -> ReportTestEvidence {
        do {
            return try AtomicCollisionEvidenceConsumer.reportTestEvidence(
                evidence,
                preset: preset,
                pair: pair
            )
        } catch {
            throw AtomicCollisionGeometryEvidenceError.collisionQuery(
                preset: preset,
                quantile: quantile.rawValue,
                sectionCount: sectionCount,
                reason: String(describing: error)
            )
        }
    }

    private static func aggregateCounts(
        _ presets: [AtomicCollisionGeometryEvidencePresetReport]
    ) -> AtomicCollisionGeometryEvidenceAggregateCounts {
        var variants = 0
        var semanticTotal = 0
        var semanticTested = 0
        var semanticSkipped = 0
        var rawTotal = 0
        var rawTested = 0
        var rawSkipped = 0
        var semanticPolicySkips = 0
        var intraSemanticSkips = 0
        var pieceQueries = 0
        var pieceClasses = MutableClassificationCounts()
        var semanticClasses = MutableClassificationCounts()
        for preset in presets {
            for quantile in preset.quantiles {
                for variant in quantile.variants {
                    variants += 1
                    semanticTotal += variant.pairCounts.total
                    semanticTested += variant.pairCounts.tested
                    semanticSkipped += variant.pairCounts.skipped
                    rawTotal += variant.rawBatchPairCounts.total
                    rawTested += variant.rawBatchPairCounts.tested
                    rawSkipped += variant.rawBatchPairCounts.skipped
                    semanticPolicySkips += variant.rawSkipBasisCounts.semanticPolicy
                    intraSemanticSkips += variant.rawSkipBasisCounts.intraSemantic
                    pieceQueries += variant.pieceQueryCount
                    pieceClasses.add(variant.pieceClassificationCounts)
                    semanticClasses.add(variant.semanticClassificationCounts)
                }
            }
        }
        return AtomicCollisionGeometryEvidenceAggregateCounts(
            presets: presets.count,
            presetQuantileGroups: presets.reduce(0) { $0 + $1.quantiles.count },
            variants: variants,
            batchCount: variants,
            semanticPairs: AtomicCollisionEvidencePairCounts(
                total: semanticTotal,
                tested: semanticTested,
                skipped: semanticSkipped
            ),
            rawBatchPairs: AtomicCollisionEvidencePairCounts(
                total: rawTotal,
                tested: rawTested,
                skipped: rawSkipped
            ),
            rawSkipBasisCounts: AtomicCollisionGeometryEvidenceRawSkipBasisCounts(
                semanticPolicy: semanticPolicySkips,
                intraSemantic: intraSemanticSkips
            ),
            pieceQueries: pieceQueries,
            pieceClassifications: pieceClasses.value,
            semanticClassifications: semanticClasses.value
        )
    }

    private static func validateFinalTotals(
        _ report: AtomicCollisionGeometryEvidenceReport
    ) throws {
        let counts = report.aggregateCounts
        guard counts.presets == 3,
              counts.presetQuantileGroups == 6,
              counts.variants == 24,
              counts.batchCount == 24,
              counts.semanticPairs == AtomicCollisionEvidencePairCounts(
                  total: 1_872,
                  tested: 1_512,
                  skipped: 360
              ),
              counts.rawBatchPairs == AtomicCollisionEvidencePairCounts(
                  total: 14_820,
                  tested: 11_340,
                  skipped: 3_480
              ),
              counts.rawSkipBasisCounts
                == AtomicCollisionGeometryEvidenceRawSkipBasisCounts(
                    semanticPolicy: 2_700,
                    intraSemantic: 780
                ),
              counts.rawSkipBasisCounts.total == counts.rawBatchPairs.skipped,
              !report.rawSkipEntriesSerialized,
              counts.pieceQueries == 11_340,
              counts.pieceClassifications.total == 11_340,
              counts.semanticClassifications.total == 1_512 else {
            throw AtomicCollisionGeometryEvidenceError.candidateContract(
                path: "report.aggregateCounts",
                reason: "final replay totals violate the accepted Phase 6B contract"
            )
        }
    }

    private static func enforceRequiredSeparation(
        _ report: AtomicCollisionGeometryEvidenceReport
    ) throws {
        for preset in report.presets {
            for quantile in preset.quantiles {
                for variant in quantile.variants {
                    for entry in variant.entries where entry.decision == "test" {
                        guard entry.aggregateClassification == "safe" else {
                            throw AtomicCollisionGeometryEvidenceError.requiredBindSeparationFailed(
                                preset: preset.preset,
                                quantile: quantile.quantile,
                                sectionCount: variant.sectionCount,
                                firstSemantic: entry.firstSemantic,
                                secondSemantic: entry.secondSemantic,
                                classification: entry.aggregateClassification ?? "missing"
                            )
                        }
                    }
                }
            }
        }
    }

    private static func pieceID(
        semanticIndex: Int,
        sectionIndex: Int
    ) -> CollisionSemanticID {
        CollisionSemanticID(rawValue: UInt32(semanticIndex * 4 + sectionIndex))
    }
}

private struct MutableClassificationCounts {
    var overlap = 0
    var contact = 0
    var safe = 0
    var uncertainty = 0

    var total: Int { overlap + contact + safe + uncertainty }

    var value: AtomicCollisionEvidenceClassificationCounts {
        AtomicCollisionEvidenceClassificationCounts(
            overlap: overlap,
            contact: contact,
            safe: safe,
            uncertainty: uncertainty
        )
    }

    @discardableResult
    mutating func add(_ classification: String) -> Bool {
        switch classification {
        case "overlap": overlap += 1
        case "contact": contact += 1
        case "safe": safe += 1
        case "uncertainty": uncertainty += 1
        default: return false
        }
        return true
    }

    mutating func add(_ counts: AtomicCollisionEvidenceClassificationCounts) {
        overlap += counts.overlap
        contact += counts.contact
        safe += counts.safe
        uncertainty += counts.uncertainty
    }
}
