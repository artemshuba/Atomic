import AtomicCollision
import Foundation

public enum AtomicCollisionMeshEvidenceConsumer {
    private struct ExactTranscriptRecord {
        let pair: TriangleOrdinalPair
        let classification: AtomicCollisionMeshSemanticClassification
    }

    private static let rawTranscriptEncoding =
        "atomic-collision-mesh/raw-aabb-pair-transcript-v1-le-u64"
    private static let exactTranscriptEncoding =
        "atomic-collision-mesh/exact-result-transcript-v1-le-u64-u8"

    public static func replay(
        meshData: Data,
        legacyData: Data,
        options: AtomicCollisionMeshEvidenceOptions = .default
    ) throws -> AtomicCollisionMeshEvidenceReport {
        let mesh: MeshSourceDocument
        do {
            mesh = try MeshSchemaV1.parse(meshData)
        } catch {
            throw AtomicCollisionMeshEvidenceError.meshInputRejected(errorDescription(error))
        }

        let legacy: SourceEvidenceDocument
        do {
            legacy = try ProducerSchemaV1.parse(legacyData)
        } catch {
            throw AtomicCollisionMeshEvidenceError.legacyInputRejected(errorDescription(error))
        }
        guard legacy.candidatePairPolicy.orderedSemantics == mesh.orderedSemantics else {
            throw AtomicCollisionMeshEvidenceError.legacyInputRejected(
                "candidate policy semantics do not match the accepted bind-mesh semantics"
            )
        }

        let surfaces: [MeshSourceIndexedSurface]
        do {
            surfaces = try mesh.indexedSurfaces()
        } catch {
            throw AtomicCollisionMeshEvidenceError.meshInputRejected(
                "accepted values cannot reconstruct IndexedTriangleSurface: \(errorDescription(error))"
            )
        }
        guard surfaces.count == mesh.presets.count else {
            throw AtomicCollisionMeshEvidenceError.meshInputRejected(
                "surface reconstruction changed the accepted preset count"
            )
        }

        let mappedCounts = mesh.semanticMembership.entries.map(\.renderVertexIndices.count)
        var presetReports: [AtomicCollisionMeshPresetReport] = []
        presetReports.reserveCapacity(surfaces.count)
        for indexed in surfaces {
            presetReports.append(try evaluatePreset(
                preset: indexed.preset,
                assetID: indexed.assetID,
                recipeID: indexed.recipeID,
                surface: indexed.surface,
                orderedSemantics: mesh.orderedSemantics,
                semanticIndexByRenderVertex:
                    mesh.semanticMembership.semanticIndexByRenderVertex,
                mappedRenderVertexCounts: mappedCounts,
                policy: legacy.candidatePairPolicy
            ))
        }

        let aggregate = aggregateCounts(presetReports)
        try validateAggregate(
            aggregate,
            presetCount: presetReports.count,
            policy: legacy.candidatePairPolicy
        )
        guard let meshSHA256 = AtomicCollisionEvidenceConsumer.sha256(meshData),
              let legacySHA256 = AtomicCollisionEvidenceConsumer.sha256(legacyData) else {
            throw AtomicCollisionMeshEvidenceError.sha256Unavailable
        }
        var policyData: Data
        do {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
            policyData = try encoder.encode(legacy.candidatePairPolicy)
            policyData.append(0x0A)
        } catch {
            throw AtomicCollisionMeshEvidenceError.reportEncoding(
                "could not encode accepted source policy: \(error.localizedDescription)"
            )
        }
        guard let policySHA256 = AtomicCollisionEvidenceConsumer.sha256(policyData) else {
            throw AtomicCollisionMeshEvidenceError.sha256Unavailable
        }

        let report = AtomicCollisionMeshEvidenceReport(
            schemaVersion: 1,
            meshInput: AtomicCollisionMeshInputIdentity(
                byteCount: meshData.count,
                sha256: meshSHA256
            ),
            legacyPolicyInput: AtomicCollisionMeshInputIdentity(
                byteCount: legacyData.count,
                sha256: legacySHA256
            ),
            sourcePolicyEncoding:
                "json-utf8-sorted-object-keys-no-whitespace-one-trailing-lf-v1",
            sourcePolicySHA256: policySHA256,
            requireSeparated: options.requireSeparated,
            scope: scope(
                exactQueryCount: aggregate.exactQueryCount,
                exactClassifications: aggregate.exactClassifications
            ),
            resources: mesh.resources.map {
                AtomicCollisionMeshResourceIdentity(
                    logicalID: $0.logicalID,
                    fileName: $0.fileName,
                    byteCount: $0.byteCount,
                    sha256: $0.sha256
                )
            },
            topology: AtomicCollisionMeshTopologySummary(
                topologyID: mesh.sharedTopology.topologyID,
                renderVertexCount: mesh.sharedTopology.renderVertexCount,
                sourceVertexCount: mesh.sharedTopology.sourceVertexCount,
                triangleCount: mesh.sharedTopology.triangleCount,
                renderTriangleIndexCount: mesh.sharedTopology.renderTriangleIndexCount,
                distinctReferencedSourceVertexCount:
                    mesh.sharedTopology.distinctReferencedSourceVertexCount,
                extraRenderAliasCount: mesh.sharedTopology.extraRenderAliasCount,
                sourceAliasGroupCount: mesh.sharedTopology.sourceAliasGroupCount,
                renderIncidenceOneEdgeCount:
                    mesh.sharedTopology.renderIncidenceOneEdgeCount,
                canonicalSourceEdgeCount: mesh.sharedTopology.canonicalSourceEdgeCount,
                sourceEdgeIncidenceTwoCount:
                    mesh.sharedTopology.sourceEdgeIncidenceTwoCount
            ),
            triangleMembershipPartition: AtomicCollisionMeshTrianglePartitionSummary(
                singleSemanticCore:
                    mesh.triangleMembershipPartition.counts.singleSemanticCore,
                multiSemanticBoundary:
                    mesh.triangleMembershipPartition.counts.multiSemanticBoundary,
                mappedUnmappedBoundary:
                    mesh.triangleMembershipPartition.counts.mappedUnmappedBoundary,
                allUnmapped: mesh.triangleMembershipPartition.counts.allUnmapped,
                total: mesh.triangleMembershipPartition.counts.total
            ),
            presets: presetReports,
            aggregateCounts: aggregate
        )
        if options.requireSeparated {
            try enforceRequiredSeparation(report.presets)
        }
        return report
    }

    public static func replay(
        meshURL: URL,
        legacyURL: URL,
        options: AtomicCollisionMeshEvidenceOptions = .default
    ) throws -> AtomicCollisionMeshEvidenceReport {
        let meshData = try read(url: meshURL, kind: "bind-mesh")
        let legacyData = try read(url: legacyURL, kind: "legacy-policy")
        return try replay(meshData: meshData, legacyData: legacyData, options: options)
    }

    /// Removes any previous destination before replay. A rejection therefore cannot leave a stale
    /// report that looks like the result of the current invocation.
    @discardableResult
    public static func run(
        meshURL: URL,
        legacyURL: URL,
        outputURL: URL,
        options: AtomicCollisionMeshEvidenceOptions = .default
    ) throws -> AtomicCollisionMeshEvidenceReport {
        try runPrepared(
            outputURL: outputURL,
            protectedInputs: [meshURL, legacyURL]
        ) {
            try replay(meshURL: meshURL, legacyURL: legacyURL, options: options)
        }
    }

    public static func deterministicReportData(
        _ report: AtomicCollisionMeshEvidenceReport
    ) throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        do {
            var data = try encoder.encode(report)
            data.append(0x0A)
            return data
        } catch {
            throw AtomicCollisionMeshEvidenceError.reportEncoding(error.localizedDescription)
        }
    }

    public static func writeAtomically(
        _ report: AtomicCollisionMeshEvidenceReport,
        to outputURL: URL
    ) throws {
        try prepareOutputDestination(outputURL, protectedInputs: [])
        let data = try deterministicReportData(report)
        do {
            try FileManager.default.createDirectory(
                at: outputURL.deletingLastPathComponent(),
                withIntermediateDirectories: true
            )
            try data.write(to: outputURL, options: .atomic)
        } catch {
            throw AtomicCollisionMeshEvidenceError.outputWrite(
                path: outputURL.path,
                reason: error.localizedDescription
            )
        }
    }

    public static func humanSummary(_ report: AtomicCollisionMeshEvidenceReport) -> String {
        let aggregate = report.aggregateCounts
        let status = report.requireSeparated
            ? "MAPPED REGIONAL BIND-SURFACE SEPARATION PASS"
            : "REPLAY COMPLETE"
        var lines = [
            "AtomicCollision bind-mesh \(status) · presets=\(aggregate.presets) · semantic=\(aggregate.semanticPolicies.total) tested=\(aggregate.semanticPolicies.tested) skipped=\(aggregate.semanticPolicies.skipped) · rawAABB=\(aggregate.rawAABBCandidateCount) eligibleAABB=\(aggregate.eligibleAABBCandidateCount) exact=\(aggregate.exactQueryCount) · semantic separated=\(aggregate.semanticClassifications.separated) contact=\(aggregate.semanticClassifications.intersectingOrTouching) uncertainty=\(aggregate.semanticClassifications.uncertainty) · basis bounds=\(aggregate.boundsSeparatedSemanticPairCount) exact=\(aggregate.exactTestedSeparatedSemanticPairCount)"
        ]
        for preset in report.presets {
            let classes = preset.semanticClassifications
            lines.append(
                "\(preset.preset): tested=\(preset.pairPolicyCounts.tested) rawAABB=\(preset.rawAABBCandidateCount) eligibleAABB=\(preset.eligibleAABBCandidateCount) exact=\(preset.exactQueryCount) separated=\(classes.separated) contact=\(classes.intersectingOrTouching) uncertainty=\(classes.uncertainty)"
            )
        }
        return lines.joined(separator: "\n")
    }

    /// Internal seam for exhaustive tiny-surface tests. Production replay always obtains every
    /// argument from the two independently validated producer documents above.
    static func evaluatePreset(
        preset: String,
        assetID: String,
        recipeID: String,
        surface: IndexedTriangleSurface,
        orderedSemantics: [String],
        semanticIndexByRenderVertex: [Int?],
        mappedRenderVertexCounts: [Int],
        policy: SourceCandidatePolicy
    ) throws -> AtomicCollisionMeshPresetReport {
        guard orderedSemantics == policy.orderedSemantics,
              orderedSemantics.count == mappedRenderVertexCounts.count,
              semanticIndexByRenderVertex.count == surface.positions.count else {
            throw AtomicCollisionMeshEvidenceError.collisionQuery(
                preset: preset,
                firstSemantic: "<regions>",
                secondSemantic: "<policy>",
                reason: "semantic regions and source policy do not share one ordered domain"
            )
        }
        let regions = try deriveRegions(
            surface: surface,
            semanticCount: orderedSemantics.count,
            semanticIndexByRenderVertex: semanticIndexByRenderVertex,
            preset: preset
        )
        let regionReports = orderedSemantics.indices.map { index in
            AtomicCollisionMeshRegionReport(
                semantic: orderedSemantics[index],
                mappedRenderVertexCount: mappedRenderVertexCounts[index],
                incidentTriangleCount: regions[index].count
            )
        }
        let index = TriangleAABBQueryIndex(surface: surface)
        var entries: [AtomicCollisionMeshPairEntry] = []
        entries.reserveCapacity(policy.rules.count)
        var tested = 0
        var skipped = 0
        var semanticCounts = zeroClassifications
        var rawCandidateCount = 0
        var eligibleCandidateCount = 0
        var exactQueryCount = 0
        var predicates = zeroPredicates

        for rule in policy.rules {
            guard let firstIndex = orderedSemantics.firstIndex(of: rule.firstSemantic),
                  let secondIndex = orderedSemantics.firstIndex(of: rule.secondSemantic) else {
                throw queryError(
                    preset: preset,
                    rule: rule,
                    reason: "accepted policy semantic is absent from the region domain"
                )
            }
            switch rule.decision {
            case "skip":
                guard rule.skipReason != nil else {
                    throw queryError(
                        preset: preset,
                        rule: rule,
                        reason: "accepted skip rule has no reason"
                    )
                }
                skipped += 1
                entries.append(AtomicCollisionMeshPairEntry(
                    firstSemantic: rule.firstSemantic,
                    secondSemantic: rule.secondSemantic,
                    decision: .skip,
                    skipReason: rule.skipReason,
                    testEvidence: nil
                ))
            case "test":
                guard rule.skipReason == nil else {
                    throw queryError(
                        preset: preset,
                        rule: rule,
                        reason: "accepted test rule unexpectedly has a skip reason"
                    )
                }
                tested += 1
                let evidence = try testEvidence(
                    preset: preset,
                    rule: rule,
                    surface: surface,
                    index: index,
                    firstRegion: regions[firstIndex],
                    secondRegion: regions[secondIndex]
                )
                add(evidence.semanticClassification, to: &semanticCounts)
                rawCandidateCount += evidence.rawAABBCandidateCount
                eligibleCandidateCount += evidence.eligibleAABBCandidateCount
                exactQueryCount += evidence.exactQueryCount
                add(evidence.predicateTotals, to: &predicates)
                entries.append(AtomicCollisionMeshPairEntry(
                    firstSemantic: rule.firstSemantic,
                    secondSemantic: rule.secondSemantic,
                    decision: .test,
                    skipReason: nil,
                    testEvidence: evidence
                ))
            default:
                throw queryError(
                    preset: preset,
                    rule: rule,
                    reason: "unknown accepted policy decision \(rule.decision)"
                )
            }
        }
        guard tested == policy.testPairCount,
              skipped == policy.skipPairCount,
              entries.count == policy.totalPairCount,
              semanticCounts.total == tested else {
            throw AtomicCollisionMeshEvidenceError.collisionQuery(
                preset: preset,
                firstSemantic: "<aggregate>",
                secondSemantic: "<aggregate>",
                reason: "pair evaluation totals differ from the accepted source policy"
            )
        }
        return AtomicCollisionMeshPresetReport(
            preset: preset,
            assetID: assetID,
            recipeID: recipeID,
            regions: regionReports,
            entries: entries,
            pairPolicyCounts: AtomicCollisionEvidencePairCounts(
                total: entries.count,
                tested: tested,
                skipped: skipped
            ),
            semanticClassifications: semanticCounts,
            rawAABBCandidateCount: rawCandidateCount,
            eligibleAABBCandidateCount: eligibleCandidateCount,
            exactQueryCount: exactQueryCount,
            predicateTotals: predicates
        )
    }

    static func semanticClassification(
        _ counts: AtomicCollisionMeshClassificationCounts
    ) -> AtomicCollisionMeshSemanticClassification {
        if counts.intersectingOrTouching > 0 { return .intersectingOrTouching }
        if counts.uncertainty > 0 { return .uncertainty }
        return .separated
    }

    static func scope(
        exactQueryCount: Int,
        exactClassifications: AtomicCollisionMeshClassificationCounts
    ) -> AtomicCollisionMeshEvidenceScope {
        AtomicCollisionMeshEvidenceScope(
            enabledPolicyMappedRegionalBindSurfaceStaticBooleanTruthValidated:
                exactClassifications.uncertainty == 0,
            exactStaticTriangleQueriesExecuted: exactQueryCount > 0
        )
    }

    private static func testEvidence(
        preset: String,
        rule: SourceCandidateRule,
        surface: IndexedTriangleSurface,
        index: TriangleAABBQueryIndex,
        firstRegion: [Int],
        secondRegion: [Int]
    ) throws -> AtomicCollisionMeshTestEvidence {
        let broadphase: TriangleRegionAABBReport
        do {
            broadphase = try index.report(
                firstRegion: firstRegion,
                secondRegion: secondRegion
            )
        } catch {
            throw queryError(preset: preset, rule: rule, reason: errorDescription(error))
        }
        let partition = broadphase.pairPartition
        guard partition.totalUniquePairCount
                == partition.sameTrianglePairCount
                    + partition.sharedSourceEdgePairCount
                    + partition.sharedSourceVertexPairCount
                    + partition.eligibleRegionalPairCount else {
            throw queryError(
                preset: preset,
                rule: rule,
                reason: "C2 regional pair partition does not conserve its universe"
            )
        }

        var rawSame = 0
        var rawEdge = 0
        var rawVertex = 0
        var rawEligible = 0
        for pair in broadphase.rawAABBCandidates {
            if pair.low == pair.high {
                rawSame += 1
                continue
            }
            let shared = sharedSourceIDCount(
                surface.triangles[pair.low].sourceVertexIDs,
                surface.triangles[pair.high].sourceVertexIDs
            )
            if shared >= 2 {
                rawEdge += 1
            } else if shared == 1 {
                rawVertex += 1
            } else {
                rawEligible += 1
            }
        }
        guard rawEligible == broadphase.eligibleAABBCandidates.count,
              rawSame + rawEdge + rawVertex + rawEligible
                == broadphase.rawAABBCandidates.count,
              broadphase.eligibleAABBCandidates.allSatisfy({ candidate in
                  broadphase.rawAABBCandidates.binarySearch(candidate)
              }),
              rawSame <= partition.sameTrianglePairCount,
              rawEdge <= partition.sharedSourceEdgePairCount,
              rawVertex <= partition.sharedSourceVertexPairCount,
              rawEligible <= partition.eligibleRegionalPairCount else {
            throw queryError(
                preset: preset,
                rule: rule,
                reason: "C2 raw/eligible AABB candidates contradict the regional partition"
            )
        }

        let rawTranscript = try rawAABBCandidateTranscript(
            broadphase.rawAABBCandidates
        )
        var exactCounts = zeroClassifications
        var predicates = zeroPredicates
        var nonSeparated: [AtomicCollisionMeshNonSeparatedRecord] = []
        var exactTranscriptRecords: [ExactTranscriptRecord] = []
        exactTranscriptRecords.reserveCapacity(broadphase.eligibleAABBCandidates.count)
        for pair in broadphase.eligibleAABBCandidates {
            let result: StaticTrianglePairQueryResult
            do {
                result = try CollisionQueries.triangleTriangle(pair, in: surface)
            } catch {
                throw queryError(preset: preset, rule: rule, reason: errorDescription(error))
            }
            let classification = meshClassification(result.classification)
            exactTranscriptRecords.append(ExactTranscriptRecord(
                pair: pair,
                classification: classification
            ))
            add(classification, to: &exactCounts)
            let queryPredicates = predicateTotals(result.predicateSummary)
            add(queryPredicates, to: &predicates)
            if classification != .separated {
                nonSeparated.append(nonSeparatedRecord(
                    result,
                    classification: classification,
                    predicateTotals: queryPredicates
                ))
            }
        }
        guard exactCounts.total == broadphase.eligibleAABBCandidates.count else {
            throw queryError(
                preset: preset,
                rule: rule,
                reason: "C4 classification totals differ from eligible AABB candidates"
            )
        }
        let boundsDisjoint = partition.eligibleRegionalPairCount
            - broadphase.eligibleAABBCandidates.count
        guard boundsDisjoint >= 0 else {
            throw queryError(
                preset: preset,
                rule: rule,
                reason: "C2 returned more eligible AABB candidates than eligible regional pairs"
            )
        }
        let semantic = semanticClassification(exactCounts)
        let exactTranscript = try exactResultTranscript(exactTranscriptRecords)
        let basis: AtomicCollisionMeshSeparationBasis? = semantic == .separated
            ? (broadphase.eligibleAABBCandidates.isEmpty
                ? .boundsSeparated
                : .exactTestedSeparated)
            : nil
        return AtomicCollisionMeshTestEvidence(
            firstRegionTriangleCount: broadphase.firstTriangleOrdinals.count,
            secondRegionTriangleCount: broadphase.secondTriangleOrdinals.count,
            pairPartition: AtomicCollisionMeshPairPartitionCounts(
                totalUniqueRegionalPairs: partition.totalUniquePairCount,
                sameTrianglePairs: partition.sameTrianglePairCount,
                sharedSourceEdgePairs: partition.sharedSourceEdgePairCount,
                sharedSourceVertexPairs: partition.sharedSourceVertexPairCount,
                eligibleRegionalPairs: partition.eligibleRegionalPairCount
            ),
            rawAABBCandidateCount: broadphase.rawAABBCandidates.count,
            rawAABBCandidateTranscript: rawTranscript,
            rawAABBExclusions: AtomicCollisionMeshRawAABBExclusionCounts(
                sameTriangle: rawSame,
                sharedSourceEdge: rawEdge,
                sharedSourceVertex: rawVertex,
                eligible: rawEligible
            ),
            eligibleAABBCandidateCount: broadphase.eligibleAABBCandidates.count,
            boundsDisjointEligiblePairCount: boundsDisjoint,
            exactQueryCount: broadphase.eligibleAABBCandidates.count,
            exactResultTranscript: exactTranscript,
            exactClassifications: exactCounts,
            predicateTotals: predicates,
            semanticClassification: semantic,
            separationBasis: basis,
            nonSeparatedRecords: nonSeparated
        )
    }

    private static func deriveRegions(
        surface: IndexedTriangleSurface,
        semanticCount: Int,
        semanticIndexByRenderVertex: [Int?],
        preset: String
    ) throws -> [[Int]] {
        var regions = Array(repeating: [Int](), count: semanticCount)
        for triangle in surface.triangles {
            var incident: [Int] = []
            for corner in 0..<3 {
                let renderVertex = triangle.renderVertexIndices[corner]
                guard renderVertex >= 0, renderVertex < semanticIndexByRenderVertex.count else {
                    throw AtomicCollisionMeshEvidenceError.collisionQuery(
                        preset: preset,
                        firstSemantic: "<regions>",
                        secondSemantic: "<topology>",
                        reason: "triangle references a vertex outside semantic membership"
                    )
                }
                guard let semantic = semanticIndexByRenderVertex[renderVertex] else { continue }
                guard semantic >= 0, semantic < semanticCount else {
                    throw AtomicCollisionMeshEvidenceError.collisionQuery(
                        preset: preset,
                        firstSemantic: "<regions>",
                        secondSemantic: "<membership>",
                        reason: "render vertex carries an out-of-domain semantic index"
                    )
                }
                if !incident.contains(semantic) { incident.append(semantic) }
            }
            for semantic in incident { regions[semantic].append(triangle.ordinal) }
        }
        return regions
    }

    private static func aggregateCounts(
        _ reports: [AtomicCollisionMeshPresetReport]
    ) -> AtomicCollisionMeshAggregateCounts {
        var policies = AtomicCollisionEvidencePairCounts(total: 0, tested: 0, skipped: 0)
        var semantic = zeroClassifications
        var exact = zeroClassifications
        var raw = 0
        var eligible = 0
        var exactQueries = 0
        var predicates = zeroPredicates
        var nonSeparated = 0
        var boundsSeparated = 0
        var exactSeparated = 0
        for report in reports {
            policies = AtomicCollisionEvidencePairCounts(
                total: policies.total + report.pairPolicyCounts.total,
                tested: policies.tested + report.pairPolicyCounts.tested,
                skipped: policies.skipped + report.pairPolicyCounts.skipped
            )
            add(report.semanticClassifications, to: &semantic)
            raw += report.rawAABBCandidateCount
            eligible += report.eligibleAABBCandidateCount
            exactQueries += report.exactQueryCount
            add(report.predicateTotals, to: &predicates)
            for entry in report.entries {
                guard let evidence = entry.testEvidence else { continue }
                add(evidence.exactClassifications, to: &exact)
                nonSeparated += evidence.nonSeparatedRecords.count
                switch evidence.separationBasis {
                case .boundsSeparated: boundsSeparated += 1
                case .exactTestedSeparated: exactSeparated += 1
                case nil: break
                }
            }
        }
        return AtomicCollisionMeshAggregateCounts(
            presets: reports.count,
            semanticPolicies: policies,
            semanticClassifications: semantic,
            rawAABBCandidateCount: raw,
            eligibleAABBCandidateCount: eligible,
            exactQueryCount: exactQueries,
            exactClassifications: exact,
            predicateTotals: predicates,
            nonSeparatedRecordCount: nonSeparated,
            boundsSeparatedSemanticPairCount: boundsSeparated,
            exactTestedSeparatedSemanticPairCount: exactSeparated
        )
    }

    private static func validateAggregate(
        _ aggregate: AtomicCollisionMeshAggregateCounts,
        presetCount: Int,
        policy: SourceCandidatePolicy
    ) throws {
        guard aggregate.presets == presetCount,
              aggregate.semanticPolicies.total == policy.totalPairCount * presetCount,
              aggregate.semanticPolicies.tested == policy.testPairCount * presetCount,
              aggregate.semanticPolicies.skipped == policy.skipPairCount * presetCount,
              aggregate.semanticClassifications.total
                == aggregate.semanticPolicies.tested,
              aggregate.exactClassifications.total == aggregate.exactQueryCount,
              aggregate.eligibleAABBCandidateCount == aggregate.exactQueryCount,
              aggregate.nonSeparatedRecordCount
                == aggregate.exactClassifications.intersectingOrTouching
                    + aggregate.exactClassifications.uncertainty,
              aggregate.boundsSeparatedSemanticPairCount
                    + aggregate.exactTestedSeparatedSemanticPairCount
                == aggregate.semanticClassifications.separated else {
            throw AtomicCollisionMeshEvidenceError.collisionQuery(
                preset: "<aggregate>",
                firstSemantic: "<aggregate>",
                secondSemantic: "<aggregate>",
                reason: "final report totals violate the accepted policy/query conservation rules"
            )
        }
    }

    static func enforceRequiredSeparation(
        _ presets: [AtomicCollisionMeshPresetReport]
    ) throws {
        for preset in presets {
            for entry in preset.entries {
                guard let evidence = entry.testEvidence,
                      evidence.semanticClassification != .separated else { continue }
                throw AtomicCollisionMeshEvidenceError.requiredSeparationFailed(
                    preset: preset.preset,
                    firstSemantic: entry.firstSemantic,
                    secondSemantic: entry.secondSemantic,
                    classification: evidence.semanticClassification.rawValue
                )
            }
        }
    }

    static func runPrepared(
        outputURL: URL,
        protectedInputs: [URL],
        replay: () throws -> AtomicCollisionMeshEvidenceReport
    ) throws -> AtomicCollisionMeshEvidenceReport {
        try prepareOutputDestination(outputURL, protectedInputs: protectedInputs)
        let report = try replay()
        try writeAtomically(report, to: outputURL)
        return report
    }

    private static func nonSeparatedRecord(
        _ result: StaticTrianglePairQueryResult,
        classification: AtomicCollisionMeshSemanticClassification,
        predicateTotals: AtomicCollisionMeshPredicateTotals
    ) -> AtomicCollisionMeshNonSeparatedRecord {
        let uncertainty: String?
        switch result.evidence {
        case .arithmeticInvariantFailure(let predicate):
            uncertainty = predicateName(predicate)
        case .exhaustiveClosedFeatureSeparation, .closedContact:
            uncertainty = nil
        }
        return AtomicCollisionMeshNonSeparatedRecord(
            firstTriangleOrdinal: result.pair.low,
            secondTriangleOrdinal: result.pair.high,
            classification: classification,
            firstPrimitiveDimension: result.firstPrimitiveDimension.map(dimensionName),
            secondPrimitiveDimension: result.secondPrimitiveDimension.map(dimensionName),
            contactWitness: result.contactWitness.map(contactWitness),
            uncertaintyPredicate: uncertainty,
            predicateTotals: predicateTotals
        )
    }

    private static func contactWitness(
        _ witness: StaticTriangleContactWitness
    ) -> AtomicCollisionMeshContactWitnessEvidence {
        AtomicCollisionMeshContactWitnessEvidence(
            kind: contactKindName(witness.kind),
            firstFeature: featureEvidence(witness.firstFeature),
            secondFeature: featureEvidence(witness.secondFeature)
        )
    }

    private static func featureEvidence(
        _ reference: StaticTriangleFeatureReference
    ) -> AtomicCollisionMeshFeatureEvidence {
        switch reference.feature {
        case .vertex(let corner):
            return AtomicCollisionMeshFeatureEvidence(
                triangleOrdinal: reference.triangleOrdinal,
                kind: "vertex",
                firstCorner: corner,
                secondCorner: nil
            )
        case .edge(let first, let second):
            return AtomicCollisionMeshFeatureEvidence(
                triangleOrdinal: reference.triangleOrdinal,
                kind: "edge",
                firstCorner: first,
                secondCorner: second
            )
        case .face:
            return AtomicCollisionMeshFeatureEvidence(
                triangleOrdinal: reference.triangleOrdinal,
                kind: "face",
                firstCorner: nil,
                secondCorner: nil
            )
        }
    }

    private static func meshClassification(
        _ value: StaticTrianglePairClassification
    ) -> AtomicCollisionMeshSemanticClassification {
        switch value {
        case .separated: return .separated
        case .intersectingOrTouching: return .intersectingOrTouching
        case .uncertainty: return .uncertainty
        }
    }

    private static func dimensionName(_ value: TrianglePrimitiveDimension) -> String {
        switch value {
        case .point: return "point"
        case .segment: return "segment"
        case .area: return "area"
        }
    }

    private static func contactKindName(_ value: StaticTriangleContactKind) -> String {
        switch value {
        case .coincidentPoints: return "coincidentPoints"
        case .pointOnSegment: return "pointOnSegment"
        case .pointOnArea: return "pointOnArea"
        case .segmentSegment: return "segmentSegment"
        case .segmentThroughArea: return "segmentThroughArea"
        }
    }

    private static func predicateName(_ value: StaticTrianglePredicateKind) -> String {
        switch value {
        case .orientation2D: return "orientation2D"
        case .orientation3D: return "orientation3D"
        }
    }

    private static func predicateTotals(
        _ value: StaticTrianglePredicateSummary
    ) -> AtomicCollisionMeshPredicateTotals {
        AtomicCollisionMeshPredicateTotals(
            evaluations: value.evaluationCount,
            fastFilters: value.fastFilterCount,
            exactFallbacks: value.exactFallbackCount
        )
    }

    private static func sharedSourceIDCount(
        _ first: SIMD3<Int>,
        _ second: SIMD3<Int>
    ) -> Int {
        var count = 0
        for firstCorner in 0..<3 {
            for secondCorner in 0..<3 where first[firstCorner] == second[secondCorner] {
                count += 1
            }
        }
        return count
    }

    private static func add(
        _ classification: AtomicCollisionMeshSemanticClassification,
        to counts: inout AtomicCollisionMeshClassificationCounts
    ) {
        switch classification {
        case .separated:
            counts = AtomicCollisionMeshClassificationCounts(
                separated: counts.separated + 1,
                intersectingOrTouching: counts.intersectingOrTouching,
                uncertainty: counts.uncertainty
            )
        case .intersectingOrTouching:
            counts = AtomicCollisionMeshClassificationCounts(
                separated: counts.separated,
                intersectingOrTouching: counts.intersectingOrTouching + 1,
                uncertainty: counts.uncertainty
            )
        case .uncertainty:
            counts = AtomicCollisionMeshClassificationCounts(
                separated: counts.separated,
                intersectingOrTouching: counts.intersectingOrTouching,
                uncertainty: counts.uncertainty + 1
            )
        }
    }

    private static func add(
        _ source: AtomicCollisionMeshClassificationCounts,
        to destination: inout AtomicCollisionMeshClassificationCounts
    ) {
        destination = AtomicCollisionMeshClassificationCounts(
            separated: destination.separated + source.separated,
            intersectingOrTouching:
                destination.intersectingOrTouching + source.intersectingOrTouching,
            uncertainty: destination.uncertainty + source.uncertainty
        )
    }

    private static func add(
        _ source: AtomicCollisionMeshPredicateTotals,
        to destination: inout AtomicCollisionMeshPredicateTotals
    ) {
        destination = AtomicCollisionMeshPredicateTotals(
            evaluations: destination.evaluations + source.evaluations,
            fastFilters: destination.fastFilters + source.fastFilters,
            exactFallbacks: destination.exactFallbacks + source.exactFallbacks
        )
    }

    private static var zeroClassifications: AtomicCollisionMeshClassificationCounts {
        AtomicCollisionMeshClassificationCounts(
            separated: 0,
            intersectingOrTouching: 0,
            uncertainty: 0
        )
    }

    private static var zeroPredicates: AtomicCollisionMeshPredicateTotals {
        AtomicCollisionMeshPredicateTotals(evaluations: 0, fastFilters: 0, exactFallbacks: 0)
    }

    private static func rawAABBCandidateTranscript(
        _ pairs: [TriangleOrdinalPair]
    ) throws -> AtomicCollisionMeshTranscriptDigest {
        var data = transcriptPrefix(
            encoding: rawTranscriptEncoding,
            recordCount: pairs.count
        )
        for pair in pairs {
            try appendOrdinal(pair.low, to: &data)
            try appendOrdinal(pair.high, to: &data)
        }
        guard let sha256 = AtomicCollisionEvidenceConsumer.sha256(data) else {
            throw AtomicCollisionMeshEvidenceError.sha256Unavailable
        }
        return AtomicCollisionMeshTranscriptDigest(
            encoding: rawTranscriptEncoding,
            recordCount: pairs.count,
            sha256: sha256
        )
    }

    private static func exactResultTranscript(
        _ records: [ExactTranscriptRecord]
    ) throws -> AtomicCollisionMeshTranscriptDigest {
        var data = transcriptPrefix(
            encoding: exactTranscriptEncoding,
            recordCount: records.count
        )
        for record in records {
            try appendOrdinal(record.pair.low, to: &data)
            try appendOrdinal(record.pair.high, to: &data)
            switch record.classification {
            case .separated: data.append(0)
            case .intersectingOrTouching: data.append(1)
            case .uncertainty: data.append(2)
            }
        }
        guard let sha256 = AtomicCollisionEvidenceConsumer.sha256(data) else {
            throw AtomicCollisionMeshEvidenceError.sha256Unavailable
        }
        return AtomicCollisionMeshTranscriptDigest(
            encoding: exactTranscriptEncoding,
            recordCount: records.count,
            sha256: sha256
        )
    }

    private static func transcriptPrefix(
        encoding: String,
        recordCount: Int
    ) -> Data {
        var data = Data(encoding.utf8)
        data.append(0)
        appendLittleEndian(UInt64(recordCount), to: &data)
        return data
    }

    private static func appendOrdinal(_ ordinal: Int, to data: inout Data) throws {
        guard let value = UInt64(exactly: ordinal) else {
            throw AtomicCollisionMeshEvidenceError.reportEncoding(
                "negative or unrepresentable triangle ordinal in transcript"
            )
        }
        appendLittleEndian(value, to: &data)
    }

    private static func appendLittleEndian(_ value: UInt64, to data: inout Data) {
        for shift in stride(from: 0, through: 56, by: 8) {
            data.append(UInt8(truncatingIfNeeded: value >> UInt64(shift)))
        }
    }

    private static func queryError(
        preset: String,
        rule: SourceCandidateRule,
        reason: String
    ) -> AtomicCollisionMeshEvidenceError {
        .collisionQuery(
            preset: preset,
            firstSemantic: rule.firstSemantic,
            secondSemantic: rule.secondSemantic,
            reason: reason
        )
    }

    private static func read(url: URL, kind: String) throws -> Data {
        do {
            return try Data(contentsOf: url)
        } catch {
            throw AtomicCollisionMeshEvidenceError.inputRead(
                kind: kind,
                path: url.path,
                reason: error.localizedDescription
            )
        }
    }

    private static func prepareOutputDestination(
        _ outputURL: URL,
        protectedInputs: [URL]
    ) throws {
        let standardized = outputURL.standardizedFileURL
        guard outputURL.isFileURL,
              standardized.path != "/",
              !standardized.lastPathComponent.isEmpty else {
            throw AtomicCollisionMeshEvidenceError.outputWrite(
                path: outputURL.path,
                reason: "destination must name a non-root file URL"
            )
        }
        for inputURL in protectedInputs where aliases(outputURL, inputURL) {
            throw AtomicCollisionMeshEvidenceError.outputWrite(
                path: outputURL.path,
                reason: "destination aliases protected input \(inputURL.path)"
            )
        }

        let fileManager = FileManager.default
        var isDirectory = ObjCBool(false)
        let exists = fileManager.fileExists(
            atPath: outputURL.path,
            isDirectory: &isDirectory
        )
        let resolved = outputURL.resolvingSymlinksInPath()
        var resolvedIsDirectory = ObjCBool(false)
        let resolvedExists = fileManager.fileExists(
            atPath: resolved.path,
            isDirectory: &resolvedIsDirectory
        )
        guard !(exists && isDirectory.boolValue),
              !(resolvedExists && resolvedIsDirectory.boolValue) else {
            throw AtomicCollisionMeshEvidenceError.outputWrite(
                path: outputURL.path,
                reason: "destination is or resolves to a directory"
            )
        }
        guard exists else { return }
        do {
            try fileManager.removeItem(at: outputURL)
        } catch {
            throw AtomicCollisionMeshEvidenceError.staleOutputRemoval(
                path: outputURL.path,
                reason: error.localizedDescription
            )
        }
    }

    private static func aliases(_ first: URL, _ second: URL) -> Bool {
        let firstStandard = first.standardizedFileURL
        let secondStandard = second.standardizedFileURL
        if firstStandard.path == secondStandard.path { return true }
        if firstStandard.resolvingSymlinksInPath().path
            == secondStandard.resolvingSymlinksInPath().path {
            return true
        }
        let keys: Set<URLResourceKey> = [.fileResourceIdentifierKey]
        guard let firstID = try? first.resourceValues(forKeys: keys).fileResourceIdentifier,
              let secondID = try? second.resourceValues(forKeys: keys).fileResourceIdentifier else {
            return false
        }
        return firstID.isEqual(secondID)
    }

    private static func errorDescription(_ error: Error) -> String {
        (error as? LocalizedError)?.errorDescription ?? String(describing: error)
    }
}

private extension Array where Element == TriangleOrdinalPair {
    func binarySearch(_ target: TriangleOrdinalPair) -> Bool {
        var low = startIndex
        var high = endIndex
        while low < high {
            let middle = low + (high - low) / 2
            if self[middle] < target {
                low = middle + 1
            } else {
                high = middle
            }
        }
        return low < endIndex && self[low] == target
    }
}
