import AtomicCollision
import Foundation

public enum AtomicCollisionGlobalMeshEvidenceConsumer {
    private struct ExactTranscriptRecord {
        let pair: TriangleOrdinalPair
        let classification: AtomicCollisionGlobalMeshClassification
    }

    private static let rawTranscriptEncoding =
        "atomic-collision-global-mesh/raw-aabb-pair-transcript-v1-le-u64"
    private static let exactTranscriptEncoding =
        "atomic-collision-global-mesh/exact-result-transcript-v1-le-u64-u8"

    public static func replay(
        meshData: Data,
        options: AtomicCollisionGlobalMeshEvidenceOptions = .default
    ) throws -> AtomicCollisionGlobalMeshEvidenceReport {
        let mesh: MeshSourceDocument
        do {
            mesh = try MeshSchemaV1.parse(meshData)
        } catch {
            throw AtomicCollisionGlobalMeshEvidenceError.meshInputRejected(
                errorDescription(error)
            )
        }
        let surfaces: [MeshSourceIndexedSurface]
        do {
            surfaces = try mesh.indexedSurfaces()
        } catch {
            throw AtomicCollisionGlobalMeshEvidenceError.meshInputRejected(
                "accepted values cannot reconstruct IndexedTriangleSurface: \(errorDescription(error))"
            )
        }
        guard !surfaces.isEmpty else {
            throw AtomicCollisionGlobalMeshEvidenceError.meshInputRejected(
                "accepted global mesh contains no presets"
            )
        }

        var reports: [AtomicCollisionGlobalMeshPresetReport] = []
        reports.reserveCapacity(surfaces.count)
        var acceptedUniverse: AtomicCollisionGlobalMeshPairUniverse?
        for indexed in surfaces {
            let evaluated = try evaluatePreset(
                preset: indexed.preset,
                assetID: indexed.assetID,
                recipeID: indexed.recipeID,
                surface: indexed.surface
            )
            if let acceptedUniverse {
                guard evaluated.universe == acceptedUniverse else {
                    throw AtomicCollisionGlobalMeshEvidenceError.collisionQuery(
                        preset: indexed.preset,
                        reason: "shared topology produced a different global pair universe"
                    )
                }
            } else {
                acceptedUniverse = evaluated.universe
            }
            reports.append(evaluated.report)
        }
        guard let pairUniverse = acceptedUniverse else {
            throw AtomicCollisionGlobalMeshEvidenceError.meshInputRejected(
                "accepted global mesh did not produce a pair universe"
            )
        }
        let aggregate = try aggregateCounts(reports, pairUniverse: pairUniverse)
        try validateAggregate(
            aggregate,
            reports: reports,
            pairUniverse: pairUniverse
        )
        guard let meshSHA256 = AtomicCollisionEvidenceConsumer.sha256(meshData) else {
            throw AtomicCollisionGlobalMeshEvidenceError.sha256Unavailable
        }
        let truthValidated = aggregate.exactClassifications.uncertainty == 0
        let nonintersectionValidated = truthValidated
            && aggregate.exactClassifications.intersectingOrTouching == 0
        let report = AtomicCollisionGlobalMeshEvidenceReport(
            schemaVersion: 1,
            meshInput: AtomicCollisionMeshInputIdentity(
                byteCount: meshData.count,
                sha256: meshSHA256
            ),
            requireSeparated: options.requireSeparated,
            scope: AtomicCollisionGlobalMeshEvidenceScope(
                truthValidated: truthValidated,
                nonintersectionValidated: nonintersectionValidated,
                exactStaticTriangleQueriesExecuted: aggregate.exactQueryCount > 0
            ),
            resources: mesh.resources.map {
                AtomicCollisionMeshResourceIdentity(
                    logicalID: $0.logicalID,
                    fileName: $0.fileName,
                    byteCount: $0.byteCount,
                    sha256: $0.sha256
                )
            },
            topology: topologySummary(mesh.sharedTopology),
            triangleMembershipPartition: trianglePartitionSummary(
                mesh.triangleMembershipPartition.counts
            ),
            pairUniverse: pairUniverse,
            presets: reports,
            aggregateCounts: aggregate
        )
        if options.requireSeparated {
            try enforceRequiredSeparation(report.presets)
        }
        return report
    }

    public static func replay(
        meshURL: URL,
        options: AtomicCollisionGlobalMeshEvidenceOptions = .default
    ) throws -> AtomicCollisionGlobalMeshEvidenceReport {
        let data: Data
        do {
            data = try Data(contentsOf: meshURL)
        } catch {
            throw AtomicCollisionGlobalMeshEvidenceError.inputRead(
                path: meshURL.path,
                reason: error.localizedDescription
            )
        }
        return try replay(meshData: data, options: options)
    }

    @discardableResult
    public static func run(
        meshURL: URL,
        outputURL: URL,
        options: AtomicCollisionGlobalMeshEvidenceOptions = .default
    ) throws -> AtomicCollisionGlobalMeshEvidenceReport {
        try runPrepared(outputURL: outputURL, protectedInputs: [meshURL]) {
            try replay(meshURL: meshURL, options: options)
        }
    }

    public static func deterministicReportData(
        _ report: AtomicCollisionGlobalMeshEvidenceReport
    ) throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        do {
            var data = try encoder.encode(report)
            data.append(0x0A)
            return data
        } catch {
            throw AtomicCollisionGlobalMeshEvidenceError.reportEncoding(
                error.localizedDescription
            )
        }
    }

    public static func writeAtomically(
        _ report: AtomicCollisionGlobalMeshEvidenceReport,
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
            throw AtomicCollisionGlobalMeshEvidenceError.outputWrite(
                path: outputURL.path,
                reason: error.localizedDescription
            )
        }
    }

    public static func humanSummary(
        _ report: AtomicCollisionGlobalMeshEvidenceReport
    ) -> String {
        let counts = report.aggregateCounts
        let status = report.requireSeparated
            ? "GLOBAL BIND-SURFACE SEPARATION PASS"
            : "GLOBAL REPLAY COMPLETE"
        var lines = [
            "AtomicCollision \(status) · presets=\(counts.presets) · perSurface total=\(report.pairUniverse.totalUniquePairsIncludingDiagonal) different=\(report.pairUniverse.differentTrianglePairs) eligible=\(report.pairUniverse.eligibleDifferentTrianglePairs) · rawAABB=\(counts.rawAABBCandidateCount) eligibleAABB=\(counts.eligibleAABBCandidateCount) exact=\(counts.exactQueryCount) · eligible separated=\(counts.eligiblePairClassifications.separated) contact=\(counts.eligiblePairClassifications.intersectingOrTouching) uncertainty=\(counts.eligiblePairClassifications.uncertainty)"
        ]
        for preset in report.presets {
            lines.append(
                "\(preset.preset): rawAABB=\(preset.rawAABBCandidateCount) eligibleAABB=\(preset.eligibleAABBCandidateCount) exact=\(preset.exactQueryCount) separated=\(preset.eligiblePairClassifications.separated) contact=\(preset.eligiblePairClassifications.intersectingOrTouching) uncertainty=\(preset.eligiblePairClassifications.uncertainty) classification=\(preset.classification.rawValue)"
            )
        }
        return lines.joined(separator: "\n")
    }

    /// Tiny-surface seam. Production replay always obtains the surface from strict C3 parsing.
    static func evaluatePreset(
        preset: String,
        assetID: String,
        recipeID: String,
        surface: IndexedTriangleSurface
    ) throws -> (
        universe: AtomicCollisionGlobalMeshPairUniverse,
        report: AtomicCollisionGlobalMeshPresetReport
    ) {
        let broadphase: TriangleGlobalAABBReport
        do {
            broadphase = try TriangleAABBQueryIndex(surface: surface).globalReport()
        } catch {
            throw AtomicCollisionGlobalMeshEvidenceError.collisionQuery(
                preset: preset,
                reason: errorDescription(error)
            )
        }
        let partition = broadphase.pairPartition
        let universe = AtomicCollisionGlobalMeshPairUniverse(
            totalUniquePairsIncludingDiagonal: partition.totalUniquePairCount,
            differentTrianglePairs:
                partition.totalUniquePairCount - partition.sameTrianglePairCount,
            sameTrianglePairs: partition.sameTrianglePairCount,
            sharedSourceEdgePairs: partition.sharedSourceEdgePairCount,
            sharedSourceVertexPairs: partition.sharedSourceVertexPairCount,
            eligibleDifferentTrianglePairs: partition.eligibleRegionalPairCount
        )
        guard universe.totalUniquePairsIncludingDiagonal
                == universe.sameTrianglePairs
                    + universe.sharedSourceEdgePairs
                    + universe.sharedSourceVertexPairs
                    + universe.eligibleDifferentTrianglePairs,
              universe.differentTrianglePairs
                == universe.sharedSourceEdgePairs
                    + universe.sharedSourceVertexPairs
                    + universe.eligibleDifferentTrianglePairs else {
            throw AtomicCollisionGlobalMeshEvidenceError.collisionQuery(
                preset: preset,
                reason: "global pair partition does not conserve its universe"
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
        let rawPartition = AtomicCollisionGlobalMeshRawAABBPartition(
            sameTriangle: rawSame,
            sharedSourceEdge: rawEdge,
            sharedSourceVertex: rawVertex,
            eligible: rawEligible
        )
        guard rawPartition.total == broadphase.rawAABBCandidates.count,
              rawSame == universe.sameTrianglePairs,
              rawEdge == universe.sharedSourceEdgePairs,
              rawVertex == universe.sharedSourceVertexPairs,
              rawEligible == broadphase.eligibleAABBCandidates.count,
              rawEligible <= universe.eligibleDifferentTrianglePairs else {
            throw AtomicCollisionGlobalMeshEvidenceError.collisionQuery(
                preset: preset,
                reason: "raw global AABB candidates omit a same/source-adjacent pair or contradict the source-aware pair universe"
            )
        }
        let rawTranscript = try rawAABBCandidateTranscript(
            broadphase.rawAABBCandidates
        )

        var exactCounts = zeroClassifications
        var predicates = zeroPredicates
        var transcriptRecords: [ExactTranscriptRecord] = []
        transcriptRecords.reserveCapacity(broadphase.eligibleAABBCandidates.count)
        var nonSeparated: [AtomicCollisionGlobalMeshNonSeparatedRecord] = []
        for pair in broadphase.eligibleAABBCandidates {
            let result: StaticTrianglePairQueryResult
            do {
                result = try CollisionQueries.triangleTriangle(pair, in: surface)
            } catch {
                throw AtomicCollisionGlobalMeshEvidenceError.collisionQuery(
                    preset: preset,
                    reason: errorDescription(error)
                )
            }
            let classification = globalClassification(result.classification)
            add(classification, to: &exactCounts)
            transcriptRecords.append(ExactTranscriptRecord(
                pair: pair,
                classification: classification
            ))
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
            throw AtomicCollisionGlobalMeshEvidenceError.collisionQuery(
                preset: preset,
                reason: "exact classifications differ from eligible AABB candidates"
            )
        }
        let exactTranscript = try exactResultTranscript(transcriptRecords)
        let boundsDisjoint = universe.eligibleDifferentTrianglePairs
            - broadphase.eligibleAABBCandidates.count
        guard boundsDisjoint >= 0 else {
            throw AtomicCollisionGlobalMeshEvidenceError.collisionQuery(
                preset: preset,
                reason: "eligible AABB candidates exceed the global eligible universe"
            )
        }
        let eligibleCounts = AtomicCollisionGlobalMeshClassificationCounts(
            separated: boundsDisjoint + exactCounts.separated,
            intersectingOrTouching: exactCounts.intersectingOrTouching,
            uncertainty: exactCounts.uncertainty
        )
        guard eligibleCounts.total == universe.eligibleDifferentTrianglePairs else {
            throw AtomicCollisionGlobalMeshEvidenceError.collisionQuery(
                preset: preset,
                reason: "eligible classifications do not conserve the global universe"
            )
        }
        let classification = classification(eligibleCounts)
        let basis: AtomicCollisionGlobalMeshSeparationBasis? = classification == .separated
            ? (broadphase.eligibleAABBCandidates.isEmpty
                ? .boundsSeparated
                : .exactTestedSeparated)
            : nil
        let report = AtomicCollisionGlobalMeshPresetReport(
            preset: preset,
            assetID: assetID,
            recipeID: recipeID,
            rawAABBCandidateCount: broadphase.rawAABBCandidates.count,
            rawAABBPartition: rawPartition,
            rawAABBCandidateTranscript: rawTranscript,
            eligibleAABBCandidateCount: broadphase.eligibleAABBCandidates.count,
            boundsDisjointEligiblePairCount: boundsDisjoint,
            exactQueryCount: broadphase.eligibleAABBCandidates.count,
            exactResultTranscript: exactTranscript,
            exactClassifications: exactCounts,
            eligiblePairClassifications: eligibleCounts,
            predicateTotals: predicates,
            classification: classification,
            separationBasis: basis,
            nonSeparatedRecords: nonSeparated
        )
        return (universe, report)
    }

    static func classification(
        _ counts: AtomicCollisionGlobalMeshClassificationCounts
    ) -> AtomicCollisionGlobalMeshClassification {
        if counts.intersectingOrTouching > 0 { return .intersectingOrTouching }
        if counts.uncertainty > 0 { return .uncertainty }
        return .separated
    }

    static func enforceRequiredSeparation(
        _ reports: [AtomicCollisionGlobalMeshPresetReport]
    ) throws {
        for report in reports where report.classification != .separated {
            throw AtomicCollisionGlobalMeshEvidenceError.requiredSeparationFailed(
                preset: report.preset,
                classification: report.classification.rawValue
            )
        }
    }

    static func runPrepared(
        outputURL: URL,
        protectedInputs: [URL],
        replay: () throws -> AtomicCollisionGlobalMeshEvidenceReport
    ) throws -> AtomicCollisionGlobalMeshEvidenceReport {
        try prepareOutputDestination(outputURL, protectedInputs: protectedInputs)
        let report = try replay()
        try writeAtomically(report, to: outputURL)
        return report
    }

    private static func aggregateCounts(
        _ reports: [AtomicCollisionGlobalMeshPresetReport],
        pairUniverse: AtomicCollisionGlobalMeshPairUniverse
    ) throws -> AtomicCollisionGlobalMeshAggregateCounts {
        let totalUniverses = try multiplied(
            pairUniverse.totalUniquePairsIncludingDiagonal,
            reports.count,
            reason: "aggregate total pair universe exceeds Int capacity"
        )
        let totalEligible = try multiplied(
            pairUniverse.eligibleDifferentTrianglePairs,
            reports.count,
            reason: "aggregate eligible pair universe exceeds Int capacity"
        )
        var raw = 0
        var eligibleAABB = 0
        var boundsDisjoint = 0
        var exactQueries = 0
        var exact = zeroClassifications
        var eligible = zeroClassifications
        var predicates = zeroPredicates
        var surfaces = zeroClassifications
        var nonSeparated = 0
        var boundsSeparatedSurfaces = 0
        var exactSeparatedSurfaces = 0
        for report in reports {
            raw += report.rawAABBCandidateCount
            eligibleAABB += report.eligibleAABBCandidateCount
            boundsDisjoint += report.boundsDisjointEligiblePairCount
            exactQueries += report.exactQueryCount
            add(report.exactClassifications, to: &exact)
            add(report.eligiblePairClassifications, to: &eligible)
            add(report.predicateTotals, to: &predicates)
            add(report.classification, to: &surfaces)
            nonSeparated += report.nonSeparatedRecords.count
            switch report.separationBasis {
            case .boundsSeparated: boundsSeparatedSurfaces += 1
            case .exactTestedSeparated: exactSeparatedSurfaces += 1
            case nil: break
            }
        }
        return AtomicCollisionGlobalMeshAggregateCounts(
            presets: reports.count,
            pairUniverseInstances: reports.count,
            totalUniquePairsIncludingDiagonal: totalUniverses,
            eligibleDifferentTrianglePairs: totalEligible,
            rawAABBCandidateCount: raw,
            eligibleAABBCandidateCount: eligibleAABB,
            boundsDisjointEligiblePairCount: boundsDisjoint,
            exactQueryCount: exactQueries,
            exactClassifications: exact,
            eligiblePairClassifications: eligible,
            predicateTotals: predicates,
            surfaceClassifications: surfaces,
            nonSeparatedRecordCount: nonSeparated,
            boundsSeparatedSurfaceCount: boundsSeparatedSurfaces,
            exactTestedSeparatedSurfaceCount: exactSeparatedSurfaces
        )
    }

    private static func validateAggregate(
        _ aggregate: AtomicCollisionGlobalMeshAggregateCounts,
        reports: [AtomicCollisionGlobalMeshPresetReport],
        pairUniverse: AtomicCollisionGlobalMeshPairUniverse
    ) throws {
        guard aggregate.presets == reports.count,
              aggregate.pairUniverseInstances == reports.count,
              aggregate.exactQueryCount == aggregate.eligibleAABBCandidateCount,
              aggregate.exactClassifications.total == aggregate.exactQueryCount,
              aggregate.eligiblePairClassifications.total
                == aggregate.eligibleDifferentTrianglePairs,
              aggregate.boundsDisjointEligiblePairCount + aggregate.exactQueryCount
                == aggregate.eligibleDifferentTrianglePairs,
              aggregate.nonSeparatedRecordCount
                == aggregate.exactClassifications.intersectingOrTouching
                    + aggregate.exactClassifications.uncertainty,
              aggregate.surfaceClassifications.total == reports.count,
              aggregate.boundsSeparatedSurfaceCount
                    + aggregate.exactTestedSeparatedSurfaceCount
                == aggregate.surfaceClassifications.separated,
              reports.allSatisfy({ report in
                  report.rawAABBPartition.total == report.rawAABBCandidateCount
                      && report.eligiblePairClassifications.total
                        == pairUniverse.eligibleDifferentTrianglePairs
              }) else {
            throw AtomicCollisionGlobalMeshEvidenceError.collisionQuery(
                preset: "<aggregate>",
                reason: "global report totals violate pair/query conservation"
            )
        }
    }

    private static func topologySummary(
        _ topology: MeshSourceTopology
    ) -> AtomicCollisionMeshTopologySummary {
        AtomicCollisionMeshTopologySummary(
            topologyID: topology.topologyID,
            renderVertexCount: topology.renderVertexCount,
            sourceVertexCount: topology.sourceVertexCount,
            triangleCount: topology.triangleCount,
            renderTriangleIndexCount: topology.renderTriangleIndexCount,
            distinctReferencedSourceVertexCount:
                topology.distinctReferencedSourceVertexCount,
            extraRenderAliasCount: topology.extraRenderAliasCount,
            sourceAliasGroupCount: topology.sourceAliasGroupCount,
            renderIncidenceOneEdgeCount: topology.renderIncidenceOneEdgeCount,
            canonicalSourceEdgeCount: topology.canonicalSourceEdgeCount,
            sourceEdgeIncidenceTwoCount: topology.sourceEdgeIncidenceTwoCount
        )
    }

    private static func trianglePartitionSummary(
        _ counts: MeshSourceTrianglePartitionCounts
    ) -> AtomicCollisionMeshTrianglePartitionSummary {
        AtomicCollisionMeshTrianglePartitionSummary(
            singleSemanticCore: counts.singleSemanticCore,
            multiSemanticBoundary: counts.multiSemanticBoundary,
            mappedUnmappedBoundary: counts.mappedUnmappedBoundary,
            allUnmapped: counts.allUnmapped,
            total: counts.total
        )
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
            throw AtomicCollisionGlobalMeshEvidenceError.sha256Unavailable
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
            throw AtomicCollisionGlobalMeshEvidenceError.sha256Unavailable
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
            throw AtomicCollisionGlobalMeshEvidenceError.reportEncoding(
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

    private static func nonSeparatedRecord(
        _ result: StaticTrianglePairQueryResult,
        classification: AtomicCollisionGlobalMeshClassification,
        predicateTotals: AtomicCollisionMeshPredicateTotals
    ) -> AtomicCollisionGlobalMeshNonSeparatedRecord {
        let uncertainty: String?
        switch result.evidence {
        case .arithmeticInvariantFailure(let predicate):
            uncertainty = predicateName(predicate)
        case .exhaustiveClosedFeatureSeparation, .closedContact:
            uncertainty = nil
        }
        return AtomicCollisionGlobalMeshNonSeparatedRecord(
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

    private static func globalClassification(
        _ value: StaticTrianglePairClassification
    ) -> AtomicCollisionGlobalMeshClassification {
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
        _ classification: AtomicCollisionGlobalMeshClassification,
        to counts: inout AtomicCollisionGlobalMeshClassificationCounts
    ) {
        switch classification {
        case .separated:
            counts = AtomicCollisionGlobalMeshClassificationCounts(
                separated: counts.separated + 1,
                intersectingOrTouching: counts.intersectingOrTouching,
                uncertainty: counts.uncertainty
            )
        case .intersectingOrTouching:
            counts = AtomicCollisionGlobalMeshClassificationCounts(
                separated: counts.separated,
                intersectingOrTouching: counts.intersectingOrTouching + 1,
                uncertainty: counts.uncertainty
            )
        case .uncertainty:
            counts = AtomicCollisionGlobalMeshClassificationCounts(
                separated: counts.separated,
                intersectingOrTouching: counts.intersectingOrTouching,
                uncertainty: counts.uncertainty + 1
            )
        }
    }

    private static func add(
        _ source: AtomicCollisionGlobalMeshClassificationCounts,
        to destination: inout AtomicCollisionGlobalMeshClassificationCounts
    ) {
        destination = AtomicCollisionGlobalMeshClassificationCounts(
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

    private static var zeroClassifications: AtomicCollisionGlobalMeshClassificationCounts {
        AtomicCollisionGlobalMeshClassificationCounts(
            separated: 0,
            intersectingOrTouching: 0,
            uncertainty: 0
        )
    }

    private static var zeroPredicates: AtomicCollisionMeshPredicateTotals {
        AtomicCollisionMeshPredicateTotals(
            evaluations: 0,
            fastFilters: 0,
            exactFallbacks: 0
        )
    }

    private static func multiplied(
        _ first: Int,
        _ second: Int,
        reason: String
    ) throws -> Int {
        let result = first.multipliedReportingOverflow(by: second)
        guard !result.overflow else {
            throw AtomicCollisionGlobalMeshEvidenceError.collisionQuery(
                preset: "<aggregate>",
                reason: reason
            )
        }
        return result.partialValue
    }

    private static func prepareOutputDestination(
        _ outputURL: URL,
        protectedInputs: [URL]
    ) throws {
        let standardized = outputURL.standardizedFileURL
        guard outputURL.isFileURL,
              standardized.path != "/",
              !standardized.lastPathComponent.isEmpty else {
            throw AtomicCollisionGlobalMeshEvidenceError.outputWrite(
                path: outputURL.path,
                reason: "destination must name a non-root file URL"
            )
        }
        for inputURL in protectedInputs where aliases(outputURL, inputURL) {
            throw AtomicCollisionGlobalMeshEvidenceError.outputWrite(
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
            throw AtomicCollisionGlobalMeshEvidenceError.outputWrite(
                path: outputURL.path,
                reason: "destination is or resolves to a directory"
            )
        }
        guard exists else { return }
        do {
            try fileManager.removeItem(at: outputURL)
        } catch {
            throw AtomicCollisionGlobalMeshEvidenceError.staleOutputRemoval(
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
