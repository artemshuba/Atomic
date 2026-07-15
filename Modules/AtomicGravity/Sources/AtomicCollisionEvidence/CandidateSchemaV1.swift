import Foundation

enum CandidateSchemaV1 {
    private enum Quantile: String, CaseIterable {
        case q1
        case p99

        var expectedCoverage: Double { self == .q1 ? 1 : 0.99 }
    }

    private static let sectionCounts = [2, 3, 4]
    private static let assignmentRule = "project-full-axis-clamp-0-1-floor-tN-v1"
    private static let outputOrder = "HumanoidCollisionCapsuleSemantic.allCases-then-sectionIndex"

    static func parse(
        _ data: Data,
        baseline: SourceEvidenceDocument
    ) throws -> CandidateSourceDocument {
        try JSONDuplicateKeyPreflight.validate(data)
        let raw: Any
        do {
            // Foundation preserves `-0.0` but loses the sign of the valid JSON integer token
            // `-0`. Normalize only that token outside strings after the grammar preflight so the
            // authoritative sign can still be checked against its recorded Double bit pattern.
            raw = try JSONSerialization.jsonObject(with: signPreservingFoundationData(data))
        } catch {
            throw AtomicCollisionEvidenceError.malformedJSON(error.localizedDescription)
        }
        let root = try ProducerSchemaV1.object(
            raw,
            path: "$",
            required: [
                "orderedPresets", "orderedSemantics", "presets", "requestedExperiments",
                "schemaVersion", "scope"
            ]
        )
        let schemaVersion = try ProducerSchemaV1.int(
            ProducerSchemaV1.member("schemaVersion", root, "$"),
            path: "$.schemaVersion"
        )
        try require(schemaVersion == 1, "$.schemaVersion", "expected exactly schema version 1")
        let orderedPresets = try canonicalStringArray(
            ProducerSchemaV1.member("orderedPresets", root, "$"),
            expected: ProducerSchemaV1.presets,
            path: "$.orderedPresets"
        )
        let orderedSemantics = try canonicalStringArray(
            ProducerSchemaV1.member("orderedSemantics", root, "$"),
            expected: ProducerSchemaV1.semantics,
            path: "$.orderedSemantics"
        )
        let requested = try parseRequestedExperiments(
            ProducerSchemaV1.member("requestedExperiments", root, "$"),
            path: "$.requestedExperiments"
        )
        let scope = try parseScope(
            ProducerSchemaV1.member("scope", root, "$"),
            path: "$.scope"
        )
        let rawPresets = try ProducerSchemaV1.array(
            ProducerSchemaV1.member("presets", root, "$"),
            path: "$.presets"
        )
        try require(
            rawPresets.count == ProducerSchemaV1.presets.count,
            "$.presets",
            "expected exactly three canonical presets"
        )
        try require(
            baseline.presets.count == ProducerSchemaV1.presets.count,
            "$.presets",
            "accepted baseline does not contain three canonical presets"
        )
        var presets: [CandidatePreset] = []
        presets.reserveCapacity(rawPresets.count)
        for index in rawPresets.indices {
            let path = "$.presets[\(index)]"
            presets.append(try parsePreset(
                rawPresets[index],
                expectedPreset: orderedPresets[index],
                baseline: baseline.presets[index],
                requested: requested,
                path: path
            ))
        }
        return CandidateSourceDocument(
            orderedPresets: orderedPresets,
            orderedSemantics: orderedSemantics,
            presets: presets,
            requestedExperiments: requested,
            schemaVersion: schemaVersion,
            scope: scope
        )
    }

    private static func parseRequestedExperiments(
        _ raw: Any,
        path: String
    ) throws -> CandidateRequestedExperiments {
        let object = try ProducerSchemaV1.object(
            raw,
            path: path,
            required: [
                "assignmentRule", "minimumSampleCountPerSection", "outputOrder",
                "p99CoverageQuantile", "q1CoverageQuantile", "radiusMargin", "sectionCounts"
            ]
        )
        let assignment = try ProducerSchemaV1.string(
            ProducerSchemaV1.member("assignmentRule", object, path),
            path: path + ".assignmentRule"
        )
        let minimum = try ProducerSchemaV1.int(
            ProducerSchemaV1.member("minimumSampleCountPerSection", object, path),
            path: path + ".minimumSampleCountPerSection"
        )
        let order = try ProducerSchemaV1.string(
            ProducerSchemaV1.member("outputOrder", object, path),
            path: path + ".outputOrder"
        )
        let p99 = try ProducerSchemaV1.doubleEvidence(
            ProducerSchemaV1.member("p99CoverageQuantile", object, path),
            path: path + ".p99CoverageQuantile"
        )
        let q1 = try ProducerSchemaV1.doubleEvidence(
            ProducerSchemaV1.member("q1CoverageQuantile", object, path),
            path: path + ".q1CoverageQuantile"
        )
        let margin = try ProducerSchemaV1.floatEvidence(
            ProducerSchemaV1.member("radiusMargin", object, path),
            path: path + ".radiusMargin"
        )
        let rawCounts = try ProducerSchemaV1.array(
            ProducerSchemaV1.member("sectionCounts", object, path),
            path: path + ".sectionCounts"
        )
        let counts = try rawCounts.enumerated().map {
            try ProducerSchemaV1.int($0.element, path: "\(path).sectionCounts[\($0.offset)]")
        }
        try require(assignment == assignmentRule, path + ".assignmentRule", "unexpected assignment rule")
        try require(minimum == 3, path + ".minimumSampleCountPerSection", "must equal 3")
        try require(order == outputOrder, path + ".outputOrder", "unexpected output order")
        try require(p99 == DoubleEvidence(0.99), path + ".p99CoverageQuantile", "must bit-match 0.99")
        try require(q1 == DoubleEvidence(1), path + ".q1CoverageQuantile", "must bit-match 1")
        try require(margin == FloatEvidence(0.005), path + ".radiusMargin", "must bit-match 0.005 Float")
        try require(counts == sectionCounts, path + ".sectionCounts", "must equal ordered [2, 3, 4]")
        return CandidateRequestedExperiments(
            assignmentRule: assignment,
            minimumSampleCountPerSection: minimum,
            outputOrder: order,
            p99CoverageQuantile: p99,
            q1CoverageQuantile: q1,
            radiusMargin: margin,
            sectionCounts: counts
        )
    }

    private static func parseScope(_ raw: Any, path: String) throws -> CandidateSourceScope {
        let object = try ProducerSchemaV1.object(
            raw,
            path: path,
            required: [
                "bindPiecewiseProfilesValidated", "claims", "deterministicMembershipValidated",
                "uniformAxialBoundsValidated"
            ]
        )
        let bind = try requiredTrue("bindPiecewiseProfilesValidated", in: object, path: path)
        let membership = try requiredTrue("deterministicMembershipValidated", in: object, path: path)
        let axial = try requiredTrue("uniformAxialBoundsValidated", in: object, path: path)
        let claimsPath = path + ".claims"
        let claimsObject = try ProducerSchemaV1.object(
            ProducerSchemaV1.member("claims", object, path),
            path: claimsPath,
            required: [
                "atomicCollisionQueryValidated", "candidatePairPolicyModified",
                "collisionFreeSeparationValidated", "continuousCollisionDetectionValidated",
                "globalCoverageValidated", "meshCoverageValidated",
                "posedBindRealizationValidated", "posedMotionValidated",
                "projectionValidated", "responseOrProjectionValidated", "responseValidated",
                "winnerSelected"
            ]
        )
        let atomic = try requiredFalse("atomicCollisionQueryValidated", in: claimsObject, path: claimsPath)
        let policy = try requiredFalse("candidatePairPolicyModified", in: claimsObject, path: claimsPath)
        let separated = try requiredFalse("collisionFreeSeparationValidated", in: claimsObject, path: claimsPath)
        let ccd = try requiredFalse("continuousCollisionDetectionValidated", in: claimsObject, path: claimsPath)
        let global = try requiredFalse("globalCoverageValidated", in: claimsObject, path: claimsPath)
        let mesh = try requiredFalse("meshCoverageValidated", in: claimsObject, path: claimsPath)
        let posedBind = try requiredFalse("posedBindRealizationValidated", in: claimsObject, path: claimsPath)
        let posedMotion = try requiredFalse("posedMotionValidated", in: claimsObject, path: claimsPath)
        let projection = try requiredFalse("projectionValidated", in: claimsObject, path: claimsPath)
        let responseOrProjection = try requiredFalse("responseOrProjectionValidated", in: claimsObject, path: claimsPath)
        let response = try requiredFalse("responseValidated", in: claimsObject, path: claimsPath)
        let winner = try requiredFalse("winnerSelected", in: claimsObject, path: claimsPath)
        return CandidateSourceScope(
            bindPiecewiseProfilesValidated: bind,
            deterministicMembershipValidated: membership,
            uniformAxialBoundsValidated: axial,
            claims: CandidateSourceScopeClaims(
                atomicCollisionQueryValidated: atomic,
                candidatePairPolicyModified: policy,
                collisionFreeSeparationValidated: separated,
                continuousCollisionDetectionValidated: ccd,
                globalCoverageValidated: global,
                meshCoverageValidated: mesh,
                posedBindRealizationValidated: posedBind,
                posedMotionValidated: posedMotion,
                projectionValidated: projection,
                responseOrProjectionValidated: responseOrProjection,
                responseValidated: response,
                winnerSelected: winner
            )
        )
    }

    private static func parsePreset(
        _ raw: Any,
        expectedPreset: String,
        baseline: SourcePreset,
        requested: CandidateRequestedExperiments,
        path: String
    ) throws -> CandidatePreset {
        let object = try ProducerSchemaV1.object(
            raw,
            path: path,
            required: ["bindVertexCount", "experiments", "preset", "recipeID", "rigidHands"]
        )
        let preset = try ProducerSchemaV1.string(
            ProducerSchemaV1.member("preset", object, path),
            path: path + ".preset"
        )
        let recipeID = try ProducerSchemaV1.string(
            ProducerSchemaV1.member("recipeID", object, path),
            path: path + ".recipeID"
        )
        let bindVertexCount = try ProducerSchemaV1.int(
            ProducerSchemaV1.member("bindVertexCount", object, path),
            path: path + ".bindVertexCount"
        )
        try require(preset == expectedPreset, path + ".preset", "expected canonical preset \(expectedPreset)")
        try require(preset == baseline.preset, path + ".preset", "does not match accepted baseline")
        try require(recipeID == baseline.recipeID, path + ".recipeID", "does not match accepted baseline")
        try require(bindVertexCount == baseline.bindVertexCount, path + ".bindVertexCount", "does not match accepted baseline")

        let rawHands = try ProducerSchemaV1.array(
            ProducerSchemaV1.member("rigidHands", object, path),
            path: path + ".rigidHands"
        )
        try require(rawHands.count == 2, path + ".rigidHands", "expected wristL and wristR")
        var hands: [CandidateRigidHand] = []
        for (index, wrist) in ["wristL", "wristR"].enumerated() {
            let handPath = "\(path).rigidHands[\(index)]"
            let handObject = try ProducerSchemaV1.object(
                rawHands[index],
                path: handPath,
                required: ["sampleVertexIndices", "wrist"]
            )
            let actualWrist = try ProducerSchemaV1.string(
                ProducerSchemaV1.member("wrist", handObject, handPath),
                path: handPath + ".wrist"
            )
            let indices = try vertexIndices(
                ProducerSchemaV1.member("sampleVertexIndices", handObject, handPath),
                bindVertexCount: bindVertexCount,
                path: handPath + ".sampleVertexIndices"
            )
            try require(actualWrist == wrist, handPath + ".wrist", "expected \(wrist)")
            try require(
                baseline.rigidHandVertexCounts[index].wrist == wrist
                    && baseline.rigidHandVertexCounts[index].vertexCount == indices.count,
                handPath + ".sampleVertexIndices",
                "rigid-hand identity/count does not match accepted baseline"
            )
            hands.append(CandidateRigidHand(sampleVertexIndices: indices, wrist: actualWrist))
        }

        let rawExperiments = try ProducerSchemaV1.array(
            ProducerSchemaV1.member("experiments", object, path),
            path: path + ".experiments"
        )
        try require(
            rawExperiments.count == requested.sectionCounts.count,
            path + ".experiments",
            "expected exactly N=2,3,4 experiments"
        )
        var experiments: [CandidateExperiment] = []
        for (index, expectedN) in requested.sectionCounts.enumerated() {
            experiments.append(try parseExperiment(
                rawExperiments[index],
                expectedSectionCount: expectedN,
                baseline: baseline,
                hands: hands,
                requested: requested,
                path: "\(path).experiments[\(index)]"
            ))
        }
        guard let first = experiments.first else {
            throw AtomicCollisionEvidenceError.contract(path: path + ".experiments", reason: "missing experiments")
        }
        for (index, experiment) in experiments.enumerated().dropFirst() {
            try require(
                experiment.q1SourceSingleCapsules == first.q1SourceSingleCapsules,
                "\(path).experiments[\(index)].q1SourceSingleCapsules",
                "source-single q1 evidence must repeat bit-identically across N"
            )
            try require(
                experiment.p99SourceSingleCapsules == first.p99SourceSingleCapsules,
                "\(path).experiments[\(index)].p99SourceSingleCapsules",
                "source-single p99 evidence must repeat bit-identically across N"
            )
        }
        let firstUnions = membershipUnions(first)
        for (index, experiment) in experiments.enumerated().dropFirst() {
            try require(
                membershipUnions(experiment) == firstUnions,
                "\(path).experiments[\(index)].bindSections",
                "semantic membership unions must repeat exactly across N"
            )
        }
        return CandidatePreset(
            bindVertexCount: bindVertexCount,
            experiments: experiments,
            preset: preset,
            recipeID: recipeID,
            rigidHands: hands
        )
    }

    private static func parseExperiment(
        _ raw: Any,
        expectedSectionCount: Int,
        baseline: SourcePreset,
        hands: [CandidateRigidHand],
        requested: CandidateRequestedExperiments,
        path: String
    ) throws -> CandidateExperiment {
        let object = try ProducerSchemaV1.object(
            raw,
            path: path,
            required: [
                "bindSections", "p99SourceSingleCapsules", "q1SourceSingleCapsules", "sectionCount"
            ]
        )
        let sectionCount = try ProducerSchemaV1.int(
            ProducerSchemaV1.member("sectionCount", object, path),
            path: path + ".sectionCount"
        )
        try require(sectionCount == expectedSectionCount, path + ".sectionCount", "unexpected N/order")
        let q1Sources = try parseSourceSingles(
            ProducerSchemaV1.member("q1SourceSingleCapsules", object, path),
            quantile: .q1,
            baseline: baseline.q1,
            requested: requested,
            path: path + ".q1SourceSingleCapsules"
        )
        let p99Sources = try parseSourceSingles(
            ProducerSchemaV1.member("p99SourceSingleCapsules", object, path),
            quantile: .p99,
            baseline: baseline.p99,
            requested: requested,
            path: path + ".p99SourceSingleCapsules"
        )
        for index in ProducerSchemaV1.semantics.indices {
            try require(
                q1Sources[index].start == p99Sources[index].start
                    && q1Sources[index].end == p99Sources[index].end
                    && q1Sources[index].radiusEvidence.baseProvenance
                        == p99Sources[index].radiusEvidence.baseProvenance,
                "\(path).p99SourceSingleCapsules[\(index)]",
                "q1/p99 source endpoint/provenance mismatch"
            )
            try require(
                p99Sources[index].radius.value <= q1Sources[index].radius.value,
                "\(path).p99SourceSingleCapsules[\(index)].radius",
                "p99 source radius must not exceed q1"
            )
        }

        let rawSections = try ProducerSchemaV1.array(
            ProducerSchemaV1.member("bindSections", object, path),
            path: path + ".bindSections"
        )
        let expectedTotal = ProducerSchemaV1.semantics.count * sectionCount
        try require(rawSections.count == expectedTotal, path + ".bindSections", "expected exactly \(expectedTotal) sections")
        var sections: [CandidateBindSection] = []
        sections.reserveCapacity(expectedTotal)
        for semanticIndex in ProducerSchemaV1.semantics.indices {
            for sectionIndex in 0..<sectionCount {
                let flatIndex = semanticIndex * sectionCount + sectionIndex
                sections.append(try parseSection(
                    rawSections[flatIndex],
                    semanticIndex: semanticIndex,
                    sectionIndex: sectionIndex,
                    sectionCount: sectionCount,
                    q1Source: q1Sources[semanticIndex],
                    p99Source: p99Sources[semanticIndex],
                    baseline: baseline,
                    requested: requested,
                    path: "\(path).bindSections[\(flatIndex)]"
                ))
            }
        }

        var globalMembership: Set<Int> = []
        for semanticIndex in ProducerSchemaV1.semantics.indices {
            let range = (semanticIndex * sectionCount)..<((semanticIndex + 1) * sectionCount)
            let chain = Array(sections[range])
            let semanticPath = "\(path).bindSections[semantic=\(ProducerSchemaV1.semantics[semanticIndex])]"
            try require(chain.first?.start == q1Sources[semanticIndex].start, semanticPath, "first section must start at source-single start")
            try require(chain.last?.end == q1Sources[semanticIndex].end, semanticPath, "last section must end at source-single end")
            for index in 1..<chain.count {
                try require(chain[index - 1].end == chain[index].start, semanticPath, "adjacent local endpoints must match exactly")
                try require(chain[index - 1].bindEnd == chain[index].bindStart, semanticPath, "adjacent Double bind endpoints must bit-match")
            }
            try validateUniformAxialChain(
                chain,
                sourceStart: q1Sources[semanticIndex].start,
                path: semanticPath
            )
            let union = chain.flatMap(\.sampleVertexIndices)
            try require(Set(union).count == union.count, semanticPath, "section memberships must be disjoint")
            try require(
                union.count == q1Sources[semanticIndex].radiusEvidence.sampleCount
                    && union.count == p99Sources[semanticIndex].radiusEvidence.sampleCount,
                semanticPath,
                "section memberships must conserve source-single sample count"
            )
            for vertex in union {
                try require(globalMembership.insert(vertex).inserted, semanticPath, "memberships must be disjoint across semantics")
            }
            if semanticIndex == 5 || semanticIndex == 8 {
                let handIndex = semanticIndex == 5 ? 0 : 1
                try require(union.sorted() == hands[handIndex].sampleVertexIndices, semanticPath, "hand membership must equal rigidHands source")
            }
        }
        return CandidateExperiment(
            bindSections: sections,
            p99SourceSingleCapsules: p99Sources,
            q1SourceSingleCapsules: q1Sources,
            sectionCount: sectionCount
        )
    }

    private static func parseSourceSingles(
        _ raw: Any,
        quantile: Quantile,
        baseline: SourceProfile,
        requested: CandidateRequestedExperiments,
        path: String
    ) throws -> [CandidateSourceSingleCapsule] {
        let values = try ProducerSchemaV1.array(raw, path: path)
        try require(values.count == ProducerSchemaV1.semantics.count, path, "expected exactly 13 source-single capsules")
        var result: [CandidateSourceSingleCapsule] = []
        for index in values.indices {
            let itemPath = "\(path)[\(index)]"
            let object = try ProducerSchemaV1.object(
                values[index],
                path: itemPath,
                required: ["end", "radius", "radiusEvidence", "semantic", "start"]
            )
            let semantic = try ProducerSchemaV1.string(
                ProducerSchemaV1.member("semantic", object, itemPath),
                path: itemPath + ".semantic"
            )
            try require(semantic == ProducerSchemaV1.semantics[index], itemPath + ".semantic", "unexpected semantic/order")
            let start = try ProducerSchemaV1.parseEndpoint(
                ProducerSchemaV1.member("start", object, itemPath),
                path: itemPath + ".start"
            )
            let end = try ProducerSchemaV1.parseEndpoint(
                ProducerSchemaV1.member("end", object, itemPath),
                path: itemPath + ".end"
            )
            let radius = try ProducerSchemaV1.floatEvidence(
                ProducerSchemaV1.member("radius", object, itemPath),
                path: itemPath + ".radius"
            )
            let evidence = try parseSourceRadiusEvidence(
                ProducerSchemaV1.member("radiusEvidence", object, itemPath),
                quantile: quantile,
                requested: requested,
                path: itemPath + ".radiusEvidence"
            )
            try require(radius.value > 0, itemPath + ".radius", "must be positive")
            try require(
                Double(radius.value) >= Double(evidence.quantileDistanceUpperBound.value)
                    + Double(evidence.radiusMargin.value),
                itemPath + ".radius",
                "must cover selected bound plus margin in Double arithmetic"
            )
            let parsed = CandidateSourceSingleCapsule(
                end: end,
                radius: radius,
                radiusEvidence: evidence,
                semantic: semantic,
                start: start
            )
            try validateSourceSingle(parsed, against: baseline.descriptors[index], path: itemPath)
            result.append(parsed)
        }
        return result
    }

    private static func parseSourceRadiusEvidence(
        _ raw: Any,
        quantile: Quantile,
        requested: CandidateRequestedExperiments,
        path: String
    ) throws -> CandidateSourceRadiusEvidence {
        let object = try ProducerSchemaV1.object(
            raw,
            path: path,
            required: [
                "baseProvenance", "coverageQuantile", "maximumSampleDistanceUpperBound",
                "quantileDistanceUpperBound", "quantileRank", "radiusMargin", "sampleCount"
            ]
        )
        let count = try ProducerSchemaV1.int(ProducerSchemaV1.member("sampleCount", object, path), path: path + ".sampleCount")
        let rank = try ProducerSchemaV1.int(ProducerSchemaV1.member("quantileRank", object, path), path: path + ".quantileRank")
        let coverage = try ProducerSchemaV1.doubleEvidence(ProducerSchemaV1.member("coverageQuantile", object, path), path: path + ".coverageQuantile")
        let selected = try ProducerSchemaV1.floatEvidence(ProducerSchemaV1.member("quantileDistanceUpperBound", object, path), path: path + ".quantileDistanceUpperBound")
        let maximum = try ProducerSchemaV1.floatEvidence(ProducerSchemaV1.member("maximumSampleDistanceUpperBound", object, path), path: path + ".maximumSampleDistanceUpperBound")
        let margin = try ProducerSchemaV1.floatEvidence(ProducerSchemaV1.member("radiusMargin", object, path), path: path + ".radiusMargin")
        let expectedCoverage = quantile == .q1 ? requested.q1CoverageQuantile : requested.p99CoverageQuantile
        try require(count > 0, path + ".sampleCount", "must be positive")
        try require(coverage == expectedCoverage, path + ".coverageQuantile", "must match requested quantile exactly")
        try require(rank == quantileRank(coverage: coverage.value, count: count), path + ".quantileRank", "must equal ceil(coverage * sampleCount)")
        try require(selected.value >= 0, path + ".quantileDistanceUpperBound", "must be nonnegative")
        try require(maximum.value >= selected.value, path + ".maximumSampleDistanceUpperBound", "must be at least selected bound")
        try require(margin == requested.radiusMargin, path + ".radiusMargin", "must match requested margin exactly")
        if quantile == .q1 {
            try require(rank == count, path + ".quantileRank", "q1 rank must equal sample count")
            try require(selected == maximum, path + ".quantileDistanceUpperBound", "q1 selected bound must bit-match maximum")
        }
        return CandidateSourceRadiusEvidence(
            baseProvenance: try ProducerSchemaV1.parseProvenance(
                ProducerSchemaV1.member("baseProvenance", object, path),
                path: path + ".baseProvenance"
            ),
            coverageQuantile: coverage,
            maximumSampleDistanceUpperBound: maximum,
            quantileDistanceUpperBound: selected,
            quantileRank: rank,
            radiusMargin: margin,
            sampleCount: count
        )
    }

    private static func parseSection(
        _ raw: Any,
        semanticIndex: Int,
        sectionIndex: Int,
        sectionCount: Int,
        q1Source: CandidateSourceSingleCapsule,
        p99Source: CandidateSourceSingleCapsule,
        baseline: SourcePreset,
        requested: CandidateRequestedExperiments,
        path: String
    ) throws -> CandidateBindSection {
        let object = try ProducerSchemaV1.object(
            raw,
            path: path,
            required: [
                "baseProvenance", "bindEnd", "bindStart", "end", "normalizedEnd",
                "normalizedStart", "p99", "partitionVersion", "q1", "sampleVertexIndices",
                "sectionCount", "sectionIndex", "semantic", "start"
            ]
        )
        let semantic = try ProducerSchemaV1.string(ProducerSchemaV1.member("semantic", object, path), path: path + ".semantic")
        let actualCount = try ProducerSchemaV1.int(ProducerSchemaV1.member("sectionCount", object, path), path: path + ".sectionCount")
        let actualIndex = try ProducerSchemaV1.int(ProducerSchemaV1.member("sectionIndex", object, path), path: path + ".sectionIndex")
        let partitionVersion = try ProducerSchemaV1.int(ProducerSchemaV1.member("partitionVersion", object, path), path: path + ".partitionVersion")
        try require(semantic == ProducerSchemaV1.semantics[semanticIndex], path + ".semantic", "unexpected semantic/order")
        try require(actualCount == sectionCount, path + ".sectionCount", "must match enclosing N")
        try require(actualIndex == sectionIndex, path + ".sectionIndex", "must be contiguous 0..<N")
        try require(partitionVersion == 1, path + ".partitionVersion", "expected partition version 1")
        let provenance = try ProducerSchemaV1.parseProvenance(ProducerSchemaV1.member("baseProvenance", object, path), path: path + ".baseProvenance")
        try require(provenance == q1Source.radiusEvidence.baseProvenance, path + ".baseProvenance", "must match source-single provenance")
        let start = try ProducerSchemaV1.parseEndpoint(ProducerSchemaV1.member("start", object, path), path: path + ".start")
        let end = try ProducerSchemaV1.parseEndpoint(ProducerSchemaV1.member("end", object, path), path: path + ".end")
        let bindStart = try doubleVectorEvidence(ProducerSchemaV1.member("bindStart", object, path), path: path + ".bindStart")
        let bindEnd = try doubleVectorEvidence(ProducerSchemaV1.member("bindEnd", object, path), path: path + ".bindEnd")
        let normalizedStart = try ProducerSchemaV1.doubleEvidence(ProducerSchemaV1.member("normalizedStart", object, path), path: path + ".normalizedStart")
        let normalizedEnd = try ProducerSchemaV1.doubleEvidence(ProducerSchemaV1.member("normalizedEnd", object, path), path: path + ".normalizedEnd")
        try require(normalizedStart == DoubleEvidence(Double(sectionIndex) / Double(sectionCount)), path + ".normalizedStart", "must bit-match i/N")
        try require(normalizedEnd == DoubleEvidence(Double(sectionIndex + 1) / Double(sectionCount)), path + ".normalizedEnd", "must bit-match (i+1)/N")
        let membership = try vertexIndices(
            ProducerSchemaV1.member("sampleVertexIndices", object, path),
            bindVertexCount: baseline.bindVertexCount,
            path: path + ".sampleVertexIndices"
        )
        try require(membership.count >= requested.minimumSampleCountPerSection, path + ".sampleVertexIndices", "below minimum sample count per section")
        let q1 = try parseSectionEvidence(
            ProducerSchemaV1.member("q1", object, path),
            quantile: .q1,
            sampleCount: membership.count,
            sourceRadius: q1Source.radius,
            requested: requested,
            path: path + ".q1"
        )
        let p99 = try parseSectionEvidence(
            ProducerSchemaV1.member("p99", object, path),
            quantile: .p99,
            sampleCount: membership.count,
            sourceRadius: p99Source.radius,
            requested: requested,
            path: path + ".p99"
        )
        try require(p99.radius.value <= q1.radius.value, path + ".p99.radius", "p99 section radius must not exceed q1")
        try validateBindVector(bindStart, endpoint: start, transforms: baseline.posedBindQ1.jointTransforms, path: path + ".bindStart")
        try validateBindVector(bindEnd, endpoint: end, transforms: baseline.posedBindQ1.jointTransforms, path: path + ".bindEnd")
        return CandidateBindSection(
            baseProvenance: provenance,
            bindEnd: bindEnd,
            bindStart: bindStart,
            end: end,
            normalizedEnd: normalizedEnd,
            normalizedStart: normalizedStart,
            p99: p99,
            partitionVersion: partitionVersion,
            q1: q1,
            sampleVertexIndices: membership,
            sectionCount: actualCount,
            sectionIndex: actualIndex,
            semantic: semantic,
            start: start
        )
    }

    private static func parseSectionEvidence(
        _ raw: Any,
        quantile: Quantile,
        sampleCount: Int,
        sourceRadius: FloatEvidence,
        requested: CandidateRequestedExperiments,
        path: String
    ) throws -> CandidateSectionRadiusEvidence {
        let object = try ProducerSchemaV1.object(
            raw,
            path: path,
            required: [
                "coverageQuantile", "maximumSampleDistanceUpperBound",
                "quantileDistanceUpperBound", "quantileRank", "radius",
                "radiusDeltaFromSourceSingle", "radiusMargin", "sampleCount"
            ]
        )
        let count = try ProducerSchemaV1.int(ProducerSchemaV1.member("sampleCount", object, path), path: path + ".sampleCount")
        let coverage = try ProducerSchemaV1.doubleEvidence(ProducerSchemaV1.member("coverageQuantile", object, path), path: path + ".coverageQuantile")
        let rank = try ProducerSchemaV1.int(ProducerSchemaV1.member("quantileRank", object, path), path: path + ".quantileRank")
        let selected = try ProducerSchemaV1.floatEvidence(ProducerSchemaV1.member("quantileDistanceUpperBound", object, path), path: path + ".quantileDistanceUpperBound")
        let maximum = try ProducerSchemaV1.floatEvidence(ProducerSchemaV1.member("maximumSampleDistanceUpperBound", object, path), path: path + ".maximumSampleDistanceUpperBound")
        let margin = try ProducerSchemaV1.floatEvidence(ProducerSchemaV1.member("radiusMargin", object, path), path: path + ".radiusMargin")
        let radius = try ProducerSchemaV1.floatEvidence(ProducerSchemaV1.member("radius", object, path), path: path + ".radius")
        let delta = try ProducerSchemaV1.doubleEvidence(ProducerSchemaV1.member("radiusDeltaFromSourceSingle", object, path), path: path + ".radiusDeltaFromSourceSingle")
        let expectedCoverage = quantile == .q1 ? requested.q1CoverageQuantile : requested.p99CoverageQuantile
        try require(count == sampleCount, path + ".sampleCount", "must equal membership count")
        try require(coverage == expectedCoverage, path + ".coverageQuantile", "must match requested quantile exactly")
        try require(rank == quantileRank(coverage: coverage.value, count: count), path + ".quantileRank", "must equal ceil(coverage * sampleCount)")
        try require(selected.value >= 0, path + ".quantileDistanceUpperBound", "must be nonnegative")
        try require(maximum.value >= selected.value, path + ".maximumSampleDistanceUpperBound", "must be at least selected bound")
        try require(margin == requested.radiusMargin, path + ".radiusMargin", "must match requested margin exactly")
        if quantile == .q1 {
            try require(rank == count, path + ".quantileRank", "q1 rank must equal sample count")
            try require(selected == maximum, path + ".quantileDistanceUpperBound", "q1 selected bound must bit-match maximum")
        }
        let expectedRadius = minimalEnvelopeRadius(selected: selected.value, margin: margin.value)
        try require(radius.bitPattern == expectedRadius.bitPattern, path + ".radius", "must be the minimal Float envelope of selected bound plus margin")
        let expectedDelta = Double(radius.value) - Double(sourceRadius.value)
        try require(delta == DoubleEvidence(expectedDelta), path + ".radiusDeltaFromSourceSingle", "must bit-match Double(sectionRadius)-Double(sourceSingleRadius)")
        return CandidateSectionRadiusEvidence(
            coverageQuantile: coverage,
            maximumSampleDistanceUpperBound: maximum,
            quantileDistanceUpperBound: selected,
            quantileRank: rank,
            radius: radius,
            radiusDeltaFromSourceSingle: delta,
            radiusMargin: margin,
            sampleCount: count
        )
    }

    private static func validateSourceSingle(
        _ candidate: CandidateSourceSingleCapsule,
        against baseline: SourceDescriptor,
        path: String
    ) throws {
        let evidence = candidate.radiusEvidence
        let baselineEvidence = baseline.radiusEvidence
        try require(candidate.semantic == baseline.semantic, path + ".semantic", "does not match baseline")
        try require(candidate.start == baseline.start, path + ".start", "does not match baseline")
        try require(candidate.end == baseline.end, path + ".end", "does not match baseline")
        try require(candidate.radius == baseline.radius, path + ".radius", "does not bit-match baseline")
        try require(evidence.baseProvenance == baselineEvidence.provenance, path + ".radiusEvidence.baseProvenance", "does not match baseline provenance")
        try require(evidence.sampleCount == baselineEvidence.sampleCount, path + ".radiusEvidence.sampleCount", "does not match baseline")
        try require(evidence.coverageQuantile == baselineEvidence.coverageQuantile, path + ".radiusEvidence.coverageQuantile", "does not match baseline")
        try require(evidence.quantileRank == baselineEvidence.quantileRank, path + ".radiusEvidence.quantileRank", "does not match baseline")
        try require(evidence.quantileDistanceUpperBound == baselineEvidence.quantileDistanceUpperBound, path + ".radiusEvidence.quantileDistanceUpperBound", "does not match baseline")
        try require(evidence.maximumSampleDistanceUpperBound == baselineEvidence.maximumSampleDistanceUpperBound, path + ".radiusEvidence.maximumSampleDistanceUpperBound", "does not match baseline")
        try require(evidence.radiusMargin == baselineEvidence.radiusMargin, path + ".radiusEvidence.radiusMargin", "does not match baseline")
    }

    private static func validateBindVector(
        _ bind: DoubleVectorEvidence,
        endpoint: SourceEndpoint,
        transforms: [SourceJointTransform],
        path: String
    ) throws {
        let expected = try ProducerSchemaV1.realizedEndpoint(endpoint, transforms: transforms, path: path)
        let expectedValues = [expected.x, expected.y, expected.z]
        for index in 0..<3 {
            let float = Float(bind.values[index])
            try require(
                float == expectedValues[index],
                "\(path).values[\(index)]",
                "Float-rounded bind coordinate must equal anchor replay (signed zero may differ from legacy)"
            )
        }
    }

    /// Replays the producer's schema-v1 boundary construction in Float. Merely labeling a
    /// continuous chain with i/N is insufficient: every internal local and bind-space boundary
    /// must be the exact Float result of the declared uniform axial subdivision.
    private static func validateUniformAxialChain(
        _ chain: [CandidateBindSection],
        sourceStart: SourceEndpoint,
        path: String
    ) throws {
        guard let first = chain.first, let last = chain.last, chain.count > 1 else {
            throw AtomicCollisionEvidenceError.contract(path: path, reason: "uniform chain is incomplete")
        }
        let count = chain.count
        let bindStart = first.bindStart.values.map(Float.init)
        let bindEnd = last.bindEnd.values.map(Float.init)
        let fullLocalAxisOffset = (0..<3).map { bindEnd[$0] - bindStart[$0] }
        for boundaryIndex in 1..<count {
            let normalized = Float(Double(boundaryIndex) / Double(count))
            let expectedOffset = fullLocalAxisOffset.map { $0 * normalized }
            let expectedOffsetEvidence = VectorEvidence(values: expectedOffset)
            let expectedBind = (0..<3).map { bindStart[$0] + expectedOffset[$0] }
            let expectedBindEvidence = DoubleVectorEvidence(
                values: expectedBind.map(Double.init),
                bitPatterns: expectedBind.map { Double($0).bitPattern }
            )
            let endpoint = chain[boundaryIndex].start
            try require(
                endpoint.anchorJoint == sourceStart.anchorJoint
                    && endpoint.anchorJointIndex == sourceStart.anchorJointIndex,
                "\(path).boundary[\(boundaryIndex)]",
                "internal boundary must remain anchored to the source start joint"
            )
            try require(
                endpoint.jointLocalOffset == expectedOffsetEvidence,
                "\(path).boundary[\(boundaryIndex)].jointLocalOffset",
                "internal boundary must bit-match fullLocalAxisOffset * Float(i/N)"
            )
            try require(
                chain[boundaryIndex].bindStart == expectedBindEvidence,
                "\(path).boundary[\(boundaryIndex)].bindStart",
                "internal bind boundary must be the exact Double lift of Float(start + offset)"
            )
        }
    }

    private static func doubleVectorEvidence(_ raw: Any, path: String) throws -> DoubleVectorEvidence {
        let object = try ProducerSchemaV1.object(raw, path: path, required: ["bitPatterns", "values"])
        let rawValues = try ProducerSchemaV1.array(ProducerSchemaV1.member("values", object, path), path: path + ".values")
        let rawBits = try ProducerSchemaV1.array(ProducerSchemaV1.member("bitPatterns", object, path), path: path + ".bitPatterns")
        try require(rawValues.count == 3, path + ".values", "expected exactly three components")
        try require(rawBits.count == 3, path + ".bitPatterns", "expected exactly three components")
        var values: [Double] = []
        var bits: [UInt64] = []
        for index in 0..<3 {
            let value = try ProducerSchemaV1.finiteDouble(rawValues[index], path: "\(path).values[\(index)]")
            let bitPattern = try ProducerSchemaV1.uint64(rawBits[index], path: "\(path).bitPatterns[\(index)]")
            try require(value.bitPattern == bitPattern, "\(path)[\(index)]", "numeric Double component does not match UInt64 bitPattern")
            let float = Float(value)
            try require(float.isFinite, "\(path).values[\(index)]", "is not a finite Float")
            try require(
                Double(float).bitPattern == bitPattern,
                "\(path).values[\(index)]",
                "Double bind coordinate must be an exact sign-preserving lift of finite Float"
            )
            values.append(value)
            bits.append(bitPattern)
        }
        return DoubleVectorEvidence(values: values, bitPatterns: bits)
    }

    private static func canonicalStringArray(
        _ raw: Any,
        expected: [String],
        path: String
    ) throws -> [String] {
        let values = try ProducerSchemaV1.array(raw, path: path)
        try require(values.count == expected.count, path, "expected exactly \(expected.count) canonical values")
        var result: [String] = []
        for index in expected.indices {
            let value = try ProducerSchemaV1.string(values[index], path: "\(path)[\(index)]")
            try require(value == expected[index], "\(path)[\(index)]", "expected \(expected[index])")
            result.append(value)
        }
        return result
    }

    private static func signPreservingFoundationData(_ data: Data) -> Data {
        let input = Array(data)
        var output: [UInt8] = []
        output.reserveCapacity(input.count + 12)
        var index = 0
        var inString = false
        var escaped = false
        while index < input.count {
            let byte = input[index]
            if inString {
                output.append(byte)
                if escaped {
                    escaped = false
                } else if byte == 0x5C {
                    escaped = true
                } else if byte == 0x22 {
                    inString = false
                }
                index += 1
                continue
            }
            if byte == 0x22 {
                inString = true
                output.append(byte)
                index += 1
                continue
            }
            if byte == 0x2D,
               index + 1 < input.count,
               input[index + 1] == 0x30,
               index + 2 == input.count || isJSONValueDelimiter(input[index + 2]) {
                output.append(contentsOf: [0x2D, 0x30, 0x2E, 0x30])
                index += 2
                continue
            }
            output.append(byte)
            index += 1
        }
        return Data(output)
    }

    private static func isJSONValueDelimiter(_ byte: UInt8) -> Bool {
        byte == 0x20 || byte == 0x09 || byte == 0x0A || byte == 0x0D
            || byte == 0x2C || byte == 0x5D || byte == 0x7D
    }

    private static func vertexIndices(
        _ raw: Any,
        bindVertexCount: Int,
        path: String
    ) throws -> [Int] {
        let values = try ProducerSchemaV1.array(raw, path: path)
        try require(!values.isEmpty, path, "must not be empty")
        var result: [Int] = []
        result.reserveCapacity(values.count)
        for (index, rawValue) in values.enumerated() {
            let value = try ProducerSchemaV1.int(rawValue, path: "\(path)[\(index)]")
            try require(value >= 0 && value < bindVertexCount, "\(path)[\(index)]", "vertex index is out of bind range")
            if let previous = result.last {
                try require(value > previous, "\(path)[\(index)]", "vertex indices must be strictly increasing and unique")
            }
            result.append(value)
        }
        return result
    }

    private static func membershipUnions(_ experiment: CandidateExperiment) -> [[Int]] {
        ProducerSchemaV1.semantics.indices.map { semanticIndex in
            let n = experiment.sectionCount
            let range = (semanticIndex * n)..<((semanticIndex + 1) * n)
            return experiment.bindSections[range].flatMap(\.sampleVertexIndices).sorted()
        }
    }

    private static func minimalEnvelopeRadius(selected: Float, margin: Float) -> Float {
        let lowerBound = Double(selected) + Double(margin)
        var radius = Float(lowerBound)
        if Double(radius) < lowerBound {
            radius = radius.nextUp
        }
        return radius
    }

    private static func quantileRank(coverage: Double, count: Int) -> Int {
        Int(ceil(coverage * Double(count)))
    }

    private static func requiredTrue(
        _ key: String,
        in object: [String: Any],
        path: String
    ) throws -> Bool {
        let value = try ProducerSchemaV1.bool(ProducerSchemaV1.member(key, object, path), path: path + "." + key)
        try require(value, path + "." + key, "must be explicitly true")
        return value
    }

    private static func requiredFalse(
        _ key: String,
        in object: [String: Any],
        path: String
    ) throws -> Bool {
        let value = try ProducerSchemaV1.bool(ProducerSchemaV1.member(key, object, path), path: path + "." + key)
        try require(!value, path + "." + key, "must be explicitly false")
        return value
    }

    private static func require(
        _ condition: @autoclosure () -> Bool,
        _ path: String,
        _ reason: @autoclosure () -> String
    ) throws {
        try ProducerSchemaV1.require(condition(), path, reason())
    }
}
