import CoreFoundation
import Foundation
import simd

enum ProducerSchemaV1 {
    static let presets = ["balanced", "athletic", "statuesque"]
    static let semantics = [
        "torsoPelvisToSpine",
        "torsoSpineToChest",
        "torsoChestToNeck",
        "upperArmL",
        "lowerArmL",
        "handL",
        "upperArmR",
        "lowerArmR",
        "handR",
        "thighL",
        "calfL",
        "thighR",
        "calfR"
    ]
    static let joints = [
        "pelvis", "spine", "chest", "neck", "head",
        "clavicleL", "shoulderL", "elbowL", "wristL",
        "clavicleR", "shoulderR", "elbowR", "wristR",
        "hipL", "kneeL", "ankleL", "toeL",
        "hipR", "kneeR", "ankleR", "toeR"
    ]

    struct ExpectedRule {
        let first: String
        let second: String
        let decision: String
        let skipReason: String?
    }

    private struct SemanticSpecification {
        let semantic: String
        let startJoint: String
        let endJoint: String
        let representativeJoint: String?
        let rigidWrist: String?
    }

    private static let semanticSpecifications = [
        SemanticSpecification(semantic: "torsoPelvisToSpine", startJoint: "pelvis", endJoint: "spine", representativeJoint: "pelvis", rigidWrist: nil),
        SemanticSpecification(semantic: "torsoSpineToChest", startJoint: "spine", endJoint: "chest", representativeJoint: "spine", rigidWrist: nil),
        SemanticSpecification(semantic: "torsoChestToNeck", startJoint: "chest", endJoint: "neck", representativeJoint: "chest", rigidWrist: nil),
        SemanticSpecification(semantic: "upperArmL", startJoint: "shoulderL", endJoint: "elbowL", representativeJoint: "shoulderL", rigidWrist: nil),
        SemanticSpecification(semantic: "lowerArmL", startJoint: "elbowL", endJoint: "wristL", representativeJoint: "elbowL", rigidWrist: nil),
        SemanticSpecification(semantic: "handL", startJoint: "wristL", endJoint: "wristL", representativeJoint: nil, rigidWrist: "wristL"),
        SemanticSpecification(semantic: "upperArmR", startJoint: "shoulderR", endJoint: "elbowR", representativeJoint: "shoulderR", rigidWrist: nil),
        SemanticSpecification(semantic: "lowerArmR", startJoint: "elbowR", endJoint: "wristR", representativeJoint: "elbowR", rigidWrist: nil),
        SemanticSpecification(semantic: "handR", startJoint: "wristR", endJoint: "wristR", representativeJoint: nil, rigidWrist: "wristR"),
        SemanticSpecification(semantic: "thighL", startJoint: "hipL", endJoint: "kneeL", representativeJoint: "hipL", rigidWrist: nil),
        SemanticSpecification(semantic: "calfL", startJoint: "kneeL", endJoint: "ankleL", representativeJoint: "kneeL", rigidWrist: nil),
        SemanticSpecification(semantic: "thighR", startJoint: "hipR", endJoint: "kneeR", representativeJoint: "hipR", rigidWrist: nil),
        SemanticSpecification(semantic: "calfR", startJoint: "kneeR", endJoint: "ankleR", representativeJoint: "kneeR", rigidWrist: nil)
    ]

    static var expectedRules: [ExpectedRule] {
        var result: [ExpectedRule] = []
        result.reserveCapacity(78)
        for firstIndex in semantics.indices {
            for secondIndex in semantics.indices where secondIndex > firstIndex {
                let first = semantics[firstIndex]
                let second = semantics[secondIndex]
                let reason = skipReason(first: first, second: second)
                result.append(ExpectedRule(
                    first: first,
                    second: second,
                    decision: reason == nil ? "test" : "skip",
                    skipReason: reason
                ))
            }
        }
        return result
    }

    static func parse(_ data: Data) throws -> SourceEvidenceDocument {
        try JSONDuplicateKeyPreflight.validate(data)
        let raw: Any
        do {
            raw = try JSONSerialization.jsonObject(with: data)
        } catch {
            throw AtomicCollisionEvidenceError.malformedJSON(error.localizedDescription)
        }
        let root = try object(
            raw,
            path: "$",
            required: [
                "schemaVersion", "scope", "presets", "morphEvidence",
                "candidatePairPolicy"
            ]
        )
        let schemaVersion = try int(member("schemaVersion", root, "$"), path: "$.schemaVersion")
        try require(schemaVersion == 1, "$.schemaVersion", "expected exactly schema version 1")
        let scope = try parseScope(member("scope", root, "$"), path: "$.scope")
        let presetValues = try array(member("presets", root, "$"), path: "$.presets")
        try require(
            presetValues.count == presets.count,
            "$.presets",
            "expected exactly \(presets.count) canonical presets"
        )
        var parsedPresets: [SourcePreset] = []
        parsedPresets.reserveCapacity(presets.count)
        for (index, expectedPreset) in presets.enumerated() {
            let path = "$.presets[\(index)]"
            let parsed = try parsePreset(presetValues[index], path: path)
            try require(
                parsed.preset == expectedPreset,
                path + ".preset",
                "expected canonical identity \(expectedPreset), found \(parsed.preset)"
            )
            parsedPresets.append(parsed)
        }
        try require(
            Set(parsedPresets.map(\.preset)).count == presets.count,
            "$.presets",
            "preset identities must be unique"
        )
        let morphEvidence = try parseMorphEvidence(
            member("morphEvidence", root, "$"),
            path: "$.morphEvidence"
        )
        try validateMorphSeriesAgainstPresets(
            morphEvidence.torso,
            presets: parsedPresets,
            path: "$.morphEvidence.torso"
        )
        try validateMorphSeriesAgainstPresets(
            morphEvidence.limb,
            presets: parsedPresets,
            path: "$.morphEvidence.limb"
        )
        let candidatePolicy = try parseCandidatePolicy(
            member("candidatePairPolicy", root, "$"),
            path: "$.candidatePairPolicy"
        )
        return SourceEvidenceDocument(
            schemaVersion: schemaVersion,
            scope: scope,
            presets: parsedPresets,
            morphEvidence: morphEvidence,
            candidatePairPolicy: candidatePolicy
        )
    }

    private static func parseScope(_ raw: Any, path: String) throws -> SourceScope {
        let value = try object(
            raw,
            path: path,
            required: [
                "bindProfileValidated", "posedBindRealizationValidated",
                "candidatePairEnumerationValidated", "claims"
            ]
        )
        let bind = try bool(member("bindProfileValidated", value, path), path: path + ".bindProfileValidated")
        let posed = try bool(member("posedBindRealizationValidated", value, path), path: path + ".posedBindRealizationValidated")
        let candidate = try bool(member("candidatePairEnumerationValidated", value, path), path: path + ".candidatePairEnumerationValidated")
        try require(bind, path + ".bindProfileValidated", "must be explicitly true")
        try require(posed, path + ".posedBindRealizationValidated", "must be explicitly true")
        try require(candidate, path + ".candidatePairEnumerationValidated", "must be explicitly true")

        let claimsPath = path + ".claims"
        let claimsObject = try object(
            member("claims", value, path),
            path: claimsPath,
            required: [
                "atomicCollisionQueryValidated", "collisionFreeSeparationValidated",
                "responseOrProjectionValidated", "meshOrGlobalCoverageValidated"
            ]
        )
        let atomic = try falseClaim("atomicCollisionQueryValidated", claimsObject, claimsPath)
        let separated = try falseClaim("collisionFreeSeparationValidated", claimsObject, claimsPath)
        let response = try falseClaim("responseOrProjectionValidated", claimsObject, claimsPath)
        let coverage = try falseClaim("meshOrGlobalCoverageValidated", claimsObject, claimsPath)
        return SourceScope(
            bindProfileValidated: bind,
            posedBindRealizationValidated: posed,
            candidatePairEnumerationValidated: candidate,
            claims: SourceScopeClaims(
                atomicCollisionQueryValidated: atomic,
                collisionFreeSeparationValidated: separated,
                responseOrProjectionValidated: response,
                meshOrGlobalCoverageValidated: coverage
            )
        )
    }

    private static func falseClaim(
        _ key: String,
        _ object: [String: Any],
        _ path: String
    ) throws -> Bool {
        let claim = try bool(member(key, object, path), path: path + "." + key)
        try require(!claim, path + "." + key, "claim must be explicitly false")
        return claim
    }

    private static func parsePreset(_ raw: Any, path: String) throws -> SourcePreset {
        let value = try object(
            raw,
            path: path,
            required: [
                "preset", "recipeID", "bindVertexCount", "rigidHandVertexCounts",
                "q1", "p99", "posedBindQ1"
            ]
        )
        let preset = try string(member("preset", value, path), path: path + ".preset")
        let recipeID = try string(member("recipeID", value, path), path: path + ".recipeID")
        try require(!recipeID.isEmpty, path + ".recipeID", "must not be empty")
        let bindVertexCount = try int(member("bindVertexCount", value, path), path: path + ".bindVertexCount")
        try require(bindVertexCount > 0, path + ".bindVertexCount", "must be positive")

        let handPath = path + ".rigidHandVertexCounts"
        let handValues = try array(member("rigidHandVertexCounts", value, path), path: handPath)
        let expectedWrists = ["wristL", "wristR"]
        try require(handValues.count == 2, handPath, "expected wristL and wristR counts")
        var handCounts: [SourceRigidHandVertexCount] = []
        for (index, wrist) in expectedWrists.enumerated() {
            let entryPath = "\(handPath)[\(index)]"
            let entry = try object(
                handValues[index],
                path: entryPath,
                required: ["wrist", "vertexCount"]
            )
            let actualWrist = try string(member("wrist", entry, entryPath), path: entryPath + ".wrist")
            let count = try int(member("vertexCount", entry, entryPath), path: entryPath + ".vertexCount")
            try require(actualWrist == wrist, entryPath + ".wrist", "expected \(wrist)")
            try require(count > 0, entryPath + ".vertexCount", "must be positive")
            handCounts.append(SourceRigidHandVertexCount(wrist: actualWrist, vertexCount: count))
        }

        let q1 = try parseProfile(member("q1", value, path), path: path + ".q1", quantile: .q1)
        let p99 = try parseProfile(member("p99", value, path), path: path + ".p99", quantile: .p99)
        for index in semantics.indices {
            try require(
                p99.descriptors[index].radius.value <= q1.descriptors[index].radius.value,
                "\(path).p99.descriptors[\(index)].radius",
                "p99 radius must not exceed q1 radius"
            )
            try require(
                p99.descriptors[index].start == q1.descriptors[index].start
                    && p99.descriptors[index].end == q1.descriptors[index].end
                    && p99.descriptors[index].radiusEvidence.provenance
                        == q1.descriptors[index].radiusEvidence.provenance,
                "\(path).p99.descriptors[\(index)]",
                "p99 endpoint/provenance must exactly replay q1 source geometry"
            )
            try require(
                p99.descriptors[index].radiusEvidence.sampleCount
                    == q1.descriptors[index].radiusEvidence.sampleCount,
                "\(path).p99.descriptors[\(index)].radiusEvidence.sampleCount",
                "p99 and q1 must replay the same source sample selection"
            )
        }
        for (handIndex, semanticIndex) in [5, 8].enumerated() {
            let expectedCount = handCounts[handIndex].vertexCount
            try require(
                q1.descriptors[semanticIndex].radiusEvidence.sampleCount == expectedCount,
                "\(path).q1.descriptors[\(semanticIndex)].radiusEvidence.sampleCount",
                "must equal the corresponding rigidHandVertexCounts entry"
            )
            try require(
                p99.descriptors[semanticIndex].radiusEvidence.sampleCount == expectedCount,
                "\(path).p99.descriptors[\(semanticIndex)].radiusEvidence.sampleCount",
                "must equal the corresponding rigidHandVertexCounts entry"
            )
        }
        let posed = try parsePosedBind(
            member("posedBindQ1", value, path),
            path: path + ".posedBindQ1",
            q1: q1
        )
        return SourcePreset(
            preset: preset,
            recipeID: recipeID,
            bindVertexCount: bindVertexCount,
            rigidHandVertexCounts: handCounts,
            q1: q1,
            p99: p99,
            posedBindQ1: posed
        )
    }

    private enum ProfileQuantile: Equatable {
        case q1
        case p99
    }

    private static func parseProfile(
        _ raw: Any,
        path: String,
        quantile: ProfileQuantile
    ) throws -> SourceProfile {
        let value = try object(raw, path: path, required: ["configuration", "descriptors"])
        let configuration = try parseConfiguration(
            member("configuration", value, path),
            path: path + ".configuration"
        )
        switch quantile {
        case .q1:
            try require(
                configuration.coverageQuantile.value == 1,
                path + ".configuration.coverageQuantile",
                "q1 coverage must be exactly 1"
            )
        case .p99:
            try require(
                configuration.coverageQuantile.value == 0.99,
                path + ".configuration.coverageQuantile",
                "p99 coverage must be exactly 0.99"
            )
        }

        let descriptorsPath = path + ".descriptors"
        let values = try array(member("descriptors", value, path), path: descriptorsPath)
        try require(values.count == semantics.count, descriptorsPath, "expected exactly 13 descriptors")
        var descriptors: [SourceDescriptor] = []
        descriptors.reserveCapacity(semantics.count)
        for (index, semantic) in semantics.enumerated() {
            let descriptorPath = "\(descriptorsPath)[\(index)]"
            let descriptor = try parseDescriptor(
                values[index],
                path: descriptorPath,
                configuration: configuration,
                requireEnvelope: quantile == .q1,
                expectedSpecification: semanticSpecifications[index]
            )
            try require(
                descriptor.semantic == semantic,
                descriptorPath + ".semantic",
                "expected canonical semantic \(semantic), found \(descriptor.semantic)"
            )
            descriptors.append(descriptor)
        }
        try require(
            Set(descriptors.map(\.semantic)).count == semantics.count,
            descriptorsPath,
            "descriptor semantics must be unique"
        )
        return SourceProfile(configuration: configuration, descriptors: descriptors)
    }

    private static func parseConfiguration(_ raw: Any, path: String) throws -> SourceConfiguration {
        let value = try object(
            raw,
            path: path,
            required: ["radiusMargin", "coverageQuantile", "minimumSampleCount"]
        )
        let margin = try floatEvidence(member("radiusMargin", value, path), path: path + ".radiusMargin")
        let coverage = try doubleEvidence(member("coverageQuantile", value, path), path: path + ".coverageQuantile")
        let minimum = try int(member("minimumSampleCount", value, path), path: path + ".minimumSampleCount")
        try require(margin.value >= 0, path + ".radiusMargin", "must be nonnegative")
        try require(coverage.value > 0 && coverage.value <= 1, path + ".coverageQuantile", "must be in (0, 1]")
        try require(minimum > 0, path + ".minimumSampleCount", "must be positive")
        return SourceConfiguration(
            radiusMargin: margin,
            coverageQuantile: coverage,
            minimumSampleCount: minimum
        )
    }

    private static func parseDescriptor(
        _ raw: Any,
        path: String,
        configuration: SourceConfiguration,
        requireEnvelope: Bool,
        expectedSpecification: SemanticSpecification
    ) throws -> SourceDescriptor {
        let value = try object(
            raw,
            path: path,
            required: ["semantic", "start", "end", "radius", "radiusEvidence"]
        )
        let semantic = try string(member("semantic", value, path), path: path + ".semantic")
        let start = try parseEndpoint(member("start", value, path), path: path + ".start")
        let end = try parseEndpoint(member("end", value, path), path: path + ".end")
        let radius = try floatEvidence(member("radius", value, path), path: path + ".radius")
        try require(radius.value > 0, path + ".radius", "must be positive")
        let evidence = try parseRadiusEvidence(
            member("radiusEvidence", value, path),
            path: path + ".radiusEvidence"
        )
        let descriptor = SourceDescriptor(
            semantic: semantic,
            start: start,
            end: end,
            radius: radius,
            radiusEvidence: evidence
        )
        try validateDescriptorMapping(
            descriptor,
            specification: expectedSpecification,
            path: path
        )
        try require(
            evidence.sampleCount >= configuration.minimumSampleCount,
            path + ".radiusEvidence.sampleCount",
            "is below configuration.minimumSampleCount"
        )
        try require(
            evidence.coverageQuantile.bitPattern == configuration.coverageQuantile.bitPattern,
            path + ".radiusEvidence.coverageQuantile",
            "must exactly match the profile configuration"
        )
        try require(
            evidence.radiusMargin.bitPattern == configuration.radiusMargin.bitPattern,
            path + ".radiusEvidence.radiusMargin",
            "must exactly match the profile configuration"
        )
        try require(
            Double(radius.value) >= Double(evidence.quantileDistanceUpperBound.value)
                + Double(evidence.radiusMargin.value),
            path + ".radius",
            "is below selected upper bound plus margin in Double arithmetic"
        )
        if requireEnvelope {
            try require(
                evidence.coverageQuantile.value == 1,
                path + ".radiusEvidence.coverageQuantile",
                "q1 requested coverage must equal 1"
            )
            try require(
                evidence.quantileRank == evidence.sampleCount,
                path + ".radiusEvidence.quantileRank",
                "q1 selected rank must equal sample count"
            )
            try require(
                evidence.quantileDistanceUpperBound.bitPattern
                    == evidence.maximumSampleDistanceUpperBound.bitPattern,
                path + ".radiusEvidence.quantileDistanceUpperBound",
                "q1 selected upper bound must equal maximum upper bound"
            )
            try require(
                Double(radius.value) >= Double(evidence.maximumSampleDistanceUpperBound.value)
                    + Double(evidence.radiusMargin.value),
                path + ".radius",
                "q1 radius is below maximum upper bound plus margin in Double arithmetic"
            )
        }
        return descriptor
    }

    static func parseEndpoint(_ raw: Any, path: String) throws -> SourceEndpoint {
        let value = try object(
            raw,
            path: path,
            required: ["anchorJoint", "anchorJointIndex", "jointLocalOffset"]
        )
        let joint = try string(member("anchorJoint", value, path), path: path + ".anchorJoint")
        let index = try int(member("anchorJointIndex", value, path), path: path + ".anchorJointIndex")
        try validateJoint(joint, index: index, path: path)
        return SourceEndpoint(
            anchorJoint: joint,
            anchorJointIndex: index,
            jointLocalOffset: try vectorEvidence(
                member("jointLocalOffset", value, path),
                path: path + ".jointLocalOffset",
                count: 3
            )
        )
    }

    private static func parseRadiusEvidence(_ raw: Any, path: String) throws -> SourceRadiusEvidence {
        let value = try object(
            raw,
            path: path,
            required: [
                "provenance", "sampleCount", "coverageQuantile", "quantileRank",
                "quantileDistanceUpperBound", "maximumSampleDistanceUpperBound", "radiusMargin"
            ]
        )
        let sampleCount = try int(member("sampleCount", value, path), path: path + ".sampleCount")
        let quantileRank = try int(member("quantileRank", value, path), path: path + ".quantileRank")
        let selected = try floatEvidence(
            member("quantileDistanceUpperBound", value, path),
            path: path + ".quantileDistanceUpperBound"
        )
        let maximum = try floatEvidence(
            member("maximumSampleDistanceUpperBound", value, path),
            path: path + ".maximumSampleDistanceUpperBound"
        )
        let margin = try floatEvidence(member("radiusMargin", value, path), path: path + ".radiusMargin")
        try require(sampleCount > 0, path + ".sampleCount", "must be positive")
        try require(quantileRank > 0 && quantileRank <= sampleCount, path + ".quantileRank", "must be in 1...sampleCount")
        try require(selected.value >= 0, path + ".quantileDistanceUpperBound", "must be nonnegative")
        try require(maximum.value >= selected.value, path + ".maximumSampleDistanceUpperBound", "must be at least the selected upper bound")
        try require(margin.value >= 0, path + ".radiusMargin", "must be nonnegative")
        return SourceRadiusEvidence(
            provenance: try parseProvenance(member("provenance", value, path), path: path + ".provenance"),
            sampleCount: sampleCount,
            coverageQuantile: try doubleEvidence(
                member("coverageQuantile", value, path),
                path: path + ".coverageQuantile"
            ),
            quantileRank: quantileRank,
            quantileDistanceUpperBound: selected,
            maximumSampleDistanceUpperBound: maximum,
            radiusMargin: margin
        )
    }

    static func parseProvenance(_ raw: Any, path: String) throws -> SourceProvenance {
        let loose = try dictionary(raw, path: path)
        let kind = try string(member("kind", loose, path), path: path + ".kind")
        switch kind {
        case "representativeJoint":
            let value = try object(
                raw,
                path: path,
                required: ["kind", "joint", "segmentStart", "segmentEnd"]
            )
            let joint = try knownJointString(member("joint", value, path), path: path + ".joint")
            let start = try knownJointString(member("segmentStart", value, path), path: path + ".segmentStart")
            let end = try knownJointString(member("segmentEnd", value, path), path: path + ".segmentEnd")
            return SourceProvenance(
                kind: kind,
                joint: joint,
                segmentStart: start,
                segmentEnd: end,
                wrist: nil
            )
        case "rigidHandVertexIndices":
            let value = try object(raw, path: path, required: ["kind", "wrist"])
            let wrist = try string(member("wrist", value, path), path: path + ".wrist")
            try require(wrist == "wristL" || wrist == "wristR", path + ".wrist", "must be wristL or wristR")
            return SourceProvenance(
                kind: kind,
                joint: nil,
                segmentStart: nil,
                segmentEnd: nil,
                wrist: wrist
            )
        default:
            throw AtomicCollisionEvidenceError.contract(
                path: path + ".kind",
                reason: "unknown provenance kind \(kind)"
            )
        }
    }

    private static func parsePosedBind(
        _ raw: Any,
        path: String,
        q1: SourceProfile
    ) throws -> SourcePosedBind {
        let value = try object(
            raw,
            path: path,
            required: ["orientationUnitLengthTolerance", "jointTransforms", "capsules"]
        )
        let tolerance = try floatEvidence(
            member("orientationUnitLengthTolerance", value, path),
            path: path + ".orientationUnitLengthTolerance"
        )
        try require(tolerance.value >= 0, path + ".orientationUnitLengthTolerance", "must be nonnegative")
        try require(
            tolerance.bitPattern == Float(0.000_1).bitPattern,
            path + ".orientationUnitLengthTolerance",
            "must match schema-v1 posed realizer tolerance"
        )
        let transformsPath = path + ".jointTransforms"
        let transformValues = try array(member("jointTransforms", value, path), path: transformsPath)
        try require(transformValues.count == joints.count, transformsPath, "expected exactly 21 joint transforms")
        var transforms: [SourceJointTransform] = []
        transforms.reserveCapacity(joints.count)
        for (index, expectedJoint) in joints.enumerated() {
            let transformPath = "\(transformsPath)[\(index)]"
            let transformObject = try object(
                transformValues[index],
                path: transformPath,
                required: ["joint", "jointIndex", "worldPosition", "worldOrientation"]
            )
            let joint = try string(member("joint", transformObject, transformPath), path: transformPath + ".joint")
            let jointIndex = try int(member("jointIndex", transformObject, transformPath), path: transformPath + ".jointIndex")
            try require(joint == expectedJoint, transformPath + ".joint", "expected canonical joint \(expectedJoint)")
            try validateJoint(joint, index: jointIndex, path: transformPath)
            let transform = SourceJointTransform(
                joint: joint,
                jointIndex: jointIndex,
                worldPosition: try vectorEvidence(
                    member("worldPosition", transformObject, transformPath),
                    path: transformPath + ".worldPosition",
                    count: 3
                ),
                worldOrientation: try vectorEvidence(
                    member("worldOrientation", transformObject, transformPath),
                    path: transformPath + ".worldOrientation",
                    count: 4
                )
            )
            try validateOrientation(
                transform.worldOrientation,
                tolerance: tolerance.value,
                path: transformPath + ".worldOrientation"
            )
            transforms.append(transform)
        }

        let capsulesPath = path + ".capsules"
        let capsuleValues = try array(member("capsules", value, path), path: capsulesPath)
        try require(capsuleValues.count == semantics.count, capsulesPath, "expected exactly 13 posed capsules")
        var capsules: [SourcePosedCapsule] = []
        capsules.reserveCapacity(semantics.count)
        for (index, semantic) in semantics.enumerated() {
            let capsulePath = "\(capsulesPath)[\(index)]"
            let capsuleObject = try object(
                capsuleValues[index],
                path: capsulePath,
                required: ["semantic", "worldStart", "worldEnd", "radius"]
            )
            let actualSemantic = try string(
                member("semantic", capsuleObject, capsulePath),
                path: capsulePath + ".semantic"
            )
            try require(actualSemantic == semantic, capsulePath + ".semantic", "expected canonical semantic \(semantic)")
            let radius = try floatEvidence(member("radius", capsuleObject, capsulePath), path: capsulePath + ".radius")
            try require(radius.value > 0, capsulePath + ".radius", "must be positive")
            try require(
                radius.bitPattern == q1.descriptors[index].radius.bitPattern,
                capsulePath + ".radius",
                "must bit-match the authored q1 radius"
            )
            capsules.append(SourcePosedCapsule(
                semantic: actualSemantic,
                worldStart: try vectorEvidence(
                    member("worldStart", capsuleObject, capsulePath),
                    path: capsulePath + ".worldStart",
                    count: 3
                ),
                worldEnd: try vectorEvidence(
                    member("worldEnd", capsuleObject, capsulePath),
                    path: capsulePath + ".worldEnd",
                    count: 3
                ),
                radius: radius
            ))
        }
        let posed = SourcePosedBind(
            orientationUnitLengthTolerance: tolerance,
            jointTransforms: transforms,
            capsules: capsules
        )
        try validatePosedReplay(posed, q1: q1, path: path)
        return posed
    }

    private static func parseMorphEvidence(_ raw: Any, path: String) throws -> SourceMorphEvidence {
        let value = try object(raw, path: path, required: ["threshold", "torso", "limb"])
        let threshold = try floatEvidence(member("threshold", value, path), path: path + ".threshold")
        try require(threshold.value > 0, path + ".threshold", "must be positive")
        let torso = try parseMorphSeries(
            member("torso", value, path),
            path: path + ".torso",
            allowedSemantics: Set(semantics[0...2]),
            threshold: threshold
        )
        let limb = try parseMorphSeries(
            member("limb", value, path),
            path: path + ".limb",
            allowedSemantics: Set([
                "upperArmL", "lowerArmL", "upperArmR", "lowerArmR",
                "thighL", "calfL", "thighR", "calfR"
            ]),
            threshold: threshold
        )
        return SourceMorphEvidence(threshold: threshold, torso: torso, limb: limb)
    }

    private static func parseMorphSeries(
        _ raw: Any,
        path: String,
        allowedSemantics: Set<String>,
        threshold: FloatEvidence
    ) throws -> SourceMorphSeries {
        let value = try object(raw, path: path, required: ["semantic", "values", "delta"])
        let semantic = try string(member("semantic", value, path), path: path + ".semantic")
        try require(allowedSemantics.contains(semantic), path + ".semantic", "semantic is outside this morph series")
        let entriesPath = path + ".values"
        let entryValues = try array(member("values", value, path), path: entriesPath)
        try require(entryValues.count == presets.count, entriesPath, "expected exactly three preset radii")
        var entries: [SourcePresetRadius] = []
        for (index, expectedPreset) in presets.enumerated() {
            let entryPath = "\(entriesPath)[\(index)]"
            let entry = try object(entryValues[index], path: entryPath, required: ["preset", "radius"])
            let preset = try string(member("preset", entry, entryPath), path: entryPath + ".preset")
            try require(preset == expectedPreset, entryPath + ".preset", "expected canonical preset \(expectedPreset)")
            let radius = try floatEvidence(member("radius", entry, entryPath), path: entryPath + ".radius")
            try require(radius.value > 0, entryPath + ".radius", "must be positive")
            entries.append(SourcePresetRadius(preset: preset, radius: radius))
        }
        let delta = try floatEvidence(member("delta", value, path), path: path + ".delta")
        let radiusValues = entries.map { $0.radius.value }
        guard let minimum = radiusValues.min(), let maximum = radiusValues.max() else {
            throw AtomicCollisionEvidenceError.contract(path: entriesPath, reason: "has no radii")
        }
        try require(delta.bitPattern == (maximum - minimum).bitPattern, path + ".delta", "must bit-match max(radius)-min(radius)")
        try require(delta.value > threshold.value, path + ".delta", "must exceed the declared threshold")
        return SourceMorphSeries(semantic: semantic, values: entries, delta: delta)
    }

    private static func validateMorphSeriesAgainstPresets(
        _ series: SourceMorphSeries,
        presets: [SourcePreset],
        path: String
    ) throws {
        guard let semanticIndex = semantics.firstIndex(of: series.semantic),
              series.values.count == presets.count else {
            throw AtomicCollisionEvidenceError.contract(
                path: path,
                reason: "cannot map morph series to canonical preset descriptors"
            )
        }
        for index in presets.indices {
            try require(
                series.values[index].radius.bitPattern
                    == presets[index].q1.descriptors[semanticIndex].radius.bitPattern,
                "\(path).values[\(index)].radius",
                "must bit-match the corresponding preset q1 descriptor"
            )
        }
    }

    private static func parseCandidatePolicy(_ raw: Any, path: String) throws -> SourceCandidatePolicy {
        let value = try object(
            raw,
            path: path,
            required: [
                "schemaVersion", "orderedSemantics", "rules", "totalPairCount",
                "testPairCount", "skipPairCount"
            ]
        )
        let schemaVersion = try int(member("schemaVersion", value, path), path: path + ".schemaVersion")
        try require(schemaVersion == 1, path + ".schemaVersion", "expected candidate policy schema 1")
        let semanticValues = try array(member("orderedSemantics", value, path), path: path + ".orderedSemantics")
        var ordered: [String] = []
        for (index, expected) in semantics.enumerated() {
            guard index < semanticValues.count else {
                throw AtomicCollisionEvidenceError.contract(path: path + ".orderedSemantics", reason: "missing canonical semantic \(expected)")
            }
            let actual = try string(semanticValues[index], path: "\(path).orderedSemantics[\(index)]")
            try require(actual == expected, "\(path).orderedSemantics[\(index)]", "expected \(expected)")
            ordered.append(actual)
        }
        try require(semanticValues.count == semantics.count, path + ".orderedSemantics", "expected exactly 13 semantics")

        let rulesPath = path + ".rules"
        let ruleValues = try array(member("rules", value, path), path: rulesPath)
        let expected = expectedRules
        try require(ruleValues.count == expected.count, rulesPath, "expected exactly 78 canonical rules")
        var rules: [SourceCandidateRule] = []
        rules.reserveCapacity(expected.count)
        for (index, expectedRule) in expected.enumerated() {
            let rulePath = "\(rulesPath)[\(index)]"
            let loose = try dictionary(ruleValues[index], path: rulePath)
            let decision = try string(member("decision", loose, rulePath), path: rulePath + ".decision")
            try require(decision == "test" || decision == "skip", rulePath + ".decision", "unknown decision \(decision)")
            let requiredKeys = decision == "test"
                ? ["firstSemantic", "secondSemantic", "decision"]
                : ["firstSemantic", "secondSemantic", "decision", "skipReason"]
            let rule = try object(ruleValues[index], path: rulePath, required: Set(requiredKeys))
            let first = try string(member("firstSemantic", rule, rulePath), path: rulePath + ".firstSemantic")
            let second = try string(member("secondSemantic", rule, rulePath), path: rulePath + ".secondSemantic")
            let reason: String?
            if decision == "skip" {
                reason = try string(member("skipReason", rule, rulePath), path: rulePath + ".skipReason")
            } else {
                reason = nil
            }
            try require(first == expectedRule.first, rulePath + ".firstSemantic", "expected canonical pair first \(expectedRule.first)")
            try require(second == expectedRule.second, rulePath + ".secondSemantic", "expected canonical pair second \(expectedRule.second)")
            try require(decision == expectedRule.decision, rulePath + ".decision", "does not match schema-v1 anatomical policy")
            try require(reason == expectedRule.skipReason, rulePath + ".skipReason", "does not match schema-v1 skip reason")
            rules.append(SourceCandidateRule(
                firstSemantic: first,
                secondSemantic: second,
                decision: decision,
                skipReason: reason
            ))
        }
        let total = try int(member("totalPairCount", value, path), path: path + ".totalPairCount")
        let tested = try int(member("testPairCount", value, path), path: path + ".testPairCount")
        let skipped = try int(member("skipPairCount", value, path), path: path + ".skipPairCount")
        try require(total == 78, path + ".totalPairCount", "must equal 78")
        try require(tested == 63, path + ".testPairCount", "must equal 63")
        try require(skipped == 15, path + ".skipPairCount", "must equal 15")
        try require(rules.count { $0.decision == "test" } == tested, rulesPath, "test count disagrees with rules")
        try require(rules.count { $0.decision == "skip" } == skipped, rulesPath, "skip count disagrees with rules")
        return SourceCandidatePolicy(
            schemaVersion: schemaVersion,
            orderedSemantics: ordered,
            rules: rules,
            totalPairCount: total,
            testPairCount: tested,
            skipPairCount: skipped
        )
    }

    private static func validateDescriptorMapping(
        _ descriptor: SourceDescriptor,
        specification: SemanticSpecification,
        path: String
    ) throws {
        try require(
            descriptor.semantic == specification.semantic,
            path + ".semantic",
            "expected canonical semantic \(specification.semantic)"
        )
        try require(
            descriptor.start.anchorJoint == specification.startJoint,
            path + ".start.anchorJoint",
            "expected \(specification.startJoint)"
        )
        try require(
            descriptor.end.anchorJoint == specification.endJoint,
            path + ".end.anchorJoint",
            "expected \(specification.endJoint)"
        )
        try require(
            descriptor.start.jointLocalOffset.bitPatterns == [0, 0, 0],
            path + ".start.jointLocalOffset",
            "canonical start offset must be bit-exact positive zero"
        )
        let provenance = descriptor.radiusEvidence.provenance
        if let wrist = specification.rigidWrist {
            try require(
                descriptor.end.jointLocalOffset.bitPatterns != [0, 0, 0],
                path + ".end.jointLocalOffset",
                "rigid hand distal offset must be nonzero"
            )
            try require(
                provenance.kind == "rigidHandVertexIndices"
                    && provenance.wrist == wrist
                    && provenance.joint == nil
                    && provenance.segmentStart == nil
                    && provenance.segmentEnd == nil,
                path + ".radiusEvidence.provenance",
                "expected rigid-hand provenance for \(wrist)"
            )
        } else if let representative = specification.representativeJoint {
            try require(
                descriptor.end.jointLocalOffset.bitPatterns == [0, 0, 0],
                path + ".end.jointLocalOffset",
                "canonical skeletal end offset must be bit-exact positive zero"
            )
            try require(
                provenance.kind == "representativeJoint"
                    && provenance.joint == representative
                    && provenance.segmentStart == specification.startJoint
                    && provenance.segmentEnd == specification.endJoint
                    && provenance.wrist == nil,
                path + ".radiusEvidence.provenance",
                "representative joint/segment does not match schema-v1 semantic"
            )
        } else {
            throw AtomicCollisionEvidenceError.contract(
                path: path,
                reason: "schema-v1 semantic specification has no provenance"
            )
        }
    }

    private static func validateOrientation(
        _ orientation: VectorEvidence,
        tolerance: Float,
        path: String
    ) throws {
        guard orientation.values.count == 4 else {
            throw AtomicCollisionEvidenceError.contract(path: path, reason: "expected four components")
        }
        let vector = SIMD4<Float>(
            orientation.values[0],
            orientation.values[1],
            orientation.values[2],
            orientation.values[3]
        )
        let lengthSquared = simd_length_squared(vector)
        try require(lengthSquared.isFinite && lengthSquared > 0, path, "quaternion must have finite nonzero length")
        let length = lengthSquared.squareRoot()
        try require(abs(length - 1) <= tolerance, path, "quaternion length exceeds recorded tolerance")
    }

    private static func validatePosedReplay(
        _ posed: SourcePosedBind,
        q1: SourceProfile,
        path: String
    ) throws {
        for index in semantics.indices {
            let descriptor = q1.descriptors[index]
            let capsule = posed.capsules[index]
            let start = try realizedEndpoint(
                descriptor.start,
                transforms: posed.jointTransforms,
                path: "\(path).capsules[\(index)].worldStart"
            )
            let end = try realizedEndpoint(
                descriptor.end,
                transforms: posed.jointTransforms,
                path: "\(path).capsules[\(index)].worldEnd"
            )
            try validateRealizedVector(
                actual: capsule.worldStart,
                expected: start,
                zeroOffset: descriptor.start.jointLocalOffset.bitPatterns == [0, 0, 0],
                path: "\(path).capsules[\(index)].worldStart"
            )
            try validateRealizedVector(
                actual: capsule.worldEnd,
                expected: end,
                zeroOffset: descriptor.end.jointLocalOffset.bitPatterns == [0, 0, 0],
                path: "\(path).capsules[\(index)].worldEnd"
            )
        }
    }

    static func realizedEndpoint(
        _ endpoint: SourceEndpoint,
        transforms: [SourceJointTransform],
        path: String
    ) throws -> SIMD3<Float> {
        guard transforms.indices.contains(endpoint.anchorJointIndex) else {
            throw AtomicCollisionEvidenceError.contract(path: path, reason: "anchor joint index is out of range")
        }
        let transform = transforms[endpoint.anchorJointIndex]
        let position = try simd3(transform.worldPosition, path: path + ".jointPosition")
        if endpoint.jointLocalOffset.bitPatterns == [0, 0, 0] {
            return position
        }
        guard transform.worldOrientation.values.count == 4 else {
            throw AtomicCollisionEvidenceError.contract(path: path, reason: "anchor orientation has wrong component count")
        }
        let orientationVector = SIMD4<Float>(
            transform.worldOrientation.values[0],
            transform.worldOrientation.values[1],
            transform.worldOrientation.values[2],
            transform.worldOrientation.values[3]
        )
        let length = simd_length_squared(orientationVector).squareRoot()
        try require(length.isFinite && length > 0, path, "anchor orientation cannot be normalized")
        let normalized = simd_quatf(vector: orientationVector / length)
        let offset = try simd3(endpoint.jointLocalOffset, path: path + ".jointLocalOffset")
        let result = position + normalized.act(offset)
        try require(
            result.x.isFinite && result.y.isFinite && result.z.isFinite,
            path,
            "skeletal endpoint replay produced a nonfinite position"
        )
        return result
    }

    private static func validateRealizedVector(
        actual: VectorEvidence,
        expected: SIMD3<Float>,
        zeroOffset: Bool,
        path: String
    ) throws {
        guard actual.values.count == 3, actual.bitPatterns.count == 3 else {
            throw AtomicCollisionEvidenceError.contract(path: path, reason: "expected three components")
        }
        let expectedValues = [expected.x, expected.y, expected.z]
        if zeroOffset {
            try require(
                actual.bitPatterns == expectedValues.map(\.bitPattern),
                path,
                "zero-offset endpoint must bit-match its recorded joint position"
            )
            return
        }
        for component in 0..<3 {
            let expectedValue = expectedValues[component]
            let actualValue = actual.values[component]
            let tolerance = max(Double(expectedValue.ulp) * 4, Double(Float.leastNonzeroMagnitude) * 4)
            try require(
                abs(Double(actualValue) - Double(expectedValue)) <= tolerance,
                "\(path).values[\(component)]",
                "rotated endpoint differs from Float replay by more than four ULPs"
            )
        }
    }

    private static func simd3(_ evidence: VectorEvidence, path: String) throws -> SIMD3<Float> {
        guard evidence.values.count == 3 else {
            throw AtomicCollisionEvidenceError.contract(path: path, reason: "expected three components")
        }
        return SIMD3<Float>(evidence.values[0], evidence.values[1], evidence.values[2])
    }

    static func floatEvidence(_ raw: Any, path: String) throws -> FloatEvidence {
        let value = try object(raw, path: path, required: ["value", "bitPattern"])
        let numeric = try finiteDouble(member("value", value, path), path: path + ".value")
        let bits = try uint32(member("bitPattern", value, path), path: path + ".bitPattern")
        let float = Float(numeric)
        try require(float.isFinite, path + ".value", "is not a finite Float")
        try require(float.bitPattern == bits, path, "numeric value does not match UInt32 bitPattern")
        return FloatEvidence(value: float, bitPattern: bits)
    }

    static func doubleEvidence(_ raw: Any, path: String) throws -> DoubleEvidence {
        let value = try object(raw, path: path, required: ["value", "bitPattern"])
        let numeric = try finiteDouble(member("value", value, path), path: path + ".value")
        let bits = try uint64(member("bitPattern", value, path), path: path + ".bitPattern")
        try require(numeric.bitPattern == bits, path, "numeric value does not match UInt64 bitPattern")
        return DoubleEvidence(value: numeric, bitPattern: bits)
    }

    static func vectorEvidence(
        _ raw: Any,
        path: String,
        count: Int
    ) throws -> VectorEvidence {
        let value = try object(raw, path: path, required: ["values", "bitPatterns"])
        let rawValues = try array(member("values", value, path), path: path + ".values")
        let rawBits = try array(member("bitPatterns", value, path), path: path + ".bitPatterns")
        try require(rawValues.count == count, path + ".values", "expected exactly \(count) components")
        try require(rawBits.count == count, path + ".bitPatterns", "expected exactly \(count) components")
        var values: [Float] = []
        var bits: [UInt32] = []
        for index in 0..<count {
            let numeric = try finiteDouble(rawValues[index], path: "\(path).values[\(index)]")
            let float = Float(numeric)
            let bitPattern = try uint32(rawBits[index], path: "\(path).bitPatterns[\(index)]")
            try require(float.isFinite, "\(path).values[\(index)]", "is not a finite Float")
            try require(float.bitPattern == bitPattern, "\(path)[\(index)]", "numeric component does not match UInt32 bitPattern")
            values.append(float)
            bits.append(bitPattern)
        }
        return VectorEvidence(values: values, bitPatterns: bits)
    }

    private static func validateJoint(_ joint: String, index: Int, path: String) throws {
        guard let expectedIndex = joints.firstIndex(of: joint) else {
            throw AtomicCollisionEvidenceError.contract(path: path, reason: "unknown joint \(joint)")
        }
        try require(index == expectedIndex, path + ".jointIndex", "joint name/index mismatch")
    }

    static func knownJointString(_ raw: Any, path: String) throws -> String {
        let value = try string(raw, path: path)
        try require(joints.contains(value), path, "unknown joint \(value)")
        return value
    }

    private static func skipReason(first: String, second: String) -> String? {
        switch (first, second) {
        case ("torsoPelvisToSpine", "torsoSpineToChest"),
             ("torsoPelvisToSpine", "torsoChestToNeck"),
             ("torsoSpineToChest", "torsoChestToNeck"):
            return "compoundTorsoChain"
        case ("upperArmL", "lowerArmL"),
             ("lowerArmL", "handL"),
             ("upperArmR", "lowerArmR"),
             ("lowerArmR", "handR"),
             ("thighL", "calfL"),
             ("thighR", "calfR"):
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

    static func member(
        _ key: String,
        _ object: [String: Any],
        _ path: String
    ) throws -> Any {
        guard let value = object[key] else {
            throw AtomicCollisionEvidenceError.contract(path: path + "." + key, reason: "missing required field")
        }
        return value
    }

    static func object(
        _ raw: Any,
        path: String,
        required: Set<String>,
        optional: Set<String> = []
    ) throws -> [String: Any] {
        let value = try dictionary(raw, path: path)
        let keys = Set(value.keys)
        let missing = required.subtracting(keys).sorted()
        if let first = missing.first {
            throw AtomicCollisionEvidenceError.contract(path: path + "." + first, reason: "missing required field")
        }
        let unknown = keys.subtracting(required.union(optional)).sorted()
        if let first = unknown.first {
            throw AtomicCollisionEvidenceError.contract(path: path + "." + first, reason: "unknown field")
        }
        return value
    }

    static func dictionary(_ raw: Any, path: String) throws -> [String: Any] {
        guard let value = raw as? [String: Any] else {
            throw AtomicCollisionEvidenceError.contract(path: path, reason: "expected object")
        }
        return value
    }

    static func array(_ raw: Any, path: String) throws -> [Any] {
        guard let value = raw as? [Any] else {
            throw AtomicCollisionEvidenceError.contract(path: path, reason: "expected array")
        }
        return value
    }

    static func string(_ raw: Any, path: String) throws -> String {
        guard let value = raw as? String else {
            throw AtomicCollisionEvidenceError.contract(path: path, reason: "expected string")
        }
        return value
    }

    static func bool(_ raw: Any, path: String) throws -> Bool {
        guard let number = raw as? NSNumber,
              CFGetTypeID(number) == CFBooleanGetTypeID() else {
            throw AtomicCollisionEvidenceError.contract(path: path, reason: "expected boolean")
        }
        return number.boolValue
    }

    static func finiteDouble(_ raw: Any, path: String) throws -> Double {
        guard let number = raw as? NSNumber,
              CFGetTypeID(number) != CFBooleanGetTypeID() else {
            throw AtomicCollisionEvidenceError.contract(path: path, reason: "expected number")
        }
        // JSONSerialization uses NSDecimalNumber for some ordinary decimal tokens; its
        // `doubleValue` can be off by ULPs, while scientific-notation tokens are already parsed as
        // binary NSNumber and `stringValue` can lose a significant digit. Select the lossless path
        // for the concrete representation Foundation chose.
        let value: Double
        if number is NSDecimalNumber {
            guard let parsed = Double(number.stringValue) else {
                throw AtomicCollisionEvidenceError.contract(path: path, reason: "expected number")
            }
            value = parsed
        } else {
            value = number.doubleValue
        }
        try require(value.isFinite, path, "must be finite")
        return value
    }

    static func int(_ raw: Any, path: String) throws -> Int {
        guard let number = raw as? NSNumber,
              CFGetTypeID(number) != CFBooleanGetTypeID(),
              let value = Int(integerText(number)) else {
            throw AtomicCollisionEvidenceError.contract(path: path, reason: "expected exact Int")
        }
        return value
    }

    static func uint32(_ raw: Any, path: String) throws -> UInt32 {
        guard let number = raw as? NSNumber,
              CFGetTypeID(number) != CFBooleanGetTypeID(),
              let value = UInt32(integerText(number)) else {
            throw AtomicCollisionEvidenceError.contract(path: path, reason: "expected exact UInt32")
        }
        return value
    }

    static func uint64(_ raw: Any, path: String) throws -> UInt64 {
        guard let number = raw as? NSNumber,
              CFGetTypeID(number) != CFBooleanGetTypeID(),
              let value = UInt64(integerText(number)) else {
            throw AtomicCollisionEvidenceError.contract(path: path, reason: "expected exact UInt64")
        }
        return value
    }

    private static func integerText(_ number: NSNumber) -> String {
        number.stringValue
    }

    static func require(
        _ condition: @autoclosure () -> Bool,
        _ path: String,
        _ reason: @autoclosure () -> String
    ) throws {
        guard condition() else {
            throw AtomicCollisionEvidenceError.contract(path: path, reason: reason())
        }
    }
}
