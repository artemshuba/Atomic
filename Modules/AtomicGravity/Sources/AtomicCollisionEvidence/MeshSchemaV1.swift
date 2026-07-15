import Foundation

enum MeshSchemaV1 {
    private struct CanonicalEdge: Hashable, Comparable {
        let low: Int
        let high: Int

        init(_ first: Int, _ second: Int) {
            low = min(first, second)
            high = max(first, second)
        }

        static func < (lhs: CanonicalEdge, rhs: CanonicalEdge) -> Bool {
            lhs.low == rhs.low ? lhs.high < rhs.high : lhs.low < rhs.low
        }
    }

    private struct ProvenanceTopologyFacts {
        let distinctReferencedSourceVertexCount: Int
        let extraRenderAliasCount: Int
        let sourceAliasGroupCount: Int
        let renderIncidenceOneEdgeCount: Int
        let canonicalSourceEdgeCount: Int
        let sourceEdgeIncidenceTwoCount: Int
    }

    private struct ResourceSpecification {
        let logicalID: String
        let fileName: String
        let byteCount: Int
        let sha256: String
    }

    private static let presetRecipeIDs = [
        "df134ef78534bcc3",
        "f732e1f063aeb85f",
        "45f019abdab66b4b"
    ]
    private static let semanticVertexCounts = [
        428, 469, 626,
        327, 276, 1_751,
        327, 276, 1_751,
        351, 254, 351, 254
    ]
    private static let resources = [
        ResourceSpecification(
            logicalID: "makehuman/base.obj",
            fileName: "base.obj",
            byteCount: 1_749_303,
            sha256: "8e761e6624b8f54536409135d1636da63b32486a90d4897f84e121d144f6fb4c"
        ),
        ResourceSpecification(
            logicalID: "makehuman/default_weights.mhw",
            fileName: "default_weights.mhw",
            byteCount: 897_521,
            sha256: "0f3641d651ae3d00ad6b4ccee43142edb109d3bd909d27d9e4139ef1beed8625"
        )
    ]
    private static let expectedPartitionCounts = MeshSourceTrianglePartitionCounts(
        singleSemanticCore: 12_852,
        multiSemanticBoundary: 590,
        mappedUnmappedBoundary: 364,
        allUnmapped: 12_950,
        total: 26_756
    )
    private static let triangleDefinitions: [MeshSourceTriangleCategoryDefinition] = [
        MeshSourceTriangleCategoryDefinition(
            category: .singleSemanticCore,
            rule: "all-three-render-vertices-mapped-to-one-semantic"
        ),
        MeshSourceTriangleCategoryDefinition(
            category: .multiSemanticBoundary,
            rule: "all-three-render-vertices-mapped-to-more-than-one-semantic"
        ),
        MeshSourceTriangleCategoryDefinition(
            category: .mappedUnmappedBoundary,
            rule: "one-or-two-mapped-render-vertices-plus-at-least-one-unmapped-regardless-of-mapped-semantic-count"
        ),
        MeshSourceTriangleCategoryDefinition(
            category: .allUnmapped,
            rule: "all-three-render-vertices-unmapped"
        )
    ]

    static func parse(_ data: Data) throws -> MeshSourceDocument {
        try JSONDuplicateKeyPreflight.validate(data)
        let lexical = try MeshJSONLexicalBridge.transform(data)
        let raw: Any
        do {
            raw = try JSONSerialization.jsonObject(with: lexical.normalizedData)
        } catch {
            throw AtomicCollisionEvidenceError.malformedJSON(error.localizedDescription)
        }

        let root = try ProducerSchemaV1.object(
            raw,
            path: "$",
            required: [
                "orderedPresets", "orderedSemantics", "presets", "resources",
                "schemaVersion", "scope", "semanticMembership", "sharedTopology",
                "triangleMembershipPartition"
            ]
        )
        let schemaVersion = try ProducerSchemaV1.int(
            ProducerSchemaV1.member("schemaVersion", root, "$"),
            path: "$.schemaVersion"
        )
        try require(schemaVersion == 1, "$.schemaVersion", "expected exactly schema version 1")
        let orderedPresets = try canonicalStrings(
            ProducerSchemaV1.member("orderedPresets", root, "$"),
            expected: ProducerSchemaV1.presets,
            path: "$.orderedPresets"
        )
        let orderedSemantics = try canonicalStrings(
            ProducerSchemaV1.member("orderedSemantics", root, "$"),
            expected: ProducerSchemaV1.semantics,
            path: "$.orderedSemantics"
        )
        let scope = try parseScope(
            ProducerSchemaV1.member("scope", root, "$"),
            path: "$.scope"
        )
        let parsedResources = try parseResources(
            ProducerSchemaV1.member("resources", root, "$"),
            path: "$.resources"
        )
        let topology = try parseTopology(
            ProducerSchemaV1.member("sharedTopology", root, "$"),
            path: "$.sharedTopology"
        )
        let membership = try parseMembership(
            ProducerSchemaV1.member("semanticMembership", root, "$"),
            topology: topology,
            path: "$.semanticMembership"
        )
        let partition = try parseTrianglePartition(
            ProducerSchemaV1.member("triangleMembershipPartition", root, "$"),
            topology: topology,
            membership: membership,
            path: "$.triangleMembershipPartition"
        )
        let presets = try parsePresets(
            ProducerSchemaV1.member("presets", root, "$"),
            lexicalNegativeZeroPaths: lexical.negativeZeroPaths,
            path: "$.presets"
        )
        let positionNegativeZeroPaths = negativeZeroPositionPaths(presets)
        try require(
            positionNegativeZeroPaths == lexical.negativeZeroPaths,
            "$.presets",
            "negative-zero tokens must correspond exactly to recorded bind-position Float bits"
        )
        try validateBindPositionAliases(presets, topology: topology)

        return MeshSourceDocument(
            schemaVersion: schemaVersion,
            orderedPresets: orderedPresets,
            orderedSemantics: orderedSemantics,
            scope: scope,
            resources: parsedResources,
            sharedTopology: topology,
            semanticMembership: membership,
            triangleMembershipPartition: partition,
            presets: presets
        )
    }

    private static func parseScope(_ raw: Any, path: String) throws -> MeshSourceScope {
        let object = try ProducerSchemaV1.object(
            raw,
            path: path,
            required: [
                "bindPositionsValidated", "claims",
                "deterministicResourceIdentityValidated",
                "deterministicSemanticMembershipValidated",
                "deterministicTopologyProvenanceValidated",
                "exhaustiveTriangleMembershipPartitionValidated"
            ]
        )
        let claimsPath = path + ".claims"
        let claimsObject = try ProducerSchemaV1.object(
            ProducerSchemaV1.member("claims", object, path),
            path: claimsPath,
            required: [
                "capsuleCoverageValidated", "continuousCollisionDetectionValidated",
                "garmentGuaranteeValidated", "globalGuaranteeValidated",
                "meshNonintersectionValidated", "posedDeformationValidated",
                "projectionValidated", "responseValidated",
                "triangleDistanceValidated", "triangleIntersectionValidated",
                "winnerSelected"
            ]
        )
        return MeshSourceScope(
            bindPositionsValidated: try requiredTrue(
                "bindPositionsValidated", in: object, path: path
            ),
            deterministicResourceIdentityValidated: try requiredTrue(
                "deterministicResourceIdentityValidated", in: object, path: path
            ),
            deterministicTopologyProvenanceValidated: try requiredTrue(
                "deterministicTopologyProvenanceValidated", in: object, path: path
            ),
            deterministicSemanticMembershipValidated: try requiredTrue(
                "deterministicSemanticMembershipValidated", in: object, path: path
            ),
            exhaustiveTriangleMembershipPartitionValidated: try requiredTrue(
                "exhaustiveTriangleMembershipPartitionValidated", in: object, path: path
            ),
            claims: MeshSourceScopeClaims(
                triangleIntersectionValidated: try requiredFalse(
                    "triangleIntersectionValidated", in: claimsObject, path: claimsPath
                ),
                triangleDistanceValidated: try requiredFalse(
                    "triangleDistanceValidated", in: claimsObject, path: claimsPath
                ),
                meshNonintersectionValidated: try requiredFalse(
                    "meshNonintersectionValidated", in: claimsObject, path: claimsPath
                ),
                capsuleCoverageValidated: try requiredFalse(
                    "capsuleCoverageValidated", in: claimsObject, path: claimsPath
                ),
                posedDeformationValidated: try requiredFalse(
                    "posedDeformationValidated", in: claimsObject, path: claimsPath
                ),
                continuousCollisionDetectionValidated: try requiredFalse(
                    "continuousCollisionDetectionValidated", in: claimsObject, path: claimsPath
                ),
                responseValidated: try requiredFalse(
                    "responseValidated", in: claimsObject, path: claimsPath
                ),
                projectionValidated: try requiredFalse(
                    "projectionValidated", in: claimsObject, path: claimsPath
                ),
                globalGuaranteeValidated: try requiredFalse(
                    "globalGuaranteeValidated", in: claimsObject, path: claimsPath
                ),
                garmentGuaranteeValidated: try requiredFalse(
                    "garmentGuaranteeValidated", in: claimsObject, path: claimsPath
                ),
                winnerSelected: try requiredFalse(
                    "winnerSelected", in: claimsObject, path: claimsPath
                )
            )
        )
    }

    private static func parseResources(_ raw: Any, path: String) throws -> [MeshSourceResource] {
        let values = try ProducerSchemaV1.array(raw, path: path)
        try require(values.count == resources.count, path, "expected exactly two pinned resources")
        var result: [MeshSourceResource] = []
        result.reserveCapacity(resources.count)
        for index in resources.indices {
            let itemPath = "\(path)[\(index)]"
            let object = try ProducerSchemaV1.object(
                values[index],
                path: itemPath,
                required: ["byteCount", "fileName", "logicalID", "sha256"]
            )
            let logicalID = try ProducerSchemaV1.string(
                ProducerSchemaV1.member("logicalID", object, itemPath),
                path: itemPath + ".logicalID"
            )
            let fileName = try ProducerSchemaV1.string(
                ProducerSchemaV1.member("fileName", object, itemPath),
                path: itemPath + ".fileName"
            )
            let byteCount = try ProducerSchemaV1.int(
                ProducerSchemaV1.member("byteCount", object, itemPath),
                path: itemPath + ".byteCount"
            )
            let sha256 = try ProducerSchemaV1.string(
                ProducerSchemaV1.member("sha256", object, itemPath),
                path: itemPath + ".sha256"
            )
            let expected = resources[index]
            try require(logicalID == expected.logicalID, itemPath + ".logicalID", "unexpected resource identity")
            try require(fileName == expected.fileName, itemPath + ".fileName", "unexpected resource file name")
            try require(byteCount == expected.byteCount, itemPath + ".byteCount", "unexpected resource byte count")
            try require(sha256 == expected.sha256, itemPath + ".sha256", "unexpected resource SHA-256")
            result.append(MeshSourceResource(
                logicalID: logicalID,
                fileName: fileName,
                byteCount: byteCount,
                sha256: sha256
            ))
        }
        return result
    }

    private static func parseTopology(_ raw: Any, path: String) throws -> MeshSourceTopology {
        let object = try ProducerSchemaV1.object(
            raw,
            path: path,
            required: [
                "indexElementType", "renderTriangleIndexCount", "renderTriangleIndices",
                "renderVertexCount", "renderVertexSourceIDs", "sourceVertexCount",
                "topologyID", "triangleCount"
            ]
        )
        let topologyID = try stringMember("topologyID", object, path)
        let renderVertexCount = try intMember("renderVertexCount", object, path)
        let renderTriangleIndexCount = try intMember("renderTriangleIndexCount", object, path)
        let triangleCount = try intMember("triangleCount", object, path)
        let sourceVertexCount = try intMember("sourceVertexCount", object, path)
        let indexElementType = try stringMember("indexElementType", object, path)
        try require(
            topologyID.utf8.count == 16
                && topologyID.utf8.allSatisfy {
                    (0x30...0x39).contains($0) || (0x61...0x66).contains($0)
                },
            path + ".topologyID",
            "must be exactly 16 lower-case hexadecimal digits"
        )
        try require(topologyID == "c7736a2709d864f2", path + ".topologyID", "unexpected topology identity")
        try require(renderVertexCount == 14_517, path + ".renderVertexCount", "must equal 14,517")
        try require(renderTriangleIndexCount == 80_268, path + ".renderTriangleIndexCount", "must equal 80,268")
        try require(triangleCount == 26_756, path + ".triangleCount", "must equal 26,756")
        try require(sourceVertexCount == 19_158, path + ".sourceVertexCount", "must equal 19,158")
        try require(indexElementType == "UInt32", path + ".indexElementType", "must equal UInt32")

        let rawIndices = try ProducerSchemaV1.array(
            ProducerSchemaV1.member("renderTriangleIndices", object, path),
            path: path + ".renderTriangleIndices"
        )
        try require(rawIndices.count == renderTriangleIndexCount, path + ".renderTriangleIndices", "count disagrees with renderTriangleIndexCount")
        var indices: [Int] = []
        var uint32Indices: [UInt32] = []
        indices.reserveCapacity(rawIndices.count)
        uint32Indices.reserveCapacity(rawIndices.count)
        for (index, rawIndex) in rawIndices.enumerated() {
            let value = try ProducerSchemaV1.uint32(
                rawIndex,
                path: "\(path).renderTriangleIndices[\(index)]"
            )
            guard let exact = Int(exactly: value) else {
                throw AtomicCollisionEvidenceError.contract(
                    path: "\(path).renderTriangleIndices[\(index)]",
                    reason: "UInt32 index is not representable as Int"
                )
            }
            indices.append(exact)
            uint32Indices.append(value)
        }
        let recomputedTopologyID = topologyIdentity(
            renderVertexCount: renderVertexCount,
            renderTriangleIndices: uint32Indices
        )
        try require(
            topologyID == recomputedTopologyID,
            path + ".topologyID",
            "does not match FNV-1a over renderVertexCount and renderTriangleIndices (recomputed \(recomputedTopologyID))"
        )

        let rawMapping = try ProducerSchemaV1.array(
            ProducerSchemaV1.member("renderVertexSourceIDs", object, path),
            path: path + ".renderVertexSourceIDs"
        )
        try require(rawMapping.count == renderVertexCount, path + ".renderVertexSourceIDs", "expected one source ID per render vertex")
        var mapping: [Int] = []
        mapping.reserveCapacity(rawMapping.count)
        for (renderVertexIndex, rawSourceID) in rawMapping.enumerated() {
            let sourceID = try ProducerSchemaV1.int(
                rawSourceID,
                path: "\(path).renderVertexSourceIDs[\(renderVertexIndex)]"
            )
            try require(
                sourceID >= 0 && sourceID < sourceVertexCount,
                "\(path).renderVertexSourceIDs[\(renderVertexIndex)]",
                "source ID is outside 0..<\(sourceVertexCount)"
            )
            mapping.append(sourceID)
        }

        try require(indices.count.isMultiple(of: 3), path + ".renderTriangleIndices", "index count is not divisible by three")
        try require(indices.count / 3 == triangleCount, path + ".triangleCount", "triangle count disagrees with index array")
        for offset in stride(from: 0, to: indices.count, by: 3) {
            let ordinal = offset / 3
            let first = indices[offset]
            let second = indices[offset + 1]
            let third = indices[offset + 2]
            for (corner, renderVertexIndex) in [first, second, third].enumerated() {
                try require(
                    renderVertexIndex >= 0 && renderVertexIndex < renderVertexCount,
                    "\(path).renderTriangleIndices[\(offset + corner)]",
                    "triangle \(ordinal) references a render vertex outside 0..<\(renderVertexCount)"
                )
            }
            try require(
                first != second && first != third && second != third,
                "\(path).renderTriangleIndices[\(offset)]",
                "triangle \(ordinal) repeats a render vertex"
            )
            let firstSource = mapping[first]
            let secondSource = mapping[second]
            let thirdSource = mapping[third]
            try require(
                firstSource != secondSource
                    && firstSource != thirdSource
                    && secondSource != thirdSource,
                "\(path).renderTriangleIndices[\(offset)]",
                "triangle \(ordinal) collapses to a repeated source vertex"
            )
        }
        let provenanceFacts = try validateProvenanceTopology(
            renderTriangleIndices: indices,
            renderVertexSourceIDs: mapping,
            path: path + ".renderVertexSourceIDs"
        )

        return MeshSourceTopology(
            topologyID: topologyID,
            renderVertexCount: renderVertexCount,
            renderTriangleIndexCount: renderTriangleIndexCount,
            triangleCount: triangleCount,
            sourceVertexCount: sourceVertexCount,
            distinctReferencedSourceVertexCount: provenanceFacts.distinctReferencedSourceVertexCount,
            extraRenderAliasCount: provenanceFacts.extraRenderAliasCount,
            sourceAliasGroupCount: provenanceFacts.sourceAliasGroupCount,
            renderIncidenceOneEdgeCount: provenanceFacts.renderIncidenceOneEdgeCount,
            canonicalSourceEdgeCount: provenanceFacts.canonicalSourceEdgeCount,
            sourceEdgeIncidenceTwoCount: provenanceFacts.sourceEdgeIncidenceTwoCount,
            indexElementType: indexElementType,
            renderTriangleIndices: indices,
            renderVertexSourceIDs: mapping
        )
    }

    private static func parseMembership(
        _ raw: Any,
        topology: MeshSourceTopology,
        path: String
    ) throws -> MeshSourceSemanticMembership {
        let object = try ProducerSchemaV1.object(
            raw,
            path: path,
            required: [
                "assignmentRule", "entries", "mappedRenderVertexCount", "outputOrder",
                "renderVertexCount", "sourceAliasConsistencyValidated", "sourceAliasRule",
                "unmappedRenderVertexCount", "unmappedRenderVertexIndices"
            ]
        )
        let assignmentRule = try stringMember("assignmentRule", object, path)
        let outputOrder = try stringMember("outputOrder", object, path)
        let sourceAliasRule = try stringMember("sourceAliasRule", object, path)
        let aliasValidated = try requiredTrue("sourceAliasConsistencyValidated", in: object, path: path)
        let renderVertexCount = try intMember("renderVertexCount", object, path)
        let mappedCount = try intMember("mappedRenderVertexCount", object, path)
        let unmappedCount = try intMember("unmappedRenderVertexCount", object, path)
        try require(
            assignmentRule == "prepared-maximum-aggregate-weight-lower-joint-id-tie-rigid-hands-v1",
            path + ".assignmentRule",
            "unexpected semantic assignment rule"
        )
        try require(outputOrder == "HumanoidCollisionCapsuleSemantic.allCases", path + ".outputOrder", "unexpected semantic output order")
        try require(
            sourceAliasRule == "all-render-vertices-sharing-source-id-have-identical-mapped-or-unmapped-assignment",
            path + ".sourceAliasRule",
            "unexpected source alias rule"
        )
        try require(renderVertexCount == topology.renderVertexCount, path + ".renderVertexCount", "does not match shared topology")
        try require(mappedCount == 7_441, path + ".mappedRenderVertexCount", "must equal 7,441")
        try require(unmappedCount == 7_076, path + ".unmappedRenderVertexCount", "must equal 7,076")
        try require(mappedCount + unmappedCount == renderVertexCount, path, "mapped and unmapped counts do not cover the render domain")

        let rawEntries = try ProducerSchemaV1.array(
            ProducerSchemaV1.member("entries", object, path),
            path: path + ".entries"
        )
        try require(rawEntries.count == ProducerSchemaV1.semantics.count, path + ".entries", "expected exactly 13 semantic entries")
        var assignment = [Int?](repeating: nil, count: renderVertexCount)
        var entries: [MeshSourceSemanticMembershipEntry] = []
        entries.reserveCapacity(rawEntries.count)
        var actualMappedCount = 0
        for semanticIndex in ProducerSchemaV1.semantics.indices {
            let entryPath = "\(path).entries[\(semanticIndex)]"
            let entryObject = try ProducerSchemaV1.object(
                rawEntries[semanticIndex],
                path: entryPath,
                required: ["renderVertexIndices", "semantic"]
            )
            let semantic = try stringMember("semantic", entryObject, entryPath)
            try require(semantic == ProducerSchemaV1.semantics[semanticIndex], entryPath + ".semantic", "semantic is not in canonical order")
            let rawIndices = try ProducerSchemaV1.array(
                ProducerSchemaV1.member("renderVertexIndices", entryObject, entryPath),
                path: entryPath + ".renderVertexIndices"
            )
            try require(
                rawIndices.count == semanticVertexCounts[semanticIndex],
                entryPath + ".renderVertexIndices",
                "unexpected canonical semantic cohort count"
            )
            var indices: [Int] = []
            indices.reserveCapacity(rawIndices.count)
            var previous: Int?
            for (membershipIndex, rawIndex) in rawIndices.enumerated() {
                let indexPath = "\(entryPath).renderVertexIndices[\(membershipIndex)]"
                let renderVertexIndex = try ProducerSchemaV1.int(rawIndex, path: indexPath)
                try require(
                    renderVertexIndex >= 0 && renderVertexIndex < renderVertexCount,
                    indexPath,
                    "render vertex is outside 0..<\(renderVertexCount)"
                )
                if let previous {
                    try require(renderVertexIndex > previous, indexPath, "semantic cohort must be strictly increasing")
                }
                try require(assignment[renderVertexIndex] == nil, indexPath, "render vertex is assigned to multiple semantics")
                assignment[renderVertexIndex] = semanticIndex
                indices.append(renderVertexIndex)
                previous = renderVertexIndex
            }
            actualMappedCount += indices.count
            entries.append(MeshSourceSemanticMembershipEntry(
                semantic: semantic,
                renderVertexIndices: indices
            ))
        }
        try require(actualMappedCount == mappedCount, path + ".mappedRenderVertexCount", "count disagrees with semantic entries")

        let unmappedPath = path + ".unmappedRenderVertexIndices"
        let rawUnmapped = try ProducerSchemaV1.array(
            ProducerSchemaV1.member("unmappedRenderVertexIndices", object, path),
            path: unmappedPath
        )
        try require(rawUnmapped.count == unmappedCount, unmappedPath, "count disagrees with unmappedRenderVertexCount")
        var unmapped: [Int] = []
        unmapped.reserveCapacity(rawUnmapped.count)
        var previousUnmapped: Int?
        for (index, rawIndex) in rawUnmapped.enumerated() {
            let indexPath = "\(unmappedPath)[\(index)]"
            let renderVertexIndex = try ProducerSchemaV1.int(rawIndex, path: indexPath)
            try require(
                renderVertexIndex >= 0 && renderVertexIndex < renderVertexCount,
                indexPath,
                "render vertex is outside 0..<\(renderVertexCount)"
            )
            if let previousUnmapped {
                try require(renderVertexIndex > previousUnmapped, indexPath, "unmapped complement must be strictly increasing")
            }
            unmapped.append(renderVertexIndex)
            previousUnmapped = renderVertexIndex
        }
        let computedUnmapped = assignment.indices.filter { assignment[$0] == nil }
        try require(unmapped == computedUnmapped, unmappedPath, "does not equal the exact semantic complement")

        let unseen = Int.min
        let unmappedAssignment = -1
        var firstAssignmentBySourceID = [Int](repeating: unseen, count: topology.sourceVertexCount)
        for renderVertexIndex in assignment.indices {
            let sourceVertexID = topology.renderVertexSourceIDs[renderVertexIndex]
            let encodedAssignment = assignment[renderVertexIndex] ?? unmappedAssignment
            let first = firstAssignmentBySourceID[sourceVertexID]
            if first == unseen {
                firstAssignmentBySourceID[sourceVertexID] = encodedAssignment
            } else {
                try require(
                    first == encodedAssignment,
                    "\(path).entries",
                    "source vertex \(sourceVertexID) has inconsistent mapped or unmapped aliases"
                )
            }
        }

        return MeshSourceSemanticMembership(
            assignmentRule: assignmentRule,
            outputOrder: outputOrder,
            sourceAliasRule: sourceAliasRule,
            sourceAliasConsistencyValidated: aliasValidated,
            renderVertexCount: renderVertexCount,
            mappedRenderVertexCount: mappedCount,
            unmappedRenderVertexCount: unmappedCount,
            entries: entries,
            unmappedRenderVertexIndices: unmapped,
            semanticIndexByRenderVertex: assignment
        )
    }

    private static func parseTrianglePartition(
        _ raw: Any,
        topology: MeshSourceTopology,
        membership: MeshSourceSemanticMembership,
        path: String
    ) throws -> MeshSourceTriangleMembershipPartition {
        let object = try ProducerSchemaV1.object(
            raw,
            path: path,
            required: ["categoryByTriangle", "counts", "definitions"]
        )
        let rawDefinitions = try ProducerSchemaV1.array(
            ProducerSchemaV1.member("definitions", object, path),
            path: path + ".definitions"
        )
        try require(rawDefinitions.count == triangleDefinitions.count, path + ".definitions", "expected exactly four canonical category definitions")
        var definitions: [MeshSourceTriangleCategoryDefinition] = []
        definitions.reserveCapacity(rawDefinitions.count)
        for index in triangleDefinitions.indices {
            let definitionPath = "\(path).definitions[\(index)]"
            let definitionObject = try ProducerSchemaV1.object(
                rawDefinitions[index],
                path: definitionPath,
                required: ["category", "rule"]
            )
            let categoryName = try stringMember("category", definitionObject, definitionPath)
            let rule = try stringMember("rule", definitionObject, definitionPath)
            let expected = triangleDefinitions[index]
            try require(categoryName == expected.category.rawValue, definitionPath + ".category", "category is not in canonical order")
            try require(rule == expected.rule, definitionPath + ".rule", "unexpected category rule")
            definitions.append(expected)
        }

        let rawCountsObject = try ProducerSchemaV1.object(
            ProducerSchemaV1.member("counts", object, path),
            path: path + ".counts",
            required: [
                "allUnmapped", "mappedUnmappedBoundary", "multiSemanticBoundary",
                "singleSemanticCore", "total"
            ]
        )
        let serializedCounts = MeshSourceTrianglePartitionCounts(
            singleSemanticCore: try intMember("singleSemanticCore", rawCountsObject, path + ".counts"),
            multiSemanticBoundary: try intMember("multiSemanticBoundary", rawCountsObject, path + ".counts"),
            mappedUnmappedBoundary: try intMember("mappedUnmappedBoundary", rawCountsObject, path + ".counts"),
            allUnmapped: try intMember("allUnmapped", rawCountsObject, path + ".counts"),
            total: try intMember("total", rawCountsObject, path + ".counts")
        )
        try require(serializedCounts == expectedPartitionCounts, path + ".counts", "does not match the canonical partition counts")

        let rawCategories = try ProducerSchemaV1.array(
            ProducerSchemaV1.member("categoryByTriangle", object, path),
            path: path + ".categoryByTriangle"
        )
        try require(rawCategories.count == topology.triangleCount, path + ".categoryByTriangle", "expected one category per triangle")
        var categories: [MeshSourceTriangleMembershipCategory] = []
        categories.reserveCapacity(rawCategories.count)
        var recomputedCounts = [Int](repeating: 0, count: MeshSourceTriangleMembershipCategory.allCases.count)
        for triangleOrdinal in 0..<topology.triangleCount {
            let categoryPath = "\(path).categoryByTriangle[\(triangleOrdinal)]"
            let categoryName = try ProducerSchemaV1.string(
                rawCategories[triangleOrdinal],
                path: categoryPath
            )
            guard let serializedCategory = MeshSourceTriangleMembershipCategory(rawValue: categoryName) else {
                throw AtomicCollisionEvidenceError.contract(
                    path: categoryPath,
                    reason: "unknown triangle membership category \(categoryName)"
                )
            }
            let offset = triangleOrdinal * 3
            let assignments = [
                membership.semanticIndexByRenderVertex[topology.renderTriangleIndices[offset]],
                membership.semanticIndexByRenderVertex[topology.renderTriangleIndices[offset + 1]],
                membership.semanticIndexByRenderVertex[topology.renderTriangleIndices[offset + 2]]
            ]
            let mapped = assignments.compactMap { $0 }
            let recomputedCategory: MeshSourceTriangleMembershipCategory
            if mapped.isEmpty {
                recomputedCategory = .allUnmapped
            } else if mapped.count < 3 {
                recomputedCategory = .mappedUnmappedBoundary
            } else if mapped[0] == mapped[1] && mapped[0] == mapped[2] {
                recomputedCategory = .singleSemanticCore
            } else {
                recomputedCategory = .multiSemanticBoundary
            }
            try require(serializedCategory == recomputedCategory, categoryPath, "does not match the recomputed corner assignment category")
            recomputedCounts[categoryIndex(recomputedCategory)] += 1
            categories.append(serializedCategory)
        }
        let actualCounts = MeshSourceTrianglePartitionCounts(
            singleSemanticCore: recomputedCounts[categoryIndex(.singleSemanticCore)],
            multiSemanticBoundary: recomputedCounts[categoryIndex(.multiSemanticBoundary)],
            mappedUnmappedBoundary: recomputedCounts[categoryIndex(.mappedUnmappedBoundary)],
            allUnmapped: recomputedCounts[categoryIndex(.allUnmapped)],
            total: categories.count
        )
        try require(actualCounts == serializedCounts, path + ".counts", "counts disagree with the recomputed category array")
        return MeshSourceTriangleMembershipPartition(
            definitions: definitions,
            categoryByTriangle: categories,
            counts: serializedCounts
        )
    }

    private static func parsePresets(
        _ raw: Any,
        lexicalNegativeZeroPaths: Set<String>,
        path: String
    ) throws -> [MeshSourcePreset] {
        let values = try ProducerSchemaV1.array(raw, path: path)
        try require(values.count == ProducerSchemaV1.presets.count, path, "expected exactly three canonical presets")
        var result: [MeshSourcePreset] = []
        result.reserveCapacity(values.count)
        for presetIndex in ProducerSchemaV1.presets.indices {
            let presetPath = "\(path)[\(presetIndex)]"
            let object = try ProducerSchemaV1.object(
                values[presetIndex],
                path: presetPath,
                required: ["assetID", "bindPositions", "bindVertexCount", "preset", "recipeID"]
            )
            let preset = try stringMember("preset", object, presetPath)
            let assetID = try stringMember("assetID", object, presetPath)
            let recipeID = try stringMember("recipeID", object, presetPath)
            let bindVertexCount = try intMember("bindVertexCount", object, presetPath)
            try require(preset == ProducerSchemaV1.presets[presetIndex], presetPath + ".preset", "preset is not in canonical order")
            try require(assetID == "makehuman-mvp", presetPath + ".assetID", "unexpected asset identity")
            try require(recipeID == presetRecipeIDs[presetIndex], presetPath + ".recipeID", "unexpected canonical recipe identity")
            try require(bindVertexCount == 14_517, presetPath + ".bindVertexCount", "must equal 14,517")
            let positionsPath = presetPath + ".bindPositions"
            let rawPositions = try ProducerSchemaV1.array(
                ProducerSchemaV1.member("bindPositions", object, presetPath),
                path: positionsPath
            )
            try require(rawPositions.count == bindVertexCount, positionsPath, "expected one bind position per render vertex")
            var positions: [VectorEvidence] = []
            positions.reserveCapacity(rawPositions.count)
            for renderVertexIndex in rawPositions.indices {
                positions.append(try parseFloatVector3(
                    rawPositions[renderVertexIndex],
                    lexicalNegativeZeroPaths: lexicalNegativeZeroPaths,
                    path: "\(positionsPath)[\(renderVertexIndex)]"
                ))
            }
            result.append(MeshSourcePreset(
                preset: preset,
                assetID: assetID,
                recipeID: recipeID,
                bindVertexCount: bindVertexCount,
                bindPositions: positions
            ))
        }
        return result
    }

    private static func parseFloatVector3(
        _ raw: Any,
        lexicalNegativeZeroPaths: Set<String>,
        path: String
    ) throws -> VectorEvidence {
        let object = try ProducerSchemaV1.object(
            raw,
            path: path,
            required: ["bitPatterns", "values"]
        )
        let rawValues = try ProducerSchemaV1.array(
            ProducerSchemaV1.member("values", object, path),
            path: path + ".values"
        )
        let rawBitPatterns = try ProducerSchemaV1.array(
            ProducerSchemaV1.member("bitPatterns", object, path),
            path: path + ".bitPatterns"
        )
        try require(rawValues.count == 3, path + ".values", "expected exactly three Float components")
        try require(rawBitPatterns.count == 3, path + ".bitPatterns", "expected exactly three UInt32 components")
        var values: [Float] = []
        var bitPatterns: [UInt32] = []
        values.reserveCapacity(3)
        bitPatterns.reserveCapacity(3)
        for component in 0..<3 {
            let valuePath = "\(path).values[\(component)]"
            let bitPath = "\(path).bitPatterns[\(component)]"
            let numeric = try ProducerSchemaV1.finiteDouble(rawValues[component], path: valuePath)
            var value = Float(numeric)
            try require(value.isFinite, valuePath, "is not a finite Float")
            let bits = try ProducerSchemaV1.uint32(rawBitPatterns[component], path: bitPath)
            let lexicalNegativeZero = lexicalNegativeZeroPaths.contains(valuePath)
            if value == 0 {
                let foundationNegativeZero = value.bitPattern == 0x8000_0000
                try require(
                    foundationNegativeZero == lexicalNegativeZero,
                    valuePath,
                    "Foundation numeric sign disagrees with the original zero token"
                )
                value = Float(bitPattern: lexicalNegativeZero ? 0x8000_0000 : 0)
                let recordedNegativeZero = bits == 0x8000_0000
                try require(
                    recordedNegativeZero == lexicalNegativeZero,
                    path + "[\(component)]",
                    "numeric signed zero does not match its UInt32 bit pattern"
                )
            } else {
                try require(!lexicalNegativeZero, valuePath, "nonzero value was recorded as a negative-zero token")
            }
            try require(
                value.bitPattern == bits,
                path + "[\(component)]",
                "numeric Float component does not match its UInt32 bit pattern"
            )
            values.append(value)
            bitPatterns.append(bits)
        }
        return VectorEvidence(values: values, bitPatterns: bitPatterns)
    }

    private static func canonicalStrings(
        _ raw: Any,
        expected: [String],
        path: String
    ) throws -> [String] {
        let values = try ProducerSchemaV1.array(raw, path: path)
        try require(values.count == expected.count, path, "expected exactly \(expected.count) canonical strings")
        var result: [String] = []
        result.reserveCapacity(values.count)
        for index in expected.indices {
            let value = try ProducerSchemaV1.string(values[index], path: "\(path)[\(index)]")
            try require(value == expected[index], "\(path)[\(index)]", "expected \(expected[index])")
            result.append(value)
        }
        return result
    }

    private static func negativeZeroPositionPaths(
        _ presets: [MeshSourcePreset]
    ) -> Set<String> {
        var result: Set<String> = []
        for presetIndex in presets.indices {
            for renderVertexIndex in presets[presetIndex].bindPositions.indices {
                let position = presets[presetIndex].bindPositions[renderVertexIndex]
                for component in position.bitPatterns.indices
                where position.bitPatterns[component] == 0x8000_0000 {
                    result.insert(
                        "$.presets[\(presetIndex)].bindPositions[\(renderVertexIndex)].values[\(component)]"
                    )
                }
            }
        }
        return result
    }

    private static func validateBindPositionAliases(
        _ presets: [MeshSourcePreset],
        topology: MeshSourceTopology
    ) throws {
        for (presetIndex, preset) in presets.enumerated() {
            var firstRenderVertexBySourceID = [Int](
                repeating: -1,
                count: topology.sourceVertexCount
            )
            var countedAliasGroupBySourceID = [Bool](
                repeating: false,
                count: topology.sourceVertexCount
            )
            var aliasGroupCount = 0
            for renderVertexIndex in preset.bindPositions.indices {
                let sourceVertexID = topology.renderVertexSourceIDs[renderVertexIndex]
                let bits = preset.bindPositions[renderVertexIndex].bitPatterns
                let firstRenderVertex = firstRenderVertexBySourceID[sourceVertexID]
                if firstRenderVertex >= 0 {
                    let firstBits = preset.bindPositions[firstRenderVertex].bitPatterns
                    try require(
                        bits == firstBits,
                        "$.presets[\(presetIndex)].bindPositions[\(renderVertexIndex)]",
                        "render aliases for source vertex \(sourceVertexID) must bit-match bind position \(firstRenderVertex)"
                    )
                    if !countedAliasGroupBySourceID[sourceVertexID] {
                        countedAliasGroupBySourceID[sourceVertexID] = true
                        aliasGroupCount += 1
                    }
                } else {
                    firstRenderVertexBySourceID[sourceVertexID] = renderVertexIndex
                }
            }
            try require(
                aliasGroupCount == topology.sourceAliasGroupCount,
                "$.presets[\(presetIndex)].bindPositions",
                "expected exactly \(topology.sourceAliasGroupCount) bit-identical source alias groups, found \(aliasGroupCount)"
            )
        }
    }

    private static func validateProvenanceTopology(
        renderTriangleIndices: [Int],
        renderVertexSourceIDs: [Int],
        path: String
    ) throws -> ProvenanceTopologyFacts {
        let distinctSourceVertexCount = Set(renderVertexSourceIDs).count
        try require(
            distinctSourceVertexCount == 13_380,
            path,
            "expected exactly 13,380 distinct source vertices referenced by render aliases"
        )
        let extraRenderAliasCount = renderVertexSourceIDs.count - distinctSourceVertexCount
        try require(
            extraRenderAliasCount == 1_137,
            path,
            "expected exactly 1,137 extra render aliases beyond distinct source vertices"
        )
        var sourceMultiplicity: [Int: Int] = [:]
        sourceMultiplicity.reserveCapacity(distinctSourceVertexCount)
        for sourceVertexID in renderVertexSourceIDs {
            sourceMultiplicity[sourceVertexID, default: 0] += 1
        }
        let sourceAliasGroupCount = sourceMultiplicity.values.count { $0 > 1 }
        try require(
            sourceAliasGroupCount == 1_122,
            path,
            "expected exactly 1,122 source IDs with multiple render aliases"
        )

        var renderEdgeIncidence: [CanonicalEdge: Int] = [:]
        var sourceEdgeIncidence: [CanonicalEdge: Int] = [:]
        for offset in stride(from: 0, to: renderTriangleIndices.count, by: 3) {
            let render = [
                renderTriangleIndices[offset],
                renderTriangleIndices[offset + 1],
                renderTriangleIndices[offset + 2]
            ]
            let source = render.map { renderVertexSourceIDs[$0] }
            for corners in [(0, 1), (1, 2), (2, 0)] {
                renderEdgeIncidence[
                    CanonicalEdge(render[corners.0], render[corners.1]),
                    default: 0
                ] += 1
                sourceEdgeIncidence[
                    CanonicalEdge(source[corners.0], source[corners.1]),
                    default: 0
                ] += 1
            }
        }
        let renderBoundaryEdgeCount = renderEdgeIncidence.values.count { $0 == 1 }
        try require(
            renderBoundaryEdgeCount == 2_266,
            path,
            "expected exactly 2,266 apparent incidence-one render edges"
        )
        try require(
            sourceEdgeIncidence.count == 40_134,
            path,
            "expected exactly 40,134 canonical source edges"
        )
        if let invalid = sourceEdgeIncidence
            .filter({ $0.value != 2 })
            .min(by: { $0.key < $1.key }) {
            throw AtomicCollisionEvidenceError.contract(
                path: path,
                reason: "canonical source edge [\(invalid.key.low), \(invalid.key.high)] has incidence \(invalid.value), expected exactly two"
            )
        }
        let sourceEdgeIncidenceTwoCount = sourceEdgeIncidence.values.count { $0 == 2 }
        try require(
            sourceEdgeIncidenceTwoCount == 40_134,
            path,
            "expected exactly 40,134 canonical source edges with incidence two"
        )
        return ProvenanceTopologyFacts(
            distinctReferencedSourceVertexCount: distinctSourceVertexCount,
            extraRenderAliasCount: extraRenderAliasCount,
            sourceAliasGroupCount: sourceAliasGroupCount,
            renderIncidenceOneEdgeCount: renderBoundaryEdgeCount,
            canonicalSourceEdgeCount: sourceEdgeIncidence.count,
            sourceEdgeIncidenceTwoCount: sourceEdgeIncidenceTwoCount
        )
    }

    /// Canonical Humanoid topology identity: FNV-1a-64 over little-endian UInt32 words.
    static func topologyIdentity(
        renderVertexCount: Int,
        renderTriangleIndices: [UInt32]
    ) -> String {
        var hash: UInt64 = 0xcbf2_9ce4_8422_2325
        func append(_ word: UInt32) {
            for shift in stride(from: 0, through: 24, by: 8) {
                hash ^= UInt64((word >> UInt32(shift)) & 0xff)
                hash &*= 0x0000_0100_0000_01B3
            }
        }
        append(UInt32(clamping: renderVertexCount))
        for index in renderTriangleIndices { append(index) }
        return String(format: "%016llx", hash)
    }

    private static func requiredTrue(
        _ key: String,
        in object: [String: Any],
        path: String
    ) throws -> Bool {
        let value = try ProducerSchemaV1.bool(
            ProducerSchemaV1.member(key, object, path),
            path: path + "." + key
        )
        try require(value, path + "." + key, "must be explicitly true")
        return value
    }

    private static func requiredFalse(
        _ key: String,
        in object: [String: Any],
        path: String
    ) throws -> Bool {
        let value = try ProducerSchemaV1.bool(
            ProducerSchemaV1.member(key, object, path),
            path: path + "." + key
        )
        try require(!value, path + "." + key, "must be explicitly false")
        return value
    }

    private static func stringMember(
        _ key: String,
        _ object: [String: Any],
        _ path: String
    ) throws -> String {
        try ProducerSchemaV1.string(
            ProducerSchemaV1.member(key, object, path),
            path: path + "." + key
        )
    }

    private static func intMember(
        _ key: String,
        _ object: [String: Any],
        _ path: String
    ) throws -> Int {
        try ProducerSchemaV1.int(
            ProducerSchemaV1.member(key, object, path),
            path: path + "." + key
        )
    }

    private static func categoryIndex(
        _ category: MeshSourceTriangleMembershipCategory
    ) -> Int {
        switch category {
        case .singleSemanticCore: return 0
        case .multiSemanticBoundary: return 1
        case .mappedUnmappedBoundary: return 2
        case .allUnmapped: return 3
        }
    }

    private static func require(
        _ condition: @autoclosure () -> Bool,
        _ path: String,
        _ reason: @autoclosure () -> String
    ) throws {
        try ProducerSchemaV1.require(condition(), path, reason())
    }
}

/// Tracks lexical signed zero before Foundation numeric bridging and changes only bare `-0` to
/// `-0.0`, which preserves its sign through `JSONSerialization` without altering any other token.
private struct MeshJSONLexicalBridge {
    struct Result {
        let normalizedData: Data
        let negativeZeroPaths: Set<String>
    }

    private let bytes: [UInt8]
    private var index = 0
    private var output: [UInt8] = []
    private var negativeZeroPaths: Set<String> = []

    static func transform(_ data: Data) throws -> Result {
        var bridge = MeshJSONLexicalBridge(bytes: Array(data))
        bridge.output.reserveCapacity(data.count + 1_024)
        try bridge.parseValue(path: "$", depth: 0)
        bridge.copyWhitespace()
        guard bridge.index == bridge.bytes.count else {
            throw AtomicCollisionEvidenceError.malformedJSON(
                "unexpected trailing bytes at offset \(bridge.index)"
            )
        }
        return Result(
            normalizedData: Data(bridge.output),
            negativeZeroPaths: bridge.negativeZeroPaths
        )
    }

    private init(bytes: [UInt8]) {
        self.bytes = bytes
    }

    private mutating func parseValue(path: String, depth: Int) throws {
        guard depth <= 256 else {
            throw AtomicCollisionEvidenceError.malformedJSON("nesting exceeds 256 levels")
        }
        copyWhitespace()
        guard let byte = peek() else {
            throw AtomicCollisionEvidenceError.malformedJSON("unexpected end of input at \(path)")
        }
        switch byte {
        case 0x7B:
            try parseObject(path: path, depth: depth)
        case 0x5B:
            try parseArray(path: path, depth: depth)
        case 0x22:
            _ = try copyString(path: path)
        case 0x2D, 0x30...0x39:
            try copyNumber(path: path)
        case 0x74:
            try copyLiteral("true", path: path)
        case 0x66:
            try copyLiteral("false", path: path)
        case 0x6E:
            try copyLiteral("null", path: path)
        default:
            throw AtomicCollisionEvidenceError.malformedJSON(
                "unexpected byte at offset \(index) in \(path)"
            )
        }
    }

    private mutating func parseObject(path: String, depth: Int) throws {
        try copyExpected(0x7B, path: path)
        copyWhitespace()
        if copyIfPresent(0x7D) { return }
        while true {
            copyWhitespace()
            let key = try copyString(path: path)
            let memberPath = Self.memberPath(path, key)
            copyWhitespace()
            try copyExpected(0x3A, path: memberPath)
            try parseValue(path: memberPath, depth: depth + 1)
            copyWhitespace()
            if copyIfPresent(0x7D) { return }
            try copyExpected(0x2C, path: path)
        }
    }

    private mutating func parseArray(path: String, depth: Int) throws {
        try copyExpected(0x5B, path: path)
        copyWhitespace()
        if copyIfPresent(0x5D) { return }
        var elementIndex = 0
        while true {
            try parseValue(path: "\(path)[\(elementIndex)]", depth: depth + 1)
            elementIndex += 1
            copyWhitespace()
            if copyIfPresent(0x5D) { return }
            try copyExpected(0x2C, path: path)
        }
    }

    private mutating func copyString(path: String) throws -> String {
        let start = index
        guard peek() == 0x22 else {
            throw AtomicCollisionEvidenceError.malformedJSON(
                "expected string at offset \(index) in \(path)"
            )
        }
        index += 1
        var escaped = false
        while let byte = peek() {
            index += 1
            if escaped {
                escaped = false
            } else if byte == 0x5C {
                escaped = true
            } else if byte == 0x22 {
                let token = Array(bytes[start..<index])
                output.append(contentsOf: token)
                if !token.contains(0x5C) {
                    return String(decoding: token.dropFirst().dropLast(), as: UTF8.self)
                }
                do {
                    guard let decoded = try JSONSerialization.jsonObject(
                        with: Data(token),
                        options: [.fragmentsAllowed]
                    ) as? String else {
                        throw AtomicCollisionEvidenceError.malformedJSON(
                            "invalid string at offset \(start)"
                        )
                    }
                    return decoded
                } catch let error as AtomicCollisionEvidenceError {
                    throw error
                } catch {
                    throw AtomicCollisionEvidenceError.malformedJSON(
                        "invalid string at offset \(start): \(error.localizedDescription)"
                    )
                }
            }
        }
        throw AtomicCollisionEvidenceError.malformedJSON(
            "unterminated string at offset \(start)"
        )
    }

    private mutating func copyNumber(path: String) throws {
        let start = index
        if peek() == 0x2D { index += 1 }
        if peek() == 0x30 {
            index += 1
        } else {
            consumeDigits()
        }
        if peek() == 0x2E {
            index += 1
            consumeDigits()
        }
        if let exponent = peek(), exponent == 0x65 || exponent == 0x45 {
            index += 1
            if let sign = peek(), sign == 0x2B || sign == 0x2D { index += 1 }
            consumeDigits()
        }
        let token = Array(bytes[start..<index])
        if Self.isNegativeZero(token) {
            negativeZeroPaths.insert(path)
        }
        if token == [0x2D, 0x30] {
            output.append(contentsOf: [0x2D, 0x30, 0x2E, 0x30])
        } else {
            output.append(contentsOf: token)
        }
    }

    private mutating func consumeDigits() {
        while let byte = peek(), (0x30...0x39).contains(byte) {
            index += 1
        }
    }

    private mutating func copyLiteral(_ literal: String, path: String) throws {
        for byte in literal.utf8 {
            try copyExpected(byte, path: path)
        }
    }

    private mutating func copyExpected(_ expected: UInt8, path: String) throws {
        guard peek() == expected else {
            throw AtomicCollisionEvidenceError.malformedJSON(
                "expected JSON delimiter at offset \(index) in \(path)"
            )
        }
        output.append(expected)
        index += 1
    }

    private mutating func copyIfPresent(_ expected: UInt8) -> Bool {
        guard peek() == expected else { return false }
        output.append(expected)
        index += 1
        return true
    }

    private mutating func copyWhitespace() {
        while let byte = peek(),
              byte == 0x20 || byte == 0x09 || byte == 0x0A || byte == 0x0D {
            output.append(byte)
            index += 1
        }
    }

    private func peek() -> UInt8? {
        guard bytes.indices.contains(index) else { return nil }
        return bytes[index]
    }

    private static func isNegativeZero(_ token: [UInt8]) -> Bool {
        guard token.first == 0x2D else { return false }
        let significandEnd = token.firstIndex { $0 == 0x65 || $0 == 0x45 } ?? token.endIndex
        var sawDigit = false
        for byte in token[token.index(after: token.startIndex)..<significandEnd]
        where byte != 0x2E {
            sawDigit = true
            if byte != 0x30 { return false }
        }
        return sawDigit
    }

    private static func memberPath(_ base: String, _ key: String) -> String {
        if !key.isEmpty,
           key.unicodeScalars.allSatisfy({ scalar in
               CharacterSet.alphanumerics.contains(scalar) || scalar == "_"
           }) {
            return base + "." + key
        }
        return base + "[" + String(reflecting: key) + "]"
    }
}
