import Foundation

/// Identifies which input region contains an invalid ordinal.
public enum TriangleRegionSide: Sendable, Equatable {
    case first
    case second
}

/// Exact counts for the unique unordered regional-pair universe.
///
/// Distinct triangles sharing all three source IDs remain in `sharedSourceEdge`: sharing two or more
/// source IDs is sufficient for that partition bucket. `eligibleRegionalPairCount` means only that
/// the pair shares no source vertex; it does not make a finer geometric claim.
public struct TriangleRegionPairPartition: Sendable, Equatable {
    public let totalUniquePairCount: Int
    public let sameTrianglePairCount: Int
    public let sharedSourceEdgePairCount: Int
    public let sharedSourceVertexPairCount: Int
    public let eligibleRegionalPairCount: Int

    init(
        totalUniquePairCount: Int,
        sameTrianglePairCount: Int,
        sharedSourceEdgePairCount: Int,
        sharedSourceVertexPairCount: Int,
        eligibleRegionalPairCount: Int
    ) {
        self.totalUniquePairCount = totalUniquePairCount
        self.sameTrianglePairCount = sameTrianglePairCount
        self.sharedSourceEdgePairCount = sharedSourceEdgePairCount
        self.sharedSourceVertexPairCount = sharedSourceVertexPairCount
        self.eligibleRegionalPairCount = eligibleRegionalPairCount
    }
}

/// Deterministic bounds-level report for two normalized triangle-ordinal regions.
public struct TriangleRegionAABBReport: Sendable, Equatable {
    /// Ascending, duplicate-free first region.
    public let firstTriangleOrdinals: [Int]
    /// Ascending, duplicate-free second region.
    public let secondTriangleOrdinals: [Int]
    /// Exact partition of the complete unique unordered regional-pair universe.
    public let pairPartition: TriangleRegionPairPartition
    /// Unique lexicographically ordered pairs whose outward Float AABBs overlap.
    public let rawAABBCandidates: [TriangleOrdinalPair]
    /// Ordered subset of ``rawAABBCandidates`` containing only eligible regional pairs.
    public let eligibleAABBCandidates: [TriangleOrdinalPair]
}

/// Deterministic bounds-level report for the complete unordered surface pair universe.
///
/// `pairPartition` includes the diagonal same-triangle bucket. Only
/// `eligibleAABBCandidates` are geometric candidates: they have different ordinals and share no
/// source vertex. The unfiltered quadratic universe is counted analytically. Bounds candidates and
/// the source-adjacency partition are materialized; the bounds traversal is output-sensitive with
/// a quadratic all-overlap worst case.
public struct TriangleGlobalAABBReport: Sendable, Equatable {
    public let triangleCount: Int
    public let pairPartition: TriangleRegionPairPartition
    public let rawAABBCandidates: [TriangleOrdinalPair]
    public let eligibleAABBCandidates: [TriangleOrdinalPair]
}

/// Immutable reusable index for source-aware regional AABB reports.
public struct TriangleAABBQueryIndex: Sendable, Equatable {
    public let surface: IndexedTriangleSurface

    private let hierarchy: TriangleAABBHierarchy
    private let sharedSourceEdgePairs: [TriangleOrdinalPair]
    private let sharedSourceVertexPairs: [TriangleOrdinalPair]

    public init(surface: IndexedTriangleSurface) {
        self.surface = surface
        hierarchy = TriangleAABBHierarchy(surface: surface)
        let adjacency = Self.makeSourceAdjacency(surface.triangles)
        sharedSourceEdgePairs = adjacency.edgePairs
        sharedSourceVertexPairs = adjacency.vertexPairs
    }

    /// Normalizes two explicit regions and returns their exact partition plus AABB candidates.
    ///
    /// Region order and duplicate input ordinals would make a set-like request ambiguous, so each
    /// valid region is sorted and duplicate ordinals are rejected with a typed error. A pair is
    /// canonicalized to `(low, high)`, including `(n, n)` when both regions contain triangle `n`.
    public func report(
        firstRegion: [Int],
        secondRegion: [Int]
    ) throws -> TriangleRegionAABBReport {
        let first = try Self.normalizedRegion(
            firstRegion,
            side: .first,
            triangleCount: surface.triangleCount
        )
        let second = try Self.normalizedRegion(
            secondRegion,
            side: .second,
            triangleCount: surface.triangleCount
        )
        let commonCount = Self.commonOrdinalCount(first, second)
        let total = try Self.totalUniquePairCount(
            firstCount: first.count,
            secondCount: second.count,
            commonCount: commonCount
        )

        var firstSelection = Array(repeating: false, count: surface.triangleCount)
        var secondSelection = Array(repeating: false, count: surface.triangleCount)
        for ordinal in first { firstSelection[ordinal] = true }
        for ordinal in second { secondSelection[ordinal] = true }

        let sharedEdgeCount = Self.regionalCount(
            sharedSourceEdgePairs,
            firstSelection: firstSelection,
            secondSelection: secondSelection
        )
        let sharedVertexCount = Self.regionalCount(
            sharedSourceVertexPairs,
            firstSelection: firstSelection,
            secondSelection: secondSelection
        )
        guard commonCount <= total else {
            throw TriangleRegionAABBQueryError.partitionCountInconsistency
        }
        var eligibleCount = total - commonCount
        guard sharedEdgeCount <= eligibleCount else {
            throw TriangleRegionAABBQueryError.partitionCountInconsistency
        }
        eligibleCount -= sharedEdgeCount
        guard sharedVertexCount <= eligibleCount else {
            throw TriangleRegionAABBQueryError.partitionCountInconsistency
        }
        eligibleCount -= sharedVertexCount

        let rawCandidates = hierarchy.rawCandidates(
            firstSelection: firstSelection,
            secondSelection: secondSelection
        )
        let eligibleCandidates = rawCandidates.filter { pair in
            pair.low != pair.high
                && Self.sharedSourceIDCount(
                    surface.triangles[pair.low].sourceVertexIDs,
                    surface.triangles[pair.high].sourceVertexIDs
                ) == 0
        }

        return TriangleRegionAABBReport(
            firstTriangleOrdinals: first,
            secondTriangleOrdinals: second,
            pairPartition: TriangleRegionPairPartition(
                totalUniquePairCount: total,
                sameTrianglePairCount: commonCount,
                sharedSourceEdgePairCount: sharedEdgeCount,
                sharedSourceVertexPairCount: sharedVertexCount,
                eligibleRegionalPairCount: eligibleCount
            ),
            rawAABBCandidates: rawCandidates,
            eligibleAABBCandidates: eligibleCandidates
        )
    }

    /// Returns an exact source-aware partition and BVH-enumerated AABB candidates for the complete
    /// surface. It counts the unfiltered O(n²) universe analytically and materializes only AABB
    /// overlaps, with an unavoidable O(n²) worst case when every bounds pair overlaps.
    public func globalReport() throws -> TriangleGlobalAABBReport {
        let triangleCount = surface.triangleCount
        let total = try Self.totalSelfPairCount(triangleCount)
        let same = triangleCount
        let sharedEdge = sharedSourceEdgePairs.count
        let sharedVertex = sharedSourceVertexPairs.count
        guard same <= total,
              sharedEdge <= total - same,
              sharedVertex <= total - same - sharedEdge else {
            throw TriangleRegionAABBQueryError.partitionCountInconsistency
        }
        let eligible = total - same - sharedEdge - sharedVertex
        let rawCandidates = try hierarchy.rawSelfCandidates()
        let eligibleCandidates = rawCandidates.filter { pair in
            pair.low != pair.high
                && Self.sharedSourceIDCount(
                    surface.triangles[pair.low].sourceVertexIDs,
                    surface.triangles[pair.high].sourceVertexIDs
                ) == 0
        }
        return TriangleGlobalAABBReport(
            triangleCount: triangleCount,
            pairPartition: TriangleRegionPairPartition(
                totalUniquePairCount: total,
                sameTrianglePairCount: same,
                sharedSourceEdgePairCount: sharedEdge,
                sharedSourceVertexPairCount: sharedVertex,
                eligibleRegionalPairCount: eligible
            ),
            rawAABBCandidates: rawCandidates,
            eligibleAABBCandidates: eligibleCandidates
        )
    }

    private struct SourceOccurrence: Comparable {
        let sourceVertexID: Int
        let triangleOrdinal: Int

        static func < (lhs: SourceOccurrence, rhs: SourceOccurrence) -> Bool {
            if lhs.sourceVertexID != rhs.sourceVertexID {
                return lhs.sourceVertexID < rhs.sourceVertexID
            }
            return lhs.triangleOrdinal < rhs.triangleOrdinal
        }
    }

    private struct SourceAdjacency {
        let edgePairs: [TriangleOrdinalPair]
        let vertexPairs: [TriangleOrdinalPair]
    }

    private static func makeSourceAdjacency(
        _ triangles: [IndexedSurfaceTriangle]
    ) -> SourceAdjacency {
        var occurrences: [SourceOccurrence] = []
        for triangle in triangles {
            for corner in 0..<3 {
                occurrences.append(SourceOccurrence(
                    sourceVertexID: triangle.sourceVertexIDs[corner],
                    triangleOrdinal: triangle.ordinal
                ))
            }
        }
        occurrences.sort()

        var pairOccurrences: [TriangleOrdinalPair] = []
        var sourceStart = 0
        while sourceStart < occurrences.count {
            var sourceEnd = sourceStart + 1
            while sourceEnd < occurrences.count,
                  occurrences[sourceEnd].sourceVertexID
                    == occurrences[sourceStart].sourceVertexID {
                sourceEnd += 1
            }
            var firstIndex = sourceStart
            while firstIndex < sourceEnd {
                var secondIndex = firstIndex + 1
                while secondIndex < sourceEnd {
                    let firstOrdinal = occurrences[firstIndex].triangleOrdinal
                    let secondOrdinal = occurrences[secondIndex].triangleOrdinal
                    if firstOrdinal != secondOrdinal {
                        pairOccurrences.append(TriangleOrdinalPair(
                            firstOrdinal,
                            secondOrdinal
                        ))
                    }
                    secondIndex += 1
                }
                firstIndex += 1
            }
            sourceStart = sourceEnd
        }
        pairOccurrences.sort()

        var edgePairs: [TriangleOrdinalPair] = []
        var vertexPairs: [TriangleOrdinalPair] = []
        var pairStart = 0
        while pairStart < pairOccurrences.count {
            var pairEnd = pairStart + 1
            while pairEnd < pairOccurrences.count,
                  pairOccurrences[pairEnd] == pairOccurrences[pairStart] {
                pairEnd += 1
            }
            if pairEnd - pairStart >= 2 {
                edgePairs.append(pairOccurrences[pairStart])
            } else {
                vertexPairs.append(pairOccurrences[pairStart])
            }
            pairStart = pairEnd
        }
        return SourceAdjacency(edgePairs: edgePairs, vertexPairs: vertexPairs)
    }

    private static func normalizedRegion(
        _ region: [Int],
        side: TriangleRegionSide,
        triangleCount: Int
    ) throws -> [Int] {
        let sorted = region.sorted()
        var previous: Int?
        for ordinal in sorted {
            guard ordinal >= 0, ordinal < triangleCount else {
                throw TriangleRegionAABBQueryError.triangleOrdinalOutOfRange(
                    region: side,
                    ordinal: ordinal,
                    triangleCount: triangleCount
                )
            }
            guard ordinal != previous else {
                throw TriangleRegionAABBQueryError.duplicateTriangleOrdinal(
                    region: side,
                    ordinal: ordinal
                )
            }
            previous = ordinal
        }
        return sorted
    }

    private static func commonOrdinalCount(_ first: [Int], _ second: [Int]) -> Int {
        var firstIndex = 0
        var secondIndex = 0
        var count = 0
        while firstIndex < first.count, secondIndex < second.count {
            let firstOrdinal = first[firstIndex]
            let secondOrdinal = second[secondIndex]
            if firstOrdinal == secondOrdinal {
                count += 1
                firstIndex += 1
                secondIndex += 1
            } else if firstOrdinal < secondOrdinal {
                firstIndex += 1
            } else {
                secondIndex += 1
            }
        }
        return count
    }

    private static func totalUniquePairCount(
        firstCount: Int,
        secondCount: Int,
        commonCount: Int
    ) throws -> Int {
        let product = firstCount.multipliedReportingOverflow(by: secondCount)
        guard !product.overflow else {
            throw TriangleRegionAABBQueryError.pairCountOverflow
        }
        guard commonCount >= 2 else { return product.partialValue }
        let halfFirst: Int
        let halfSecond: Int
        if commonCount.isMultiple(of: 2) {
            halfFirst = commonCount / 2
            halfSecond = commonCount - 1
        } else {
            halfFirst = commonCount
            halfSecond = (commonCount - 1) / 2
        }
        let duplicateOrientations = halfFirst.multipliedReportingOverflow(by: halfSecond)
        guard !duplicateOrientations.overflow,
              duplicateOrientations.partialValue <= product.partialValue else {
            throw TriangleRegionAABBQueryError.pairCountOverflow
        }
        return product.partialValue - duplicateOrientations.partialValue
    }

    private static func totalSelfPairCount(_ count: Int) throws -> Int {
        guard count >= 0 else {
            throw TriangleRegionAABBQueryError.partitionCountInconsistency
        }
        let first: Int
        let second: Int
        if count.isMultiple(of: 2) {
            first = count / 2
            second = count + 1
        } else {
            first = count
            second = count / 2 + 1
        }
        let product = first.multipliedReportingOverflow(by: second)
        guard !product.overflow else {
            throw TriangleRegionAABBQueryError.pairCountOverflow
        }
        return product.partialValue
    }

    private static func regionalCount(
        _ pairs: [TriangleOrdinalPair],
        firstSelection: [Bool],
        secondSelection: [Bool]
    ) -> Int {
        pairs.count { pair in
            (firstSelection[pair.low] && secondSelection[pair.high])
                || (firstSelection[pair.high] && secondSelection[pair.low])
        }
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
}

extension CollisionQueries {
    /// Convenience entry point for one source-aware regional AABB report.
    public static func triangleRegionAABBReport(
        _ surface: IndexedTriangleSurface,
        firstRegion: [Int],
        secondRegion: [Int]
    ) throws -> TriangleRegionAABBReport {
        try TriangleAABBQueryIndex(surface: surface).report(
            firstRegion: firstRegion,
            secondRegion: secondRegion
        )
    }

    /// Convenience entry point for a complete source-aware surface AABB report.
    public static func triangleGlobalAABBReport(
        _ surface: IndexedTriangleSurface
    ) throws -> TriangleGlobalAABBReport {
        try TriangleAABBQueryIndex(surface: surface).globalReport()
    }
}

/// Typed failures for a source-aware regional AABB request.
public enum TriangleRegionAABBQueryError: LocalizedError, Sendable, Equatable {
    case duplicateTriangleOrdinal(region: TriangleRegionSide, ordinal: Int)
    case triangleOrdinalOutOfRange(
        region: TriangleRegionSide,
        ordinal: Int,
        triangleCount: Int
    )
    case pairCountOverflow
    case partitionCountInconsistency
    case duplicateGlobalAABBCandidate(TriangleOrdinalPair)

    public var errorDescription: String? {
        switch self {
        case let .duplicateTriangleOrdinal(region, ordinal):
            return "The \(Self.name(of: region)) triangle region repeats ordinal \(ordinal)"
        case let .triangleOrdinalOutOfRange(region, ordinal, triangleCount):
            return "The \(Self.name(of: region)) triangle region contains ordinal \(ordinal) outside 0..<\(triangleCount)"
        case .pairCountOverflow:
            return "The regional pair count exceeds Int capacity"
        case .partitionCountInconsistency:
            return "The regional pair partition counts are inconsistent"
        case .duplicateGlobalAABBCandidate(let pair):
            return "The global AABB traversal repeated pair (\(pair.low), \(pair.high))"
        }
    }

    private static func name(of region: TriangleRegionSide) -> String {
        switch region {
        case .first: return "first"
        case .second: return "second"
        }
    }
}
