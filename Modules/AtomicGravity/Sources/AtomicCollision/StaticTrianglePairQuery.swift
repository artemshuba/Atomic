import Foundation

/// Closed relationship of two static triangles at one instant.
public enum StaticTrianglePairClassification: Sendable, Equatable {
    /// The represented closed primitive sets have no common point.
    case separated
    /// The represented closed primitive sets share at least one point, including boundary contact.
    case intersectingOrTouching
    /// An exact arithmetic invariant failed before a truthful classification was available.
    case uncertainty
}

/// Exact geometric dimension of a structurally valid triangle after degeneracy reduction.
public enum TrianglePrimitiveDimension: Int, Sendable, Equatable {
    case point = 0
    case segment = 1
    case area = 2
}

/// One original feature identified without constructing an approximate contact position.
public enum StaticTriangleFeature: Sendable, Equatable {
    case vertex(corner: Int)
    case edge(firstCorner: Int, secondCorner: Int)
    case face
}

/// Original triangle ordinal and feature participating in a closed-set contact.
public struct StaticTriangleFeatureReference: Sendable, Equatable {
    public let triangleOrdinal: Int
    public let feature: StaticTriangleFeature

    init(triangleOrdinal: Int, feature: StaticTriangleFeature) {
        self.triangleOrdinal = triangleOrdinal
        self.feature = feature
    }
}

/// Deterministic kind of exact topological contact evidence.
public enum StaticTriangleContactKind: Sendable, Equatable {
    case coincidentPoints
    case pointOnSegment
    case pointOnArea
    case segmentSegment
    case segmentThroughArea
}

/// A deterministic pair of original features witnessing closed-set contact.
///
/// No approximate intersection position is reported. Replaying the identified feature pair through
/// the same exact predicates reproduces the contact decision from the original Float inputs. Corner
/// identity follows the caller's winding, so a vertex permutation may change this witness while the
/// classification and primitive dimensions remain invariant.
public struct StaticTriangleContactWitness: Sendable, Equatable {
    public let kind: StaticTriangleContactKind
    public let firstFeature: StaticTriangleFeatureReference
    public let secondFeature: StaticTriangleFeatureReference

    init(
        kind: StaticTriangleContactKind,
        firstFeature: StaticTriangleFeatureReference,
        secondFeature: StaticTriangleFeatureReference
    ) {
        self.kind = kind
        self.firstFeature = firstFeature
        self.secondFeature = secondFeature
    }
}

/// Predicate family whose arithmetic invariant failed.
public enum StaticTrianglePredicateKind: Sendable, Equatable {
    case orientation2D
    case orientation3D
}

/// Exact decision evidence for the complete primitive dispatch.
public enum StaticTrianglePairEvidence: Sendable, Equatable {
    /// Every closed feature path for the reduced primitive pair was exhausted.
    case exhaustiveClosedFeatureSeparation
    /// The identified original features share at least one exact point.
    case closedContact(StaticTriangleContactWitness)
    /// A validated finite input unexpectedly failed an exact predicate invariant.
    case arithmeticInvariantFailure(predicate: StaticTrianglePredicateKind)
}

/// Counts deterministic predicate resolutions used by one query.
public struct StaticTrianglePredicateSummary: Sendable, Equatable {
    public let evaluationCount: Int
    public let fastFilterCount: Int
    public let exactFallbackCount: Int

    init(evaluationCount: Int, exactFallbackCount: Int) {
        self.evaluationCount = evaluationCount
        self.exactFallbackCount = exactFallbackCount
        fastFilterCount = evaluationCount - exactFallbackCount
    }
}

/// Exact closed static relationship, primitive dimensions, and replayable evidence for a pair.
public struct StaticTrianglePairQueryResult: Sendable, Equatable {
    public let pair: TriangleOrdinalPair
    /// Present for every successfully reduced first triangle. Both dimensions are present whenever
    /// `classification` is not ``StaticTrianglePairClassification/uncertainty``.
    public let firstPrimitiveDimension: TrianglePrimitiveDimension?
    /// Present for every successfully reduced second triangle.
    public let secondPrimitiveDimension: TrianglePrimitiveDimension?
    public let evidence: StaticTrianglePairEvidence
    public let predicateSummary: StaticTrianglePredicateSummary

    public var classification: StaticTrianglePairClassification {
        switch evidence {
        case .exhaustiveClosedFeatureSeparation:
            return .separated
        case .closedContact:
            return .intersectingOrTouching
        case .arithmeticInvariantFailure:
            return .uncertainty
        }
    }

    public var contactWitness: StaticTriangleContactWitness? {
        guard case .closedContact(let witness) = evidence else { return nil }
        return witness
    }
}

/// Typed input failures for a static triangle-pair query.
public enum StaticTrianglePairQueryError: LocalizedError, Sendable, Equatable {
    case triangleOrdinalOutOfRange(ordinal: Int, triangleCount: Int)

    public var errorDescription: String? {
        switch self {
        case let .triangleOrdinalOutOfRange(ordinal, triangleCount):
            return "Triangle ordinal \(ordinal) is outside 0..<\(triangleCount)"
        }
    }
}

extension CollisionQueries {
    /// Classifies the exact closed static relationship of two triangles.
    ///
    /// The query reduces zero-area inputs to points or segments, retains identical and source-adjacent
    /// pairs, and treats every exact zero as contact. It performs no distance query, sweep, response,
    /// candidate-coverage certification, or winner selection.
    public static func triangleTriangle(
        _ pair: TriangleOrdinalPair,
        in surface: IndexedTriangleSurface
    ) throws -> StaticTrianglePairQueryResult {
        for ordinal in [pair.low, pair.high] {
            guard ordinal >= 0, ordinal < surface.triangleCount else {
                throw StaticTrianglePairQueryError.triangleOrdinalOutOfRange(
                    ordinal: ordinal,
                    triangleCount: surface.triangleCount
                )
            }
        }
        var query = StaticTrianglePairEngine(pair: pair, surface: surface)
        return query.run()
    }
}

private enum TriangleProjectionPlane: CaseIterable {
    case xy
    case xz
    case yz

    func project(_ point: SIMD3<Float>) -> SIMD2<Float> {
        switch self {
        case .xy: return SIMD2<Float>(point.x, point.y)
        case .xz: return SIMD2<Float>(point.x, point.z)
        case .yz: return SIMD2<Float>(point.y, point.z)
        }
    }
}

private struct PrimitiveCorner {
    let triangleOrdinal: Int
    let corner: Int
    let position: SIMD3<Float>

    var vertexFeature: StaticTriangleFeatureReference {
        StaticTriangleFeatureReference(
            triangleOrdinal: triangleOrdinal,
            feature: .vertex(corner: corner)
        )
    }
}

private struct PrimitiveSegment {
    let first: PrimitiveCorner
    let second: PrimitiveCorner

    var triangleOrdinal: Int { first.triangleOrdinal }

    var edgeFeature: StaticTriangleFeatureReference {
        StaticTriangleFeatureReference(
            triangleOrdinal: triangleOrdinal,
            feature: .edge(
                firstCorner: min(first.corner, second.corner),
                secondCorner: max(first.corner, second.corner)
            )
        )
    }
}

private struct PrimitiveArea {
    let corners: [PrimitiveCorner]
    let projection: TriangleProjectionPlane
    let projectedOrientation: ExactPredicateSign

    var triangleOrdinal: Int { corners[0].triangleOrdinal }

    var faceFeature: StaticTriangleFeatureReference {
        StaticTriangleFeatureReference(triangleOrdinal: triangleOrdinal, feature: .face)
    }

    var edges: [PrimitiveSegment] {
        [
            PrimitiveSegment(first: corners[0], second: corners[1]),
            PrimitiveSegment(first: corners[1], second: corners[2]),
            PrimitiveSegment(first: corners[2], second: corners[0])
        ]
    }
}

private enum ReducedTrianglePrimitive {
    case point(PrimitiveCorner)
    case segment(PrimitiveSegment)
    case area(PrimitiveArea)

    var dimension: TrianglePrimitiveDimension {
        switch self {
        case .point: return .point
        case .segment: return .segment
        case .area: return .area
        }
    }
}

private struct PredicateInvariantFailure: Error {
    let predicate: StaticTrianglePredicateKind
}

private struct StaticTrianglePredicateRecorder {
    private(set) var evaluationCount = 0
    private(set) var exactFallbackCount = 0

    var summary: StaticTrianglePredicateSummary {
        StaticTrianglePredicateSummary(
            evaluationCount: evaluationCount,
            exactFallbackCount: exactFallbackCount
        )
    }

    mutating func orient2D(
        _ first: SIMD2<Float>,
        _ second: SIMD2<Float>,
        _ third: SIMD2<Float>
    ) throws(PredicateInvariantFailure) -> ExactPredicateSign {
        do {
            let evidence = try ExactFloatPredicates.orient2D(first, second, third)
            evaluationCount += 1
            if evidence.resolution == .exactFallback { exactFallbackCount += 1 }
            return evidence.sign
        } catch {
            throw PredicateInvariantFailure(predicate: .orientation2D)
        }
    }

    mutating func orient3D(
        _ first: SIMD3<Float>,
        _ second: SIMD3<Float>,
        _ third: SIMD3<Float>,
        _ fourth: SIMD3<Float>
    ) throws(PredicateInvariantFailure) -> ExactPredicateSign {
        do {
            let evidence = try ExactFloatPredicates.orient3D(first, second, third, fourth)
            evaluationCount += 1
            if evidence.resolution == .exactFallback { exactFallbackCount += 1 }
            return evidence.sign
        } catch {
            throw PredicateInvariantFailure(predicate: .orientation3D)
        }
    }
}

private struct StaticTrianglePairEngine {
    let pair: TriangleOrdinalPair
    let surface: IndexedTriangleSurface
    private var predicates = StaticTrianglePredicateRecorder()
    private var firstDimension: TrianglePrimitiveDimension?
    private var secondDimension: TrianglePrimitiveDimension?

    init(pair: TriangleOrdinalPair, surface: IndexedTriangleSurface) {
        self.pair = pair
        self.surface = surface
    }

    mutating func run() -> StaticTrianglePairQueryResult {
        do {
            let first = try reduce(surface.triangles[pair.low])
            firstDimension = first.dimension
            let second = try reduce(surface.triangles[pair.high])
            secondDimension = second.dimension
            let witness = try contact(first, second)
            let evidence: StaticTrianglePairEvidence = witness.map {
                .closedContact($0)
            } ?? .exhaustiveClosedFeatureSeparation
            return result(evidence)
        } catch let failure {
            return result(.arithmeticInvariantFailure(predicate: failure.predicate))
        }
    }

    private func result(
        _ evidence: StaticTrianglePairEvidence
    ) -> StaticTrianglePairQueryResult {
        StaticTrianglePairQueryResult(
            pair: pair,
            firstPrimitiveDimension: firstDimension,
            secondPrimitiveDimension: secondDimension,
            evidence: evidence,
            predicateSummary: predicates.summary
        )
    }

    private mutating func reduce(
        _ triangle: IndexedSurfaceTriangle
    ) throws(PredicateInvariantFailure) -> ReducedTrianglePrimitive {
        let render = triangle.renderVertexIndices
        let corners = [
            PrimitiveCorner(
                triangleOrdinal: triangle.ordinal,
                corner: 0,
                position: surface.positions[render.x]
            ),
            PrimitiveCorner(
                triangleOrdinal: triangle.ordinal,
                corner: 1,
                position: surface.positions[render.y]
            ),
            PrimitiveCorner(
                triangleOrdinal: triangle.ordinal,
                corner: 2,
                position: surface.positions[render.z]
            )
        ]
        if equal(corners[0].position, corners[1].position),
           equal(corners[0].position, corners[2].position) {
            return .point(corners[0])
        }

        for projection in TriangleProjectionPlane.allCases {
            let orientation = try predicates.orient2D(
                projection.project(corners[0].position),
                projection.project(corners[1].position),
                projection.project(corners[2].position)
            )
            if orientation != .zero {
                return .area(PrimitiveArea(
                    corners: corners,
                    projection: projection,
                    projectedOrientation: orientation
                ))
            }
        }

        return .segment(extremeSegment(corners))
    }

    private func extremeSegment(_ corners: [PrimitiveCorner]) -> PrimitiveSegment {
        for axis in 0..<3 {
            var low = corners[0]
            var high = corners[0]
            for corner in corners.dropFirst() {
                if corner.position[axis] < low.position[axis] { low = corner }
                if corner.position[axis] > high.position[axis] { high = corner }
            }
            if low.position[axis] != high.position[axis] {
                return PrimitiveSegment(first: low, second: high)
            }
        }
        return PrimitiveSegment(first: corners[0], second: corners[1])
    }

    private mutating func contact(
        _ first: ReducedTrianglePrimitive,
        _ second: ReducedTrianglePrimitive
    ) throws(PredicateInvariantFailure) -> StaticTriangleContactWitness? {
        switch (first, second) {
        case let (.point(firstPoint), .point(secondPoint)):
            guard equal(firstPoint.position, secondPoint.position) else { return nil }
            return witness(
                .coincidentPoints,
                firstPoint.vertexFeature,
                secondPoint.vertexFeature
            )

        case let (.point(point), .segment(segment)):
            guard try pointOnSegment(point.position, segment) else { return nil }
            return witness(.pointOnSegment, point.vertexFeature, segment.edgeFeature)

        case let (.segment(segment), .point(point)):
            guard try pointOnSegment(point.position, segment) else { return nil }
            return witness(.pointOnSegment, segment.edgeFeature, point.vertexFeature)

        case let (.point(point), .area(area)):
            guard try pointOnArea(point.position, area) else { return nil }
            return witness(.pointOnArea, point.vertexFeature, area.faceFeature)

        case let (.area(area), .point(point)):
            guard try pointOnArea(point.position, area) else { return nil }
            return witness(.pointOnArea, area.faceFeature, point.vertexFeature)

        case let (.segment(firstSegment), .segment(secondSegment)):
            guard try segmentsIntersect(firstSegment, secondSegment) else { return nil }
            return witness(
                .segmentSegment,
                firstSegment.edgeFeature,
                secondSegment.edgeFeature
            )

        case let (.segment(segment), .area(area)):
            return try segmentAreaContact(segment, area)

        case let (.area(area), .segment(segment)):
            return try segmentAreaContact(segment, area)

        case let (.area(firstArea), .area(secondArea)):
            // Fixed cyclic edge order supplies both noncoplanar boundary crossings and the closed
            // endpoint paths needed for coplanar containment. The reverse pass handles strict
            // containment in either direction.
            for edge in firstArea.edges {
                if let contact = try segmentAreaContact(edge, secondArea) { return contact }
            }
            for edge in secondArea.edges {
                if let contact = try segmentAreaContact(edge, firstArea) { return contact }
            }
            return nil
        }
    }

    private mutating func pointOnSegment(
        _ point: SIMD3<Float>,
        _ segment: PrimitiveSegment
    ) throws(PredicateInvariantFailure) -> Bool {
        for projection in TriangleProjectionPlane.allCases {
            let sign = try predicates.orient2D(
                projection.project(segment.first.position),
                projection.project(segment.second.position),
                projection.project(point)
            )
            if sign != .zero { return false }
        }
        for axis in 0..<3 {
            let lower = min(segment.first.position[axis], segment.second.position[axis])
            let upper = max(segment.first.position[axis], segment.second.position[axis])
            if point[axis] < lower || point[axis] > upper { return false }
        }
        return true
    }

    private mutating func pointOnArea(
        _ point: SIMD3<Float>,
        _ area: PrimitiveArea
    ) throws(PredicateInvariantFailure) -> Bool {
        let plane = try predicates.orient3D(
            area.corners[0].position,
            area.corners[1].position,
            area.corners[2].position,
            point
        )
        guard plane == .zero else { return false }
        return try projectedPointInsideArea(point, area)
    }

    private mutating func projectedPointInsideArea(
        _ point: SIMD3<Float>,
        _ area: PrimitiveArea
    ) throws(PredicateInvariantFailure) -> Bool {
        var signs: [ExactPredicateSign] = []
        for edge in area.edges {
            signs.append(try predicates.orient2D(
                area.projection.project(edge.first.position),
                area.projection.project(edge.second.position),
                area.projection.project(point)
            ))
        }
        switch area.projectedOrientation {
        case .positive:
            return !signs.contains(.negative)
        case .negative:
            return !signs.contains(.positive)
        case .zero:
            return false
        }
    }

    private mutating func segmentsIntersect(
        _ first: PrimitiveSegment,
        _ second: PrimitiveSegment
    ) throws(PredicateInvariantFailure) -> Bool {
        let coplanarity = try predicates.orient3D(
            first.first.position,
            first.second.position,
            second.first.position,
            second.second.position
        )
        guard coplanarity == .zero else { return false }

        var injectiveProjection: TriangleProjectionPlane?
        for projection in TriangleProjectionPlane.allCases {
            let firstAgainstSecondStart = try predicates.orient2D(
                projection.project(first.first.position),
                projection.project(first.second.position),
                projection.project(second.first.position)
            )
            if firstAgainstSecondStart != .zero {
                injectiveProjection = projection
                break
            }
            let firstAgainstSecondEnd = try predicates.orient2D(
                projection.project(first.first.position),
                projection.project(first.second.position),
                projection.project(second.second.position)
            )
            if firstAgainstSecondEnd != .zero {
                injectiveProjection = projection
                break
            }
        }

        guard let projection = injectiveProjection else {
            return collinearSegmentsOverlap(first, second)
        }
        return try projectedSegmentsIntersect(first, second, projection: projection)
    }

    private mutating func projectedSegmentsIntersect(
        _ first: PrimitiveSegment,
        _ second: PrimitiveSegment,
        projection: TriangleProjectionPlane
    ) throws(PredicateInvariantFailure) -> Bool {
        let firstStart = projection.project(first.first.position)
        let firstEnd = projection.project(first.second.position)
        let secondStart = projection.project(second.first.position)
        let secondEnd = projection.project(second.second.position)
        let firstToSecondStart = try predicates.orient2D(firstStart, firstEnd, secondStart)
        let firstToSecondEnd = try predicates.orient2D(firstStart, firstEnd, secondEnd)
        let secondToFirstStart = try predicates.orient2D(secondStart, secondEnd, firstStart)
        let secondToFirstEnd = try predicates.orient2D(secondStart, secondEnd, firstEnd)

        if firstToSecondStart == .zero,
           projectedPoint(secondStart, liesOn: firstStart, firstEnd) {
            return true
        }
        if firstToSecondEnd == .zero,
           projectedPoint(secondEnd, liesOn: firstStart, firstEnd) {
            return true
        }
        if secondToFirstStart == .zero,
           projectedPoint(firstStart, liesOn: secondStart, secondEnd) {
            return true
        }
        if secondToFirstEnd == .zero,
           projectedPoint(firstEnd, liesOn: secondStart, secondEnd) {
            return true
        }
        return opposite(firstToSecondStart, firstToSecondEnd)
            && opposite(secondToFirstStart, secondToFirstEnd)
    }

    private func projectedPoint(
        _ point: SIMD2<Float>,
        liesOn first: SIMD2<Float>,
        _ second: SIMD2<Float>
    ) -> Bool {
        point.x >= min(first.x, second.x) && point.x <= max(first.x, second.x)
            && point.y >= min(first.y, second.y) && point.y <= max(first.y, second.y)
    }

    private func collinearSegmentsOverlap(
        _ first: PrimitiveSegment,
        _ second: PrimitiveSegment
    ) -> Bool {
        for axis in 0..<3 where first.first.position[axis] != first.second.position[axis] {
            let firstLow = min(first.first.position[axis], first.second.position[axis])
            let firstHigh = max(first.first.position[axis], first.second.position[axis])
            let secondLow = min(second.first.position[axis], second.second.position[axis])
            let secondHigh = max(second.first.position[axis], second.second.position[axis])
            return max(firstLow, secondLow) <= min(firstHigh, secondHigh)
        }
        return equal(first.first.position, second.first.position)
    }

    private mutating func segmentAreaContact(
        _ segment: PrimitiveSegment,
        _ area: PrimitiveArea
    ) throws(PredicateInvariantFailure) -> StaticTriangleContactWitness? {
        let firstPlaneSign = try predicates.orient3D(
            area.corners[0].position,
            area.corners[1].position,
            area.corners[2].position,
            segment.first.position
        )
        let secondPlaneSign = try predicates.orient3D(
            area.corners[0].position,
            area.corners[1].position,
            area.corners[2].position,
            segment.second.position
        )

        if firstPlaneSign == .zero,
           try projectedPointInsideArea(segment.first.position, area) {
            return witness(.pointOnArea, segment.first.vertexFeature, area.faceFeature)
        }
        if secondPlaneSign == .zero,
           try projectedPointInsideArea(segment.second.position, area) {
            return witness(.pointOnArea, segment.second.vertexFeature, area.faceFeature)
        }

        if firstPlaneSign == .zero, secondPlaneSign == .zero {
            for edge in area.edges {
                if try segmentsIntersect(segment, edge) {
                    return witness(.segmentSegment, segment.edgeFeature, edge.edgeFeature)
                }
            }
            return nil
        }
        if firstPlaneSign == .zero || secondPlaneSign == .zero {
            return nil
        }
        guard opposite(firstPlaneSign, secondPlaneSign) else { return nil }

        var edgeSigns: [ExactPredicateSign] = []
        for edge in area.edges {
            edgeSigns.append(try predicates.orient3D(
                segment.first.position,
                segment.second.position,
                edge.first.position,
                edge.second.position
            ))
        }
        let allNonnegative = !edgeSigns.contains(.negative)
        let allNonpositive = !edgeSigns.contains(.positive)
        guard allNonnegative || allNonpositive else { return nil }
        return witness(.segmentThroughArea, segment.edgeFeature, area.faceFeature)
    }

    private func witness(
        _ kind: StaticTriangleContactKind,
        _ first: StaticTriangleFeatureReference,
        _ second: StaticTriangleFeatureReference
    ) -> StaticTriangleContactWitness {
        if featureKey(second) < featureKey(first) {
            return StaticTriangleContactWitness(
                kind: kind,
                firstFeature: second,
                secondFeature: first
            )
        }
        return StaticTriangleContactWitness(
            kind: kind,
            firstFeature: first,
            secondFeature: second
        )
    }

    private func featureKey(
        _ reference: StaticTriangleFeatureReference
    ) -> (Int, Int, Int, Int) {
        switch reference.feature {
        case .vertex(let corner):
            return (reference.triangleOrdinal, 0, corner, corner)
        case let .edge(firstCorner, secondCorner):
            return (reference.triangleOrdinal, 1, firstCorner, secondCorner)
        case .face:
            return (reference.triangleOrdinal, 2, 0, 0)
        }
    }

    private func equal(_ first: SIMD3<Float>, _ second: SIMD3<Float>) -> Bool {
        first.x == second.x && first.y == second.y && first.z == second.z
    }

    private func opposite(_ first: ExactPredicateSign, _ second: ExactPredicateSign) -> Bool {
        (first == .negative && second == .positive)
            || (first == .positive && second == .negative)
    }
}
