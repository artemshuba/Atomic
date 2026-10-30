/// Canonical unordered pair of stable triangle ordinals. Equal ordinals are allowed.
public struct TriangleOrdinalPair: Hashable, Sendable, Comparable {
    public let low: Int
    public let high: Int

    public init(_ first: Int, _ second: Int) {
        low = min(first, second)
        high = max(first, second)
    }

    public static func < (lhs: TriangleOrdinalPair, rhs: TriangleOrdinalPair) -> Bool {
        if lhs.low != rhs.low { return lhs.low < rhs.low }
        return lhs.high < rhs.high
    }
}

/// Immutable deterministic hierarchy used only to enumerate bounds-level AABB candidates.
///
/// Each branch splits the longest triangle-centroid extent. Exact extent ties prefer x, then y,
/// then z. Centroid ties prefer the original triangle ordinal. Surface storage remains untouched;
/// only a private ordinal array is reordered while building the hierarchy.
struct TriangleAABBHierarchy: Sendable, Equatable {
    private static let leafCapacity = 4

    private indirect enum Node: Sendable, Equatable {
        case leaf(bounds: TriangleAABB, ordinals: [Int])
        case branch(bounds: TriangleAABB, axis: Int, left: Node, right: Node)

        var bounds: TriangleAABB {
            switch self {
            case .leaf(let bounds, _), .branch(let bounds, _, _, _):
                return bounds
            }
        }
    }

    private let triangles: [IndexedSurfaceTriangle]
    private let root: Node?

    init(surface: IndexedTriangleSurface) {
        triangles = surface.triangles
        let centroids = surface.triangles.map { triangle in
            let first = surface.positions[triangle.renderVertexIndices.x]
            let second = surface.positions[triangle.renderVertexIndices.y]
            let third = surface.positions[triangle.renderVertexIndices.z]
            return SIMD3<Double>(
                (Double(first.x) + Double(second.x) + Double(third.x)) / 3,
                (Double(first.y) + Double(second.y) + Double(third.y)) / 3,
                (Double(first.z) + Double(second.z) + Double(third.z)) / 3
            )
        }
        root = Self.makeNode(
            ordinals: Array(surface.triangles.indices),
            triangles: surface.triangles,
            centroids: centroids
        )
    }

    /// Returns unique lexicographically ordered raw AABB candidates for two validated selections.
    func rawCandidates(
        firstSelection: [Bool],
        secondSelection: [Bool]
    ) -> [TriangleOrdinalPair] {
        guard firstSelection.count == triangles.count,
              secondSelection.count == triangles.count,
              let root,
              let firstRoot = restricted(root, selection: firstSelection),
              let secondRoot = restricted(root, selection: secondSelection) else {
            return []
        }

        var candidates: [TriangleOrdinalPair] = []
        collectCandidates(firstRoot, secondRoot, into: &candidates)
        candidates.sort()
        return Self.removingAdjacentDuplicates(candidates)
    }

    /// Returns every unique unordered self-pair whose outward Float AABBs overlap.
    ///
    /// The traversal visits each BVH subtree against itself and each disjoint child pair once. It
    /// is output-sensitive: only AABB overlaps are materialized, with an unavoidable quadratic
    /// worst case when every AABB overlaps. Diagonal `(n, n)` pairs are retained so callers can
    /// report them separately from geometric candidates.
    func rawSelfCandidates() throws -> [TriangleOrdinalPair] {
        guard let root else { return [] }
        var candidates: [TriangleOrdinalPair] = []
        collectSelfCandidates(root, into: &candidates)
        candidates.sort()
        for index in candidates.indices.dropFirst()
        where candidates[index - 1] == candidates[index] {
            throw TriangleRegionAABBQueryError.duplicateGlobalAABBCandidate(
                candidates[index]
            )
        }
        return candidates
    }

    /// Outward bounds of every triangle, or `nil` for an empty surface.
    var rootBounds: TriangleAABB? { root?.bounds }

    /// Returns the ordinals whose outward AABB overlaps the closed box `minimum...maximum`, ascending.
    func ordinals(overlappingMinimum minimum: SIMD3<Float>, maximum: SIMD3<Float>) -> [Int] {
        guard let root else { return [] }
        var result: [Int] = []
        collectOverlapping(root, minimum: minimum, maximum: maximum, into: &result)
        result.sort()
        return result
    }

    /// Visits triangles whose outward AABB, grown by `halfExtents`, meets the segment
    /// `origin + fraction * translation` for a fraction in `0...limit`. Nearer subtrees go first and
    /// `visit` returns the limit to continue with, so a closest-hit caller prunes farther subtrees.
    func sweep(
        origin: SIMD3<Float>,
        translation: SIMD3<Float>,
        halfExtents: SIMD3<Float>,
        limit: Float,
        visit: (_ ordinal: Int, _ limit: Float) -> Float
    ) {
        guard let root else { return }
        let ray = SweepRay(origin: origin, translation: translation, halfExtents: halfExtents)
        var currentLimit = limit
        guard let entry = ray.entryFraction(root.bounds, limit: currentLimit) else { return }
        sweep(root, entry: entry, ray: ray, limit: &currentLimit, visit: visit)
    }

    private func collectOverlapping(
        _ node: Node,
        minimum: SIMD3<Float>,
        maximum: SIMD3<Float>,
        into result: inout [Int]
    ) {
        guard Self.overlaps(node.bounds, minimum: minimum, maximum: maximum) else { return }
        switch node {
        case .leaf(_, let ordinals):
            for ordinal in ordinals
            where triangles.indices.contains(ordinal)
                && Self.overlaps(triangles[ordinal].aabb, minimum: minimum, maximum: maximum) {
                result.append(ordinal)
            }
        case .branch(_, _, let left, let right):
            collectOverlapping(left, minimum: minimum, maximum: maximum, into: &result)
            collectOverlapping(right, minimum: minimum, maximum: maximum, into: &result)
        }
    }

    private func sweep(
        _ node: Node,
        entry: Float,
        ray: SweepRay,
        limit: inout Float,
        visit: (_ ordinal: Int, _ limit: Float) -> Float
    ) {
        guard entry <= limit else { return }
        switch node {
        case .leaf(_, let ordinals):
            for ordinal in ordinals where triangles.indices.contains(ordinal) {
                guard let triangleEntry = ray.entryFraction(triangles[ordinal].aabb, limit: limit) else {
                    continue
                }
                if triangleEntry <= limit {
                    limit = visit(ordinal, limit)
                }
            }
        case .branch(_, _, let left, let right):
            let leftEntry = ray.entryFraction(left.bounds, limit: limit)
            let rightEntry = ray.entryFraction(right.bounds, limit: limit)
            switch (leftEntry, rightEntry) {
            case (nil, nil):
                return
            case (.some(let only), nil):
                sweep(left, entry: only, ray: ray, limit: &limit, visit: visit)
            case (nil, .some(let only)):
                sweep(right, entry: only, ray: ray, limit: &limit, visit: visit)
            case (.some(let leftValue), .some(let rightValue)):
                // Nearer child first; an exact tie keeps the left child first for determinism.
                if rightValue < leftValue {
                    sweep(right, entry: rightValue, ray: ray, limit: &limit, visit: visit)
                    sweep(left, entry: leftValue, ray: ray, limit: &limit, visit: visit)
                } else {
                    sweep(left, entry: leftValue, ray: ray, limit: &limit, visit: visit)
                    sweep(right, entry: rightValue, ray: ray, limit: &limit, visit: visit)
                }
            }
        }
    }

    private static func overlaps(
        _ bounds: TriangleAABB,
        minimum: SIMD3<Float>,
        maximum: SIMD3<Float>
    ) -> Bool {
        bounds.minimum.x <= maximum.x && minimum.x <= bounds.maximum.x
            && bounds.minimum.y <= maximum.y && minimum.y <= bounds.maximum.y
            && bounds.minimum.z <= maximum.z && minimum.z <= bounds.maximum.z
    }

    private static func makeNode(
        ordinals: [Int],
        triangles: [IndexedSurfaceTriangle],
        centroids: [SIMD3<Double>]
    ) -> Node? {
        guard let bounds = bounds(for: ordinals, triangles: triangles) else { return nil }
        guard ordinals.count > leafCapacity else {
            return .leaf(bounds: bounds, ordinals: ordinals)
        }

        let axis = splitAxis(for: ordinals, centroids: centroids)
        let sorted = ordinals.sorted { first, second in
            let firstValue = component(centroids[first], axis: axis)
            let secondValue = component(centroids[second], axis: axis)
            if firstValue != secondValue { return firstValue < secondValue }
            return first < second
        }
        let midpoint = sorted.count / 2
        let leftOrdinals = Array(sorted.prefix(midpoint))
        let rightOrdinals = Array(sorted.dropFirst(midpoint))
        guard let left = makeNode(
            ordinals: leftOrdinals,
            triangles: triangles,
            centroids: centroids
        ), let right = makeNode(
            ordinals: rightOrdinals,
            triangles: triangles,
            centroids: centroids
        ) else {
            return .leaf(bounds: bounds, ordinals: ordinals)
        }
        return .branch(bounds: bounds, axis: axis, left: left, right: right)
    }

    private static func bounds(
        for ordinals: [Int],
        triangles: [IndexedSurfaceTriangle]
    ) -> TriangleAABB? {
        guard let firstOrdinal = ordinals.first,
              triangles.indices.contains(firstOrdinal) else {
            return nil
        }
        var result = triangles[firstOrdinal].aabb
        for ordinal in ordinals.dropFirst() where triangles.indices.contains(ordinal) {
            result = TriangleAABB(enclosing: result, triangles[ordinal].aabb)
        }
        return result
    }

    private static func splitAxis(
        for ordinals: [Int],
        centroids: [SIMD3<Double>]
    ) -> Int {
        guard let firstOrdinal = ordinals.first,
              centroids.indices.contains(firstOrdinal) else {
            return 0
        }
        var minimum = centroids[firstOrdinal]
        var maximum = minimum
        for ordinal in ordinals.dropFirst() where centroids.indices.contains(ordinal) {
            let value = centroids[ordinal]
            minimum = SIMD3<Double>(
                min(minimum.x, value.x),
                min(minimum.y, value.y),
                min(minimum.z, value.z)
            )
            maximum = SIMD3<Double>(
                max(maximum.x, value.x),
                max(maximum.y, value.y),
                max(maximum.z, value.z)
            )
        }
        let extents = maximum - minimum
        var axis = 0
        var longest = extents.x
        if extents.y > longest {
            axis = 1
            longest = extents.y
        }
        if extents.z > longest {
            axis = 2
        }
        return axis
    }

    private static func component(_ value: SIMD3<Double>, axis: Int) -> Double {
        switch axis {
        case 1: return value.y
        case 2: return value.z
        default: return value.x
        }
    }

    private func restricted(_ node: Node, selection: [Bool]) -> Node? {
        switch node {
        case .leaf(_, let ordinals):
            let retained = ordinals.filter { ordinal in
                selection.indices.contains(ordinal) && selection[ordinal]
            }
            guard let bounds = Self.bounds(for: retained, triangles: triangles) else {
                return nil
            }
            return .leaf(bounds: bounds, ordinals: retained)
        case .branch(_, let axis, let left, let right):
            let retainedLeft = restricted(left, selection: selection)
            let retainedRight = restricted(right, selection: selection)
            switch (retainedLeft, retainedRight) {
            case (nil, nil):
                return nil
            case (.some(let retained), nil), (nil, .some(let retained)):
                return retained
            case (.some(let retainedLeft), .some(let retainedRight)):
                return .branch(
                    bounds: TriangleAABB(
                        enclosing: retainedLeft.bounds,
                        retainedRight.bounds
                    ),
                    axis: axis,
                    left: retainedLeft,
                    right: retainedRight
                )
            }
        }
    }

    private func collectCandidates(
        _ first: Node,
        _ second: Node,
        into candidates: inout [TriangleOrdinalPair]
    ) {
        guard first.bounds.overlaps(second.bounds) else { return }
        switch (first, second) {
        case let (.leaf(_, firstOrdinals), .leaf(_, secondOrdinals)):
            for firstOrdinal in firstOrdinals where triangles.indices.contains(firstOrdinal) {
                for secondOrdinal in secondOrdinals where triangles.indices.contains(secondOrdinal) {
                    guard triangles[firstOrdinal].aabb.overlaps(triangles[secondOrdinal].aabb) else {
                        continue
                    }
                    candidates.append(TriangleOrdinalPair(firstOrdinal, secondOrdinal))
                }
            }
        case let (.branch(_, _, left, right), .leaf):
            collectCandidates(left, second, into: &candidates)
            collectCandidates(right, second, into: &candidates)
        case let (.leaf, .branch(_, _, left, right)):
            collectCandidates(first, left, into: &candidates)
            collectCandidates(first, right, into: &candidates)
        case let (
            .branch(_, _, firstLeft, firstRight),
            .branch(_, _, secondLeft, secondRight)
        ):
            collectCandidates(firstLeft, secondLeft, into: &candidates)
            collectCandidates(firstLeft, secondRight, into: &candidates)
            collectCandidates(firstRight, secondLeft, into: &candidates)
            collectCandidates(firstRight, secondRight, into: &candidates)
        }
    }

    private func collectSelfCandidates(
        _ node: Node,
        into candidates: inout [TriangleOrdinalPair]
    ) {
        switch node {
        case .leaf(_, let ordinals):
            for firstIndex in ordinals.indices {
                let firstOrdinal = ordinals[firstIndex]
                guard triangles.indices.contains(firstOrdinal) else { continue }
                for secondIndex in firstIndex..<ordinals.count {
                    let secondOrdinal = ordinals[secondIndex]
                    guard triangles.indices.contains(secondOrdinal),
                          triangles[firstOrdinal].aabb.overlaps(
                              triangles[secondOrdinal].aabb
                          ) else {
                        continue
                    }
                    candidates.append(TriangleOrdinalPair(firstOrdinal, secondOrdinal))
                }
            }
        case .branch(_, _, let left, let right):
            collectSelfCandidates(left, into: &candidates)
            collectCandidates(left, right, into: &candidates)
            collectSelfCandidates(right, into: &candidates)
        }
    }

    private static func removingAdjacentDuplicates(
        _ sorted: [TriangleOrdinalPair]
    ) -> [TriangleOrdinalPair] {
        var result: [TriangleOrdinalPair] = []
        result.reserveCapacity(sorted.count)
        var previous: TriangleOrdinalPair?
        for pair in sorted where pair != previous {
            result.append(pair)
            previous = pair
        }
        return result
    }
}
