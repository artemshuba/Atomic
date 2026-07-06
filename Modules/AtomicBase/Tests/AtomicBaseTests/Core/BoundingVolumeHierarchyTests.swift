//
//  BoundingVolumeHierarchyTests.swift
//  AtomicBaseTests
//

import XCTest
@testable import AtomicBase

final class BoundingVolumeHierarchyTests: XCTestCase {
    private func box(_ cx: Float, _ cy: Float, _ cz: Float, _ r: Float = 0.5) -> AxisAlignedBoundingBox {
        AxisAlignedBoundingBox(min: Vector3(cx - r, cy - r, cz - r), max: Vector3(cx + r, cy + r, cz + r))
    }

    private func intersects(_ a: AxisAlignedBoundingBox, _ b: AxisAlignedBoundingBox) -> Bool {
        a.min.x <= b.max.x && a.max.x >= b.min.x &&
        a.min.y <= b.max.y && a.max.y >= b.min.y &&
        a.min.z <= b.max.z && a.max.z >= b.min.z
    }

    func testTraverseAllVisitsEveryEntryExactlyOnce() {
        let boxes = (0..<50).map { box(Float($0), 0, 0) }
        let bvh = BoundingVolumeHierarchy(bounds: boxes)
        var visited: [Int] = []
        bvh.traverse(accept: { _ in true }, visit: { visited.append($0) })

        XCTAssertEqual(visited.count, 50)
        XCTAssertEqual(Set(visited), Set(0..<50))
        XCTAssertEqual(Set(bvh.orderedEntries), Set(0..<50))
    }

    func testTraverseIsConservativeAndCulls() {
        var boxes: [AxisAlignedBoundingBox] = []
        for x in 0..<10 {
            for z in 0..<10 {
                boxes.append(box(Float(x) * 2, 0, Float(z) * 2))
            }
        }
        let bvh = BoundingVolumeHierarchy(bounds: boxes)
        let query = box(4, 0, 4, 3)

        let expected = Set(boxes.indices.filter { intersects(boxes[$0], query) })
        var visited = Set<Int>()
        bvh.traverse(accept: { intersects($0, query) }, visit: { visited.insert($0) })

        XCTAssertFalse(expected.isEmpty)
        // Conservative: never cull something that truly intersects (no false negatives).
        XCTAssertTrue(expected.isSubset(of: visited))
        // And the broad phase actually rejects far entries rather than visiting everything.
        XCTAssertLessThan(visited.count, boxes.count)
    }

    func testEmptyBVH() {
        let bvh = BoundingVolumeHierarchy(bounds: [])
        XCTAssertTrue(bvh.isEmpty)
        var count = 0
        bvh.traverse(accept: { _ in true }, visit: { _ in count += 1 })
        XCTAssertEqual(count, 0)
    }

    // MARK: - Refit

    func testRefitMatchesFreshBuildTraversalAfterMovingSomeEntries() {
        // A refit must keep the broad phase correct: for any query, the refitted tree visits at least
        // every truly-intersecting entry (no false negatives), same as a fresh build over the moved
        // bounds.
        var boxes: [AxisAlignedBoundingBox] = []
        for x in 0..<8 { for z in 0..<8 { boxes.append(box(Float(x) * 2, 0, Float(z) * 2)) } }
        var bvh = BoundingVolumeHierarchy(bounds: boxes)

        // Move a handful of entries, refit from the new bounds.
        let moved = [3, 17, 40, 63]
        for i in moved { boxes[i] = box(Float(i) * 0.5, 12, -8) }
        bvh.refit(changedPayloads: moved, currentBounds: { boxes[$0] })

        // Compare against a fresh build over the same moved bounds, for several queries.
        let fresh = BoundingVolumeHierarchy(bounds: boxes)
        for q in [box(4, 0, 4, 3), box(2, 12, -8, 4), box(0, 0, 0, 30)] {
            let expected = Set(boxes.indices.filter { intersects(boxes[$0], q) })
            var refitVisited = Set<Int>()
            bvh.traverse(accept: { intersects($0, q) }, visit: { refitVisited.insert($0) })
            var freshVisited = Set<Int>()
            fresh.traverse(accept: { intersects($0, q) }, visit: { freshVisited.insert($0) })

            // Both are conservative supersets of the true set (no false negatives).
            XCTAssertTrue(expected.isSubset(of: refitVisited), "refit dropped a true hit for query \(q.center)")
            XCTAssertTrue(expected.isSubset(of: freshVisited))
        }
    }

    func testRefitPropagatesGrowthToRootBounds() {
        let boxes0 = (0..<16).map { box(Float($0), 0, 0) }
        var boxes = boxes0
        var bvh = BoundingVolumeHierarchy(bounds: boxes)
        let builtArea = bvh.rootBounds?.surfaceArea ?? 0

        boxes[0] = box(0, 500, 0)   // fling one entry far in Y
        bvh.refit(changedPayloads: [0], currentBounds: { boxes[$0] })

        let root = bvh.rootBounds
        XCTAssertNotNil(root)
        XCTAssertGreaterThan(root!.max.y, 400, "root bounds must grow to enclose the moved entry")
        XCTAssertGreaterThan(root!.surfaceArea, builtArea, "refit must expand the root surface area")
    }
}
