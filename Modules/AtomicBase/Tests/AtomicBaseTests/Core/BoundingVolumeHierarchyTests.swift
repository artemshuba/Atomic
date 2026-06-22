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
}
