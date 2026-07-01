import XCTest
@testable import AtomicBase

/// A deterministic 3D parallax starfield. Stars hold real world positions across
/// a distance range (so camera translation parallaxes them) and are reproducible by seed.
final class ProceduralStarfieldTests: XCTestCase {
    func testDeterministicBySeed() {
        let a = ProceduralStarfield(seed: 42, count: 500).makeBillboardBatch()
        let b = ProceduralStarfield(seed: 42, count: 500).makeBillboardBatch()
        XCTAssertEqual(a.instances, b.instances, "same seed + parameters → identical stars")
        let c = ProceduralStarfield(seed: 43, count: 500).makeBillboardBatch()
        XCTAssertNotEqual(a.instances, c.instances, "a different seed → a different field")
    }

    func testStarsSpanDistanceRangeForParallax() {
        let batch = ProceduralStarfield(seed: 1, count: 1000, minDistance: 500, maxDistance: 2000)
            .makeBillboardBatch()
        XCTAssertEqual(batch.instances.count, 1000)

        var distanceBuckets: Set<Int> = []
        for star in batch.instances {
            let distance = star.worldPosition.length()
            XCTAssertGreaterThanOrEqual(distance, 499)
            XCTAssertLessThanOrEqual(distance, 2001)
            distanceBuckets.insert(Int(distance / 200))
        }
        XCTAssertGreaterThan(distanceBuckets.count, 3, "stars at varied distances → per-star parallax")
        XCTAssertEqual(batch.blendMode, .additive)
        XCTAssertEqual(batch.depthMode, .depthTested)
    }

    func testSizesAndAlphaWithinRange() {
        let batch = ProceduralStarfield(seed: 7, count: 400, minSizePixels: 1, maxSizePixels: 5)
            .makeBillboardBatch()
        for star in batch.instances {
            XCTAssertGreaterThanOrEqual(star.sizeInPixels, 1 - 0.01)
            XCTAssertLessThanOrEqual(star.sizeInPixels, 5 + 0.01)
            XCTAssertGreaterThanOrEqual(star.alpha, 0)
            XCTAssertLessThanOrEqual(star.alpha, 1)
        }
    }
}
