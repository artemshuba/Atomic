import AtomicCollision
import XCTest

final class CollisionSemanticFilterTests: XCTestCase {
    private let torso = CollisionSemanticID(rawValue: 0)
    private let upperArm = CollisionSemanticID(rawValue: 7)
    private let forearm = CollisionSemanticID(rawValue: 11)
    private let hand = CollisionSemanticID(rawValue: 19)

    func testCanonicalPairIsSymmetricHashIdenticalAndAcceptsSameID() {
        let forward = CollisionSemanticPair(torso, upperArm)
        let reverse = CollisionSemanticPair(upperArm, torso)
        XCTAssertEqual(forward, reverse)
        XCTAssertEqual(forward.low, torso)
        XCTAssertEqual(forward.high, upperArm)
        XCTAssertEqual(Set([forward, reverse]).count, 1)

        let same = CollisionSemanticPair(hand, hand)
        XCTAssertEqual(same.low, hand)
        XCTAssertEqual(same.high, hand)
    }

    func testDefaultTestAndSkipDecisionsApplyToUnknownPairs() {
        let conservative = CollisionSemanticFilter()
        XCTAssertEqual(conservative.defaultDecision, .test)
        XCTAssertEqual(conservative.decision(for: torso, and: hand), .test)
        XCTAssertTrue(conservative.shouldTest(torso, with: hand))

        let optOut = CollisionSemanticFilter(defaultDecision: .skip)
        XCTAssertEqual(optOut.decision(for: torso, and: hand), .skip)
        XCTAssertFalse(optOut.shouldTest(torso, with: hand))
    }

    func testOverridesWorkInBothDirectionsAndCanOverrideEitherDefault() {
        let skipPair = CollisionSemanticPair(upperArm, forearm)
        let conservative = CollisionSemanticFilter(overrides: [skipPair: .skip])
        XCTAssertEqual(conservative.decision(for: upperArm, and: forearm), .skip)
        XCTAssertEqual(conservative.decision(for: forearm, and: upperArm), .skip)

        let explicitTest = CollisionSemanticFilter(
            defaultDecision: .skip,
            overrides: [skipPair: .test]
        )
        XCTAssertEqual(explicitTest.decision(for: upperArm, and: forearm), .test)
        XCTAssertEqual(explicitTest.decision(for: forearm, and: upperArm), .test)
    }

    func testSameIDOverrideAndUnrelatedPairIsolation() {
        let sameHand = CollisionSemanticPair(hand, hand)
        let filter = CollisionSemanticFilter(overrides: [sameHand: .skip])
        XCTAssertFalse(filter.shouldTest(hand, with: hand))
        XCTAssertTrue(filter.shouldTest(upperArm, with: forearm))
        XCTAssertTrue(filter.shouldTest(torso, with: hand))
    }

    func testRepeatedLookupIsDeterministic() {
        let pair = CollisionSemanticPair(upperArm, forearm)
        let filter = CollisionSemanticFilter(overrides: [pair: .skip])
        for iteration in 0..<1_000 {
            let first = iteration.isMultiple(of: 2) ? upperArm : forearm
            let second = iteration.isMultiple(of: 2) ? forearm : upperArm
            XCTAssertEqual(filter.decision(for: first, and: second), .skip)
        }
    }
}
