import XCTest
@testable import AtomicWorkload

final class WorkloadOptionsTests: XCTestCase {
    func testDefaultsKeepRegisteredMinimum() throws {
        let options = try WorkloadOptions(arguments: ["--output", "/tmp/unused.json"])
        XCTAssertEqual(options.profile, .minimum)
        XCTAssertEqual(options.frames, 10_000)
        XCTAssertFalse(options.offscreenOnly)
    }

    func testExplicitExtendedCompanionProfile() throws {
        let options = try WorkloadOptions(arguments: ["--profile", "host-extended", "--offscreen-output", "/tmp/unused.json"])
        XCTAssertEqual(options.profile, .hostExtended)
        XCTAssertTrue(options.offscreenOnly)
    }

    func testMalformedOrAmbiguousArgumentsAreRejected() {
        for arguments in [[], ["--output"], ["--output", ""], ["--output", "/tmp/x", "--profile", "unknown"],
            ["--output", "/tmp/x", "--frames", "NaN"], ["--output", "/tmp/x", "--frames", "99"],
            ["--output", "/tmp/x", "--output", "/tmp/y"], ["--output", "/tmp/x", "--offscreen-output", "/tmp/y"],
            ["--output", "/tmp/x", "--unregistered", "yes"]] {
            XCTAssertThrowsError(try WorkloadOptions(arguments: arguments))
        }
    }
}
