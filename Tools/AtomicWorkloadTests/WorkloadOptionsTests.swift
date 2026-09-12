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

    func testDenseScenariosAndPointBudgetAreExplicit() throws {
        let options = try WorkloadOptions(arguments: ["--output", "/tmp/unused.json", "--workload", "dense", "--scenario", "lights-512"])
        XCTAssertEqual(options.workload, .dense)
        XCTAssertEqual(options.denseScenario, .lights)
        XCTAssertEqual(options.preferredFPS, 60)
        XCTAssertEqual(options.configuration.shadowSettings.maxPointShadowLights, 16)
        XCTAssertThrowsError(try WorkloadOptions(arguments: ["--output", "/tmp/x", "--scenario", "parked"]))
        XCTAssertThrowsError(try WorkloadOptions(arguments: ["--output", "/tmp/x", "--workload", "dense", "--profile", "host-extended"]))
    }

    func testInteriorUsesRegisteredRoomWithoutProfileOverrides() throws {
        let options = try WorkloadOptions(arguments: ["--output", "/tmp/unused.json", "--workload", "interior"])
        XCTAssertEqual(options.workload, .interior)
        XCTAssertEqual(options.profileID, "textured-room")
        XCTAssertEqual(options.preferredFPS, 60)
        XCTAssertThrowsError(try WorkloadOptions(arguments: ["--output", "/tmp/x", "--workload", "interior", "--scenario", "parked"]))
        XCTAssertThrowsError(try WorkloadOptions(arguments: ["--output", "/tmp/x", "--workload", "interior", "--profile", "minimum"]))
    }

    func testCountersOnlyCannotMasqueradeAsCompleteCompanionRun() throws {
        let options = try WorkloadOptions(arguments: ["--counter-output", "/tmp/unused.json"])
        XCTAssertTrue(options.countersOnly)
        XCTAssertTrue(options.offscreenOnly)
        for other in ["--output", "--offscreen-output"] {
            XCTAssertThrowsError(try WorkloadOptions(arguments: ["--counter-output", "/tmp/x", other, "/tmp/y"]))
        }
    }

    func testMalformedOrAmbiguousArgumentsAreRejected() {
        for arguments in [[], ["--output"], ["--output", ""], ["--output", "/tmp/x", "--profile", "unknown"],
            ["--output", "/tmp/x", "--frames", "NaN"], ["--output", "/tmp/x", "--frames", "99"],
            ["--output", "/tmp/x", "--output", "/tmp/y"], ["--output", "/tmp/x", "--offscreen-output", "/tmp/y"],
            ["--output", "/tmp/x", "--unregistered", "yes"]] {
            XCTAssertThrowsError(try WorkloadOptions(arguments: arguments))
        }
    }

    func testAssemblyScenariosRemainSeparateFromDenseAndPlanetary() throws {
        for scenario in AssemblyScenario.allCases {
            let options = try WorkloadOptions(arguments: ["--output", "/tmp/unused.json", "--workload", "assembly",
                                                         "--scenario", scenario.rawValue])
            XCTAssertEqual(options.profileID, scenario.rawValue)
            XCTAssertEqual(options.assemblyScenario, scenario)
            XCTAssertEqual(options.preferredFPS, 60)
            XCTAssertEqual(options.configuration.shadowSettings.isEnabled, scenario.shadows)
        }
        XCTAssertThrowsError(try WorkloadOptions(arguments: ["--output", "/tmp/x", "--workload", "assembly", "--scenario", "parked"]))
        XCTAssertThrowsError(try WorkloadOptions(arguments: ["--output", "/tmp/x", "--workload", "dense", "--scenario", "unique"]))
    }

    func testClassicScenariosUseBakedLightingWithoutShadows() throws {
        for scenario in ClassicScenario.allCases {
            let options = try WorkloadOptions(arguments: ["--output", "/tmp/unused.json", "--workload", "classic",
                                                         "--scenario", scenario.rawValue])
            XCTAssertEqual(options.classicScenario, scenario)
            XCTAssertEqual(options.profileID, scenario.rawValue)
            XCTAssertFalse(options.configuration.shadowSettings.isEnabled)
        }
        XCTAssertThrowsError(try WorkloadOptions(arguments: ["--output", "/tmp/x", "--workload", "classic", "--scenario", "unique"]))
    }
}
