import XCTest
@testable import AtomicBase

final class DiagnosticsCLICapabilitiesTests: XCTestCase {
    func testManifestListsOnlyImplementedCommands() throws {
        let manifest = DiagnosticsCLICapabilities.manifest()

        XCTAssertEqual(manifest["schema"] as? String, "atomic.cli-capabilities")
        let version = try XCTUnwrap(manifest["schemaVersion"] as? [String: Any])
        XCTAssertEqual(version["major"] as? Int, 1)

        let commands = try XCTUnwrap(manifest["commands"] as? [[String: Any]])
        let paths = commands.map { $0["path"] as? [String] }
        XCTAssertEqual(paths, [["inspect-world"], ["graph", "render"]], "only implemented commands, in order")

        // Every command is read-only, one-shot, and advertises an output schema and a runnable example.
        for command in commands {
            XCTAssertEqual(command["readOnly"] as? Bool, true)
            XCTAssertFalse(try XCTUnwrap(command["outputSchemas"] as? [String]).isEmpty)
            let examples = try XCTUnwrap(command["examples"] as? [[String: Any]])
            XCTAssertFalse(examples.isEmpty)
            for example in examples {
                XCTAssertFalse(try XCTUnwrap(example["argv"] as? [String]).isEmpty)
                XCTAssertFalse((example["answers"] as? String ?? "").isEmpty)
            }
        }
    }

    func testExampleArgvBeginWithTheirCommandPath() throws {
        // Each example must be an invocation of its own command, so it is runnable as advertised.
        for descriptor in DiagnosticsCLICapabilities.descriptors() {
            for example in descriptor.examples {
                XCTAssertEqual(
                    Array(example.argv.prefix(descriptor.path.count)),
                    descriptor.path,
                    "example argv \(example.argv) should start with \(descriptor.path)"
                )
            }
        }
    }

    func testImplementedAttachedModeIsDiscoverable() {
        for descriptor in DiagnosticsCLICapabilities.descriptors() {
            XCTAssertTrue(descriptor.sourceModes.contains("attached"))
            XCTAssertTrue(descriptor.options.contains("--connect auto|<socket>"))
            XCTAssertTrue(descriptor.options.contains("--token <token>"))
            XCTAssertTrue(descriptor.examples.contains { $0.argv.contains("--connect") && $0.argv.contains("auto") })
        }
    }

    func testEngineRevisionComesFromTheHost() throws {
        let plist: [String: Any] = [DiagnosticEngineInfo.revisionInfoPlistKey: "183f5af8"]
        XCTAssertEqual(DiagnosticEngineInfo.resolveRevision(environment: [:], infoDictionary: plist), "183f5af8")
        XCTAssertEqual(
            DiagnosticEngineInfo.resolveRevision(
                environment: [DiagnosticEngineInfo.revisionEnvironmentKey: "a1b2c3d4+dirty"], infoDictionary: plist),
            "a1b2c3d4+dirty", "the environment overrides the bundle")
        XCTAssertEqual(
            DiagnosticEngineInfo.resolveRevision(
                environment: [DiagnosticEngineInfo.revisionEnvironmentKey: " "], infoDictionary: nil),
            "unknown", "a blank value is no revision")

        let engine = try XCTUnwrap(DiagnosticsCLICapabilities.manifest()["engine"] as? [String: Any])
        XCTAssertEqual(engine["version"] as? String, DiagnosticEngineInfo.revision)
    }

    func testManifestJSONIsDeterministic() throws {
        let a = try DiagnosticsCLICapabilities.manifestJSON()
        let b = try DiagnosticsCLICapabilities.manifestJSON()
        XCTAssertEqual(a, b)
    }
}
