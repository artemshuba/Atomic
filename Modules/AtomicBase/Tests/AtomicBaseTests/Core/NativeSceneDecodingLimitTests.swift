import XCTest
@testable import AtomicBase

final class NativeSceneDecodingLimitTests: XCTestCase {
    func testContainerBoundaryAndOverLimitError() throws {
        for depth in [64, 65, 128] {
            let source = String(repeating: "[", count: depth) + "0" + String(repeating: "]", count: depth)
            if depth == 64 {
                try NativeSceneDecodingLimits.validateNesting(in: Data(source.utf8))
                _ = try NativeSceneJSON.decode(JSONValue.self, from: Data(source.utf8))
            } else {
                XCTAssertThrowsError(try NativeSceneJSON.decode(JSONValue.self, from: Data(source.utf8))) {
                    XCTAssertEqual($0 as? NativeSceneDecodingError, .nestingLimitExceeded(maximumDepth: 64))
                }
            }
        }
    }

    func testEscapedStringsDoNotConsumeDepth() throws {
        let value = String(repeating: "[{\\\"漢字", count: 100)
        let data = try JSONEncoder().encode(["text": value])
        let decoded = try NativeSceneJSON.decode([String: String].self, from: data)
        XCTAssertEqual(decoded, ["text": value])
    }

    func testUnicodeInputsPreserveValuesAndCannotBypassLimit() throws {
        for encoding in [String.Encoding.utf8, .utf16, .utf16LittleEndian, .utf16BigEndian,
                         .utf32, .utf32LittleEndian, .utf32BigEndian] {
            let valid = try XCTUnwrap("{\"text\":\"漢字\"}".data(using: encoding))
            XCTAssertEqual(try NativeSceneJSON.decode([String: String].self, from: valid), ["text":"漢字"])
            let invalid = try XCTUnwrap((String(repeating: "[", count: 65) + "0"
                + String(repeating: "]", count: 65)).data(using: encoding))
            XCTAssertThrowsError(try NativeSceneJSON.decode(JSONValue.self, from: invalid)) {
                XCTAssertEqual($0 as? NativeSceneDecodingError, .nestingLimitExceeded(maximumDepth: 64))
            }
        }
    }

    func testMalformedJSONStillFails() {
        for source in ["}{", "[1,", "{\"text\":\"unterminated", "][]"] {
            XCTAssertThrowsError(try NativeSceneJSON.decode(JSONValue.self, from: Data(source.utf8)))
        }
    }

    @MainActor
    func testValuePreparationPreservesNestedStructuralExpansion() async throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("atomic-parity-\(UUID())")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appendingPathComponent("nested.ascene")
        try Data("""
        {"version":1,"nodes":[
          {"name":"Bays","repeat":{"count":3,"spacing":5},"children":[
            {"name":"Bay","scatter":{"count":3,"area":[3,3],"rotationJitter":90,"scaleJitter":[0.5,1.5]},
             "children":[{"name":"Rock","position":[1,2,3],"choice":{"options":[
                {"weight":1,"nodes":[{"name":"A","procedural":{"type":"box"}}]},
                {"weight":2,"nodes":[{"name":"B","procedural":{"type":"box"}}]}]}}]}]}]}
        """.utf8).write(to: url)
        let registry = AssetRegistry(loaders: [AtomicSceneAssetLoader()])
        let loaded = try await registry.load(.init(url: url), context: .init(registry: registry))
        guard case .scene(let legacy) = loaded else { return XCTFail("Expected scene") }
        let job = SceneBuildWorker().build { reporter in
            try await AtomicSceneBuildProductLoader().loadSceneBuildProduct(.init(url: url), reporter: reporter)
        }
        let value = try await job.value().sceneAsset
        XCTAssertEqual(value.issues, legacy.issues)
        XCTAssertEqual(value.nodes.count, legacy.nodes.count)
        var stack = Array(zip(value.nodes, legacy.nodes))
        var compared = 0
        while let (actual, expected) = stack.popLast() {
            compared += 1
            XCTAssertEqual(actual.name, expected.name)
            XCTAssertEqual(actual.position, expected.position)
            XCTAssertEqual(actual.rotation, expected.rotation)
            XCTAssertEqual(actual.scale, expected.scale)
            XCTAssertEqual(actual.isGeneratedContent, expected.isGeneratedContent)
            XCTAssertEqual(actual.children.count, expected.children.count)
            XCTAssertEqual(actual.mesh?.vertices, expected.mesh?.vertices)
            stack.append(contentsOf: zip(actual.children, expected.children))
        }
        XCTAssertEqual(compared, 22)
    }

    @MainActor
    func testRecipeExpansionCannotBypassHierarchyLimitAcrossFiles() async throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("atomic-chain-\(UUID())")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        for index in 0..<17 {
            var node = index == 16 ? "{\"name\":\"leaf\"}"
                : "{\"recipe\":{\"asset\":\"r\(index + 1).arecipe\"}}"
            for _ in 1..<16 { node = "{\"children\":[\(node)]}" }
            try Data("{\"version\":1,\"nodes\":[\(node)]}".utf8)
                .write(to: directory.appendingPathComponent("r\(index).arecipe"))
        }
        let registry = AssetRegistry(loaders: [AtomicSceneAssetLoader()])
        let content = try await AtomicAssetRecipeLoader.load(at: directory.appendingPathComponent("r1.arecipe"),
                                                            context: .init(registry: registry))
        var nodes = content.nodes
        var depth = 0
        while let node = nodes.first { depth += 1; nodes = node.children }
        XCTAssertEqual(depth, 256)
        do {
            _ = try await AtomicAssetRecipeLoader.load(at: directory.appendingPathComponent("r0.arecipe"),
                                                       context: .init(registry: registry))
            XCTFail("An acyclic multi-file chain must not bypass the expansion depth limit")
        } catch {
            XCTAssertEqual(error as? NativeSceneDecodingError, .expandedHierarchyLimitExceeded(maximumDepth: 256))
        }
    }

    @MainActor
    func testDeepSceneAndRecipeFailBeforeNativeDecodeOnEveryLoaderPath() async throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("atomic-limit-\(UUID())")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        var node = "{\"name\":\"leaf\"}"
        for _ in 1..<128 { node = "{\"children\":[\(node)]}" }
        let scene = directory.appendingPathComponent("deep.ascene")
        let recipe = directory.appendingPathComponent("deep.arecipe")
        let data = Data("{\"version\":1,\"nodes\":[\(node)]}".utf8)
        try data.write(to: scene)
        try data.write(to: recipe)
        let registry = AssetRegistry(loaders: [AtomicSceneAssetLoader()])
        do {
            _ = try await registry.load(.init(url: scene), context: .init(registry: registry))
            XCTFail("Deep scene must fail")
        } catch { XCTAssertEqual(error as? NativeSceneDecodingError, .nestingLimitExceeded(maximumDepth: 64)) }
        let worker = SceneBuildWorker()
        let sceneJob = worker.build { reporter in
            try await AtomicSceneBuildProductLoader().loadSceneBuildProduct(.init(url: scene), reporter: reporter)
        }
        do { _ = try await sceneJob.value(); XCTFail("Deep product must fail") }
        catch { XCTAssertEqual(error as? NativeSceneDecodingError, .nestingLimitExceeded(maximumDepth: 64)) }
        do {
            _ = try await AtomicAssetRecipeLoader.load(at: recipe, context: .init(registry: registry))
            XCTFail("Deep recipe must fail")
        } catch { XCTAssertEqual(error as? NativeSceneDecodingError, .nestingLimitExceeded(maximumDepth: 64)) }
        let nested = directory.appendingPathComponent("nested.ascene")
        try Data("{\"nodes\":[{\"recipe\":{\"asset\":\"deep.arecipe\"}}]}".utf8).write(to: nested)
        do {
            _ = try await registry.load(.init(url: nested), context: .init(registry: registry))
            XCTFail("Nested recipe must propagate the depth failure")
        } catch { XCTAssertEqual(error as? NativeSceneDecodingError, .nestingLimitExceeded(maximumDepth: 64)) }

    }
}
