import Foundation
import Testing
@testable import AtomicAssets

struct AssetTests {
    private struct Beam: Asset {
        var length: Float
        var body: some Asset { Box(width: length, height: 0.1, depth: 0.2) }
    }

    @Test func compositionPreservesOrderTransformsAndForwardedValues() throws {
        let definition = AssetDefinition("pair", title: "Pair", parameters: [
            AssetParameter("length", title: "Length", default: 2, range: 1...5)
        ]) { values, _ in
            for index in 0..<2 {
                Beam(length: values["length"]!).offset(y: Float(index)).named("Beam \(index)")
            }
        }
        let recipe = try definition.recipe(parameters: ["length": 4])
        #expect(recipe.nodes.map(\.name) == ["Beam 0", "Beam 1"])
        #expect(recipe.nodes[1].children?[0].position == [0, 1, 0])
        #expect(recipe.nodes[0].children?[0].children?[0].procedural?.parameters["width"] == 4)
        let json = try #require(JSONSerialization.jsonObject(with: recipe.encoded()) as? [String: Any])
        #expect(json["version"] as? Int == 1)
        #expect(String(decoding: try recipe.encoded(), as: UTF8.self).contains("\"data\""))
    }

    @Test func parameterContractClampsAndRejectsTypos() throws {
        let definition = AssetDefinition("beam", title: "Beam", parameters: [
            AssetParameter("length", title: "Length", default: 2, range: 1...5)
        ]) { values, _ in Beam(length: values["length"]!) }
        #expect(try definition.recipe(parameters: ["length": 9]).nodes[0].procedural?.parameters["width"] == 5)
        #expect(throws: AssetPreviewError.self) { try definition.recipe(parameters: ["lenght": 3]) }
        #expect(throws: AssetPreviewError.self) { try definition.recipe(parameters: ["length": .nan]) }
    }

    @Test func variationIsStableAndIndependentOfOtherCalls() {
        let first = AssetVariation.value(seed: 42, id: "log", in: -1...1)
        _ = AssetVariation.value(seed: 42, id: "unrelated", in: -1...1)
        #expect(AssetVariation.value(seed: 42, id: "log", in: -1...1) == first)
        #expect(AssetVariation.value(seed: 43, id: "log", in: -1...1) != first)
        #expect((-1...1).contains(first))
    }

    @Test func conditionalsAndMaterialsSurviveEncoding() throws {
        let enabled = true
        let group = AssetGroup {
            if enabled { Beam(length: 2) }
            if !enabled { Beam(length: 3) } else { Beam(length: 4) }
        }.material(AssetMaterial(red: 0.5, green: 0.3, blue: 0.1))
        let recipe = AssetRecipe(group)
        #expect(recipe.nodes.count == 2)
        #expect(recipe.nodes.allSatisfy { $0.material?.color == [0.5, 0.3, 0.1] })
        #expect(try JSONDecoder().decode(AssetRecipe.self, from: recipe.encoded()) == recipe)
    }

    @Test func programEchoesInputsAndRejectsUnknownAssets() throws {
        let assets = [AssetDefinition("beam", title: "Beam") { _, _ in Beam(length: 2) }]
        let response = try AssetPreviewProgram.response(assets: assets, request: .init(asset: "beam", seed: 7))
        #expect(response.request.seed == 7)
        #expect(response.catalog.map(\.id) == ["beam"])
        #expect(throws: AssetPreviewError.self) {
            try AssetPreviewProgram.response(assets: assets, request: .init(asset: "missing"))
        }
    }

    @Test func previewDropsControlsRemovedBySourceEditButKeepsRequestIdentity() throws {
        let assets = [AssetDefinition("beam", title: "Beam", parameters: [
            AssetParameter("length", title: "Length", default: 2, range: 1...5)
        ]) { values, _ in Beam(length: values["length"]!) }]
        let response = try AssetPreviewProgram.response(assets: assets,
            request: .init(asset: "beam", parameters: ["removedControl": 8, "length": 4]))
        #expect(response.request.parameters == ["removedControl": 8, "length": 4])
        #expect(response.recipe.nodes[0].procedural?.parameters["width"] == 4)
        #expect(response.catalog[0].parameters.map(\.id) == ["length"])
    }
}
