import Foundation
import Testing
@testable import AtomicAssets

struct AssetLayoutTests {
    private let wood = AssetMaterial(red: 0.4, green: 0.2, blue: 0.1)
    private let cut = AssetMaterial(red: 0.8, green: 0.6, blue: 0.3)

    private func bounds<A: Asset>(_ asset: A) throws -> AssetMeasurement.Bounds {
        try #require(try AssetMeasurement.bounds(of: asset.assetNodes()))
    }
    private func near(_ actual: Float, _ expected: Float, accuracy: Float = 0.0001) {
        #expect(abs(actual - expected) < accuracy, "Expected \(expected), got \(actual)")
    }
    private func flatten(_ nodes: [AssetNode]) -> [AssetNode] {
        nodes.flatMap { [$0] + flatten($0.children ?? []) }
    }

    @Test func mixedSizesUseBoundsAndKeepPerpendicularOffsets() throws {
        let stack = AssetStack(along: .x, spacing: 0.5) {
            Box(width: 2, height: 1, depth: 1).offset(x: 20, y: 7)
            Box(width: 4, height: 1, depth: 1).offset(x: -10, z: 3)
        }
        let b = try bounds(stack)
        near(b.minimum.x, -3.25); near(b.maximum.x, 3.25)
        near(b.maximum.y, 7.5); near(b.maximum.z, 3.5)
        let items = try #require(stack.assetNodes()[0].children)
        let first = try bounds(AssetGroup(nodes: [items[0]]))
        let second = try bounds(AssetGroup(nodes: [items[1]]))
        near(second.minimum.x - first.maximum.x, 0.5)
    }

    private struct Pair: Asset {
        var body: some Asset {
            Box(width: 1, height: 1, depth: 1).offset(x: -2)
            Box(width: 1, height: 1, depth: 1).offset(x: 2)
        }
    }
    @Test func customMultiNodeComponentIsOneItemAndEmptyItemsAddNoGap() throws {
        let stack = AssetStack(along: .x, spacing: 1) {
            Pair()
            AssetGroup {}
            if false { Pair() }
            Box(width: 1, height: 1, depth: 1)
        }
        let b = try bounds(stack)
        near(b.minimum.x, -3.5); near(b.maximum.x, 3.5)
        let boxes = flatten(stack.assetNodes()).filter { $0.procedural?.type == "box" }
        #expect(boxes.count == 3)
        #expect(try AssetMeasurement.bounds(of: AssetStack(along: .y) {}.grounded().assetNodes()) == nil)
    }

    @Test func composedRotationIsMeasuredBeforeReducingBounds() throws {
        let box = Box(width: 4, height: 2, depth: 1)
            .rotated(z: .pi / 4).rotated(z: -.pi / 4).offset(y: -9).grounded()
        let b = try bounds(box)
        near(b.minimum.x, -2); near(b.maximum.x, 2)
        near(b.minimum.y, 0); near(b.maximum.y, 2)
        let rotated = try bounds(Box(width: 4, height: 2, depth: 1).rotated(z: .pi / 2))
        near(rotated.maximum.x, 1); near(rotated.maximum.y, 2)
    }

    @Test func nestedRowsSupportOverlapAndAllAxes() throws {
        let grid = AssetStack(along: .y, spacing: -0.25) {
            for _ in 0..<3 {
                AssetStack(along: .z, spacing: 0.1) {
                    for _ in 0..<2 { Box(width: 2, height: 1, depth: 1) }
                }
            }
        }.grounded()
        let b = try bounds(grid)
        near(b.minimum.y, 0); near(b.maximum.y, 2.5)
        near(b.minimum.z, -1.05); near(b.maximum.z, 1.05)
        // Extreme overlap may reverse the running cursor; centring still uses the entire extent.
        let overlapping = try bounds(AssetStack(along: .x, spacing: -4) {
            Box(width: 1, height: 1, depth: 1)
            Box(width: 1, height: 1, depth: 1)
        })
        near(overlapping.minimum.x, -2); near(overlapping.maximum.x, 2)
    }

    @Test func measurementUsesNativeDimensionAndTessellationClamps() throws {
        let b = try bounds(AssetStack(along: .y) {
            Box(width: 0.00001, height: 2000, depth: 1)
            Cylinder(radius: 0.5, length: 2000, along: .x).materials(side: wood, ends: cut)
        }.grounded())
        near(b.minimum.y, 0); near(b.maximum.y, 1001, accuracy: 0.001)
        near(b.minimum.x, -500); near(b.maximum.x, 500)
        let rounded = AssetGroup(nodes: [AssetNode(procedural: .init(type: "disk", parameters: [
            "radius": 1, "segments": 3.6
        ]))])
        near(try bounds(rounded).maximum.z, 1) // Four segments, matching native rounding.
    }

    @Test func invalidLayoutFailsBeforePublicationIncludingDirectEncoding() throws {
        let unsupported = AssetGroup(nodes: [AssetNode(procedural: .init(type: "custom", parameters: [:]))])
        for bad in [unsupported.grounded(), Box(width: -.infinity, height: 1, depth: 1).grounded(),
                    AssetStack(along: .x, spacing: .nan) { Pair() }.body,
                    Pair().offset(x: .infinity).grounded()] {
            #expect(throws: AssetPreviewError.self) { try AssetRecipe(bad).encoded() }
            #expect(throws: AssetPreviewError.self) { try JSONEncoder().encode(AssetRecipe(bad)) }
            #expect(throws: AssetPreviewError.self) {
                try AssetDefinition("bad", title: "Bad") { _, _ in bad }.recipe()
            }
        }
    }

    @Test func cylinderAxesSeparateSurfacesAndMaterialOverride() throws {
        for axis in AssetAxis.allCases {
            let cylinder = Cylinder(radius: 0.5, length: 4, segments: 16, along: axis)
                .materials(side: wood, ends: cut)
            let b = try bounds(cylinder)
            near(b.maximum[axis.rawValue] - b.minimum[axis.rawValue], 4)
            let leaves = flatten(cylinder.assetNodes()).filter { $0.procedural != nil }
            #expect(leaves.count == 3)
            #expect(leaves[0].procedural?.parameters["capped"] == 0)
            #expect(leaves[0].material == wood)
            #expect(leaves.dropFirst().allSatisfy { $0.material == cut && $0.procedural?.type == "disk" })
            #expect(flatten(cylinder.material(cut).assetNodes()).filter { $0.procedural != nil }.allSatisfy { $0.material == cut })
        }
        let open = Cylinder(radius: 1, length: 2, capped: false).materials(side: wood, ends: cut)
        #expect(flatten(open.assetNodes()).filter { $0.procedural != nil }.count == 1)
        let context = AssetVariation(seed: 42, id: "Log 1-2")
        #expect(context.value("tone", in: 0.8...1.2) == AssetVariation.value(seed: 42, id: "Log 1-2", channel: "tone", in: 0.8...1.2))
        #expect(wood.tone(2).color == [0.8, 0.4, 0.2])
        #expect(wood.tone(2).roughness == wood.roughness)
    }

    private struct Controlled: Asset {
        var width: Float = 2
        var rows = 3
        var seed = 0
        var body: some Asset {
            Box(width: width, height: Float(rows), depth: Float(seed + 1))
        }
    }
    @Test func keyPathControlsUseDefaultsRoundClampAndCopyFreshValues() throws {
        let definition = AssetDefinition("controlled", title: "Controlled", asset: Controlled(), seed: \.seed, controls: [
            .float("width", title: "Width", value: \.width, range: 1...5),
            .integer("rows", title: "Rows", value: \.rows, range: 1...8)
        ]) { $0.grounded() }
        #expect(definition.parameters.map(\.defaultValue) == [2, 3])
        let changed = try definition.recipe(parameters: ["width": 20, "rows": 4.6], seed: 6)
        let changedBounds = try bounds(AssetGroup(nodes: changed.nodes))
        near(changedBounds.maximum.y, 5); near(changedBounds.minimum.y, 0)
        near(changedBounds.maximum.x, 2.5); near(changedBounds.maximum.z, 3.5)
        let reset = try definition.recipe()
        let resetBounds = try bounds(AssetGroup(nodes: reset.nodes))
        near(resetBounds.maximum.y, 3); near(resetBounds.maximum.x, 1)
        #expect(throws: AssetPreviewError.self) { try definition.recipe(parameters: ["typo": 1]) }
        let invalid = AssetDefinition("bad", title: "Bad", asset: Controlled(), controls: [
            .integer("rows", title: "Rows", value: \.rows, range: 1...Int.max)
        ])
        #expect(throws: AssetPreviewError.self) { try invalid.recipe() }
    }
}
