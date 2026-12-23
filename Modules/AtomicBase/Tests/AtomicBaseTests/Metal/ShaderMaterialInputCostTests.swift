import Foundation
import Testing
@testable import AtomicBase

/// CPU cost of binding 500 draws over 20 shader materials: four texture slots against eight textures in the struct
/// of named inputs, in alternating frames. Prints the medians and asserts only the counts, for a clock is no
/// pass/fail signal.
///
/// Opt-in and Release only:
///
///     ATOMIC_SHADER_INPUTS_PERF=1 swift test -c release --filter ShaderMaterialInputCostTests
struct ShaderMaterialInputCostTests {
    private static let isRequested = ProcessInfo.processInfo.environment["ATOMIC_SHADER_INPUTS_PERF"] == "1"
    private static let drawCount = 500
    private static let materialCount = 20
    private static let frameCount = 300

    @Test(.enabled(if: isRequested, "Set ATOMIC_SHADER_INPUTS_PERF=1 to measure"))
    func namedInputsAgainstSlots() throws {
        let slots = try ShaderMaterialInputHarness(
            members: "", body: "return a.sample(s, 0.5) + b.sample(s, 0.5) + c.sample(s, 0.5) + d.sample(s, 0.5);",
            arguments: """
                , texture2d<float> a [[texture(18)]], texture2d<float> b [[texture(19)]]
                , texture2d<float> c [[texture(20)]], texture2d<float> d [[texture(21)]]
                """)
        let named = try ShaderMaterialInputHarness(
            members: (0..<8).map { "texture2d<float> t\($0);" }.joined(),
            body: "return " + (0..<8).map { "inputs.t\($0).sample(s, 0.5)" }.joined(separator: " + ") + ";")
        let slotCaptures = captures { index in
            ShaderMaterialInputHarness.material(ShaderMaterialInputs(), textures: (0..<4).map { texture(index, $0) })
        }
        let namedCaptures = captures { index in
            var inputs = ShaderMaterialInputs()
            for member in 0..<8 { inputs[texture: "t\(member)"] = texture(index, member) }
            return ShaderMaterialInputHarness.material(inputs)
        }

        for order in [Order.interleaved, .sorted] {
            var slotTimes: [Duration] = []
            var namedTimes: [Duration] = []
            for _ in 0..<Self.frameCount {
                _ = try slots.draw(order.draws(slotCaptures, count: Self.drawCount))
                slotTimes.append(slots.encodingDuration)
                _ = try named.draw(order.draws(namedCaptures, count: Self.drawCount))
                namedTimes.append(named.encodingDuration)
            }

            #expect(named.state.residentInputBlockCount == Self.materialCount, "once per material, not per draw")
            print("[inputs-cost] \(order): 4 slots \(median(slotTimes)), 8 named \(median(namedTimes))")
        }
        #expect(named.stats.textureUploadCount == Self.materialCount * 8)
    }

    private enum Order {
        /// A new material with every draw.
        case interleaved
        /// Draws of one material together, as the forward pass sorts them.
        case sorted

        func draws(_ captures: [RasterMaterialBox], count: Int) -> [RasterMaterialBox] {
            (0..<count).map { draw in
                switch self {
                case .interleaved: captures[draw % captures.count]
                case .sorted: captures[draw * captures.count / count]
                }
            }
        }
    }

    private func captures(_ make: (Int) -> ShaderMaterial) -> [RasterMaterialBox] {
        (0..<Self.materialCount).map { ShaderMaterialInputHarness.capture(make($0)) }
    }

    private func texture(_ material: Int, _ member: Int) -> TextureReference {
        .generated(TextureAsset(width: 1, height: 1, bytes: [UInt8(material), UInt8(member), 0, 255]))
    }

    private func median(_ samples: [Duration]) -> Duration {
        samples.sorted()[samples.count / 2]
    }
}
