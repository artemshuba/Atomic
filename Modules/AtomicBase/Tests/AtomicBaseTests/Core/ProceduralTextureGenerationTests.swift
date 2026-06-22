import XCTest
import AtomicBase

@MainActor
final class ProceduralTextureGenerationTests: XCTestCase {
    func testRegistryBuildsTextureAssetFromRegisteredGenerator() throws {
        let registry = ProceduralTextureGeneratorRegistry(generators: [TestCheckerTextureGenerator()])
        let source = ProceduralTextureSource(type: "test.checker", parameters: .object([
            "width": .number(2),
            "height": .number(1),
            "red": .number(64),
            "green": .number(128),
            "blue": .number(255)
        ]))

        let asset = try registry.makeTextureAsset(from: source)

        XCTAssertEqual(asset.width, 2)
        XCTAssertEqual(asset.height, 1)
        XCTAssertEqual(asset.pixelFormat, .rgba8Unorm)
        XCTAssertEqual(asset.bytes, [
            64, 128, 255, 255,
            255, 255, 255, 255
        ])
    }

    func testRegistryReportsUnsupportedProceduralTextureType() {
        let registry = ProceduralTextureGeneratorRegistry()

        XCTAssertThrowsError(try registry.makeTextureAsset(from: ProceduralTextureSource(type: "missing"))) { error in
            XCTAssertEqual(error as? ProceduralTextureGeneratorError, .unsupportedType("missing"))
        }
    }
}

private final class TestCheckerTextureGenerator: ProceduralTextureGenerator {
    let type = "test.checker"

    func makeTextureAsset(from source: ProceduralTextureSource) throws -> TextureAsset {
        let parameters = try source.decodeParameters(as: Parameters.self)
        let width = max(1, parameters.width)
        let height = max(1, parameters.height)
        let color = [
            UInt8(clamping: parameters.red),
            UInt8(clamping: parameters.green),
            UInt8(clamping: parameters.blue),
            UInt8(255)
        ]
        var bytes: [UInt8] = []
        bytes.reserveCapacity(width * height * 4)
        for y in 0..<height {
            for x in 0..<width {
                if (x + y).isMultiple(of: 2) {
                    bytes.append(contentsOf: color)
                } else {
                    bytes.append(contentsOf: [255, 255, 255, 255])
                }
            }
        }
        return TextureAsset.rgba8Unorm(width: width, height: height, bytes: bytes)
    }

    private struct Parameters: Decodable {
        var width: Int
        var height: Int
        var red: UInt8
        var green: UInt8
        var blue: UInt8
    }
}
