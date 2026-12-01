import Foundation
import Metal
import Testing
@testable import AtomicBase

/// Block compression on the GPU decodes back close to its source, through the same decoder the path tracer and a
/// device without BC support use, and keeps the source's mip chain.
struct TextureBlockCompressorTests {
    private let compressor: TextureBlockCompressor

    init() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        compressor = try #require(TextureBlockCompressor(device: device))
    }

    /// A side of the test maps: several blocks, and mips down to 1×1.
    private static let side = 32

    /// Smooth colour with a little texture, like a bake: what BC1 has to fit line by line.
    private static func colourMap() -> TextureAsset {
        var bytes: [UInt8] = []
        let levels = TextureAsset.fullMipmapLevelCount(width: side, height: side)
        for level in 0..<levels {
            let size = max(1, side >> level)
            for y in 0..<size {
                for x in 0..<size {
                    let grain = (x * 7 + y * 13) % 9
                    bytes += [UInt8(40 + x * 4 + grain), UInt8(90 + y * 3), UInt8(160 - x * 2 - grain), 255]
                }
            }
        }
        return TextureAsset(width: side, height: side, bytes: bytes, mipmapLevelCount: levels)
    }

    private static func meanError(_ a: [UInt8], _ b: [UInt8], channels: [Int]) -> Double {
        var total = 0
        var count = 0
        for texel in stride(from: 0, to: a.count, by: 4) {
            for channel in channels {
                total += abs(Int(a[texel + channel]) - Int(b[texel + channel]))
                count += 1
            }
        }
        return Double(total) / Double(count)
    }

    @Test func aColourMapDecodesCloseToItselfAtEveryLevel() throws {
        let source = Self.colourMap()
        let compressed = try #require(compressor.compress(source, to: .bc1RGBA))

        #expect(compressed.hasValidStorage)
        #expect(compressed.mipmapLevelCount == source.mipmapLevelCount)
        #expect(compressed.bytes.count * 8 <= source.bytes.count * 2)
        for level in 0..<source.mipmapLevelCount {
            let original = try #require(TexturePixelDecoding.rgba8(of: source, level: level))
            let decoded = try #require(TexturePixelDecoding.rgba8(of: compressed, level: level))
            #expect(Self.meanError(original, decoded, channels: [0, 1, 2]) < 3, "level \(level)")
        }
    }

    @Test func oneColourDecodesToItself() throws {
        let colour: [UInt8] = [201, 77, 13, 255]
        let source = TextureAsset(width: 8, height: 8, bytes: Array([[UInt8]](repeating: colour, count: 64).joined()))
        let compressed = try #require(compressor.compress(source, to: .bc1RGBA))
        let decoded = try #require(TexturePixelDecoding.rgba8(of: compressed))

        for texel in stride(from: 0, to: decoded.count, by: 4) {
            for channel in 0..<3 {
                #expect(abs(Int(decoded[texel + channel]) - Int(colour[channel])) <= 1)
            }
        }
    }

    @Test func aNormalMapKeepsItsXAndYAsTwoChannels() throws {
        let source = Self.colourMap()
        let compressed = try #require(compressor.compress(source, to: .bc5RG))
        let original = try #require(TexturePixelDecoding.rgba8(of: source))
        let decoded = try #require(TexturePixelDecoding.rgba8(of: compressed))

        #expect(compressed.isTwoChannelNormalSource)
        #expect(Self.meanError(original, decoded, channels: [0, 1]) < 1.5)
    }

    @Test func oneChannelSpansItsBlockInEightLevels() throws {
        let side = 8
        let values = (0..<(side * side)).map { UInt8(($0 * 37) % 256) }
        let source = TextureAsset(width: side, height: side, pixelFormat: .r8Unorm, bytes: values)
        let compressed = try #require(compressor.compress(source, to: .bc4R))
        let decoded = try #require(TexturePixelDecoding.rgba8(of: compressed))

        // Eight levels over a block's whole range: no texel further than half a step from its value.
        for (index, value) in values.enumerated() {
            #expect(abs(Int(decoded[index * 4]) - Int(value)) <= 255 / 14 + 1)
        }
    }

    @Test func onlyRGBA8AndR8EncodeAndOnlyToBC1BC4OrBC5() {
        let source = Self.colourMap()
        #expect(compressor.compress(source, to: .bc3RGBA) == nil)
        #expect(compressor.compress(source, to: .rgba8Unorm) == nil)

        let compressed = compressor.compress(source, to: .bc1RGBA)
        #expect(compressed.flatMap { compressor.compress($0, to: .bc1RGBA) } == nil)
    }
}
