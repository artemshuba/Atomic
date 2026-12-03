import Metal
import XCTest
@testable import AtomicBase

/// The path tracer's atlas reads generated 8-bit maps on the GPU (`MetalPathTracerAtlasTileDecoder`).
///
/// Origin: with a furnished flat's 31 block-compressed bakes the path tracer drew flat materials for
/// seconds. Its atlas read every map back from disk (the raster had let the bytes go), decoded the blocks on the
/// CPU and box-filtered them to the budget. These tests pin that the GPU route gives the bytes the CPU decode gave,
/// and that it copies from the raster's texture without reading the bake back.
final class PathTracerAtlasGPUTileTests: XCTestCase {
    /// Side of the test maps: several BC blocks, and a second level.
    private static let size = 64

    // MARK: - Same bytes as the CPU decode

    func testBlockCompressedColourMatchesTheCPUDecodeAtEveryLevel() throws {
        let device = try makeDevice()
        let decoder = try XCTUnwrap(MetalPathTracerAtlasTileDecoder(device: device))
        let compressor = try XCTUnwrap(TextureBlockCompressor(device: device))
        let colour = try XCTUnwrap(compressor.compress(Self.gradient(levels: 2), to: .bc1RGBA))

        for level in 0..<2 {
            let side = Self.size >> level
            let gpu = try XCTUnwrap(decoder.pixels(
                of: colour, colorEncoding: .sRGB, residentTexture: nil, width: side, height: side))
            let cpu = try XCTUnwrap(TexturePixelDecoding.rgba8(of: colour, level: level))
            XCTAssertLessThanOrEqual(Self.largestDifference(gpu, cpu), 1,
                                     "level \(level): the sRGB page keeps the authored bytes")
        }
    }

    func testTwoChannelAndSwizzledDataMatchTheCPUDecode() throws {
        let device = try makeDevice()
        let decoder = try XCTUnwrap(MetalPathTracerAtlasTileDecoder(device: device))
        let compressor = try XCTUnwrap(TextureBlockCompressor(device: device))
        let normal = try XCTUnwrap(compressor.compress(Self.gradient(levels: 1), to: .bc5RG))
        let swizzled = TextureAsset(
            width: Self.size, height: Self.size, bytes: Self.gradient(levels: 1).bytes,
            channelSwizzle: TextureChannelSwizzle(red: .alpha, green: .green, blue: .zero, alpha: .one))

        for (name, asset) in [("BC5", normal), ("swizzled RGBA8", swizzled)] {
            let gpu = try XCTUnwrap(decoder.pixels(
                of: asset, colorEncoding: .linear, residentTexture: nil, width: Self.size, height: Self.size))
            let cpu = try XCTUnwrap(TexturePixelDecoding.rgba8(of: asset))
            XCTAssertLessThanOrEqual(Self.largestDifference(gpu, cpu), 1, name)
        }
    }

    // MARK: - No read back

    func testTheAtlasCopiesTheRasterTextureWithoutReadingTheBakeBack() throws {
        let device = try makeDevice()
        let compressor = try XCTUnwrap(TextureBlockCompressor(device: device))
        let colour = try XCTUnwrap(compressor.compress(Self.gradient(levels: 2), to: .bc1RGBA))
        let reference = TextureReference.generated(colour, colorEncoding: .sRGB)
        nonisolated(unsafe) let rasterTexture = try XCTUnwrap(TextureLoader(device: device).createTexture(from: colour, colorEncoding: .sRGB))
        let reads = ReadCounter()
        let bytes = colour.bytes
        colour.makeReloadable { reads.count(); return bytes }
        colour.releaseBytesIfReloadable()

        let atlas = MetalPathTracerTextureAtlas(device: device)
        let frame = try XCTUnwrap(atlas.frame(
            for: [reference], allowsSynchronousBuild: true, residentTexture: { _ in rasterTexture }))

        XCTAssertEqual(reads.value, 0, "the raster's texture is copied; the bake is not read back")
        XCTAssertFalse(colour.areBytesResident, "the bytes stay let go")
        let expected = ColorEncoding.sRGB.decodeToLinear(Float(Self.gradient(levels: 1).bytes[0]) / 255)
        XCTAssertEqual(frame.linearTexel(of: frame.regionTable[0]).x, expected, accuracy: 0.03)
    }

    func testWithoutARasterTextureTheBytesGoAgainAfterTheBuild() throws {
        let device = try makeDevice()
        let compressor = try XCTUnwrap(TextureBlockCompressor(device: device))
        let colour = try XCTUnwrap(compressor.compress(Self.gradient(levels: 1), to: .bc1RGBA))
        let bytes = colour.bytes
        colour.makeReloadable { bytes }
        colour.releaseBytesIfReloadable()

        let atlas = MetalPathTracerTextureAtlas(device: device)
        _ = try XCTUnwrap(atlas.frame(
            for: [.generated(colour, colorEncoding: .sRGB)], allowsSynchronousBuild: true))

        XCTAssertFalse(colour.areBytesResident, "the atlas leaves the memory as it found it")
    }

    // MARK: - Fixtures

    private final class ReadCounter: @unchecked Sendable {
        private let lock = NSLock()
        private var reads = 0

        var value: Int {
            lock.lock()
            defer { lock.unlock() }
            return reads
        }

        func count() {
            lock.lock()
            reads += 1
            lock.unlock()
        }
    }

    /// An RGBA8 map whose channels vary across it, with `levels` box-filtered levels.
    private static func gradient(levels: Int) -> TextureAsset {
        var bytes: [UInt8] = []
        var previous: [UInt8] = []
        for level in 0..<levels {
            let side = size >> level
            var pixels = [UInt8](repeating: 0, count: side * side * 4)
            for y in 0..<side {
                for x in 0..<side {
                    let offset = (y * side + x) * 4
                    if level == 0 {
                        pixels[offset] = UInt8(x * 4 % 256)
                        pixels[offset + 1] = UInt8(y * 4 % 256)
                        pixels[offset + 2] = UInt8((x + y) * 2 % 256)
                        pixels[offset + 3] = UInt8(255 - x * 2)
                    } else {
                        let parentSide = side * 2
                        for channel in 0..<4 {
                            var sum = 0
                            for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                                sum += Int(previous[((y * 2 + dy) * parentSide + x * 2 + dx) * 4 + channel])
                            }
                            pixels[offset + channel] = UInt8((sum + 2) / 4)
                        }
                    }
                }
            }
            bytes += pixels
            previous = pixels
        }
        return TextureAsset(width: size, height: size, bytes: bytes, mipmapLevelCount: levels)
    }

    private static func largestDifference(_ lhs: [UInt8], _ rhs: [UInt8]) -> Int {
        zip(lhs, rhs).reduce(0) { max($0, abs(Int($1.0) - Int($1.1))) }
    }

    private func makeDevice() throws -> MTLDevice {
        try XCTUnwrap(MTLCreateSystemDefaultDevice())
    }
}
