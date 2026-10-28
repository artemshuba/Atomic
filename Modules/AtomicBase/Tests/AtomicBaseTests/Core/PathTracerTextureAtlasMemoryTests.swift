import Metal
import XCTest
@testable import AtomicBase

/// Memory contract of the path-tracer material texture atlas.
///
/// Origin: switching a 65-texture 1K interior to the live path tracer
/// allocated a 16384×8192 rgba16Float atlas — 1 GiB for 272 MB of 8-bit source pixels — and doubled
/// that again in CPU staging while it was built. These tests pin the three fixes: 8-bit sources land
/// on 4-byte-per-texel pages (sRGB colour on the hardware-decoded page, data on the linear page) in a
/// tight non-power-of-two extent; a byte budget halves tiles instead of allocating past it; and
/// 16-bit sources keep their HDR range on the half page.
final class PathTracerTextureAtlasMemoryTests: XCTestCase {

    // MARK: - Bytes per texel and packing

    func testOneKRGBA8TilesStayWithinASmallFactorOfTheirSourceBytes() throws {
        let device = try makeDevice()
        let tileCount = 12
        let size = 1024
        var references: [TextureReference] = []
        for index in 0..<tileCount {
            // Alternate colour (sRGB) and data (linear) maps the way an interior's base colour / normal /
            // ORM sets do, so both 8-bit pages carry half the tiles.
            references.append(.generated(
                makeSolidAsset(size: size, seed: UInt8(index * 19 + 7)),
                colorEncoding: index.isMultiple(of: 2) ? .sRGB : .linear
            ))
        }
        let sourceBytes = tileCount * size * size * 4

        let atlas = MetalPathTracerTextureAtlas(device: device)
        let frame = try XCTUnwrap(atlas.frame(for: references, allowsSynchronousBuild: true))

        XCTAssertEqual(atlas.downscaledTileCount, 0, "12 × 4 MiB fits the default budget at full resolution")
        XCTAssertGreaterThanOrEqual(atlas.memoryByteCount, sourceBytes, "every source texel is resident")
        XCTAssertLessThanOrEqual(
            Double(atlas.memoryByteCount), Double(sourceBytes) * 1.5,
            "atlas bytes \(atlas.memoryByteCount) exceed 1.5× the \(sourceBytes) source bytes: 8-bit sources "
                + "must not be widened to half-float or padded to power-of-two pages (one headroom shelf "
                + "plus the 1-texel border ring is the whole allowance)"
        )

        let regions = frame.regionTable
        XCTAssertEqual(regions.count, tileCount)
        for (index, region) in regions.enumerated() {
            XCTAssertTrue(isValidAtlasRegion(region), "tile \(index) placed")
            let expectedPage: MetalPathTracerTextureAtlasPage = index.isMultiple(of: 2) ? .srgb8 : .linear8
            XCTAssertEqual(MetalPathTracerTextureAtlasFrame.page(of: region), expectedPage, "tile \(index) page")
            XCTAssertEqual(
                region.texelSizeAndFlags.x, 1 / Float(size), accuracy: 1e-7,
                "tile \(index) resident at source resolution"
            )
            // The stored bytes are the authored ones: the sRGB page decodes on sample, the linear page not.
            let expected = Float(UInt8(index * 19 + 7)) / 255
            let texel = frame.linearTexel(of: region)
            let expectedLinear = expectedPage == .srgb8 ? ColorEncoding.sRGB.decodeToLinear(expected) : expected
            XCTAssertEqual(texel.x, expectedLinear, accuracy: 0.002, "tile \(index) texel")
        }
        XCTAssertEqual(frame.texture(for: .srgb8).pixelFormat, .rgba8Unorm_srgb)
        XCTAssertEqual(frame.texture(for: .linear8).pixelFormat, .rgba8Unorm)
        XCTAssertEqual(frame.texture(for: .half).width, 1, "no 16-bit source, so the half page is the 1×1 fallback")
        XCTAssertEqual(
            frame.texture(for: .half).pixelFormat, .rgba16Float,
            "the shared fallback stays half-float so an absent page samples exact white"
        )
    }

    func testPagesAreNotRoundedToPowersOfTwo() throws {
        let device = try makeDevice()
        // Three 300×200 tiles: the tight shelf is 906 wide × 202 tall (+ one 202-row headroom shelf).
        // The previous packer would have rounded that to 1024 × 512.
        let references = (0..<3).map { index in
            TextureReference.generated(
                makeSolidAsset(width: 300, height: 200, seed: UInt8(40 + index)),
                colorEncoding: .linear
            )
        }
        let atlas = MetalPathTracerTextureAtlas(device: device)
        _ = try XCTUnwrap(atlas.frame(for: references, allowsSynchronousBuild: true))
        let page = try XCTUnwrap(atlas.residentTexture(for: .linear8))

        XCTAssertLessThanOrEqual(page.width * page.height, 906 * 404, "no wider or taller than the tightest shelf pack plus one headroom shelf")
        XCTAssertGreaterThanOrEqual(page.width * page.height, 3 * 302 * 202 + 302 * 202 / 2, "the headroom shelf is kept")
        XCTAssertNotEqual(page.height.nonzeroBitCount, 1, "height must not be rounded up to a power of two")
    }

    // MARK: - Byte budget

    func testByteBudgetHalvesTilesInsteadOfAllocatingPastIt() throws {
        let device = try makeDevice()
        let tileCount = 8
        let size = 1024
        let references = (0..<tileCount).map { index in
            TextureReference.generated(
                makeSolidAsset(size: size, seed: UInt8(index * 31 + 5)),
                colorEncoding: .linear
            )
        }
        // 8 MiB for 32 MiB of source: one halving (8 × 514² × 4 B ≈ 8.45 MB) still misses, so every tile
        // must land at 256².
        let budget = 8 * 1024 * 1024
        let atlas = MetalPathTracerTextureAtlas(device: device)
        let frame = try XCTUnwrap(atlas.frame(for: references, byteBudget: budget, allowsSynchronousBuild: true))

        XCTAssertLessThanOrEqual(atlas.memoryByteCount, budget)
        XCTAssertEqual(atlas.downscaledTileCount, tileCount)
        let regions = frame.regionTable
        XCTAssertEqual(regions.count, tileCount)
        for (index, region) in regions.enumerated() {
            XCTAssertTrue(isValidAtlasRegion(region), "tile \(index) placed")
            XCTAssertEqual(region.texelSizeAndFlags.x, 1 / 256, accuracy: 1e-7, "tile \(index) halved twice")
            XCTAssertEqual(region.texelSizeAndFlags.y, 1 / 256, accuracy: 1e-7, "tile \(index) halved twice")
            // A solid colour survives the box filter exactly, borders included.
            let expected = Float(UInt8(index * 31 + 5)) / 255
            XCTAssertEqual(frame.linearTexel(of: region).x, expected, accuracy: 0.002, "tile \(index) interior")
            XCTAssertEqual(frame.linearTexel(of: region, dx: -1, dy: -1).x, expected, accuracy: 0.002, "tile \(index) border")
        }
        XCTAssertTrue(atlas.isReady(for: references, byteBudget: budget))
        XCTAssertFalse(atlas.isReady(for: references), "a different budget is different content — the default budget would repack")
    }

    func testBudgetShrinksTheLargestTilesFirst() throws {
        let device = try makeDevice()
        let large = TextureReference.generated(makeSolidAsset(size: 1024, seed: 90), colorEncoding: .linear)
        let small = TextureReference.generated(makeSolidAsset(size: 64, seed: 91), colorEncoding: .linear)
        // 2 MiB holds the 64² tile untouched with the 1024² one at 512² (1 MiB + headroom) — halving the
        // small tile would gain nothing.
        let budget = 2 * 1024 * 1024
        let atlas = MetalPathTracerTextureAtlas(device: device)
        let frame = try XCTUnwrap(atlas.frame(for: [large, small], byteBudget: budget, allowsSynchronousBuild: true))

        let regions = frame.regionTable
        XCTAssertLessThanOrEqual(atlas.memoryByteCount, budget)
        XCTAssertEqual(atlas.downscaledTileCount, 1)
        XCTAssertEqual(regions[0].texelSizeAndFlags.x, 1 / 512, accuracy: 1e-7, "the 1K tile is the one halved")
        XCTAssertEqual(regions[1].texelSizeAndFlags.x, 1 / 64, accuracy: 1e-7, "the 64² tile keeps its resolution")
    }

    func testDownscaledFileSourceKeepsItsColour() throws {
        let device = try makeDevice()
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("AtomicTextureAtlasMemoryTests", isDirectory: true)
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let url = directory.appendingPathComponent("wide.png")
        try writeSolidRGBA8PNG(to: url, width: 512, height: 256, rgba: [200, 120, 40, 255])

        let atlas = MetalPathTracerTextureAtlas(device: device)
        let reference = TextureReference.file(url, colorEncoding: .sRGB)
        // 512 KiB: the 512×256 sRGB tile (512 KiB + border and headroom) must halve to 256×128.
        let frame = try XCTUnwrap(atlas.frame(for: [reference], byteBudget: 512 * 1024, allowsSynchronousBuild: true))

        let region = frame.regionTable[0]
        XCTAssertTrue(isValidAtlasRegion(region))
        XCTAssertEqual(MetalPathTracerTextureAtlasFrame.page(of: region), .srgb8)
        XCTAssertEqual(region.texelSizeAndFlags.x, 1 / 256, accuracy: 1e-7)
        XCTAssertEqual(region.texelSizeAndFlags.y, 1 / 128, accuracy: 1e-7)
        XCTAssertEqual(atlas.downscaledTileCount, 1)
        let texel = frame.linearTexel(of: region)
        XCTAssertEqual(texel.x, ColorEncoding.sRGB.decodeToLinear(200 / 255), accuracy: 0.01)
        XCTAssertEqual(texel.y, ColorEncoding.sRGB.decodeToLinear(120 / 255), accuracy: 0.01)
        XCTAssertEqual(texel.z, ColorEncoding.sRGB.decodeToLinear(40 / 255), accuracy: 0.01)
    }

    // MARK: - Page routing

    func testFileSourcesLandOnThePageOfTheirEncoding() throws {
        let device = try makeDevice()
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("AtomicTextureAtlasMemoryTests", isDirectory: true)
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let url = directory.appendingPathComponent("gray.png")
        try writeSolidRGBA8PNG(to: url, width: 4, height: 4, rgba: [128, 128, 128, 255])

        let atlas = MetalPathTracerTextureAtlas(device: device)
        let references = [
            TextureReference.file(url, colorEncoding: .sRGB),
            TextureReference.file(url, colorEncoding: .linear)
        ]
        let frame = try XCTUnwrap(atlas.frame(for: references, allowsSynchronousBuild: true))
        let regions = frame.regionTable

        XCTAssertEqual(MetalPathTracerTextureAtlasFrame.page(of: regions[0]), .srgb8)
        XCTAssertEqual(MetalPathTracerTextureAtlasFrame.page(of: regions[1]), .linear8)
        // Same bytes on both pages; only the page's format decides what the sampler returns.
        XCTAssertEqual(frame.linearTexel(of: regions[0]).x, ColorEncoding.sRGB.decodeToLinear(128 / 255), accuracy: 0.002)
        XCTAssertEqual(frame.linearTexel(of: regions[1]).x, 128 / 255, accuracy: 0.002)
    }

    func testSixteenBitSourcesKeepTheirRangeOnTheHalfPage() throws {
        let device = try makeDevice()
        var halves: [Float16] = []
        for _ in 0..<(4 * 4) {
            halves.append(contentsOf: [3.5, 0.5, 0.25, 1])
        }
        let bytes = halves.withUnsafeBytes { Array($0) }
        let asset = TextureAsset(width: 4, height: 4, pixelFormat: .rgba16Float, bytes: bytes)
        let hdr = TextureReference.generated(asset, colorEncoding: .linear)
        let ldr = TextureReference.generated(makeSolidAsset(size: 4, seed: 200), colorEncoding: .linear)

        let atlas = MetalPathTracerTextureAtlas(device: device)
        let frame = try XCTUnwrap(atlas.frame(for: [hdr, ldr], allowsSynchronousBuild: true))
        let regions = frame.regionTable

        XCTAssertEqual(MetalPathTracerTextureAtlasFrame.page(of: regions[0]), .half)
        XCTAssertEqual(MetalPathTracerTextureAtlasFrame.page(of: regions[1]), .linear8)
        XCTAssertEqual(frame.texture(for: .half).pixelFormat, .rgba16Float)
        XCTAssertEqual(frame.linearTexel(of: regions[0]).x, 3.5, accuracy: 0.001, "HDR value above one survives")
        XCTAssertEqual(frame.linearTexel(of: regions[1]).x, 200 / 255, accuracy: 0.002)
        XCTAssertLessThan(
            atlas.memoryByteCount, 256 * 1024,
            "two 4×4 tiles cost a few page-aligned allocations, not a power-of-two atlas"
        )
    }

    // MARK: - Incremental append across pages

    func testAppendReusesEveryResidentPage() throws {
        let device = try makeDevice()
        let colour = TextureReference.generated(makeSolidAsset(size: 8, seed: 10), colorEncoding: .sRGB)
        let data = TextureReference.generated(makeSolidAsset(size: 8, seed: 20), colorEncoding: .linear)
        let added = TextureReference.generated(makeSolidAsset(size: 8, seed: 30), colorEncoding: .linear)

        let atlas = MetalPathTracerTextureAtlas(device: device)
        let firstFrame = try XCTUnwrap(atlas.frame(for: [colour, data], allowsSynchronousBuild: true))
        let residentSRGB = firstFrame.texture(for: .srgb8)
        let residentLinear = firstFrame.texture(for: .linear8)
        let residentRegions = firstFrame.regionTable

        _ = atlas.frame(for: [colour, data, added])
        try waitForReady(atlas, references: [colour, data, added])
        let secondFrame = try XCTUnwrap(atlas.frame(for: [colour, data, added]))

        XCTAssertEqual(atlas.incrementalUpdateCount, 1, "the third tile appends into the linear page's free space")
        XCTAssertTrue(secondFrame.texture(for: .srgb8) === residentSRGB)
        XCTAssertTrue(secondFrame.texture(for: .linear8) === residentLinear)
        let regions = secondFrame.regionTable
        XCTAssertEqual(regions[0].originAndScale, residentRegions[0].originAndScale)
        XCTAssertEqual(regions[1].originAndScale, residentRegions[1].originAndScale)
        XCTAssertEqual(MetalPathTracerTextureAtlasFrame.page(of: regions[2]), .linear8)
        XCTAssertEqual(secondFrame.linearTexel(of: regions[2]).x, 30 / 255, accuracy: 0.002)
    }

    func testAppendOntoAnAbsentPageRepacks() throws {
        let device = try makeDevice()
        let data = TextureReference.generated(makeSolidAsset(size: 8, seed: 20), colorEncoding: .linear)
        let colour = TextureReference.generated(makeSolidAsset(size: 8, seed: 10), colorEncoding: .sRGB)

        let atlas = MetalPathTracerTextureAtlas(device: device)
        _ = try XCTUnwrap(atlas.frame(for: [data], allowsSynchronousBuild: true))
        _ = atlas.frame(for: [data, colour])
        try waitForReady(atlas, references: [data, colour])
        let frame = try XCTUnwrap(atlas.frame(for: [data, colour]))

        XCTAssertEqual(atlas.rebuildCount, 2)
        XCTAssertEqual(atlas.incrementalUpdateCount, 0, "no sRGB page existed to append into, so the atlas repacked")
        XCTAssertEqual(MetalPathTracerTextureAtlasFrame.page(of: frame.regionTable[1]), .srgb8)
        XCTAssertEqual(frame.linearTexel(of: frame.regionTable[1]).x, ColorEncoding.sRGB.decodeToLinear(10 / 255), accuracy: 0.002)
    }

    // MARK: - Helpers

    private func makeDevice() throws -> MTLDevice {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        return device
    }

    private func makeSolidAsset(size: Int, seed: UInt8) -> TextureAsset {
        makeSolidAsset(width: size, height: size, seed: seed)
    }

    /// A solid RGBA8 asset whose red channel is `seed`; solid so a box-filtered downscale is exact.
    private func makeSolidAsset(width: Int, height: Int, seed: UInt8) -> TextureAsset {
        var bytes = [UInt8](repeating: 255, count: width * height * 4)
        var index = 0
        while index < bytes.count {
            bytes[index] = seed
            bytes[index + 1] = seed &+ 40
            bytes[index + 2] = seed &+ 80
            index += 4
        }
        return TextureAsset.rgba8Unorm(width: width, height: height, bytes: bytes)
    }

    private func writeSolidRGBA8PNG(to url: URL, width: Int, height: Int, rgba: [UInt8]) throws {
        let pixels = [UInt8](unsafeUninitializedCapacity: width * height * 4) { buffer, count in
            for index in 0..<(width * height) {
                buffer[index * 4] = rgba[0]
                buffer[index * 4 + 1] = rgba[1]
                buffer[index * 4 + 2] = rgba[2]
                buffer[index * 4 + 3] = rgba[3]
            }
            count = width * height * 4
        }
        let colorSpace = try XCTUnwrap(CGColorSpace(name: CGColorSpace.sRGB))
        let provider = try XCTUnwrap(CGDataProvider(data: Data(pixels) as CFData))
        let bitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue)
            .union(CGBitmapInfo(rawValue: CGImageByteOrderInfo.order32Big.rawValue))
        let image = try XCTUnwrap(CGImage(
            width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: width * 4,
            space: colorSpace, bitmapInfo: bitmapInfo, provider: provider, decode: nil,
            shouldInterpolate: false, intent: .defaultIntent
        ))
        let destination = try XCTUnwrap(CGImageDestinationCreateWithURL(url as CFURL, "public.png" as CFString, 1, nil))
        CGImageDestinationAddImage(destination, image, nil)
        XCTAssertTrue(CGImageDestinationFinalize(destination))
    }

    private func waitForReady(
        _ atlas: MetalPathTracerTextureAtlas,
        references: [TextureReference],
        file: StaticString = #filePath,
        line: UInt = #line
    ) throws {
        for _ in 0..<40 {
            if atlas.isReady(for: references) { return }
            RunLoop.current.run(until: Date().addingTimeInterval(0.02))
            _ = atlas.frame(for: references)
        }
        XCTFail("Texture atlas did not become ready", file: file, line: line)
    }
}
