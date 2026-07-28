import Metal
import XCTest
@testable import AtomicBase

/// Incremental path-tracer material texture atlas.
///
/// Two properties are under test. First, the packed copy is a rectangular blit — the per-pixel loop it
/// replaced dominated whole profiling windows — so its output must be *exactly* what it was, borders
/// included. Second, a frame that only *adds* references must place the new tiles in the resident
/// atlas's free space and upload only those, instead of repacking every texture.
final class PathTracerTextureAtlasIncrementalTests: XCTestCase {

    // MARK: - Bulk copy fidelity

    func testPackedAtlasReproducesSourceTexelsAndClampedBorder() throws {
        let device = try makeDevice()
        let atlas = MetalPathTracerTextureAtlas(device: device)
        // A 2x2 image with four distinct primaries, so a transposed or off-by-one copy cannot pass.
        let asset = DynamicTextureAsset(
            width: 2,
            height: 2,
            mipmapped: false,
            initialBytes: [
                255, 0, 0, 255, /* */ 0, 255, 0, 255,
                0, 0, 255, 255, /* */ 255, 255, 0, 255
            ]
        )
        let reference = TextureReference.dynamic(asset, colorEncoding: .linear)
            .pinDynamicTextureForRenderFrame()

        let frame = try XCTUnwrap(atlas.frame(for: [reference], allowsSynchronousBuild: true))
        let pixels = try readBack(texture: frame.texture, device: device)
        let region = try XCTUnwrap(regions(of: frame).first)
        let originX = Int((region.originAndScale.x * Float(frame.texture.width)).rounded())
        let originY = Int((region.originAndScale.y * Float(frame.texture.height)).rounded())

        func texel(_ x: Int, _ y: Int) -> SIMD4<Float> {
            let base = (y * frame.texture.width + x) * 4
            return SIMD4<Float>(pixels[base], pixels[base + 1], pixels[base + 2], pixels[base + 3])
        }

        let red = SIMD4<Float>(1, 0, 0, 1)
        let green = SIMD4<Float>(0, 1, 0, 1)
        let blue = SIMD4<Float>(0, 0, 1, 1)
        let yellow = SIMD4<Float>(1, 1, 0, 1)
        assertTexel(texel(originX, originY), red, "interior (0,0)")
        assertTexel(texel(originX + 1, originY), green, "interior (1,0)")
        assertTexel(texel(originX, originY + 1), blue, "interior (0,1)")
        assertTexel(texel(originX + 1, originY + 1), yellow, "interior (1,1)")

        // The border ring clamps to the nearest source texel — that is what stops bilinear sampling from
        // bleeding a neighbouring tile into this one.
        assertTexel(texel(originX - 1, originY), red, "left border of row 0")
        assertTexel(texel(originX + 2, originY), green, "right border of row 0")
        assertTexel(texel(originX - 1, originY - 1), red, "top-left corner")
        assertTexel(texel(originX + 2, originY + 2), yellow, "bottom-right corner")
        assertTexel(texel(originX, originY - 1), red, "top border")
        assertTexel(texel(originX + 1, originY + 2), yellow, "bottom border")
    }

    // MARK: - Rebuild avoidance

    func testUnchangedReferenceSetPerformsNoFurtherBuilds() throws {
        let device = try makeDevice()
        let atlas = MetalPathTracerTextureAtlas(device: device)
        let references = [makeReference(seed: 1, size: 4)]

        XCTAssertNotNil(atlas.frame(for: references, allowsSynchronousBuild: true))
        XCTAssertEqual(atlas.rebuildCount, 1)

        for _ in 0..<8 {
            XCTAssertNotNil(atlas.frame(for: references))
        }
        XCTAssertEqual(atlas.rebuildCount, 1, "a settled scene must not schedule another atlas build")
        XCTAssertEqual(atlas.incrementalUpdateCount, 0)
    }

    // MARK: - Incremental append

    func testAddedReferenceAppendsInsteadOfRepackingTheAtlas() throws {
        let device = try makeDevice()
        let atlas = MetalPathTracerTextureAtlas(device: device)
        let first = makeReference(seed: 1, size: 4)
        let second = makeReference(seed: 2, size: 4)

        let firstFrame = try XCTUnwrap(atlas.frame(for: [first], allowsSynchronousBuild: true))
        let residentTexture = firstFrame.texture
        let firstRegion = try XCTUnwrap(regions(of: firstFrame).first)

        _ = atlas.frame(for: [first, second])
        try waitForReady(atlas, references: [first, second])
        let secondFrame = try XCTUnwrap(atlas.frame(for: [first, second]))

        XCTAssertEqual(
            atlas.incrementalUpdateCount, 1,
            "bringing one new material into view must cost one append, not a repack"
        )
        XCTAssertTrue(
            secondFrame.texture === residentTexture,
            "an append reuses the resident atlas texture — nothing already packed is moved"
        )
        let updatedRegions = regions(of: secondFrame)
        XCTAssertEqual(updatedRegions.count, 2)
        XCTAssertEqual(updatedRegions[0].originAndScale, firstRegion.originAndScale,
                       "the resident tile keeps its exact placement")
        XCTAssertGreaterThan(updatedRegions[1].originAndScale.z, 0, "the added tile is placed")
        XCTAssertGreaterThan(secondFrame.contentRevision, firstFrame.contentRevision)
    }

    func testAppendedTilePixelsLandInTheAtlas() throws {
        let device = try makeDevice()
        let atlas = MetalPathTracerTextureAtlas(device: device)
        let first = makeReference(seed: 1, size: 4)
        // Solid blue, distinguishable from the first reference's pattern.
        let asset = DynamicTextureAsset(
            width: 2,
            height: 2,
            mipmapped: false,
            initialBytes: Array(repeating: [0, 0, 255, 255], count: 4).flatMap { $0 }
        )
        let second = TextureReference.dynamic(asset, colorEncoding: .linear)
            .pinDynamicTextureForRenderFrame()

        _ = try XCTUnwrap(atlas.frame(for: [first], allowsSynchronousBuild: true))
        _ = atlas.frame(for: [first, second])
        try waitForReady(atlas, references: [first, second])
        let frame = try XCTUnwrap(atlas.frame(for: [first, second]))
        XCTAssertEqual(atlas.incrementalUpdateCount, 1)

        let pixels = try readBack(texture: frame.texture, device: device)
        let region = regions(of: frame)[1]
        let originX = Int((region.originAndScale.x * Float(frame.texture.width)).rounded())
        let originY = Int((region.originAndScale.y * Float(frame.texture.height)).rounded())
        let base = (originY * frame.texture.width + originX) * 4
        assertTexel(
            SIMD4<Float>(pixels[base], pixels[base + 1], pixels[base + 2], pixels[base + 3]),
            SIMD4<Float>(0, 0, 1, 1),
            "appended tile"
        )
    }

    /// An animated surface advances the *content* of an allocation-stable reference. Its tile is the same
    /// size and in the same place, so it is refreshed in place — no repack, no reshuffled regions, and
    /// every other material's tile untouched. This is what keeps a cycling texture from churning the atlas.
    func testAnimatedSurfaceRefreshesItsTileInPlace() throws {
        let device = try makeDevice()
        let atlas = MetalPathTracerTextureAtlas(device: device)
        let still = makeReference(seed: 1, size: 4)
        let asset = DynamicTextureAsset(
            width: 4, height: 4, mipmapped: false,
            initialBytes: Array(repeating: UInt8(20), count: 4 * 4 * 4)
        )
        func animatedFrame() -> TextureReference {
            TextureReference.dynamic(asset, colorEncoding: .linear).pinDynamicTextureForRenderFrame()
        }

        let firstFrame = try XCTUnwrap(
            atlas.frame(for: [still, animatedFrame()], allowsSynchronousBuild: true)
        )
        let residentTexture = firstFrame.texture
        let residentRegions = regions(of: firstFrame)

        XCTAssertTrue(asset.replaceSlice(Array(repeating: UInt8(240), count: 4 * 4 * 4)))
        let advanced = animatedFrame()
        _ = atlas.frame(for: [still, advanced])
        try waitForReady(atlas, references: [still, advanced])
        let secondFrame = try XCTUnwrap(atlas.frame(for: [still, advanced]))

        XCTAssertEqual(
            atlas.incrementalUpdateCount, 1,
            "advancing an animated texture must refresh one tile, not repack the atlas"
        )
        XCTAssertTrue(secondFrame.texture === residentTexture)
        XCTAssertEqual(regions(of: secondFrame).map(\.originAndScale), residentRegions.map(\.originAndScale),
                       "every tile keeps its placement, including the animated one")

        // The refreshed pixels really landed.
        let pixels = try readBack(texture: secondFrame.texture, device: device)
        let region = regions(of: secondFrame)[1]
        let originX = Int((region.originAndScale.x * Float(secondFrame.texture.width)).rounded())
        let originY = Int((region.originAndScale.y * Float(secondFrame.texture.height)).rounded())
        let base = (originY * secondFrame.texture.width + originX) * 4
        XCTAssertEqual(pixels[base], 240.0 / 255.0, accuracy: 0.02)
    }

    func testReplacedReferenceFallsBackToAFullRepack() throws {
        let device = try makeDevice()
        let atlas = MetalPathTracerTextureAtlas(device: device)
        let first = makeReference(seed: 1, size: 4)
        let second = makeReference(seed: 2, size: 4)

        _ = try XCTUnwrap(atlas.frame(for: [first], allowsSynchronousBuild: true))
        _ = atlas.frame(for: [second])
        try waitForReady(atlas, references: [second])

        XCTAssertEqual(atlas.rebuildCount, 2)
        XCTAssertEqual(
            atlas.incrementalUpdateCount, 0,
            "the resident reference is gone, so appending would strand its tile — repack instead"
        )
    }

    // MARK: - Helpers

    private func makeDevice() throws -> MTLDevice {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        return device
    }

    /// A distinct dynamic texture per seed, pinned for one render frame the way the snapshot does.
    private func makeReference(seed: UInt8, size: Int) -> TextureReference {
        var bytes: [UInt8] = []
        bytes.reserveCapacity(size * size * 4)
        for index in 0..<(size * size) {
            bytes.append(contentsOf: [seed, UInt8(index % 256), 128, 255])
        }
        let asset = DynamicTextureAsset(width: size, height: size, mipmapped: false, initialBytes: bytes)
        return TextureReference.dynamic(asset, colorEncoding: .linear).pinDynamicTextureForRenderFrame()
    }

    private func regions(of frame: MetalPathTracerTextureAtlasFrame) -> [GPUPathTracerTextureRegion] {
        let count = frame.regionsBuffer.length / MemoryLayout<GPUPathTracerTextureRegion>.stride
        let raw = frame.regionsBuffer.contents().bindMemory(to: GPUPathTracerTextureRegion.self, capacity: count)
        return (0..<count).map { raw[$0] }
    }

    private func readBack(texture: MTLTexture, device: MTLDevice) throws -> [Float] {
        let componentCount = texture.width * texture.height * 4
        var storage = [Float16](repeating: 0, count: componentCount)
        storage.withUnsafeMutableBytes { raw in
            texture.getBytes(
                raw.baseAddress!,
                bytesPerRow: texture.width * 4 * MemoryLayout<Float16>.stride,
                from: MTLRegionMake2D(0, 0, texture.width, texture.height),
                mipmapLevel: 0
            )
        }
        return storage.map { Float($0) }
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

    private func assertTexel(
        _ actual: SIMD4<Float>,
        _ expected: SIMD4<Float>,
        _ label: String,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        for component in 0..<4 {
            XCTAssertEqual(
                actual[component], expected[component], accuracy: 0.01,
                "\(label) component \(component)", file: file, line: line
            )
        }
    }
}
