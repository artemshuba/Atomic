import XCTest
import Metal
@testable import AtomicBase

final class DynamicTextureAssetTests: XCTestCase {
    func testStableReferenceRecordsOnlyChangedArraySlice() throws {
        let bytesPerSlice = 4 * 4 * 4
        let asset = DynamicTextureAsset(
            width: 4,
            height: 4,
            arrayLength: 3,
            initialBytes: [UInt8](repeating: 0, count: bytesPerSlice * 3)
        )
        let reference = TextureReference.dynamic(asset, colorEncoding: .linear)
        let originalReference = reference
        let replacement = [UInt8](repeating: 77, count: bytesPerSlice)

        XCTAssertTrue(asset.replaceSlice(replacement, slice: 1))
        XCTAssertEqual(reference, originalReference, "dynamic reference identity must stay stable")
        XCTAssertEqual(asset.revision, 1)

        let batch = asset.uploadBatch(after: 0)
        XCTAssertNil(batch.fullBytes)
        XCTAssertEqual(batch.revision, 1)
        XCTAssertEqual(batch.updates.count, 1)
        XCTAssertEqual(batch.updates[0].slice, 1)
        XCTAssertEqual(batch.uploadedByteCount, bytesPerSlice)

        let slice0 = try XCTUnwrap(asset.makeTextureAssetSnapshot(slice: 0))
        let slice1 = try XCTUnwrap(asset.makeTextureAssetSnapshot(slice: 1))
        XCTAssertEqual(Set(slice0.bytes), [0])
        XCTAssertEqual(Set(slice1.bytes), [77])
    }

    func testRegionUpdateUsesTightDestinationRows() throws {
        let asset = DynamicTextureAsset(
            width: 4,
            height: 3,
            mipmapped: false,
            initialBytes: [UInt8](repeating: 0, count: 4 * 3 * 4)
        )
        let row = [UInt8](repeating: 9, count: 2 * 4)
        XCTAssertTrue(asset.replace(
            region: TextureAssetRegion(x: 1, y: 1, width: 2, height: 1),
            bytes: row,
            bytesPerRow: row.count
        ))

        let snapshot = try XCTUnwrap(asset.makeTextureAssetSnapshot())
        let changed = Array(snapshot.bytes[(4 * 4 + 4)..<(4 * 4 + 12)])
        XCTAssertEqual(changed, row)
        XCTAssertEqual(snapshot.bytes.filter { $0 == 9 }.count, row.count)
    }

    func testLaggingRendererFallsBackToFullSnapshot() {
        let asset = DynamicTextureAsset(width: 1, height: 1, initialBytes: [0, 0, 0, 0])
        for value in 1...70 {
            XCTAssertTrue(asset.replaceSlice([UInt8(value), 0, 0, 255]))
        }

        let batch = asset.uploadBatch(after: 0)
        XCTAssertEqual(batch.revision, 70)
        XCTAssertEqual(batch.fullBytes, [70, 0, 0, 255])
        XCTAssertTrue(batch.updates.isEmpty)
    }

    func testMetalCacheReusesAllocationAndUploadsChangedSlice() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal unavailable")
        }
        let bytesPerSlice = 4 * 4 * 4
        let asset = DynamicTextureAsset(
            width: 4,
            height: 4,
            arrayLength: 2,
            initialBytes: [UInt8](repeating: 0, count: bytesPerSlice * 2)
        )
        let reference = TextureReference.dynamic(asset, colorEncoding: .linear)
        let cache = MetalResourceCache(device: device)
        var stats = RendererStats()

        let first = try XCTUnwrap(cache.resolveTexture(reference, stats: &stats))
        XCTAssertEqual(first.textureType, .type2DArray)
        XCTAssertEqual(first.arrayLength, 2)
        XCTAssertGreaterThan(first.mipmapLevelCount, 1)
        XCTAssertEqual(stats.textureUploadCount, 1)

        XCTAssertTrue(asset.replaceSlice([UInt8](repeating: 91, count: bytesPerSlice), slice: 1))
        let second = try XCTUnwrap(cache.resolveTexture(reference, stats: &stats))
        XCTAssertTrue(first === second, "dynamic update must preserve the GPU allocation")
        XCTAssertEqual(cache.textureResourceCacheCount, 1)
        XCTAssertEqual(stats.textureUploadCount, 2, "partial update is reported without a cache miss")
        XCTAssertEqual(stats.textureCacheMissCount, 1)
        XCTAssertEqual(stats.textureCacheHitCount, 1)

        var readback = [UInt8](repeating: 0, count: bytesPerSlice)
        readback.withUnsafeMutableBytes { raw in
            second.getBytes(
                raw.baseAddress!,
                bytesPerRow: 4 * 4,
                bytesPerImage: bytesPerSlice,
                from: MTLRegionMake2D(0, 0, 4, 4),
                mipmapLevel: 0,
                slice: 1
            )
        }
        XCTAssertEqual(Set(readback), Set<UInt8>([91]))
    }
}
