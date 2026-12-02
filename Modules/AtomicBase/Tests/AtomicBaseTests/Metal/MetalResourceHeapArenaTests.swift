import Metal
import XCTest
@testable import AtomicBase

/// Mesh buffers and generated textures are placed in a few shared heaps (`MetalResourceHeapArena`),
/// keep their contents, and fall back to their own allocation when they are too large to share one.
final class MetalResourceHeapArenaTests: XCTestCase {
    private func device() throws -> MTLDevice {
        try XCTUnwrap(MTLCreateSystemDefaultDevice(), "no Metal device")
    }

    func testBuffersArePlacedInOneHeapAndKeepTheirBytes() throws {
        let arena = MetalResourceHeapArena(device: try device())
        let values: [UInt32] = Array(0..<1024)
        var buffers: [MTLBuffer] = []
        for _ in 0..<50 {
            let buffer = try XCTUnwrap(values.withUnsafeBytes {
                arena.makeBuffer(bytes: $0.baseAddress!, byteCount: $0.count)
            })
            buffers.append(buffer)
        }

        XCTAssertEqual(arena.heapCount, 1)
        let heaps = Set(buffers.compactMap { $0.heap.map(ObjectIdentifier.init) })
        XCTAssertEqual(heaps.count, 1, "every buffer in the one heap")
        let read = buffers[37].contents().bindMemory(to: UInt32.self, capacity: values.count)
        XCTAssertEqual(Array(UnsafeBufferPointer(start: read, count: values.count)), values)
        XCTAssertEqual(buffers[0].storageMode, .shared)
        XCTAssertEqual(buffers[0].hazardTrackingMode, .tracked)
    }

    func testAResourceTooLargeToShareAHeapGetsItsOwnAllocation() throws {
        let arena = MetalResourceHeapArena(device: try device())
        let byteCount = MetalResourceHeapArena.largestPlacedByteCount + 4096
        let bytes = [UInt8](repeating: 7, count: byteCount)
        let buffer = try XCTUnwrap(bytes.withUnsafeBytes { arena.makeBuffer(bytes: $0.baseAddress!, byteCount: byteCount) })

        XCTAssertNil(buffer.heap)
        XCTAssertEqual(arena.heapCount, 0)
        XCTAssertEqual(buffer.contents().load(fromByteOffset: byteCount - 1, as: UInt8.self), 7)
    }

    func testSharedTexturesArePlacedAndPrivateOnesAreNot() throws {
        let arena = MetalResourceHeapArena(device: try device())
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm, width: 256, height: 256,
                                                                  mipmapped: true)
        descriptor.usage = [.shaderRead]
        descriptor.storageMode = .shared
        let shared = try XCTUnwrap(arena.makeTexture(descriptor: descriptor))
        descriptor.storageMode = .private
        let placedPrivately = try XCTUnwrap(arena.makeTexture(descriptor: descriptor))

        XCTAssertNotNil(shared.heap)
        XCTAssertEqual(shared.mipmapLevelCount, 9)
        XCTAssertNil(placedPrivately.heap, "the heaps are shared; a private texture keeps its own allocation")
    }

    func testEmptyHeapsAreReleasedButOneIsKept() throws {
        let arena = MetalResourceHeapArena(device: try device())
        let byteCount = MetalResourceHeapArena.largestPlacedByteCount
        let bytes = [UInt8](repeating: 1, count: byteCount)
        var buffers: [MTLBuffer] = []
        // Four of the largest placed buffers fill a heap; the fifth needs a second one. The pool lets
        // the driver's autoreleased references go, so dropping the array frees the heaps' ranges.
        try autoreleasepool {
            for _ in 0..<5 {
                buffers.append(try XCTUnwrap(bytes.withUnsafeBytes {
                    arena.makeBuffer(bytes: $0.baseAddress!, byteCount: byteCount)
                }))
            }
        }
        XCTAssertEqual(arena.heapCount, 2)

        arena.releaseEmptyHeaps()
        XCTAssertEqual(arena.heapCount, 2, "both still hold buffers")
        buffers.removeAll()
        arena.releaseEmptyHeaps()
        XCTAssertEqual(arena.heapCount, 1)
    }

    func testTheLoaderPlacesGeneratedTexturesInHeaps() throws {
        let device = try device()
        let loader = TextureLoader(device: device, heapArena: MetalResourceHeapArena(device: device))
        let asset = TextureAsset(width: 4, height: 4, bytes: [UInt8](repeating: 200, count: 64))
        let texture = try loader.loadTexture(.generated(asset, colorEncoding: .linear))

        XCTAssertNotNil(texture.heap)
        XCTAssertEqual(texture.width, 4)
    }
}
