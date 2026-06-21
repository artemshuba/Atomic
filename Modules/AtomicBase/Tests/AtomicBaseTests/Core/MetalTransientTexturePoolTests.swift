import XCTest
import Metal
@testable import AtomicBase

final class MetalTransientTexturePoolTests: XCTestCase {
    private func descriptor(
        width: Int = 64,
        height: Int = 64,
        format: MTLPixelFormat = .rgba8Unorm,
        usage: MTLTextureUsage = [.renderTarget, .shaderRead]
    ) -> RenderGraph.RenderGraphTextureDescriptor {
        RenderGraph.RenderGraphTextureDescriptor(
            width: width,
            height: height,
            format: format.rawValue,
            usage: usage.rawValue
        )
    }

    func testAllocatesTexturesMatchingDescriptors() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let pool = MetalTransientTexturePool(device: device)

        let textures = try XCTUnwrap(pool.textures(for: [descriptor(width: 32, height: 16)]))
        XCTAssertEqual(textures.count, 1)
        XCTAssertEqual(textures[0].width, 32)
        XCTAssertEqual(textures[0].height, 16)
        XCTAssertEqual(textures[0].pixelFormat, .rgba8Unorm)
    }

    func testReusesTexturesWhenLayoutUnchanged() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let pool = MetalTransientTexturePool(device: device)
        let layout = [descriptor(format: .rgba16Float), descriptor(format: .r32Float)]

        let first = try XCTUnwrap(pool.textures(for: layout))
        let second = try XCTUnwrap(pool.textures(for: layout))

        XCTAssertEqual(first.count, 2)
        XCTAssertTrue(first[0] === second[0]) // same instances, no reallocation
        XCTAssertTrue(first[1] === second[1])
    }

    func testReusesMatchingTextureWhenLayoutGrows() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let pool = MetalTransientTexturePool(device: device)
        let d = descriptor()

        let first = try XCTUnwrap(pool.textures(for: [d]))
        let grown = try XCTUnwrap(pool.textures(for: [d, d])) // one matching slot can be reused

        XCTAssertEqual(grown.count, 2)
        XCTAssertTrue(grown.contains { $0 === first[0] }) // the original texture is carried over
    }

    func testNewLayoutWithDifferentDescriptorAllocatesFresh() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let pool = MetalTransientTexturePool(device: device)

        let first = try XCTUnwrap(pool.textures(for: [descriptor(format: .rgba8Unorm)]))
        let changed = try XCTUnwrap(pool.textures(for: [descriptor(format: .rgba16Float)]))

        XCTAssertEqual(changed[0].pixelFormat, .rgba16Float)
        XCTAssertFalse(changed[0] === first[0])
    }
}
