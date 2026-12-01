import Foundation
import Metal
import Synchronization
import Testing
@testable import AtomicBase

/// A texture's bytes can be let go once the renderer has them, for a host that keeps them elsewhere, and read back
/// when needed again; a texture without a way back keeps its bytes.
struct TextureAssetBytesTests {
    private static let pixels: [UInt8] = [10, 20, 30, 255, 40, 50, 60, 255, 70, 80, 90, 255, 100, 110, 120, 255]

    private static func asset() -> TextureAsset {
        TextureAsset(width: 2, height: 2, bytes: pixels)
    }

    @Test func bytesWithoutAWayBackStay() {
        let asset = Self.asset()
        asset.releaseBytesIfReloadable()

        #expect(asset.areBytesResident)
        #expect(asset.bytes == Self.pixels)
    }

    @Test func letGoBytesAreReadBackForEveryCopy() {
        let asset = Self.asset()
        let copy = asset
        let reads = Mutex(0)
        asset.makeReloadable {
            reads.withLock { $0 += 1 }
            return Self.pixels
        }
        copy.releaseBytesIfReloadable()

        #expect(!asset.areBytesResident, "a copy shares its bytes")
        #expect(asset.bytes == Self.pixels)
        #expect(copy.bytes == Self.pixels)
        #expect(reads.withLock { $0 } == 1, "read back once, then kept until let go again")
        #expect(asset.hasValidStorage)
    }

    @Test func newBytesBelongToTheirCopyAlone() {
        let asset = Self.asset()
        var changed = asset
        changed.bytes = Array(repeating: 0, count: 16)
        asset.makeReloadable { Self.pixels }
        asset.releaseBytesIfReloadable()

        #expect(changed.areBytesResident && changed.bytes == Array(repeating: 0, count: 16))
    }

    @Test func theLoaderLetsBytesGoOnceTheTextureIsOnTheGPU() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let asset = Self.asset()
        asset.makeReloadable { Self.pixels }
        let loader = TextureLoader(device: device)

        let texture = try loader.loadTexture(.generated(asset, colorEncoding: .linear))

        #expect(texture.width == 2)
        #expect(!asset.areBytesResident)
    }
}
