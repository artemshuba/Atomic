import XCTest
import Metal
@testable import AtomicBase

final class MeshContentVersionTests: XCTestCase {
    func testVertexMutationBumpsContentVersionAndBounds() {
        var mesh = Primitives.cube(size: 1)
        let initialVersion = mesh.contentVersion
        let initialBounds = mesh.bounds

        mesh.vertices = Primitives.cube(size: 2).vertices

        XCTAssertGreaterThan(mesh.contentVersion, initialVersion)
        // Bounds must refresh to the new geometry's actual extent, not merely "change".
        // cube(size: 2) has half-extent 1.0; the original cube(size: 1) had 0.5.
        XCTAssertNotEqual(initialBounds?.max.x, 1.0)
        XCTAssertEqual(mesh.bounds?.max.x, 1.0)
        XCTAssertEqual(mesh.bounds?.min.x, -1.0)
    }

    func testIndexMutationBumpsContentVersion() {
        var mesh = Primitives.cube(size: 1)
        let initialVersion = mesh.contentVersion

        mesh.indices = Array(mesh.indices.reversed())

        XCTAssertGreaterThan(mesh.contentVersion, initialVersion)
    }

    func testContentVersionKeepsStableMeshIdentity() {
        var mesh = Primitives.cube(size: 1)
        let id = mesh.id

        mesh.vertices = Primitives.cube(size: 2).vertices

        XCTAssertEqual(mesh.id, id)
    }
}

@MainActor
final class MetalResourceCacheContentVersionTests: XCTestCase {
    func testInPlaceMeshMutationInvalidatesCachedBuffers() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("No Metal device available")
        }

        let cache = MetalResourceCache(device: device)
        var stats = RendererStats()
        var mesh = Primitives.cube(size: 1)

        let initialBuffers = try XCTUnwrap(cache.buffers(for: mesh, stats: &stats))
        XCTAssertEqual(stats.meshUploadCount, 1)

        let cachedBuffers = try XCTUnwrap(cache.buffers(for: mesh, stats: &stats))
        XCTAssertEqual(stats.meshCacheHitCount, 1)
        XCTAssertTrue(cachedBuffers.vertexBuffer === initialBuffers.vertexBuffer)

        mesh.vertices = Primitives.cube(size: 2).vertices

        let rebuiltBuffers = try XCTUnwrap(cache.buffers(for: mesh, stats: &stats))
        XCTAssertEqual(stats.meshUploadCount, 2)
        XCTAssertFalse(rebuiltBuffers.vertexBuffer === initialBuffers.vertexBuffer)
        XCTAssertEqual(rebuiltBuffers.contentVersion, mesh.contentVersion)

        // The rebuilt entry replaces the stale one instead of growing the cache.
        XCTAssertEqual(cache.meshBufferCacheCount, 1)
    }

    func testCachedBuffersCanBeReadByRenderMeshResourceKey() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("No Metal device available")
        }

        let cache = MetalResourceCache(device: device)
        var stats = RendererStats()
        let mesh = Primitives.cube(size: 1)
        let key = RenderMeshResourceKey(meshID: mesh.id, contentVersion: mesh.contentVersion)

        XCTAssertNil(cache.cachedBuffers(for: key, stats: &stats))
        XCTAssertEqual(stats.meshCacheMissCount, 1)

        let uploaded = try XCTUnwrap(cache.buffers(for: mesh, stats: &stats))
        let cached = try XCTUnwrap(cache.cachedBuffers(for: key, stats: &stats))

        XCTAssertTrue(cached.vertexBuffer === uploaded.vertexBuffer)
        XCTAssertEqual(cached.contentVersion, key.contentVersion)
        XCTAssertEqual(stats.meshCacheHitCount, 1)
    }

    func testGeneratedTextureRevisionInvalidatesCachedTexture() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("No Metal device available")
        }

        let cache = MetalResourceCache(device: device)
        var stats = RendererStats()
        let id = UUID()
        let firstAsset = TextureAsset.rgba8Unorm(
            id: id,
            revision: 0,
            width: 2,
            height: 2,
            bytes: [
                255, 0, 0, 255, 255, 0, 0, 255,
                255, 0, 0, 255, 255, 0, 0, 255
            ]
        )
        let firstReference = TextureReference.generated(firstAsset, colorEncoding: .linear)

        let firstTexture = try XCTUnwrap(cache.resolveTexture(firstReference, stats: &stats))
        XCTAssertEqual(stats.textureUploadCount, 1)
        XCTAssertEqual(firstTexture.pixelFormat, .rgba8Unorm)

        let cachedTexture = try XCTUnwrap(cache.resolveTexture(firstReference, stats: &stats))
        XCTAssertEqual(stats.textureCacheHitCount, 1)
        XCTAssertEqual(ObjectIdentifier(firstTexture as AnyObject), ObjectIdentifier(cachedTexture as AnyObject))

        let nextAsset = TextureAsset.rgba8Unorm(
            id: id,
            revision: 1,
            width: 2,
            height: 2,
            bytes: [
                0, 255, 0, 255, 0, 255, 0, 255,
                0, 255, 0, 255, 0, 255, 0, 255
            ]
        )
        let nextReference = TextureReference.generated(nextAsset, colorEncoding: .linear)
        let nextTexture = try XCTUnwrap(cache.resolveTexture(nextReference, stats: &stats))

        XCTAssertEqual(stats.textureUploadCount, 2)
        XCTAssertNotEqual(ObjectIdentifier(firstTexture as AnyObject), ObjectIdentifier(nextTexture as AnyObject))
    }
}
