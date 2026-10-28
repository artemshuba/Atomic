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

    // MARK: - Batch mutation API (M9)

    func testMutateVerticesPublishesANewContentGeneration() {
        var mesh = Primitives.cube(size: 1)
        let initialVersion = mesh.contentVersion

        mesh.mutateVertices { vertices in
            for index in vertices.indices {
                vertices[index].position = vertices[index].position * 2
            }
        }

        // Generation values are opaque; the GPU batch-vs-element test below verifies one upload.
        XCTAssertNotEqual(mesh.contentVersion, initialVersion)
    }

    func testMutateVerticesMatchesWholeArrayAssignmentBoundsAndVersion() {
        var batchMesh = Primitives.cube(size: 1)
        var assignMesh = Primitives.cube(size: 1)
        XCTAssertNotEqual(batchMesh.contentVersion, assignMesh.contentVersion)

        // Batch: scale every vertex by 2 in place.
        batchMesh.mutateVertices { vertices in
            for index in vertices.indices {
                vertices[index].position = vertices[index].position * 2
            }
        }
        // Whole-array assignment producing the identical geometry.
        assignMesh.vertices = assignMesh.vertices.map { vertex in
            var scaled = vertex
            scaled.position = scaled.position * 2
            return scaled
        }

        XCTAssertNotEqual(batchMesh.contentVersion, assignMesh.contentVersion)
        XCTAssertEqual(batchMesh.bounds?.min, assignMesh.bounds?.min)
        XCTAssertEqual(batchMesh.bounds?.max, assignMesh.bounds?.max)
        // Bounds must reflect the new geometry (half-extent 1.0 after scaling cube(size: 1)).
        XCTAssertEqual(batchMesh.bounds?.max.x, 1.0)
        XCTAssertEqual(batchMesh.bounds?.min.x, -1.0)
    }

    func testMutateVerticesRecomputesBoundsAfterAppend() {
        var mesh = Primitives.cube(size: 1)
        let initialVersion = mesh.contentVersion
        var farVertex = mesh.vertices[0]
        farVertex.position = Vector3(10, 0, 0)

        mesh.mutateVertices { $0.append(farVertex) }

        XCTAssertNotEqual(mesh.contentVersion, initialVersion)
        XCTAssertEqual(mesh.bounds?.max.x, 10.0)
    }

    func testMutateVerticesForwardsReturnValue() {
        var mesh = Primitives.cube(size: 1)
        let count = mesh.mutateVertices { vertices -> Int in
            vertices.removeLast()
            return vertices.count
        }
        XCTAssertEqual(count, mesh.vertices.count)
    }

    func testMutateVerticesRefreshesEvenWhenClosureThrows() {
        struct EditError: Error {}
        var mesh = Primitives.cube(size: 1)
        let initialVersion = mesh.contentVersion

        XCTAssertThrowsError(
            try mesh.mutateVertices { vertices in
                vertices.removeAll()
                throw EditError()
            }
        )

        // Partial edits made before the throw are kept and bookkeeping still runs once.
        XCTAssertTrue(mesh.vertices.isEmpty)
        XCTAssertNil(mesh.bounds)
        XCTAssertNotEqual(mesh.contentVersion, initialVersion)
    }

    func testMutateVerticesCanUseExplicitConservativeBounds() {
        var mesh = Primitives.cube(size: 1)
        let initialVersion = mesh.contentVersion
        let supplied = AxisAlignedBoundingBox(
            min: Vector3(-10, -10, -10),
            max: Vector3(10, 10, 10)
        )

        mesh.mutateVertices(conservativeBounds: supplied) { vertices in
            vertices[0].position = Vector3(2, 3, 4)
        }

        XCTAssertEqual(mesh.bounds, supplied)
        XCTAssertNotEqual(mesh.contentVersion, initialVersion)
    }

    func testMutateIndicesPublishesANewContentGeneration() {
        var mesh = Primitives.cube(size: 1)
        let initialVersion = mesh.contentVersion

        mesh.mutateIndices { indices in
            indices.reverse()
        }

        XCTAssertNotEqual(mesh.contentVersion, initialVersion)
    }

    func testMutateIndicesMatchesWholeArrayAssignmentVersion() {
        var batchMesh = Primitives.cube(size: 1)
        var assignMesh = Primitives.cube(size: 1)

        batchMesh.mutateIndices { $0.reverse() }
        assignMesh.indices = Array(assignMesh.indices.reversed())

        XCTAssertNotEqual(batchMesh.contentVersion, assignMesh.contentVersion)
        XCTAssertEqual(batchMesh.indices, assignMesh.indices)
    }
}

@MainActor
final class MeshBatchMutationUploadTests: XCTestCase {
    /// A per-element edit loop through the `vertices` setter re-uploads once per element, while the
    /// batch API re-uploads exactly once — the behavioral proxy for the O(n²) footgun.
    func testBatchMutationCausesSingleReuploadVersusPerElementLoop() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("No Metal device available")
        }

        // Per-element path: each `vertices[i] = …` write bumps the content version and forces a
        // fresh upload on the next `buffers(for:)`.
        let perElementCache = MetalResourceCache(device: device)
        var perElementStats = RendererStats()
        var perElementMesh = Primitives.cube(size: 1)
        _ = try XCTUnwrap(perElementCache.buffers(for: perElementMesh, stats: &perElementStats))
        let uploadsAfterInitial = perElementStats.meshUploadCount
        for index in perElementMesh.vertices.indices {
            perElementMesh.vertices[index].position = perElementMesh.vertices[index].position * 2
            _ = try XCTUnwrap(perElementCache.buffers(for: perElementMesh, stats: &perElementStats))
        }
        let perElementUploads = perElementStats.meshUploadCount - uploadsAfterInitial
        XCTAssertEqual(perElementUploads, perElementMesh.vertices.count)

        // Batch path: the same logical edit invalidates the cache once.
        let batchCache = MetalResourceCache(device: device)
        var batchStats = RendererStats()
        var batchMesh = Primitives.cube(size: 1)
        _ = try XCTUnwrap(batchCache.buffers(for: batchMesh, stats: &batchStats))
        let batchUploadsAfterInitial = batchStats.meshUploadCount
        batchMesh.mutateVertices { vertices in
            for index in vertices.indices {
                vertices[index].position = vertices[index].position * 2
            }
        }
        _ = try XCTUnwrap(batchCache.buffers(for: batchMesh, stats: &batchStats))
        let batchUploads = batchStats.meshUploadCount - batchUploadsAfterInitial
        XCTAssertEqual(batchUploads, 1)
        XCTAssertLessThan(batchUploads, perElementUploads)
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
        XCTAssertTrue(rebuiltBuffers.indexBuffer === initialBuffers.indexBuffer)
        XCTAssertEqual(rebuiltBuffers.contentVersion, mesh.contentVersion)

        // Both immutable generations coexist until the frame residency set retires the old one.
        XCTAssertEqual(cache.meshBufferCacheCount, 2)
        cache.pruneMeshBufferCache(retaining: [mesh.id], generations: [
            RenderMeshResourceKey(meshID: mesh.id, contentVersion: mesh.contentVersion)
        ])
        XCTAssertEqual(cache.meshBufferCacheCount, 1)
    }

    func testStreamingGenerationsPreservePublishedBytesAndPruneInactiveEntries() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("No Metal device") }
        let cache = MetalResourceCache(device: device)
        var stats = RendererStats()
        var mesh = Primitives.cube(size: 1)
        let initial = try XCTUnwrap(cache.buffers(for: mesh, stats: &stats))
        let originalPosition = initial.vertexBuffer.contents().load(as: Vertex.self).position
        let settledBytes = cache.meshBufferMemoryByteCount
        for frame in 0..<100 {
            mesh.mutateVertices { $0[0].position.x += 0.01 }
            let current = try XCTUnwrap(cache.buffers(for: mesh, frameSlot: frame % 3, stats: &stats))
            XCTAssertFalse(current.vertexBuffer === initial.vertexBuffer)
            XCTAssertTrue(current.indexBuffer === initial.indexBuffer)
            XCTAssertEqual(initial.vertexBuffer.contents().load(as: Vertex.self).position, originalPosition)
            XCTAssertEqual(current.vertexBuffer.contents().load(as: Vertex.self).position, mesh.vertices[0].position)
            cache.pruneMeshBufferCache(retaining: [mesh.id], generations: [
                RenderMeshResourceKey(meshID: mesh.id, contentVersion: mesh.contentVersion)
            ])
            XCTAssertEqual(cache.meshBufferCacheCount, 1)
            XCTAssertEqual(cache.meshBufferMemoryByteCount, settledBytes)
        }
        XCTAssertEqual(stats.meshIndexUploadCount, 1)
    }

    func testStreamingMeshGrowsOnlyUndersizedAllocation() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("No Metal device available")
        }

        let cache = MetalResourceCache(device: device)
        var stats = RendererStats()
        var mesh = Primitives.cube(size: 1)
        let initial = try XCTUnwrap(cache.buffers(for: mesh, stats: &stats))

        let extraVertices = mesh.vertices
        mesh.mutateVertices { $0.append(contentsOf: extraVertices) }
        let grown = try XCTUnwrap(cache.buffers(for: mesh, stats: &stats))

        XCTAssertFalse(grown.vertexBuffer === initial.vertexBuffer)
        XCTAssertTrue(grown.indexBuffer === initial.indexBuffer)
        XCTAssertGreaterThanOrEqual(grown.vertexBuffer.length, mesh.vertices.count * MemoryLayout<Vertex>.stride)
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
