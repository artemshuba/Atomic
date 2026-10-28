import XCTest
import Metal
@testable import AtomicBase

private final class ConcurrentDynamicTextureResults: @unchecked Sendable {
    private let lock = NSLock()
    private var storage: [MTLTexture?]

    init(count: Int) {
        storage = Array(repeating: nil, count: count)
    }

    func store(_ texture: MTLTexture?, at index: Int) {
        lock.lock()
        storage[index] = texture
        lock.unlock()
    }

    func values() -> [MTLTexture?] {
        lock.lock()
        defer { lock.unlock() }
        return storage
    }
}

final class DynamicTextureAssetTests: XCTestCase {
    func testGeneratedRGBA16FloatSRGBDecodesRGBButKeepsLinearAlphaAndHDRLinearData() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal unavailable")
        }
        let loader = TextureLoader(device: device)
        let srgbAsset = TextureAsset(
            width: 1,
            height: 1,
            pixelFormat: .rgba16Float,
            bytes: halfBytes([0.5, 0.25, 2, 0.75]))
        let srgbTexture = try XCTUnwrap(loader.createTexture(
            from: srgbAsset,
            colorEncoding: .sRGB,
            generateMipmaps: false))
        let decoded = readRGBA16FloatPixel(srgbTexture)
        XCTAssertEqual(decoded.x, ColorEncoding.sRGB.decodeToLinear(0.5), accuracy: 0.001)
        XCTAssertEqual(decoded.y, ColorEncoding.sRGB.decodeToLinear(0.25), accuracy: 0.001)
        XCTAssertEqual(decoded.z, 1, accuracy: 0.001)
        XCTAssertEqual(decoded.w, 0.75, accuracy: 0.001)

        let linearAsset = TextureAsset(
            width: 1,
            height: 1,
            pixelFormat: .rgba16Float,
            bytes: halfBytes([4, 2, 0.5, 1.5]))
        let linearTexture = try XCTUnwrap(loader.createTexture(
            from: linearAsset,
            colorEncoding: .linear,
            generateMipmaps: false))
        XCTAssertEqual(
            readRGBA16FloatPixel(linearTexture),
            SIMD4<Float>(4, 2, 0.5, 1.5))

        let rgba8Texture = try XCTUnwrap(loader.createTexture(
            from: .rgba8Unorm(width: 1, height: 1, bytes: [128, 64, 32, 255]),
            colorEncoding: .sRGB,
            generateMipmaps: false))
        XCTAssertEqual(
            rgba8Texture.pixelFormat,
            .rgba8Unorm_srgb,
            "RGBA8 color references must keep hardware sRGB decoding")
    }

    func testDynamicRGBA16FloatSRGBCreateAndOrderedUpdateStoreLinearRGB() throws {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue(),
              let createCommand = queue.makeCommandBuffer() else {
            throw XCTSkip("Metal unavailable")
        }
        let loader = TextureLoader(device: device)
        let asset = DynamicTextureAsset(
            width: 1,
            height: 1,
            pixelFormat: .rgba16Float,
            mipmapped: false,
            initialBytes: halfBytes([0.5, 0.25, 2, 0.75]))
        let resource = try XCTUnwrap(loader.createTexture(
            from: asset,
            colorEncoding: .sRGB,
            commandBuffer: createCommand))
        createCommand.commit()
        createCommand.waitUntilCompleted()
        XCTAssertEqual(createCommand.status, .completed)
        var pixel = readRGBA16FloatPixel(resource.texture)
        XCTAssertEqual(pixel.x, ColorEncoding.sRGB.decodeToLinear(0.5), accuracy: 0.001)
        XCTAssertEqual(pixel.y, ColorEncoding.sRGB.decodeToLinear(0.25), accuracy: 0.001)
        XCTAssertEqual(pixel.z, 1, accuracy: 0.001)
        XCTAssertEqual(pixel.w, 0.75, accuracy: 0.001)

        XCTAssertTrue(asset.replaceSlice(halfBytes([0.25, 0.5, 0.75, 0.125])))
        let updatedSnapshot = asset.fullSnapshot()
        let updateCommand = try XCTUnwrap(queue.makeCommandBuffer())
        let update = loader.updateTexture(
            resource.texture,
            from: asset,
            after: resource.revision,
            through: updatedSnapshot,
            colorEncoding: .sRGB,
            commandBuffer: updateCommand)
        XCTAssertEqual(update.revision, updatedSnapshot.revision)
        XCTAssertEqual(update.uploadedByteCount, asset.byteCount)
        pixel = readRGBA16FloatPixel(resource.texture)
        XCTAssertEqual(
            pixel.x,
            ColorEncoding.sRGB.decodeToLinear(0.5),
            accuracy: 0.001,
            "command-buffer upload must not become visible before submission")

        updateCommand.commit()
        updateCommand.waitUntilCompleted()
        XCTAssertEqual(updateCommand.status, .completed)
        pixel = readRGBA16FloatPixel(resource.texture)
        XCTAssertEqual(pixel.x, ColorEncoding.sRGB.decodeToLinear(0.25), accuracy: 0.001)
        XCTAssertEqual(pixel.y, ColorEncoding.sRGB.decodeToLinear(0.5), accuracy: 0.001)
        XCTAssertEqual(pixel.z, ColorEncoding.sRGB.decodeToLinear(0.75), accuracy: 0.001)
        XCTAssertEqual(pixel.w, 0.125, accuracy: 0.001)
    }

    func testRGBA16FloatDynamicTextureKeepsEightBytePixelStrideAndMetalFormat() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal unavailable")
        }
        let halfPixels = [Float16](repeating: 0.5, count: 2 * 2 * 4)
        let bytes = halfPixels.withUnsafeBytes { Array($0) }
        let asset = DynamicTextureAsset(
            width: 2,
            height: 2,
            pixelFormat: .rgba16Float,
            initialBytes: bytes)
        XCTAssertEqual(asset.bytesPerRow, 16)
        XCTAssertEqual(asset.byteCount, 32)

        let cache = MetalResourceCache(device: device)
        var stats = RendererStats()
        let texture = try XCTUnwrap(cache.resolveTexture(
            .dynamic(asset, colorEncoding: .linear), stats: &stats))
        XCTAssertEqual(texture.pixelFormat, .rgba16Float)
        XCTAssertTrue(asset.replaceSlice(bytes))
        XCTAssertNotNil(cache.resolveTexture(.dynamic(asset, colorEncoding: .linear), stats: &stats))
    }

    func testLongLivedCacheAndContentKeysStripPinnedSnapshotBytes() throws {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue(),
              let commandBuffer = queue.makeCommandBuffer() else {
            throw XCTSkip("Metal unavailable")
        }
        let byteCount = 32 * 32 * 4
        let asset = DynamicTextureAsset(
            width: 32,
            height: 32,
            mipmapped: false,
            initialBytes: [UInt8](repeating: 17, count: byteCount))
        let liveReference = TextureReference.dynamic(asset, colorEncoding: .linear)
        let pinned = liveReference.pinDynamicTextureForRenderFrame()
        XCTAssertEqual(pinned.dynamicFrameSnapshot?.bytes.count, byteCount)
        XCTAssertTrue(asset.replaceSlice([UInt8](repeating: 99, count: byteCount)))

        let identity = pinned.unpinnedIdentity
        let contentKey = pinned.contentKey
        XCTAssertNil(identity.dynamicFrameSnapshot)
        XCTAssertNil(contentKey.reference.dynamicFrameSnapshot)
        XCTAssertEqual(contentKey.dynamicRevision, 0)

        let cache = MetalResourceCache(device: device)
        var stats = RendererStats()
        cache.prepareDynamicTextures(
            retaining: [pinned],
            commandBuffer: commandBuffer,
            scope: .liveFrameSlot(0),
            stats: &stats)
        XCTAssertNotNil(cache.resolveTexture(pinned, stats: &stats))
        cache.finishDynamicTexturePreparation()
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()

        XCTAssertEqual(cache.textureResourceCacheCount, 1)
        XCTAssertEqual(cache.dynamicTextureCacheKeySnapshotByteCount, 0)
    }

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

    func testRegionHistoryCompactsPaddedAndTrailingInput() throws {
        let asset = DynamicTextureAsset(
            width: 4,
            height: 2,
            mipmapped: false,
            initialBytes: [UInt8](repeating: 0, count: 4 * 2 * 4)
        )
        let firstRow = [UInt8](repeating: 11, count: 8)
        let secondRow = [UInt8](repeating: 22, count: 8)
        let padded = firstRow + [90, 91, 92, 93] + secondRow + [94, 95, 96, 97] + [255, 255]

        XCTAssertTrue(asset.replace(
            region: TextureAssetRegion(x: 1, y: 0, width: 2, height: 2),
            bytes: padded,
            bytesPerRow: 12
        ))

        XCTAssertEqual(asset.retainedChangeCount, 1)
        XCTAssertEqual(asset.retainedChangeByteCount, 16)
        let batch = asset.uploadBatch(after: 0)
        let upload = try XCTUnwrap(batch.updates.first)
        XCTAssertEqual(upload.bytesPerRow, 8)
        XCTAssertEqual(upload.bytes, firstRow + secondRow)
        XCTAssertEqual(upload.bytes.count, 16)
    }

    func testChangeHistoryPayloadNeverExceedsFullShadowByteCount() {
        let bytesPerSlice = 4 * 4 * 4
        let asset = DynamicTextureAsset(
            width: 4,
            height: 4,
            arrayLength: 4,
            mipmapped: false,
            initialBytes: [UInt8](repeating: 0, count: bytesPerSlice * 4)
        )

        for revision in 1...10 {
            XCTAssertTrue(asset.replaceSlice(
                [UInt8](repeating: UInt8(revision), count: bytesPerSlice),
                slice: revision % 4
            ))
            XCTAssertLessThanOrEqual(asset.retainedChangeByteCount, asset.byteCount)
        }

        XCTAssertEqual(asset.retainedChangeCount, 4)
        XCTAssertEqual(asset.retainedChangeByteCount, asset.byteCount)
        XCTAssertEqual(asset.uploadBatch(after: 6).updates.count, 4)

        let lagging = asset.uploadBatch(after: 0)
        XCTAssertEqual(lagging.fullBytes?.count, asset.byteCount)
        XCTAssertTrue(lagging.updates.isEmpty)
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

    func testFramePreflightUsesProvidedCommandBufferAndPinsPreparedRevision() throws {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue(),
              let firstCommandBuffer = queue.makeCommandBuffer() else {
            throw XCTSkip("Metal unavailable")
        }
        let bytesPerSlice = 4 * 4 * 4
        let firstSlice = [UInt8](repeating: 9, count: bytesPerSlice)
        let initialSecondSlice = [UInt8](repeating: 17, count: bytesPerSlice)
        let asset = DynamicTextureAsset(
            width: 4,
            height: 4,
            arrayLength: 2,
            mipmapped: true,
            initialBytes: firstSlice + initialSecondSlice
        )
        let reference = TextureReference.dynamic(asset, colorEncoding: .linear)
        let cache = MetalResourceCache(device: device)
        var stats = RendererStats()

        XCTAssertEqual(firstCommandBuffer.status, .notEnqueued)
        cache.prepareDynamicTextures(
            retaining: [reference],
            commandBuffer: firstCommandBuffer,
            stats: &stats
        )
        XCTAssertEqual(
            firstCommandBuffer.status,
            .notEnqueued,
            "preflight must encode on, but never commit or wait for, the caller's frame command buffer"
        )
        let texture = try XCTUnwrap(cache.resolveTexture(reference, stats: &stats))
        XCTAssertEqual(stats.textureUploadCount, 1)

        // A producer may publish the next revision while this frame is still binding materials. The
        // current encode must remain on its prepared snapshot and defer that revision to next frame.
        let nextSecondSlice = [UInt8](repeating: 201, count: bytesPerSlice)
        XCTAssertTrue(asset.replaceSlice(nextSecondSlice, slice: 1))
        XCTAssertTrue(texture === cache.resolveTexture(reference, stats: &stats))
        XCTAssertEqual(stats.textureUploadCount, 1, "material binding must not perform a second frame update")
        cache.finishDynamicTexturePreparation()

        firstCommandBuffer.commit()
        firstCommandBuffer.waitUntilCompleted()
        XCTAssertEqual(firstCommandBuffer.status, .completed)
        XCTAssertEqual(readRGBA8Pixel(texture, mipmapLevel: 2, slice: 1), [17, 17, 17, 17])

        let secondCommandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
        cache.prepareDynamicTextures(
            retaining: [reference],
            commandBuffer: secondCommandBuffer,
            stats: &stats
        )
        XCTAssertEqual(secondCommandBuffer.status, .notEnqueued)
        XCTAssertTrue(texture === cache.resolveTexture(reference, stats: &stats))
        XCTAssertEqual(stats.textureUploadCount, 2)
        cache.finishDynamicTexturePreparation()

        secondCommandBuffer.commit()
        secondCommandBuffer.waitUntilCompleted()
        XCTAssertEqual(readRGBA8Pixel(texture, mipmapLevel: 2, slice: 1), [201, 201, 201, 201])
    }

    @MainActor
    func testRenderFramePreflightKeepsFourDynamicTexturesWithCapturedShaderParameters() throws {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue() else {
            throw XCTSkip("Metal unavailable")
        }
        let generation1: [UInt8] = [11, 1, 1, 255]
        let generation2: [UInt8] = [22, 2, 2, 255]
        let assets = (0..<ShaderMaterial.maximumTextureCount).map { _ in
            DynamicTextureAsset(
                width: 1,
                height: 1,
                mipmapped: false,
                initialBytes: generation1)
        }
        var parameters = ShaderMaterialParameters()
        parameters.vector0.x = 1
        let material = ShaderMaterial(
            shaderID: "dynamic-generation-test",
            parameters: parameters,
            textures: assets.map { .dynamic($0, colorEncoding: .linear) })

        let scene = Scene()
        let cameraNode = scene.addCamera(
            position: Vector3(0, 0, 5),
            lookAt: Vector3.zero,
            fov: 60,
            far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addMesh(name: "Dynamic generation", mesh: Primitives.cube(), material: material)

        let firstFrame = RenderFrameSnapshot.make(scene: scene, camera: camera)
        let firstMaterial = try XCTUnwrap(shaderMaterial(in: firstFrame))
        XCTAssertEqual(firstMaterial.parameters.vector0.x, 1)
        XCTAssertEqual(firstMaterial.textures.count, ShaderMaterial.maximumTextureCount)
        XCTAssertEqual(firstFrame.activeTextureReferences.count, ShaderMaterial.maximumTextureCount)
        XCTAssertEqual(
            Set(firstMaterial.textures.compactMap { $0.dynamicFrameSnapshot?.revision }),
            Set<UInt64>([0]))

        // Publish the next logical generation after frame capture but before worker preflight. The first
        // frame must retain both its old parameters and all four old pixel sources.
        material.parameters.vector0.x = 2
        for asset in assets {
            XCTAssertTrue(asset.replaceSlice(generation2))
        }

        let cache = MetalResourceCache(device: device)
        var stats = RendererStats()
        let firstCommandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
        cache.prepareDynamicTextures(
            retaining: firstFrame.activeTextureReferences,
            commandBuffer: firstCommandBuffer,
            stats: &stats)
        let firstTextures = try firstMaterial.textures.map {
            try XCTUnwrap(cache.resolveTexture($0, stats: &stats))
        }
        cache.finishDynamicTexturePreparation()
        firstCommandBuffer.commit()
        firstCommandBuffer.waitUntilCompleted()
        XCTAssertEqual(firstCommandBuffer.status, .completed)
        for texture in firstTextures {
            XCTAssertEqual(readRGBA8Pixel(texture, mipmapLevel: 0, slice: 0), generation1)
        }

        let secondFrame = RenderFrameSnapshot.make(scene: scene, camera: camera)
        let secondMaterial = try XCTUnwrap(shaderMaterial(in: secondFrame))
        XCTAssertEqual(secondMaterial.parameters.vector0.x, 2)
        XCTAssertEqual(
            Set(secondMaterial.textures.compactMap { $0.dynamicFrameSnapshot?.revision }),
            Set<UInt64>([1]))

        let secondCommandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
        cache.prepareDynamicTextures(
            retaining: secondFrame.activeTextureReferences,
            commandBuffer: secondCommandBuffer,
            stats: &stats)
        let secondTextures = try secondMaterial.textures.map {
            try XCTUnwrap(cache.resolveTexture($0, stats: &stats))
        }
        cache.finishDynamicTexturePreparation()
        secondCommandBuffer.commit()
        secondCommandBuffer.waitUntilCompleted()
        XCTAssertEqual(secondCommandBuffer.status, .completed)

        for (first, second) in zip(firstTextures, secondTextures) {
            XCTAssertTrue(first === second, "each logical texture must keep one stable GPU allocation")
            XCTAssertEqual(readRGBA8Pixel(second, mipmapLevel: 0, slice: 0), generation2)
        }
        XCTAssertEqual(cache.textureResourceCacheCount, ShaderMaterial.maximumTextureCount)
    }

    @MainActor
    func testRenderFrameRegistryKeepsMaterialParticleAndPreflightOnOneRevision() throws {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue() else {
            throw XCTSkip("Metal unavailable")
        }
        let generation0: [UInt8] = [12, 34, 56, 255]
        let generation1: [UInt8] = [98, 76, 54, 255]
        let asset = DynamicTextureAsset(
            width: 1,
            height: 1,
            mipmapped: false,
            initialBytes: generation0)
        let liveReference = TextureReference.dynamic(asset, colorEncoding: .linear)

        // Deterministically model a concurrent producer advancing after the material reference was
        // observed but before the collector's residency/particle references were consumed.
        let materialRevision = liveReference.pinDynamicTextureForRenderFrame()
        let material = ShaderMaterial(
            shaderID: "dynamic-frame-registry-test",
            textures: [materialRevision])
        let scene = Scene()
        let cameraNode = scene.addCamera(
            position: Vector3(0, 0, 5),
            lookAt: .zero,
            fov: 60,
            far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addMesh(name: "Frame registry", mesh: Primitives.cube(), material: material)

        var submission = SceneRenderCollector().collect(scene: scene, camera: camera)
        XCTAssertTrue(asset.replaceSlice(generation1))
        let producerRevision = liveReference.pinDynamicTextureForRenderFrame()
        submission.activeTextureReferences = [producerRevision]
        submission.particleBatches = [ParticleBatchSnapshot(
            instances: [ParticleInstance(worldPosition: .zero, size: 1)],
            texture: producerRevision)]

        let frame = RenderFrameSnapshot(submission: submission, camera: camera)
        let shader = try XCTUnwrap(shaderMaterial(in: frame))
        let materialTexture = try XCTUnwrap(shader.textures.first)
        let particleTexture = try XCTUnwrap(frame.particleBatches.first?.texture)
        let activeTexture = try XCTUnwrap(frame.activeTextureReferences.first)

        XCTAssertEqual(materialTexture.dynamicFrameSnapshot?.revision, 0)
        XCTAssertEqual(particleTexture.dynamicFrameSnapshot?.revision, 0)
        XCTAssertEqual(activeTexture.dynamicFrameSnapshot?.revision, 0)
        XCTAssertEqual(frame.activeTextureReferences.count, 1)

        let cache = MetalResourceCache(device: device)
        var stats = RendererStats()
        let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
        cache.prepareDynamicTextures(
            retaining: frame.activeTextureReferences,
            commandBuffer: commandBuffer,
            scope: .isolated,
            stats: &stats)
        let materialAllocation = try XCTUnwrap(cache.resolveTexture(materialTexture, stats: &stats))
        let particleAllocation = try XCTUnwrap(cache.resolveTexture(particleTexture, stats: &stats))
        cache.finishDynamicTexturePreparation()
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()

        XCTAssertTrue(materialAllocation === particleAllocation)
        XCTAssertEqual(readRGBA8Pixel(materialAllocation, mipmapLevel: 0, slice: 0), generation0)
    }

    func testPinnedRevisionFallsBackToItsOwnBytesAfterChangeLogEviction() throws {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue() else {
            throw XCTSkip("Metal unavailable")
        }
        func pixel(_ value: UInt8) -> [UInt8] { [value, 0, 0, 255] }

        let asset = DynamicTextureAsset(
            width: 1,
            height: 1,
            mipmapped: false,
            initialBytes: pixel(0))
        let reference = TextureReference.dynamic(asset, colorEncoding: .linear)
        let cache = MetalResourceCache(device: device)
        var stats = RendererStats()
        let initialCommandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
        cache.prepareDynamicTextures(
            retaining: [reference],
            commandBuffer: initialCommandBuffer,
            scope: .liveFrameSlot(0),
            stats: &stats)
        let allocation = try XCTUnwrap(cache.resolveTexture(reference, stats: &stats))
        cache.finishDynamicTexturePreparation()
        initialCommandBuffer.commit()
        initialCommandBuffer.waitUntilCompleted()

        XCTAssertTrue(asset.replaceSlice(pixel(1)))
        let pinned = reference.pinDynamicTextureForRenderFrame()
        let pinnedSnapshot = try XCTUnwrap(pinned.dynamicFrameSnapshot)
        XCTAssertEqual(pinnedSnapshot.revision, 1)
        for revision in 2...71 {
            XCTAssertTrue(asset.replaceSlice(pixel(UInt8(revision))))
        }

        let fallback = asset.uploadBatch(after: 0, through: pinnedSnapshot)
        XCTAssertEqual(fallback.revision, 1)
        XCTAssertEqual(fallback.fullBytes, pixel(1))
        XCTAssertTrue(fallback.updates.isEmpty)

        let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
        cache.prepareDynamicTextures(
            retaining: [pinned],
            commandBuffer: commandBuffer,
            scope: .liveFrameSlot(0),
            stats: &stats)
        let updated = try XCTUnwrap(cache.resolveTexture(pinned, stats: &stats))
        cache.finishDynamicTexturePreparation()
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()

        XCTAssertTrue(allocation === updated)
        XCTAssertEqual(readRGBA8Pixel(updated, mipmapLevel: 0, slice: 0), pixel(1))
        XCTAssertEqual(cache.textureResourceCacheCount, 1)
    }

    func testLiveFrameSlotsOwnDistinctStableDynamicAllocations() throws {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue() else {
            throw XCTSkip("Metal unavailable")
        }
        let bytes: [UInt8] = [7, 8, 9, 255]
        let asset = DynamicTextureAsset(
            width: 1,
            height: 1,
            mipmapped: false,
            initialBytes: bytes)
        let reference = TextureReference.dynamic(asset, colorEncoding: .linear)
        let cache = MetalResourceCache(device: device)
        var stats = RendererStats()

        func prepare(slot: Int) throws -> (MTLCommandBuffer, MTLTexture) {
            let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
            cache.prepareDynamicTextures(
                retaining: [reference.pinDynamicTextureForRenderFrame()],
                commandBuffer: commandBuffer,
                scope: .liveFrameSlot(slot),
                stats: &stats)
            let texture = try XCTUnwrap(cache.resolveTexture(reference, stats: &stats))
            cache.finishDynamicTexturePreparation()
            return (commandBuffer, texture)
        }

        let (command0, texture0) = try prepare(slot: 0)
        command0.commit()
        command0.waitUntilCompleted()
        let (command1, texture1) = try prepare(slot: 1)
        command1.commit()
        command1.waitUntilCompleted()

        XCTAssertFalse(texture0 === texture1)
        XCTAssertEqual(readRGBA8Pixel(texture0, mipmapLevel: 0, slice: 0), bytes)
        XCTAssertEqual(readRGBA8Pixel(texture1, mipmapLevel: 0, slice: 0), bytes)
        XCTAssertEqual(cache.textureResourceCacheCount, 2)

        let (command0Again, texture0Again) = try prepare(slot: 0)
        command0Again.commit()
        command0Again.waitUntilCompleted()
        XCTAssertTrue(texture0 === texture0Again)
        XCTAssertEqual(cache.textureResourceCacheCount, 2)
    }

    func testConcurrentFirstPreparationsCannotReturnAnotherSlotsTarget() throws {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue() else {
            throw XCTSkip("Metal unavailable")
        }
        let firstPixels: [UInt8] = [13, 0, 0, 255]
        let secondPixels: [UInt8] = [29, 0, 0, 255]
        let asset = DynamicTextureAsset(
            width: 1,
            height: 1,
            mipmapped: false,
            initialBytes: firstPixels)
        let liveReference = TextureReference.dynamic(asset, colorEncoding: .linear)
        let firstReference = liveReference.pinDynamicTextureForRenderFrame()
        XCTAssertTrue(asset.replaceSlice(secondPixels))
        let references = [firstReference, liveReference.pinDynamicTextureForRenderFrame()]
        let cache = MetalResourceCache(device: device)
        let results = ConcurrentDynamicTextureResults(count: references.count)
        let start = DispatchSemaphore(value: 0)
        let group = DispatchGroup()

        for index in references.indices {
            group.enter()
            DispatchQueue.global(qos: .userInitiated).async {
                defer { group.leave() }
                start.wait()
                guard let commandBuffer = queue.makeCommandBuffer() else { return }
                var stats = RendererStats()
                let reference = references[index]
                cache.prepareDynamicTextures(
                    retaining: [reference],
                    commandBuffer: commandBuffer,
                    scope: .liveFrameSlot(index),
                    stats: &stats)
                let texture = cache.resolveTexture(reference, stats: &stats)
                cache.finishDynamicTexturePreparation()
                commandBuffer.commit()
                commandBuffer.waitUntilCompleted()
                results.store(texture, at: index)
            }
        }
        for _ in references.indices { start.signal() }
        XCTAssertEqual(group.wait(timeout: .now() + 5), .success)

        let textures = results.values()
        let first = try XCTUnwrap(textures[0])
        let second = try XCTUnwrap(textures[1])
        XCTAssertFalse(first === second)
        XCTAssertEqual(readRGBA8Pixel(first, mipmapLevel: 0, slice: 0), firstPixels)
        XCTAssertEqual(readRGBA8Pixel(second, mipmapLevel: 0, slice: 0), secondPixels)
        XCTAssertEqual(cache.textureResourceCacheCount, 2)
    }

    func testIsolatedReverseCommitAndAbandonCannotPolluteLiveSlot() throws {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue() else {
            throw XCTSkip("Metal unavailable")
        }
        func pixel(_ value: UInt8) -> [UInt8] { [value, 0, 0, 255] }
        let asset = DynamicTextureAsset(
            width: 1,
            height: 1,
            mipmapped: false,
            initialBytes: pixel(0))
        let reference = TextureReference.dynamic(asset, colorEncoding: .linear)
        let cache = MetalResourceCache(device: device)
        var stats = RendererStats()

        func prepare(
            _ pinned: TextureReference,
            scope: DynamicTexturePreparationScope
        ) throws -> (MTLCommandBuffer, MTLTexture) {
            let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
            cache.prepareDynamicTextures(
                retaining: [pinned],
                commandBuffer: commandBuffer,
                scope: scope,
                stats: &stats)
            let texture = try XCTUnwrap(cache.resolveTexture(pinned, stats: &stats))
            cache.finishDynamicTexturePreparation()
            return (commandBuffer, texture)
        }

        let (warmCommand, liveTexture) = try prepare(
            reference.pinDynamicTextureForRenderFrame(),
            scope: .liveFrameSlot(0))
        warmCommand.commit()
        warmCommand.waitUntilCompleted()

        XCTAssertTrue(asset.replaceSlice(pixel(1)))
        let generation1 = reference.pinDynamicTextureForRenderFrame()
        let (liveCommand, sameLiveTexture) = try prepare(generation1, scope: .liveFrameSlot(0))
        XCTAssertTrue(liveTexture === sameLiveTexture)

        XCTAssertTrue(asset.replaceSlice(pixel(2)))
        let generation2 = reference.pinDynamicTextureForRenderFrame()
        let cachedCountBeforeIsolated = cache.textureResourceCacheCount
        let (isolatedCommand, isolatedTexture) = try prepare(generation2, scope: .isolated)
        XCTAssertFalse(isolatedTexture === liveTexture)
        XCTAssertEqual(cache.textureResourceCacheCount, cachedCountBeforeIsolated)

        // Reverse the encode order at submission: the isolated/offscreen generation commits first.
        isolatedCommand.commit()
        isolatedCommand.waitUntilCompleted()
        XCTAssertEqual(readRGBA8Pixel(isolatedTexture, mipmapLevel: 0, slice: 0), pixel(2))
        liveCommand.commit()
        liveCommand.waitUntilCompleted()
        XCTAssertEqual(readRGBA8Pixel(liveTexture, mipmapLevel: 0, slice: 0), pixel(1))

        let (restoreCommand, restoredLiveTexture) = try prepare(generation2, scope: .liveFrameSlot(0))
        restoreCommand.commit()
        restoreCommand.waitUntilCompleted()
        XCTAssertTrue(restoredLiveTexture === liveTexture)
        XCTAssertEqual(readRGBA8Pixel(liveTexture, mipmapLevel: 0, slice: 0), pixel(2))

        // An offscreen encoder may return false and drop this buffer without ever committing it. Its
        // disposable allocation must not publish speculative state into the live slot.
        XCTAssertTrue(asset.replaceSlice(pixel(3)))
        let generation3 = reference.pinDynamicTextureForRenderFrame()
        let (abandonedCommand, abandonedTexture) = try prepare(generation3, scope: .isolated)
        XCTAssertEqual(abandonedCommand.status, .notEnqueued)
        XCTAssertFalse(abandonedTexture === liveTexture)
        XCTAssertEqual(cache.textureResourceCacheCount, cachedCountBeforeIsolated)

        let (finalCommand, finalLiveTexture) = try prepare(generation3, scope: .liveFrameSlot(0))
        finalCommand.commit()
        finalCommand.waitUntilCompleted()
        XCTAssertTrue(finalLiveTexture === liveTexture)
        XCTAssertEqual(readRGBA8Pixel(finalLiveTexture, mipmapLevel: 0, slice: 0), pixel(3))
    }

    func testSerialSurfaceAllocationIsReleasedWithItsLifetimeToken() throws {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue(),
              let commandBuffer = queue.makeCommandBuffer() else {
            throw XCTSkip("Metal unavailable")
        }
        let asset = DynamicTextureAsset(
            width: 1,
            height: 1,
            mipmapped: false,
            initialBytes: [5, 6, 7, 255])
        let reference = TextureReference.dynamic(asset, colorEncoding: .linear)
            .pinDynamicTextureForRenderFrame()
        let cache = MetalResourceCache(device: device)
        let surfaceID = UUID()
        var stats = RendererStats()

        cache.prepareDynamicTextures(
            retaining: [reference],
            commandBuffer: commandBuffer,
            scope: .serialSurface(surfaceID),
            stats: &stats)
        XCTAssertNotNil(cache.resolveTexture(reference, stats: &stats))
        cache.finishDynamicTexturePreparation()
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        XCTAssertEqual(cache.textureResourceCacheCount, 1)

        cache.releaseSerialSurface(surfaceID)
        XCTAssertEqual(cache.textureResourceCacheCount, 0)
    }

    @MainActor
    func testPathTracerContentIdentityAdvancesWithoutChangingAllocationIdentity() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal unavailable")
        }
        let asset = DynamicTextureAsset(
            width: 1,
            height: 1,
            mipmapped: false,
            initialBytes: [255, 0, 0, 255])
        let liveReference = TextureReference.dynamic(asset, colorEncoding: .linear)
        let material = TextureMaterial(diffuse: liveReference, lightingEnabled: false)
        let scene = Scene()
        let cameraNode = scene.addCamera(
            position: Vector3(0, 0, 5),
            lookAt: .zero,
            fov: 60,
            far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addMesh(name: "Dynamic PT", mesh: Primitives.cube(), material: material)

        let firstSnapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let firstReference = try XCTUnwrap(dynamicDiffuseReference(in: firstSnapshot))
        let firstAccelerationKey = PathTracerAccelerationKey(snapshot: firstSnapshot)
        guard case .texture(let firstKeyMaterial) = firstAccelerationKey.items.first?.material else {
            return XCTFail("expected normalized texture material in path-tracer key")
        }
        XCTAssertNil(firstKeyMaterial.diffuseTexture?.dynamicFrameSnapshot)
        XCTAssertNil(
            firstAccelerationKey.items.first?.materialTextureContentKeys.first?
                .reference.dynamicFrameSnapshot)
        let atlas = MetalPathTracerTextureAtlas(device: device)
        let firstAtlasFrame = try XCTUnwrap(atlas.frame(
            for: [firstReference],
            allowsSynchronousBuild: true))
        XCTAssertEqual(atlas.rebuildCount, 1)

        XCTAssertTrue(asset.replaceSlice([0, 255, 0, 255]))
        let secondSnapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let secondReference = try XCTUnwrap(dynamicDiffuseReference(in: secondSnapshot))
        let secondAccelerationKey = PathTracerAccelerationKey(snapshot: secondSnapshot)

        XCTAssertEqual(firstReference, secondReference, "realtime allocation identity stays stable")
        XCTAssertNotEqual(firstReference.contentKey, secondReference.contentKey)
        XCTAssertNotEqual(firstAccelerationKey, secondAccelerationKey)
        let secondAtlasFrame = try XCTUnwrap(atlas.frame(
            for: [secondReference],
            allowsSynchronousBuild: true))
        XCTAssertEqual(atlas.rebuildCount, 2)
        XCTAssertGreaterThan(secondAtlasFrame.contentRevision, firstAtlasFrame.contentRevision)
        XCTAssertTrue(atlas.isReady(for: [secondReference]))
        XCTAssertFalse(atlas.isReady(for: [firstReference]))
    }

    @MainActor
    func testSceneSnapshotRegistryCanonicalizesSharedDynamicReferenceAcrossGeometry() throws {
        let asset = DynamicTextureAsset(
            width: 1,
            height: 1,
            mipmapped: false,
            initialBytes: [1, 2, 3, 255])
        let liveReference = TextureReference.dynamic(asset, colorEncoding: .linear)
        let revision0 = liveReference.pinDynamicTextureForRenderFrame()
        XCTAssertTrue(asset.replaceSlice([4, 5, 6, 255]))
        let revision1 = liveReference.pinDynamicTextureForRenderFrame()

        // Model two geometry captures straddling a concurrent publication. Path-tracer atlas slot
        // dedup uses stable texture identity, so every geometry snapshot must be remapped to the same
        // first-observed revision before that deduplication happens.
        let scene = Scene()
        let cameraNode = scene.addCamera(
            position: Vector3(0, 0, 5),
            lookAt: .zero,
            fov: 60,
            far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addMesh(
            name: "PT revision 0",
            mesh: Primitives.cube(),
            material: TextureMaterial(diffuse: revision0, lightingEnabled: false))
        scene.addMesh(
            name: "PT revision 1",
            mesh: Primitives.cube(),
            material: TextureMaterial(diffuse: revision1, lightingEnabled: false))

        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let references = snapshot.items.compactMap { item -> TextureReference? in
            guard case .texture(let material) = item.material else { return nil }
            return material.diffuseTexture
        }
        XCTAssertEqual(references.count, 2)
        XCTAssertEqual(
            Set(references.compactMap { $0.dynamicFrameSnapshot?.revision }).count,
            1,
            "one scene snapshot cannot assign two revisions to one path-tracer atlas identity")
        XCTAssertEqual(Set(references.map(\.contentKey)).count, 1)
    }

    @MainActor
    func testSceneRenderSnapshotPinsDynamicTextureForNonRasterConsumers() throws {
        let generation1: [UInt8] = [31, 32, 33, 255]
        let generation2: [UInt8] = [41, 42, 43, 255]
        let asset = DynamicTextureAsset(
            width: 1,
            height: 1,
            mipmapped: false,
            initialBytes: generation1)
        let material = TextureMaterial(
            diffuse: .dynamic(asset, colorEncoding: .linear),
            lightingEnabled: false)
        let scene = Scene()
        let cameraNode = scene.addCamera(
            position: Vector3(0, 0, 5),
            lookAt: Vector3.zero,
            fov: 60,
            far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addMesh(name: "Non-raster dynamic", mesh: Primitives.cube(), material: material)

        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        XCTAssertTrue(asset.replaceSlice(generation2))

        let item = try XCTUnwrap(snapshot.items.first)
        guard case .texture(let textureMaterial) = item.material else {
            return XCTFail("Expected texture material snapshot")
        }
        let retained = try XCTUnwrap(textureMaterial.diffuseTexture?.dynamicFrameSnapshot)
        XCTAssertEqual(retained.revision, 0)
        XCTAssertEqual(retained.bytes, generation1)
        XCTAssertEqual(asset.revision, 1)
    }

    private func shaderMaterial(in frame: RenderFrameSnapshot) -> RasterShaderMaterialSnapshot? {
        guard let item = frame.visibleItems.first,
              case .shader(let material) = item.material else { return nil }
        return material
    }

    private func dynamicDiffuseReference(in snapshot: SceneRenderSnapshot) -> TextureReference? {
        guard let item = snapshot.items.first,
              case .texture(let material) = item.material else { return nil }
        return material.diffuseTexture
    }

    private func readRGBA8Pixel(
        _ texture: MTLTexture,
        mipmapLevel: Int,
        slice: Int
    ) -> [UInt8] {
        var bytes = [UInt8](repeating: 0, count: 4)
        bytes.withUnsafeMutableBytes { raw in
            texture.getBytes(
                raw.baseAddress!,
                bytesPerRow: 4,
                bytesPerImage: 4,
                from: MTLRegionMake2D(0, 0, 1, 1),
                mipmapLevel: mipmapLevel,
                slice: slice
            )
        }
        return bytes
    }

    private func halfBytes(_ values: [Float16]) -> [UInt8] {
        values.withUnsafeBytes { Array($0) }
    }

    private func readRGBA16FloatPixel(_ texture: MTLTexture) -> SIMD4<Float> {
        var halves = [Float16](repeating: 0, count: 4)
        halves.withUnsafeMutableBytes { raw in
            texture.getBytes(
                raw.baseAddress!,
                bytesPerRow: 4 * MemoryLayout<Float16>.stride,
                from: MTLRegionMake2D(0, 0, 1, 1),
                mipmapLevel: 0)
        }
        return SIMD4<Float>(
            Float(halves[0]),
            Float(halves[1]),
            Float(halves[2]),
            Float(halves[3]))
    }
}
