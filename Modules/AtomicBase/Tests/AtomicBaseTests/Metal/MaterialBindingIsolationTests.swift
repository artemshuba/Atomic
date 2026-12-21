import Metal
import XCTest
@testable import AtomicBase

/// A material capture shared by renderers that own different resource caches: what one cache
/// prepared from it must never be replayed by another, whatever their texture generations.
final class MaterialBindingIsolationTests: XCTestCase {
    /// A device, a queue and a render target to encode into.
    private struct Rig: @unchecked Sendable {
        let device: MTLDevice
        let queue: MTLCommandQueue
        let target: MTLTexture

        init() throws {
            device = try XCTUnwrap(MTLCreateSystemDefaultDevice(), "no Metal device")
            queue = try XCTUnwrap(device.makeCommandQueue())
            let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm, width: 4, height: 4,
                                                                      mipmapped: false)
            descriptor.usage = .renderTarget
            descriptor.storageMode = .private
            target = try XCTUnwrap(device.makeTexture(descriptor: descriptor))
        }

        /// Runs `body` with a render encoder of a new command buffer, then ends and commits it.
        func encode(_ body: (MTLRenderCommandEncoder) throws -> Void) throws {
            let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
            let pass = MTLRenderPassDescriptor()
            pass.colorAttachments[0].texture = target
            let encoder = try XCTUnwrap(commandBuffer.makeRenderCommandEncoder(descriptor: pass))
            try body(encoder)
            encoder.endEncoding()
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
        }
    }

    /// One renderer's side: its resource cache, binder and encoder state.
    private struct Owner: @unchecked Sendable {
        let cache: MetalResourceCache
        let binder: MetalMaterialBinder
        let state = MetalEncoderStateCache()

        init(device: MTLDevice) {
            cache = MetalResourceCache(device: device)
            binder = MetalMaterialBinder(resourceCache: cache)
        }

        /// Binds `material` and returns the textures the encoder holds afterwards, and how many textures
        /// the binding looked up: none when it replayed a preparation.
        @discardableResult
        func bind(_ material: RasterMaterialBox,
                  on encoder: MTLRenderCommandEncoder) -> (textures: [ObjectIdentifier], lookups: Int) {
            var stats = RendererStats()
            binder.bind(material, state: state, encoder: encoder, stats: &stats)
            return (state.boundFragmentTextures, stats.textureCacheHitCount + stats.textureCacheMissCount)
        }

        func texture(of reference: TextureReference) throws -> ObjectIdentifier {
            var stats = RendererStats()
            return ObjectIdentifier(try XCTUnwrap(cache.resolveTexture(reference, stats: &stats)))
        }
    }

    private static func texturedMaterial() -> (RasterMaterialBox, TextureReference) {
        let asset = TextureAsset(width: 2, height: 2, bytes: [UInt8](repeating: 128, count: 16))
        let reference = TextureReference.generated(asset, colorEncoding: .sRGB)
        return (RasterMaterialBox(RasterMaterialSnapshot(material: TextureMaterial(diffuse: reference))), reference)
    }

    func testCachesAtTheSameGenerationEachBindTheirOwnTextures() throws {
        let rig = try Rig()
        let (material, reference) = Self.texturedMaterial()
        let live = Owner(device: rig.device), output = Owner(device: rig.device)
        let liveTexture = try live.texture(of: reference), outputTexture = try output.texture(of: reference)
        XCTAssertNotEqual(liveTexture, outputTexture)
        XCTAssertEqual(live.cache.textureContentGeneration, output.cache.textureContentGeneration,
                       "the experiment needs equal numeric generations")

        for frame in 0..<2 {
            try rig.encode { encoder in
                let bound = live.bind(material, on: encoder)
                XCTAssertTrue(bound.textures.contains(liveTexture))
                XCTAssertFalse(bound.textures.contains(outputTexture))
                if frame > 0 { XCTAssertEqual(bound.lookups, 0, "the live binding stays with the capture") }
            }
            try rig.encode { encoder in
                let bound = output.bind(material, on: encoder)
                XCTAssertTrue(bound.textures.contains(outputTexture),
                              "the output cache replayed another cache's binding")
                XCTAssertFalse(bound.textures.contains(liveTexture))
                if frame > 0 { XCTAssertEqual(bound.lookups, 0, "the output binding stays beside the live one") }
            }
        }
    }

    func testAnOwnerThatIsGoneLeavesNothingToALaterOne() throws {
        let rig = try Rig()
        let (material, reference) = Self.texturedMaterial()
        var first: Owner? = Owner(device: rig.device)
        try rig.encode { encoder in _ = first?.bind(material, on: encoder) }
        first = nil

        let later = Owner(device: rig.device)
        let laterTexture = try later.texture(of: reference)
        try rig.encode { encoder in
            let bound = later.bind(material, on: encoder)
            XCTAssertTrue(bound.textures.contains(laterTexture))
            XCTAssertGreaterThan(bound.lookups, 0, "a new cache prepares its own binding")
        }
    }

    // MARK: - Dynamic textures

    /// A dynamic texture's frame: its revision is prepared on the frame's command buffer before the
    /// material bindings run, and ended however the encoding ends.
    private static func frame(
        _ rig: Rig,
        _ owner: Owner,
        references: Set<TextureReference>,
        scope: DynamicTexturePreparationScope,
        commit: Bool = true,
        _ body: (MTLRenderCommandEncoder) throws -> Void
    ) throws {
        let commandBuffer = try XCTUnwrap(rig.queue.makeCommandBuffer())
        var stats = RendererStats()
        owner.cache.prepareDynamicTextures(retaining: references, commandBuffer: commandBuffer, scope: scope,
                                           stats: &stats)
        defer { owner.cache.finishDynamicTexturePreparation() }
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = rig.target
        let encoder = try XCTUnwrap(commandBuffer.makeRenderCommandEncoder(descriptor: pass))
        do {
            try body(encoder)
        } catch {
            encoder.endEncoding()
            throw error
        }
        encoder.endEncoding()
        guard commit else { return }

        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
    }

    private static func pixel(_ value: UInt8) -> [UInt8] {
        [value, 0, 0, 255]
    }

    private static func dynamicMaterial() -> (DynamicTextureAsset, TextureReference, () -> RasterMaterialBox) {
        let asset = DynamicTextureAsset(width: 1, height: 1, mipmapped: false, initialBytes: pixel(1))
        let reference = TextureReference.dynamic(asset, colorEncoding: .linear)
        return (asset, reference, {
            RasterMaterialBox(RasterMaterialSnapshot(material: TextureMaterial(diffuse: reference)))
        })
    }

    private func texture(_ identity: ObjectIdentifier, in textures: [MTLTexture]) throws -> MTLTexture {
        try XCTUnwrap(textures.first { ObjectIdentifier($0) == identity })
    }

    private func firstPixel(of texture: MTLTexture) -> [UInt8] {
        var bytes = [UInt8](repeating: 0, count: 4)
        bytes.withUnsafeMutableBytes { raw in
            texture.getBytes(raw.baseAddress!, bytesPerRow: 4, from: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0)
        }
        return bytes
    }

    func testADynamicTextureChangedWhileAFrameEncodesWaitsForTheNextFrame() throws {
        let rig = try Rig()
        let (asset, reference, capture) = Self.dynamicMaterial()
        let live = Owner(device: rig.device)
        let first = capture(), second = capture()
        var frameTextures: [MTLTexture] = []

        for (index, next) in [UInt8(2), 3].enumerated() {
            var bound: ObjectIdentifier?
            try Self.frame(rig, live, references: [reference], scope: .liveFrameSlot(0)) { encoder in
                var stats = RendererStats()
                let prepared = try XCTUnwrap(live.cache.resolveTexture(reference, stats: &stats))
                if frameTextures.isEmpty { frameTextures.append(prepared) }
                let before = live.bind(first, on: encoder).textures
                XCTAssertTrue(asset.replaceSlice(Self.pixel(next)))
                let after = live.bind(second, on: encoder).textures
                XCTAssertEqual(before, after, "both draws of the frame bind its prepared revision")
                XCTAssertTrue(after.contains(ObjectIdentifier(prepared)))
                bound = ObjectIdentifier(prepared)
                XCTAssertNil(first.preparedBinding(for: live.cache.bindingOwner,
                                                   at: live.cache.textureContentGeneration),
                             "a binding of a dynamic map is not kept past its frame")
            }
            let shown = try texture(try XCTUnwrap(bound), in: frameTextures)
            XCTAssertEqual(firstPixel(of: shown), Self.pixel(index == 0 ? 1 : 2),
                           "the frame shows the revision it prepared, not the one published while it encoded")
        }
    }

    func testOverlappingLiveAndOutputFramesEachKeepTheirRevision() throws {
        let rig = try Rig()
        let (asset, reference, capture) = Self.dynamicMaterial()
        let material = capture()
        let live = Owner(device: rig.device)
        let output = Owner(device: rig.device)
        var stats = RendererStats()
        var liveShown: MTLTexture?

        try Self.frame(rig, live, references: [reference], scope: .liveFrameSlot(0)) { encoder in
            let liveTexture = try XCTUnwrap(live.cache.resolveTexture(reference, stats: &stats))
            XCTAssertTrue(asset.replaceSlice(Self.pixel(7)))

            // The output renders the newer revision on another thread while the live frame encodes.
            let outputDone = expectation(description: "output frame")
            nonisolated(unsafe) var outputResult: (bound: [ObjectIdentifier], texture: MTLTexture?)?
            DispatchQueue.global().async {
                defer { outputDone.fulfill() }
                try? Self.frame(rig, output, references: [reference], scope: .isolated) { encoder in
                    var outputStats = RendererStats()
                    let texture = output.cache.resolveTexture(reference, stats: &outputStats)
                    outputResult = (output.bind(material, on: encoder).textures, texture)
                }
            }
            wait(for: [outputDone], timeout: 10)

            let bound = live.bind(material, on: encoder).textures
            XCTAssertTrue(bound.contains(ObjectIdentifier(liveTexture)))
            let result = try XCTUnwrap(outputResult)
            let outputTexture = try XCTUnwrap(result.texture)
            XCTAssertTrue(result.bound.contains(ObjectIdentifier(outputTexture)))
            XCTAssertFalse(result.bound.contains(ObjectIdentifier(liveTexture)))
            XCTAssertEqual(firstPixel(of: outputTexture), Self.pixel(7))
            liveShown = liveTexture
        }
        XCTAssertEqual(firstPixel(of: try XCTUnwrap(liveShown)), Self.pixel(1))
        XCTAssertEqual(live.cache.preparedDynamicTextureScopeCount, 0)
        XCTAssertEqual(output.cache.preparedDynamicTextureScopeCount, 0)
    }

    // MARK: - Ending a frame

    private struct EncodingFailed: Error {}

    func testAFrameThatFailsOrIsAbandonedEndsItsPreparation() throws {
        let rig = try Rig()
        let (asset, reference, capture) = Self.dynamicMaterial()
        let material = capture()
        let live = Owner(device: rig.device)
        var stats = RendererStats()
        var preparedTexture: MTLTexture?

        XCTAssertThrowsError(try Self.frame(rig, live, references: [reference], scope: .liveFrameSlot(0)) { encoder in
            preparedTexture = live.cache.resolveTexture(reference, stats: &stats)
            live.bind(material, on: encoder)
            throw EncodingFailed()
        })
        XCTAssertEqual(live.cache.preparedDynamicTextureScopeCount, 0, "a failed frame ended its preparation")

        // A frame encoded and then dropped without a commit.
        XCTAssertTrue(asset.replaceSlice(Self.pixel(4)))
        try Self.frame(rig, live, references: [reference], scope: .isolated, commit: false) { encoder in
            live.bind(material, on: encoder)
        }
        XCTAssertEqual(live.cache.preparedDynamicTextureScopeCount, 0, "an abandoned frame ended its preparation")

        // Outside a frame nothing prepared is found: a lookup gets the latest revision, not a frame's.
        let outside = try XCTUnwrap(live.cache.resolveTexture(reference, stats: &stats))
        XCTAssertFalse(outside === preparedTexture)

        try Self.frame(rig, live, references: [reference], scope: .liveFrameSlot(0)) { encoder in
            let next = try XCTUnwrap(live.cache.resolveTexture(reference, stats: &stats))
            XCTAssertTrue(next === preparedTexture, "the live slot is the frame's again")
            live.bind(material, on: encoder)
        }
        XCTAssertEqual(firstPixel(of: try XCTUnwrap(preparedTexture)), Self.pixel(4))
    }

    @MainActor
    func testAStillThatFailsOnTheGPUEndsItsPreparation() async throws {
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        let asset = DynamicTextureAsset(width: 1, height: 1, mipmapped: false, initialBytes: Self.pixel(200))
        let scene = Scene()
        let camera = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero)
        scene.addMesh(name: "Screen", mesh: Primitives.cube(),
                      material: TextureMaterial(diffuse: .dynamic(asset, colorEncoding: .linear),
                                                lightingEnabled: false))
        renderer.commandCompletionPolicy.failureOverride = { _ in
            RenderFailure(stage: "raster still", message: "Injected GPU failure")
        }
        let failed = await renderer.renderImage(scene: scene, camera: camera, size: CGSize(width: 16, height: 16),
                                                supersampleFactor: 1)
        XCTAssertNil(failed)
        XCTAssertEqual(renderer.preparedDynamicTextureScopeCount, 0)

        renderer.commandCompletionPolicy = .init()
        let rendered = await renderer.renderImage(scene: scene, camera: camera, size: CGSize(width: 16, height: 16),
                                                  supersampleFactor: 1)
        let image = try XCTUnwrap(rendered)
        XCTAssertGreaterThan(image.rgba8Pixels[(8 * image.width + 8) * 4], 150)
        XCTAssertEqual(renderer.preparedDynamicTextureScopeCount, 0)
    }
}
