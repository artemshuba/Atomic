import Metal
import XCTest
@testable import AtomicBase

/// What passes look up for each draw is kept between frames, and never past a change: mesh buffers by
/// the draw's mesh slot (`MetalResourceCache.cachedBuffers(for:slot:)`) and prepared material
/// bindings with their frame capture (`RasterMaterialBox.preparedBinding(for:at:)`).
final class MetalPerDrawLookupTests: XCTestCase {
    func testSlotLookupFollowsTheKeyAndForgetsPrunedBuffers() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice(), "no Metal device")
        let cache = MetalResourceCache(device: device)
        var stats = RendererStats()
        let cube = Primitives.cube(size: 1)
        let sphere = Primitives.sphere(radius: 1)
        let cubeBuffers = try XCTUnwrap(cache.buffers(for: cube, stats: &stats))
        let sphereBuffers = try XCTUnwrap(cache.buffers(for: sphere, stats: &stats))
        let cubeKey = RenderMeshResourceKey(meshID: cube.id, contentVersion: cube.contentVersion)
        let sphereKey = RenderMeshResourceKey(meshID: sphere.id, contentVersion: sphere.contentVersion)

        XCTAssertTrue(cache.cachedBuffers(for: cubeKey, slot: 3)?.vertexBuffer === cubeBuffers.vertexBuffer)
        XCTAssertTrue(cache.cachedBuffers(for: cubeKey, slot: 3)?.vertexBuffer === cubeBuffers.vertexBuffer)
        XCTAssertTrue(cache.cachedBuffers(for: sphereKey, slot: 3)?.vertexBuffer === sphereBuffers.vertexBuffer,
                      "a slot handed to another mesh looks the new key up")

        cache.pruneMeshBufferCache(retaining: [cube.id])
        XCTAssertNil(cache.cachedBuffers(for: sphereKey, slot: 3), "a pruned mesh is gone from its slot too")
        XCTAssertTrue(cache.cachedBuffers(for: cubeKey, slot: 0)?.vertexBuffer === cubeBuffers.vertexBuffer)
    }

    func testAPreparedBindingStaysWithItsCaptureWhileTheTexturesStay() {
        let material = RasterMaterialBox(.fallback(cullMode: .back))
        let binding = MetalPreparedMaterialBinding(
            MetalPreparedMaterial(kind: .basic, uniforms: MaterialUniforms.surface(), maps: []))

        let owner = MaterialBindingOwner.make()

        XCTAssertNil(material.preparedBinding(for: owner, at: 4))
        material.storePreparedBinding(binding, for: owner, generation: 4)
        XCTAssertTrue(material.preparedBinding(for: owner, at: 4) === binding)
        XCTAssertNil(material.preparedBinding(for: owner, at: 5), "the textures changed")
        XCTAssertNil(material.preparedBinding(for: MaterialBindingOwner.make(), at: 4), "another owner")
        XCTAssertNil(RasterMaterialBox(.fallback(cullMode: .back)).preparedBinding(for: owner, at: 4),
                     "another capture")
    }

    func testAMaterialIsPreparedOnceAcrossEncodersAndFrames() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice(), "no Metal device")
        let cache = MetalResourceCache(device: device)
        let binder = MetalMaterialBinder(resourceCache: cache)
        let state = MetalEncoderStateCache()
        let asset = TextureAsset(width: 2, height: 2, bytes: [UInt8](repeating: 128, count: 16))
        let textured = TextureMaterial(diffuse: .generated(asset, colorEncoding: .sRGB))
        let material = RasterMaterialBox(RasterMaterialSnapshot(material: textured))
        let target = try XCTUnwrap(device.makeTexture(descriptor: {
            let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm, width: 4, height: 4,
                                                                      mipmapped: false)
            descriptor.usage = .renderTarget
            descriptor.storageMode = .private
            return descriptor
        }()))
        let queue = try XCTUnwrap(device.makeCommandQueue())
        var stats = RendererStats()
        for _ in 0..<3 {
            let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
            let pass = MTLRenderPassDescriptor()
            pass.colorAttachments[0].texture = target
            let encoder = try XCTUnwrap(commandBuffer.makeRenderCommandEncoder(descriptor: pass))
            binder.bind(material, state: state, encoder: encoder, stats: &stats)
            binder.bind(material, state: state, encoder: encoder, stats: &stats)
            encoder.endEncoding()
            commandBuffer.commit()
        }

        XCTAssertEqual(stats.textureUploadCount, 1)
        XCTAssertEqual(stats.textureCacheHitCount, 1, "the second frame's preparation reads the loaded texture; later ones keep it")
        XCTAssertNotNil(material.preparedBinding(for: cache.bindingOwner, at: cache.textureContentGeneration))
    }
}
