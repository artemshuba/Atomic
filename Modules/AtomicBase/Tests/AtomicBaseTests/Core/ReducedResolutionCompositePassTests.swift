import Metal
import XCTest
@testable import AtomicBase

/// The reusable reduced-resolution upsample-composite pass.
/// A 2×2 premultiplied-green (α=0.5) reduced source composited over an 8×8 red target must source-over to
/// `(0.5, 0.5, 0)` at full resolution: `dst = src + dst·(1 − src.a) = (0,0.5,0) + (1,0,0)·0.5`.
final class ReducedResolutionCompositePassTests: XCTestCase {
    func testBilinearSourceOverCompositeUpsamples() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let library = try makeAtomicBaseLibrary(device: device)
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let pass = try MetalReducedResolutionCompositePass(device: device, library: library, colorPixelFormat: .rgba16Float)

        let source = makeFilled(device, 2, 2, (0, 0.5, 0, 0.5), usage: [.shaderRead])
        let target = makeFilled(device, 8, 8, (0, 0, 0, 0), usage: [.renderTarget, .shaderRead])

        let cmd = try XCTUnwrap(queue.makeCommandBuffer())
        // Pre-fill the target red (the composite loads + blends over it).
        let clear = MTLRenderPassDescriptor()
        clear.colorAttachments[0].texture = target
        clear.colorAttachments[0].loadAction = .clear
        clear.colorAttachments[0].storeAction = .store
        clear.colorAttachments[0].clearColor = MTLClearColor(red: 1, green: 0, blue: 0, alpha: 1)
        try XCTUnwrap(cmd.makeRenderCommandEncoder(descriptor: clear)).endEncoding()

        pass.encode(source: source, sourceDepth: source, fullDepth: source, target: target,
                    filter: .bilinear, depthSigma: 0.1, commandBuffer: cmd)
        cmd.commit()
        cmd.waitUntilCompleted()

        let (r, g, b, a) = readPixel(target, 4, 4, device: device, queue: queue)
        XCTAssertEqual(r, 0.5, accuracy: 0.05, "red background shows through at 1 - srcAlpha")
        XCTAssertEqual(g, 0.5, accuracy: 0.05, "premultiplied green source adds on top")
        XCTAssertLessThan(b, 0.05)
        XCTAssertEqual(a, 1.0, accuracy: 0.05)
    }

    /// follow-up: in the live viewport the composite's target (scene color) has the *configured*
    /// color format (`BGRA8Unorm_sRGB`), not the reduced source's `RGBA16Float` the pass was
    /// constructed for. The pass must rebuild a format-matching pipeline from the actual target format
    /// (binding the RGBA16Float pipeline there trips Metal's pipeline/framebuffer format validation)
    /// and still composite source-over correctly.
    func testCompositeIntoDrawableFormatTargetRebuildsFormatMatchingPipeline() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let library = try makeAtomicBaseLibrary(device: device)
        let queue = try XCTUnwrap(device.makeCommandQueue())
        // Constructed for the HDR reduced format, exactly like `MetalRenderer.loadCoreResourcesIfNeeded`.
        let pass = try MetalReducedResolutionCompositePass(device: device, library: library, colorPixelFormat: .rgba16Float)

        let source = makeFilled(device, 2, 2, (0, 0.5, 0, 0.5), usage: [.shaderRead])
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: 8, height: 8, mipmapped: false)
        d.usage = [.renderTarget, .shaderRead]
        let target = try XCTUnwrap(device.makeTexture(descriptor: d))

        let cmd = try XCTUnwrap(queue.makeCommandBuffer())
        let clear = MTLRenderPassDescriptor()
        clear.colorAttachments[0].texture = target
        clear.colorAttachments[0].loadAction = .clear
        clear.colorAttachments[0].storeAction = .store
        clear.colorAttachments[0].clearColor = MTLClearColor(red: 1, green: 0, blue: 0, alpha: 1)
        try XCTUnwrap(cmd.makeRenderCommandEncoder(descriptor: clear)).endEncoding()

        pass.encode(source: source, sourceDepth: source, fullDepth: source, target: target,
                    filter: .bilinear, depthSigma: 0.1, commandBuffer: cmd)
        cmd.commit()
        cmd.waitUntilCompleted()

        XCTAssertEqual(pass.pipelineColorFormatForTesting, .bgra8Unorm,
                       "encode must bind a pipeline matching the target's format, not the constructed one")
        let (r, g, b, a) = readPixelBGRA8(target, 4, 4, device: device, queue: queue)
        XCTAssertEqual(r, 0.5, accuracy: 0.05, "red background shows through at 1 - srcAlpha")
        XCTAssertEqual(g, 0.5, accuracy: 0.05, "premultiplied green source adds on top")
        XCTAssertLessThan(b, 0.05)
        XCTAssertEqual(a, 1.0, accuracy: 0.05)
    }

    // MARK: - helpers

    private func makeFilled(_ device: MTLDevice, _ w: Int, _ h: Int,
                            _ rgba: (Float, Float, Float, Float), usage: MTLTextureUsage) -> MTLTexture {
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: w, height: h, mipmapped: false)
        d.usage = usage
        let tex = device.makeTexture(descriptor: d)!
        let px: [Float16] = [Float16(rgba.0), Float16(rgba.1), Float16(rgba.2), Float16(rgba.3)]
        var data: [Float16] = []
        data.reserveCapacity(w * h * 4)
        for _ in 0..<(w * h) { data.append(contentsOf: px) }
        data.withUnsafeBytes {
            tex.replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0,
                        withBytes: $0.baseAddress!, bytesPerRow: w * 4 * MemoryLayout<Float16>.stride)
        }
        return tex
    }

    private func readPixel(_ tex: MTLTexture, _ x: Int, _ y: Int,
                           device: MTLDevice, queue: MTLCommandQueue) -> (Float, Float, Float, Float) {
        let bytesPerRow = tex.width * 4 * MemoryLayout<Float16>.stride
        let buffer = device.makeBuffer(length: bytesPerRow * tex.height, options: .storageModeShared)!
        let cmd = queue.makeCommandBuffer()!
        let blit = cmd.makeBlitCommandEncoder()!
        blit.copy(from: tex, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                  sourceSize: MTLSize(width: tex.width, height: tex.height, depth: 1),
                  to: buffer, destinationOffset: 0, destinationBytesPerRow: bytesPerRow,
                  destinationBytesPerImage: bytesPerRow * tex.height)
        blit.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        let ptr = buffer.contents().bindMemory(to: Float16.self, capacity: tex.width * tex.height * 4)
        let i = (y * tex.width + x) * 4
        return (Float(ptr[i]), Float(ptr[i + 1]), Float(ptr[i + 2]), Float(ptr[i + 3]))
    }

    private func readPixelBGRA8(_ tex: MTLTexture, _ x: Int, _ y: Int,
                                device: MTLDevice, queue: MTLCommandQueue) -> (Float, Float, Float, Float) {
        let bytesPerRow = tex.width * 4
        let buffer = device.makeBuffer(length: bytesPerRow * tex.height, options: .storageModeShared)!
        let cmd = queue.makeCommandBuffer()!
        let blit = cmd.makeBlitCommandEncoder()!
        blit.copy(from: tex, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                  sourceSize: MTLSize(width: tex.width, height: tex.height, depth: 1),
                  to: buffer, destinationOffset: 0, destinationBytesPerRow: bytesPerRow,
                  destinationBytesPerImage: bytesPerRow * tex.height)
        blit.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        let ptr = buffer.contents().bindMemory(to: UInt8.self, capacity: tex.width * tex.height * 4)
        let i = (y * tex.width + x) * 4
        // BGRA byte order.
        return (Float(ptr[i + 2]) / 255, Float(ptr[i + 1]) / 255, Float(ptr[i]) / 255, Float(ptr[i + 3]) / 255)
    }

    private func makeAtomicBaseLibrary(device: MTLDevice) throws -> MTLLibrary {
        for bundle in [Bundle(for: ReducedResolutionCompositePassTests.self), Bundle.main] {
            if let url = bundle.url(forResource: "Atomic_AtomicBase", withExtension: "bundle"),
               let resourceBundle = Bundle(url: url),
               let library = try? device.makeDefaultLibrary(bundle: resourceBundle) {
                return library
            }
            if let library = try? device.makeDefaultLibrary(bundle: bundle) {
                return library
            }
        }
        throw XCTSkip("AtomicBase Metal library unavailable")
    }
}
