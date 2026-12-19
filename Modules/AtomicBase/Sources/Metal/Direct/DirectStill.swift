import Foundation
import Metal

/// Draws one direct frame with the passes of a direct view into a texture of its own and reads it back.
///
/// Nothing is shared with a view but the device and the resident meshes: the pipelines, the per-frame
/// buffers, the textures between passes and the command queue are the still's.
struct DirectStill: Sendable {
    let resources: DirectFrameDriver.Resources
    let look: DirectViewLook
    let passKey: DirectViewPassKey
    let completionPolicy: MetalCommandCompletionPolicy
    let width: Int
    let height: Int

    /// What failures of a still name as their stage, unless a frame or a pass is at fault.
    private static let stage = "direct still"

    /// Draws `frame` away from the calling thread, which waits for neither the pipelines nor the GPU.
    func render(_ frame: DirectRenderFrame) async throws -> RenderedImage {
        try await withCheckedThrowingContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                do {
                    try submit(frame) { continuation.resume(with: $0) }
                } catch {
                    continuation.resume(throwing: error)
                }
            }
        }
    }

    /// Encodes and commits `frame`. `completion` is called once when the GPU is done, and never when this throws.
    private func submit(_ frame: DirectRenderFrame,
                        completion: @escaping @Sendable (Result<RenderedImage, any Error>) -> Void) throws {
        if let failure = frame.directViewFailure(isResident: resources.cache.hasValidBuffers(for:)) { throw failure }

        let passes = try DirectViewPasses(
            generation: 1, key: passKey, device: resources.device, library: resources.library,
            resourceCache: resources.cache, colorPixelFormat: resources.colorPixelFormat, frameSlotCount: 1)
        guard let target = makeTarget(), let commandBuffer = resources.queue.makeCommandBuffer() else {
            throw unavailable
        }
        commandBuffer.label = "Atomic Direct Still"
        switch passes.encode(frame, look: look, into: target, frameSlot: 0, commandBuffer: commandBuffer) {
        case .encoded: break
        case .unavailable: throw unavailable
        case .failed(let failure): throw failure
        }
        // A mesh may have gone while the frame was encoded. Nothing is committed yet.
        if let failure = frame.directViewFailure(isResident: resources.cache.hasValidBuffers(for:)) { throw failure }

        let image = ReadbackTarget(texture: target)
        commandBuffer.addCompletedHandler { [completionPolicy] command in
            let failure = completionPolicy.failure(for: command, stage: Self.stage)
            withExtendedLifetime(passes) { completion(failure.map { .failure($0) } ?? .success(image.read())) }
        }
        commandBuffer.commit()
    }

    private var unavailable: RenderFailure {
        RenderFailure(stage: Self.stage, message: "Metal gave no command buffer, encoder or texture.")
    }

    private func makeTarget() -> MTLTexture? {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: resources.colorPixelFormat, width: width, height: height, mipmapped: false)
        descriptor.usage = .renderTarget
        descriptor.storageMode = .shared
        let texture = resources.device.makeTexture(descriptor: descriptor)
        texture?.label = "Atomic Direct Still"
        return texture
    }

    /// The finished target, read on the completion handler's thread alone.
    private struct ReadbackTarget: @unchecked Sendable {
        let texture: MTLTexture

        /// The pixels as tightly packed RGBA.
        func read() -> RenderedImage {
            let (width, height) = (texture.width, texture.height)
            var pixels = [UInt8](repeating: 0, count: width * height * 4)
            texture.getBytes(&pixels, bytesPerRow: width * 4, from: MTLRegionMake2D(0, 0, width, height),
                             mipmapLevel: 0)
            BGRAReadback.swapRedAndBlue(&pixels, width: width, height: height)
            return RenderedImage(width: width, height: height, rgba8Pixels: pixels)
        }
    }
}
