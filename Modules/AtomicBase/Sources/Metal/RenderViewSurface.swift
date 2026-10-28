import Foundation
import Metal

/// Persistent Metal target for an interactive secondary camera view.
///
/// The public surface is deliberately small: hosts can observe its dimensions, revision, and
/// in-flight state, and sample its colour output through ``colorTexture``; the depth target, queue
/// and presentation pipeline stay inside the Metal implementation.
@MainActor
public final class RenderViewSurface {
    /// Physical texture width in pixels.
    public let width: Int
    /// Physical texture height in pixels.
    public let height: Int
    /// Increments after each successfully submitted render.
    public private(set) var revision: UInt64 = 0

    let device: MTLDevice
    let commandQueue: MTLCommandQueue
    /// The surface's colour output, read-only for hosts.
    ///
    /// A private-storage, shader-readable 2D texture in the renderer's colour pixel format, allocated
    /// once for the surface's lifetime (the object never changes across renders). It holds the last
    /// completed `renderView` result: before the first submission its contents are undefined, and
    /// while ``isRenderInFlight`` is true the GPU may still be writing it.
    ///
    /// Owned by the surface — hosts must not release, resize or write it. It can be sampled by
    /// materials in the same renderer through ``TextureReference/external(_:colorEncoding:)`` with an
    /// `ExternalTextureHandle`, which needs no CPU readback: the renderer encodes every frame on the
    /// queue that wrote this texture, so a `renderView` submission is complete before the next frame
    /// that samples it. Reading it from another command queue needs host-side synchronization.
    public let colorTexture: MTLTexture
    let depthTexture: MTLTexture
    let presentationPipeline: MTLRenderPipelineState
    let dynamicTextureResourceScopeID = UUID()
    var releaseDynamicTextureResourceScope: (@Sendable (UUID) -> Void)?
    private var submittedCommandBuffer: MTLCommandBuffer?

    deinit {
        releaseDynamicTextureResourceScope?(dynamicTextureResourceScopeID)
    }

    /// Whether this surface has a pending render command. Each accepted command owns one of the
    /// renderer's bounded surface slots until GPU completion, independently of the surface's lifetime.
    public var isRenderInFlight: Bool {
        guard let submittedCommandBuffer else { return false }
        switch submittedCommandBuffer.status {
        case .completed, .error:
            return false
        default:
            return true
        }
    }

    init(
        width: Int,
        height: Int,
        device: MTLDevice,
        commandQueue: MTLCommandQueue,
        colorTexture: MTLTexture,
        depthTexture: MTLTexture,
        presentationPipeline: MTLRenderPipelineState
    ) {
        self.width = width
        self.height = height
        self.device = device
        self.commandQueue = commandQueue
        self.colorTexture = colorTexture
        self.depthTexture = depthTexture
        self.presentationPipeline = presentationPipeline
    }

    func canSubmitRender() -> Bool {
        guard !isRenderInFlight else { return false }
        submittedCommandBuffer = nil
        return true
    }

    func markRenderSubmitted(commandBuffer: MTLCommandBuffer) {
        submittedCommandBuffer = commandBuffer
        revision &+= 1
    }
}
