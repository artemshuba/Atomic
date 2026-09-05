import Foundation
import Metal

/// Persistent Metal target for an interactive secondary camera view.
///
/// The public surface is intentionally opaque: hosts can observe its dimensions, revision, and
/// in-flight state, while native textures and queues stay inside the Metal implementation.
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
    let colorTexture: MTLTexture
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
