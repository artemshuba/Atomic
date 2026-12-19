import Metal
import QuartzCore

/// What a direct view draws one frame into: a layer's drawable, or a test's stand-in.
protocol DirectDrawable {
    var texture: MTLTexture { get }

    /// Shows the drawable once `commandBuffer` has run, and tells `observer` when the display did. Call
    /// before the commit.
    func present(with commandBuffer: MTLCommandBuffer, frameID: UInt64,
                 observer: @escaping @Sendable (RenderPresentationSample) -> Void)
}

/// A drawable of a `CAMetalLayer`.
struct DirectLayerDrawable: DirectDrawable {
    let drawable: any CAMetalDrawable

    var texture: MTLTexture { drawable.texture }

    func present(with commandBuffer: MTLCommandBuffer, frameID: UInt64,
                 observer: @escaping @Sendable (RenderPresentationSample) -> Void) {
        MetalPresentationObservation(frameIndex: frameID, handler: observer).observe(drawable)
        commandBuffer.present(drawable)
    }
}
