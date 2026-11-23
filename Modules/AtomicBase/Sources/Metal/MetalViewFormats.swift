import Metal
import MetalKit

/// The formats of what a live view draws into: all a view's pipelines depend on, so they can be built
/// without the view, off the main actor.
struct MetalViewFormats: Hashable, Sendable {
    let colorPixelFormat: MTLPixelFormat
    let depthStencilPixelFormat: MTLPixelFormat
    let sampleCount: Int
}

extension MetalViewFormats {
    @MainActor
    init(view: MTKView) {
        self.init(colorPixelFormat: view.colorPixelFormat, depthStencilPixelFormat: view.depthStencilPixelFormat,
                  sampleCount: view.sampleCount)
    }
}
