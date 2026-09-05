import Metal
import MetalKit

/// Native host seam used only by Atomic's Metal-backed SwiftUI view adapter.
///
/// `Renderer` intentionally does not require a Metal device or `MTKView`. A different backend can
/// therefore drive `SceneRuntime` without importing either framework.
@MainActor
package protocol MetalRendererHost: Renderer {
    var device: MTLDevice { get }
    func attachTo(view: MTKView) throws
}

extension MetalRenderer: @MainActor MetalRendererHost {}

/// Metal-only interactive render-to-texture capability consumed by Atomic Editor.
///
/// Keeping it separate prevents the portable `Renderer` contract from naming a Metal-backed surface.
@MainActor
public protocol MetalRenderViewRenderer: Renderer {
    /// Creates a persistent render target, or nil if unavailable or the renderer is torn down.
    func makeRenderViewSurface(size: CGSize) -> RenderViewSurface?

    /// Attempts one submission without waiting for GPU completion. False leaves the surface's
    /// revision unchanged; retry busy surface/capacity requests later. MetalRenderer bounds pending
    /// surface renders to three and drains admitted CPU encoding before using shared pass state.
    @discardableResult
    func renderView(scene: Scene, camera: Node, to surface: RenderViewSurface) -> Bool
}

extension MetalRenderer: @MainActor MetalRenderViewRenderer {}
