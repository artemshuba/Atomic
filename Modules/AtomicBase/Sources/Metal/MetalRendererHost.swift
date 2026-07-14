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
    func makeRenderViewSurface(size: CGSize) -> RenderViewSurface?

    @discardableResult
    func renderView(scene: Scene, camera: Node, to surface: RenderViewSurface) -> Bool
}

extension MetalRenderer: @MainActor MetalRenderViewRenderer {}
