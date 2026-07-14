import Foundation

/// Package SPI for selecting one concrete rendering backend when a scene runtime is created.
///
/// This seam is intentionally crossed once at construction. Backend passes and draw calls remain
/// concrete; they do not dispatch through this protocol.
package protocol RenderBackendFactory: Sendable {
    var id: RenderBackendID { get }

    @MainActor
    func makeBackend(configuration: RenderConfiguration) throws -> any RenderBackend
}

/// Transitional runtime backend seam.
///
/// `compatibilityRenderer` keeps the existing public `Renderer` facade working while its remaining
/// Metal-shaped surface is migrated. Frame submission moves onto this protocol only after the neutral
/// `RenderFrameRequest` contract exists; until then this object owns construction, identity,
/// capabilities, and teardown.
@MainActor
package protocol RenderBackend: AnyObject {
    var id: RenderBackendID { get }
    var capabilities: RendererCapabilities { get }
    var compatibilityRenderer: any Renderer { get }

    func teardown()
}

/// Adapts an existing renderer to the coarse backend lifecycle. Used both by the Metal factory and
/// by the source-compatible `SceneRuntime(renderer:)` initializer.
@MainActor
package final class RendererBackedBackend: RenderBackend {
    package let id: RenderBackendID
    package let capabilities: RendererCapabilities
    package let compatibilityRenderer: any Renderer

    private var isTornDown = false

    package init(
        id: RenderBackendID,
        capabilities: RendererCapabilities,
        renderer: any Renderer
    ) {
        self.id = id
        self.capabilities = capabilities
        self.compatibilityRenderer = renderer
    }

    package func teardown() {
        guard !isTornDown else { return }
        isTornDown = true
        compatibilityRenderer.teardown()
    }
}
