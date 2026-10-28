import Foundation

/// Deterministic non-presenting backend used to prove the portable runtime boundary.
///
/// It intentionally owns no native GPU resources and imports no platform graphics framework. Frames
/// are recorded at the `Renderer` compatibility seam while `SceneRuntime` construction and teardown
/// exercise the same backend lifecycle as production.
package struct RecordingRenderBackendFactory: RenderBackendFactory {
    package let id = RenderBackendID(rawValue: "recording")

    package init() {}

    @MainActor
    package func makeBackend(configuration: RenderConfiguration) throws -> any RenderBackend {
        RecordingRenderBackend(
            id: id,
            renderer: RecordingRenderer(configuration: configuration)
        )
    }
}

@MainActor
package final class RecordingRenderBackend: RenderBackend {
    package let id: RenderBackendID
    package let capabilities = RendererCapabilities()
    package let compatibilityRenderer: any Renderer

    private var isTornDown = false

    package init(id: RenderBackendID, renderer: RecordingRenderer) {
        self.id = id
        self.compatibilityRenderer = renderer
    }

    package func teardown() {
        guard !isTornDown else { return }
        isTornDown = true
        compatibilityRenderer.teardown()
    }
}

/// Minimal renderer facade for the recording backend.
@MainActor
package final class RecordingRenderer: Renderer {
    package var isWireframeModeEnabled = false
    package private(set) var renderedFrameCount = 0
    package private(set) var resourceCacheClearCount = 0
    package private(set) var teardownCallCount = 0
    package private(set) var lastDrawableSize: CGSize = .zero
    package let configuration: RenderConfiguration

    package init(configuration: RenderConfiguration = RenderConfiguration()) {
        self.configuration = configuration
    }

    package func updateDrawableSize(to size: CGSize) {
        lastDrawableSize = size
    }

    package func clearResourceCache() {
        resourceCacheClearCount += 1
    }

    package func render(scene: Scene) {
        renderedFrameCount += 1
    }

    package func teardown() {
        teardownCallCount += 1
    }
}
