import Metal

/// Default backend factory for Apple-platform Atomic runtimes.
package struct MetalRenderBackendFactory: RenderBackendFactory {
    package let id = RenderBackendID(rawValue: "metal")

    package init() {}

    @MainActor
    package func makeBackend(configuration: RenderConfiguration) throws -> any RenderBackend {
        let renderer = try MetalRenderer(configuration: configuration)
        return RendererBackedBackend(
            id: id,
            capabilities: Self.capabilities(for: renderer.device),
            renderer: renderer
        )
    }

    @MainActor
    package static func adapting(_ renderer: any Renderer) -> any RenderBackend {
        let isMetalRenderer = renderer is MetalRenderer
        return RendererBackedBackend(
            id: RenderBackendID(rawValue: isMetalRenderer ? "metal" : "injected.renderer"),
            capabilities: isMetalRenderer
                ? capabilities(for: renderer.device)
                : RendererCapabilities(),
            renderer: renderer
        )
    }

    private static func capabilities(for device: MTLDevice) -> RendererCapabilities {
        RendererCapabilities(
            supportedSampleCounts: Set([1, 2, 4, 8].filter(device.supportsTextureSampleCount)),
            supportsRayTracing: device.supportsRaytracing,
            supportsBindlessResources: device.argumentBuffersSupport == .tier2,
            supportsMemorylessAttachments: device.supportsFamily(.apple1),
            // Atomic does not yet schedule independent graphics/compute queues. Advertise only
            // capabilities the backend can currently honor, not every primitive Metal exposes.
            supportsAsyncCompute: false,
            // Metal on the package's macOS deployment baseline supports 16K 2D textures. Metal has
            // no `MTLDevice` query for this limit, so keep the platform value localized here.
            maximumTextureDimension2D: 16_384
        )
    }
}
