import Metal

/// The renderer settings a direct view draws with, taken as values on the main actor so that its render
/// thread never reads the live ``MetalRenderer``.
struct DirectViewLook: Sendable {
    var settings: RenderFrameSettingsSnapshot
    /// The ambient fill of an environment that leaves it to the renderer.
    var defaultAmbientLight: Vector3
    /// The background of an environment that leaves it to the renderer.
    var defaultClearColor: MTLClearColor
    /// The drawable's format.
    var colorFormat: RendererColorFormat
}
