import Metal

/// What a generation of a direct view's pipelines is built from. A change builds another generation; it
/// never alters one that a frame may be encoding with.
struct DirectViewPassKey: Sendable {
    /// Samples per pixel.
    var sampleCount: Int
    /// The host's own passes.
    var hostPasses = DirectPassGraph()
    /// The shader materials registered with the passes.
    var shaderMaterials: [MetalShaderMaterialDefinition] = []
}
