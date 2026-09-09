// atomic-feature: materials.alpha_cutout
import Metal
import simd

/// Per-draw alpha-cutout state for the depth, shadow and velocity prepasses. Mirrors the Metal
/// `AlphaCutoutUniforms` in `AlphaCutout.h`; the forward pass uses the full `MaterialUniforms`
/// instead and must stay in agreement with this (see `MetalAlphaCutout`).
struct GPUAlphaCutoutUniforms {
    /// x = threshold in `(0, 1]`; y = source channel (0 = `.a`, 1 = `.r`); zw reserved.
    var params: SIMD4<Float>
    /// xy = UV offset, zw = UV scale.
    var uvTransform: SIMD4<Float>
}

/// Everything a cutout prepass draw binds: one texture and one small uniform block.
struct MetalAlphaCutoutBinding {
    var uniforms: GPUAlphaCutoutUniforms
    var texture: MTLTexture
}

/// Resolves the alpha-cutout inputs a prepass needs from a captured material.
///
/// The prepasses cannot afford the forward pass's whole material binding, so the CPU picks the single
/// texture that carries opacity and tells the shader which channel to read. Both decisions must match
/// the forward pass exactly — a dedicated mask map wins and is read from `.r`, otherwise the
/// base-colour texture's `.a` is used — or a shadow would part company with its silhouette.
enum MetalAlphaCutout {
    /// The cutout inputs for a material, or `nil` when it does not alpha-test.
    ///
    /// Returns `nil` for a zero threshold and for a material that has a threshold but no texture to
    /// read opacity from: with no map the resolved opacity is a constant 1, so the test could never
    /// reject and the caller should use its ordinary (cheaper) pipeline.
    ///
    /// - Performance: pure value inspection, no allocation. Called once per draw or instanced run.
    static func inputs(
        for material: RasterMaterialSnapshot
    ) -> (reference: TextureReference, usesRedChannel: Bool, threshold: Float, uvTransform: MaterialUVTransform)? {
        guard case .texture(let texture) = material else { return nil }
        let threshold = texture.surface.opacityThreshold
        guard threshold > 0 else { return nil }
        if let opacityTexture = texture.opacityTexture {
            return (opacityTexture, true, threshold, texture.uvTransform)
        }
        guard let diffuseTexture = texture.diffuseTexture else { return nil }
        return (diffuseTexture, false, threshold, texture.uvTransform)
    }

    /// Resolves the GPU binding for a material, or `nil` when it does not alpha-test or its opacity
    /// texture is not resident yet (in which case the draw falls back to the ordinary pipeline and
    /// renders solid for that frame rather than disappearing).
    static func binding(
        for material: RasterMaterialSnapshot,
        resourceCache: MetalResourceCache,
        stats: inout RendererStats
    ) -> MetalAlphaCutoutBinding? {
        guard let inputs = inputs(for: material) else { return nil }
        guard let texture = resourceCache.resolveTexture(inputs.reference, stats: &stats) else { return nil }
        return MetalAlphaCutoutBinding(
            uniforms: GPUAlphaCutoutUniforms(
                params: SIMD4<Float>(inputs.threshold, inputs.usesRedChannel ? 1 : 0, 0, 0),
                uvTransform: SIMD4<Float>(
                    inputs.uvTransform.offset.x,
                    inputs.uvTransform.offset.y,
                    inputs.uvTransform.scale.x,
                    inputs.uvTransform.scale.y
                )
            ),
            texture: texture
        )
    }

    /// Binds a resolved cutout state on a prepass encoder: the opacity source at fragment texture 0
    /// and the uniform block at fragment buffer 0. The cutout pipelines read exactly these two slots
    /// (plus their own frame/draw uniforms), so nothing bound here goes unread.
    static func bind(_ binding: MetalAlphaCutoutBinding, on encoder: MTLRenderCommandEncoder) {
        var uniforms = binding.uniforms
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<GPUAlphaCutoutUniforms>.stride, index: 0)
        encoder.setFragmentTexture(binding.texture, index: 0)
    }
}
