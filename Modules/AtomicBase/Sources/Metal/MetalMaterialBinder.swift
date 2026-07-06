import Metal

/// Encodes raster material bindings for either live `Material` instances or frame snapshots.
///
/// The live-material overload is `@MainActor` because it reads mutable engine objects. The
/// `RasterMaterialSnapshot` overload is intentionally nonisolated so a render worker can bind
/// already-captured frame data without touching scene/material state.
final class MetalMaterialBinder: @unchecked Sendable {
    private let resourceCache: MetalResourceCache
    private let placeholderTexture2D: MTLTexture?

    init(resourceCache: MetalResourceCache) {
        self.resourceCache = resourceCache
        self.placeholderTexture2D = Self.makePlaceholderTexture2D(device: resourceCache.device)
    }

    /// Forward `texture2d` material slots. Excludes the IBL cubes (8/9), the BRDF LUT (10), and the
    /// refraction slot (16) — the forward pass always binds slot 16 to a 2D texture itself.
    private static let standardMaterialTextureSlots = [0, 1, 2, 4, 5, 6, 7, 13, 17, 18, 19, 20, 21]

    /// Fragment texture slot of baked-lighting layer 0. Extra layers (1…) occupy the following slots.
    /// These share the numeric range used by ``ShaderMaterial`` custom textures, which is safe because
    /// the two material kinds are bound in separate draws and the sanitize pass resets the slots.
    static let lightLayerTextureBaseSlot = 18

    /// Lays a 2D placeholder over every standard material texture slot so a texture a previous pass
    /// left bound (e.g. the sky's environment *cube* at slot 1) cannot leak into `f_main`/`f_main_oit`,
    /// whose material slots are declared `texture2d` — a type mismatch trips Metal API validation.
    /// Materials overwrite these with their real maps; an absent map keeps the placeholder, which the
    /// shader never samples (sampling is gated by the `has*Texture` uniforms).
    private func sanitizeStandardMaterialTextureSlots(encoder: MTLRenderCommandEncoder) {
        for index in Self.standardMaterialTextureSlots {
            encoder.setFragmentTexture(placeholderTexture2D, index: index)
        }
    }

    private static func makePlaceholderTexture2D(device: MTLDevice) -> MTLTexture? {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba8Unorm, width: 1, height: 1, mipmapped: false)
        descriptor.usage = [.shaderRead]
        descriptor.storageMode = .shared
        guard let texture = device.makeTexture(descriptor: descriptor) else { return nil }
        let white: [UInt8] = [255, 255, 255, 255]
        white.withUnsafeBytes { bytes in
            texture.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0,
                            withBytes: bytes.baseAddress!, bytesPerRow: 4)
        }
        return texture
    }

    @MainActor
    func bind(_ material: (any Material)?, encoder: MTLRenderCommandEncoder, stats: inout RendererStats) {
        guard let material else {
            bindDefaultMaterial(encoder: encoder)
            return
        }

        switch material {
        case let material as BasicMaterial:
            bindBasicMaterial(material, encoder: encoder)
        case let material as GridMaterial:
            bindGridMaterial(material, encoder: encoder)
        case let material as TextureMaterial:
            bindTextureMaterial(material, encoder: encoder, stats: &stats)
        case let material as PortalBackdropMaterial:
            bindPortalBackdropMaterial(material, encoder: encoder, stats: &stats)
        case let material as ShaderMaterial:
            bindShaderMaterial(RasterShaderMaterialSnapshot(material: material), encoder: encoder, stats: &stats)
        default:
            bindDefaultMaterial(encoder: encoder)
        }
    }

    func bind(_ material: RasterMaterialSnapshot, encoder: MTLRenderCommandEncoder, stats: inout RendererStats) {
        switch material {
        case .basic(let material):
            bindBasicMaterial(material, encoder: encoder)
        case .grid(let material):
            bindGridMaterial(material, encoder: encoder)
        case .texture(let material):
            bindTextureMaterial(material, encoder: encoder, stats: &stats)
        case .portalBackdrop(let material):
            bindPortalBackdropMaterial(material, encoder: encoder, stats: &stats)
        case .shader(let material):
            bindShaderMaterial(material, encoder: encoder, stats: &stats)
        case .fallback:
            bindDefaultMaterial(encoder: encoder)
        }
    }

    static func metalCullMode(for mode: MaterialCullMode) -> MTLCullMode {
        switch mode {
        case .none:
            return .none
        case .front:
            return .front
        case .back:
            return .back
        }
    }

    @MainActor
    private func bindBasicMaterial(_ material: BasicMaterial, encoder: MTLRenderCommandEncoder) {
        bindBasicMaterial(RenderBasicMaterialSnapshot(material: material), encoder: encoder)
    }

    private func bindBasicMaterial(_ material: RenderBasicMaterialSnapshot, encoder: MTLRenderCommandEncoder) {
        sanitizeStandardMaterialTextureSlots(encoder: encoder)
        var uniforms = MaterialUniforms.surface(
            color: material.surface.baseColor,
            colorEncoding: material.surface.colorEncoding,
            roughness: material.surface.roughness,
            metallic: material.surface.metallic,
            lightingEnabled: material.lightingEnabled,
            isEmissive: material.isEmissive,
            usesVertexColor: material.usesVertexColor,
            specularStrength: material.surface.specularStrength,
            emissionColor: material.surface.emissionColor,
            emissionStrength: material.surface.emissionStrength,
            emissionKeyLightSuppression: material.surface.emissionLightGating.keyLightSuppression,
            clearcoat: material.surface.clearcoat,
            clearcoatRoughness: material.surface.clearcoatRoughness,
            sheen: material.surface.sheen,
            sheenTint: material.surface.sheenTint,
            sheenRoughness: material.surface.sheenRoughness,
            anisotropy: material.surface.anisotropy,
            anisotropyRotation: material.surface.anisotropyRotation,
            transmission: material.surface.transmission,
            ior: material.surface.ior,
            thickness: material.surface.thickness,
            attenuationColor: material.surface.attenuationColor,
            attenuationDistance: material.surface.attenuationDistance,
            subsurface: material.surface.subsurface,
            subsurfaceColor: material.surface.subsurfaceColor
        )
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<MaterialUniforms>.stride, index: 0)
    }

    @MainActor
    private func bindGridMaterial(_ material: GridMaterial, encoder: MTLRenderCommandEncoder) {
        bindGridMaterial(RenderGridMaterialSnapshot(material: material), encoder: encoder)
    }

    private func bindGridMaterial(_ material: RenderGridMaterialSnapshot, encoder: MTLRenderCommandEncoder) {
        sanitizeStandardMaterialTextureSlots(encoder: encoder)
        var uniforms = MaterialUniforms.surface(
            color: material.surface.baseColor,
            colorEncoding: material.surface.colorEncoding,
            roughness: material.surface.roughness,
            metallic: material.surface.metallic,
            lightingEnabled: material.lightingEnabled,
            specularStrength: material.surface.specularStrength,
            emissionColor: material.surface.emissionColor,
            emissionStrength: material.surface.emissionStrength,
            emissionKeyLightSuppression: material.surface.emissionLightGating.keyLightSuppression,
            clearcoat: material.surface.clearcoat,
            clearcoatRoughness: material.surface.clearcoatRoughness,
            sheen: material.surface.sheen,
            sheenTint: material.surface.sheenTint,
            sheenRoughness: material.surface.sheenRoughness,
            anisotropy: material.surface.anisotropy,
            anisotropyRotation: material.surface.anisotropyRotation,
            transmission: material.surface.transmission,
            ior: material.surface.ior,
            thickness: material.surface.thickness,
            attenuationColor: material.surface.attenuationColor,
            attenuationDistance: material.surface.attenuationDistance,
            subsurface: material.surface.subsurface,
            subsurfaceColor: material.surface.subsurfaceColor,
            grid: material.grid
        )
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<MaterialUniforms>.stride, index: 0)
    }

    @MainActor
    private func bindTextureMaterial(
        _ material: TextureMaterial,
        encoder: MTLRenderCommandEncoder,
        stats: inout RendererStats
    ) {
        bindTextureMaterial(RenderTextureMaterialSnapshot(material: material), encoder: encoder, stats: &stats)
    }

    private func bindTextureMaterial(
        _ material: RenderTextureMaterialSnapshot,
        encoder: MTLRenderCommandEncoder,
        stats: inout RendererStats
    ) {
        sanitizeStandardMaterialTextureSlots(encoder: encoder)
        let diffuseTexture = resourceCache.resolveTexture(material.diffuseTexture, stats: &stats)
        let specularTexture = resourceCache.resolveTexture(material.specularTexture, stats: &stats)
        let normalTexture = resourceCache.resolveTexture(material.normalTexture, stats: &stats)
        let roughnessTexture = resourceCache.resolveTexture(material.roughnessTexture, stats: &stats)
        let metallicTexture = resourceCache.resolveTexture(material.metallicTexture, stats: &stats)
        let ambientOcclusionTexture = resourceCache.resolveTexture(material.ambientOcclusionTexture, stats: &stats)
        let occlusionRoughnessMetallicTexture = resourceCache.resolveTexture(
            material.occlusionRoughnessMetallicTexture,
            stats: &stats
        )
        let emissionTexture = resourceCache.resolveTexture(material.emissionTexture, stats: &stats)
        let lightmapTexture = resourceCache.resolveTexture(material.lightmapTexture, stats: &stats)
        let displacementTexture = resourceCache.resolveTexture(material.displacementTexture, stats: &stats)

        if let diffuseTexture {
            encoder.setFragmentTexture(diffuseTexture, index: 0)
        }
        if let specularTexture {
            encoder.setFragmentTexture(specularTexture, index: 1)
        }
        if let normalTexture {
            encoder.setFragmentTexture(normalTexture, index: 2)
        }
        if let roughnessTexture {
            encoder.setFragmentTexture(roughnessTexture, index: 4)
        }
        if let metallicTexture {
            encoder.setFragmentTexture(metallicTexture, index: 5)
        }
        if let ambientOcclusionTexture {
            encoder.setFragmentTexture(ambientOcclusionTexture, index: 6)
        }
        if let occlusionRoughnessMetallicTexture {
            encoder.setFragmentTexture(occlusionRoughnessMetallicTexture, index: 7)
        }
        if let displacementTexture {
            encoder.setFragmentTexture(displacementTexture, index: 13)
        }
        if let emissionTexture {
            encoder.setFragmentTexture(emissionTexture, index: 17)
        }
        // Baked-lighting layers: layer 0 is `lightmapTexture` at the base slot; extra layers follow.
        // Absent layers keep the sanitize placeholder, which the shader never samples (the layer loop
        // is bounded by `lightmapLayerCount`).
        var boundLightLayerCount = 0
        if let lightmapTexture {
            encoder.setFragmentTexture(lightmapTexture, index: Self.lightLayerTextureBaseSlot)
            boundLightLayerCount = 1
            for (offset, layerReference) in material.lightmapLayerTextures.enumerated()
            where boundLightLayerCount < MaterialUniforms.maximumLightLayerCount {
                if let layerTexture = resourceCache.resolveTexture(layerReference, stats: &stats) {
                    encoder.setFragmentTexture(layerTexture, index: Self.lightLayerTextureBaseSlot + 1 + offset)
                    boundLightLayerCount += 1
                }
            }
        }

        var uniforms = MaterialUniforms.surface(
            color: material.surface.baseColor,
            colorEncoding: material.surface.colorEncoding,
            roughness: material.surface.roughness,
            metallic: material.surface.metallic,
            hasDiffuseTexture: diffuseTexture != nil,
            hasSpecularTexture: specularTexture != nil,
            hasNormalTexture: normalTexture != nil,
            hasRoughnessTexture: roughnessTexture != nil,
            hasMetallicTexture: metallicTexture != nil,
            hasAmbientOcclusionTexture: ambientOcclusionTexture != nil,
            hasOcclusionRoughnessMetallicTexture: occlusionRoughnessMetallicTexture != nil,
            hasDisplacementTexture: displacementTexture != nil,
            hasEmissionTexture: emissionTexture != nil,
            lightmapLayerCount: boundLightLayerCount,
            lightLayerWeights: material.lightLayerWeights,
            uvTransform: material.uvTransform,
            textureFactors: material.textureFactors,
            lightingEnabled: material.lightingEnabled,
            usesVertexColor: material.usesVertexColor,
            specularStrength: material.surface.specularStrength,
            emissionColor: material.surface.emissionColor,
            emissionStrength: material.surface.emissionStrength,
            emissionKeyLightSuppression: material.surface.emissionLightGating.keyLightSuppression,
            clearcoat: material.surface.clearcoat,
            clearcoatRoughness: material.surface.clearcoatRoughness,
            sheen: material.surface.sheen,
            sheenTint: material.surface.sheenTint,
            sheenRoughness: material.surface.sheenRoughness,
            anisotropy: material.surface.anisotropy,
            anisotropyRotation: material.surface.anisotropyRotation,
            transmission: material.surface.transmission,
            ior: material.surface.ior,
            thickness: material.surface.thickness,
            attenuationColor: material.surface.attenuationColor,
            attenuationDistance: material.surface.attenuationDistance,
            subsurface: material.surface.subsurface,
            subsurfaceColor: material.surface.subsurfaceColor
        )
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<MaterialUniforms>.stride, index: 0)
    }

    @MainActor
    private func bindPortalBackdropMaterial(
        _ material: PortalBackdropMaterial,
        encoder: MTLRenderCommandEncoder,
        stats: inout RendererStats
    ) {
        bindPortalBackdropMaterial(
            RasterPortalBackdropMaterialSnapshot(material: material),
            encoder: encoder,
            stats: &stats
        )
    }

    private func bindPortalBackdropMaterial(
        _ material: RasterPortalBackdropMaterialSnapshot,
        encoder: MTLRenderCommandEncoder,
        stats: inout RendererStats
    ) {
        sanitizeStandardMaterialTextureSlots(encoder: encoder)
        let layer0Reference = material.layers.indices.contains(0) ? material.layers[0].texture : nil
        let layer1Reference = material.layers.indices.contains(1) ? material.layers[1].texture : nil
        let layer0Texture = resourceCache.resolveTexture(layer0Reference, stats: &stats)
        let layer1Texture = resourceCache.resolveTexture(layer1Reference, stats: &stats)

        if let layer0Texture {
            encoder.setFragmentTexture(layer0Texture, index: 14)
        }
        if let layer1Texture {
            encoder.setFragmentTexture(layer1Texture, index: 15)
        }

        var uniforms = MaterialUniforms.portalBackdrop(
            material: material,
            hasLayer0Texture: layer0Texture != nil,
            hasLayer1Texture: layer1Texture != nil
        )
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<MaterialUniforms>.stride, index: 0)
    }

    private func bindShaderMaterial(
        _ material: RasterShaderMaterialSnapshot,
        encoder: MTLRenderCommandEncoder,
        stats: inout RendererStats
    ) {
        bindBasicMaterial(material.fallback, encoder: encoder)

        var parameters = material.parameters
        encoder.setFragmentBytes(
            &parameters,
            length: MemoryLayout<ShaderMaterialParameters>.stride,
            index: 5
        )

        for slot in 0..<ShaderMaterial.maximumTextureCount {
            encoder.setFragmentTexture(nil, index: 18 + slot)
        }
        for (slot, reference) in material.textures.prefix(ShaderMaterial.maximumTextureCount).enumerated() {
            if let texture = resourceCache.resolveTexture(reference, stats: &stats) {
                encoder.setFragmentTexture(texture, index: 18 + slot)
            }
        }
    }

    private func bindDefaultMaterial(encoder: MTLRenderCommandEncoder) {
        sanitizeStandardMaterialTextureSlots(encoder: encoder)
        var uniforms = MaterialUniforms.surface()
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<MaterialUniforms>.stride, index: 0)
    }
}
