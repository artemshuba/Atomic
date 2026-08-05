import Metal

/// Encodes raster material bindings from frame snapshots.
///
/// Intentionally nonisolated so a render worker can bind already-captured frame data without
/// touching scene/material state. All fragment-texture traffic goes through the caller's
/// ``MetalEncoderStateCache`` so repeat binds of the same texture (and the placeholder sanitize)
/// encode only once per encoder.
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
    /// Materials overwrite these with their real maps; an absent map keeps the placeholder — or a
    /// previous item's 2D map, which is equally type-safe — because the shader never samples a slot
    /// its `has*Texture` uniform gates off. Runs once per encoder via the state cache's claim.
    private func sanitizeStandardMaterialTextureSlots(
        state: MetalEncoderStateCache,
        encoder: MTLRenderCommandEncoder
    ) {
        guard state.claimStandardMaterialSanitize(on: encoder) else { return }
        for index in Self.standardMaterialTextureSlots {
            state.setFragmentTexture(placeholderTexture2D, index: index, on: encoder)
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

    func bind(
        _ material: RasterMaterialSnapshot,
        state: MetalEncoderStateCache,
        encoder: MTLRenderCommandEncoder,
        stats: inout RendererStats
    ) {
        switch material {
        case .basic(let material):
            bindBasicMaterial(material, state: state, encoder: encoder)
        case .grid(let material):
            bindGridMaterial(material, state: state, encoder: encoder)
        case .texture(let material):
            bindTextureMaterial(material, state: state, encoder: encoder, stats: &stats)
        case .portalBackdrop(let material):
            bindPortalBackdropMaterial(material, state: state, encoder: encoder, stats: &stats)
        case .shader(let material):
            bindShaderMaterial(material, state: state, encoder: encoder, stats: &stats)
        case .fallback:
            bindDefaultMaterial(state: state, encoder: encoder)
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

    private func bindBasicMaterial(
        _ material: RenderBasicMaterialSnapshot,
        state: MetalEncoderStateCache,
        encoder: MTLRenderCommandEncoder
    ) {
        sanitizeStandardMaterialTextureSlots(state: state, encoder: encoder)
        // Decode the material's sRGB->linear colours once per encoder, not per draw. The render-item
        // sort key orders draws into material-contiguous runs (material outranks mesh), so this cache
        // hits for every draw after a material's first. The GPU bind is still issued every draw.
        var uniforms: MaterialUniforms
        if let cached = state.cachedBasicMaterialUniforms(for: material) {
            uniforms = cached
        } else {
            uniforms = Self.makeSurfaceUniforms(for: material)
            state.storeBasicMaterialUniforms(uniforms, for: material)
        }
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<MaterialUniforms>.stride, index: 0)
    }

    /// Builds the decoded fragment ``MaterialUniforms`` for a basic-material surface. A pure function
    /// of the snapshot — memoized per encoder by ``bindBasicMaterial`` so the sRGB->linear colour
    /// decode (nine colours worth of `pow`) runs once per material instead of once per draw.
    private static func makeSurfaceUniforms(for material: RenderBasicMaterialSnapshot) -> MaterialUniforms {
        MaterialUniforms.surface(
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
            dynamicLightOverlay: material.surface.dynamicLightOverlay,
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
    }

    private func bindGridMaterial(
        _ material: RenderGridMaterialSnapshot,
        state: MetalEncoderStateCache,
        encoder: MTLRenderCommandEncoder
    ) {
        sanitizeStandardMaterialTextureSlots(state: state, encoder: encoder)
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
            dynamicLightOverlay: material.surface.dynamicLightOverlay,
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

    private func bindTextureMaterial(
        _ material: RenderTextureMaterialSnapshot,
        state: MetalEncoderStateCache,
        encoder: MTLRenderCommandEncoder,
        stats: inout RendererStats
    ) {
        sanitizeStandardMaterialTextureSlots(state: state, encoder: encoder)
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
            state.setFragmentTexture(diffuseTexture, index: 0, on: encoder)
        }
        if let specularTexture {
            state.setFragmentTexture(specularTexture, index: 1, on: encoder)
        }
        if let normalTexture {
            state.setFragmentTexture(normalTexture, index: 2, on: encoder)
        }
        if let roughnessTexture {
            state.setFragmentTexture(roughnessTexture, index: 4, on: encoder)
        }
        if let metallicTexture {
            state.setFragmentTexture(metallicTexture, index: 5, on: encoder)
        }
        if let ambientOcclusionTexture {
            state.setFragmentTexture(ambientOcclusionTexture, index: 6, on: encoder)
        }
        if let occlusionRoughnessMetallicTexture {
            state.setFragmentTexture(occlusionRoughnessMetallicTexture, index: 7, on: encoder)
        }
        if let displacementTexture {
            state.setFragmentTexture(displacementTexture, index: 13, on: encoder)
        }
        if let emissionTexture {
            state.setFragmentTexture(emissionTexture, index: 17, on: encoder)
        }
        // Baked-lighting layers: layer 0 is `lightmapTexture` at the base slot; extra layers follow.
        // Absent layers keep the sanitize placeholder, which the shader never samples (the layer loop
        // is bounded by `lightmapLayerCount`).
        var boundLightLayerCount = 0
        if let lightmapTexture {
            state.setFragmentTexture(lightmapTexture, index: Self.lightLayerTextureBaseSlot, on: encoder)
            boundLightLayerCount = 1
            for (offset, layerReference) in material.lightmapLayerTextures.enumerated()
            where boundLightLayerCount < MaterialUniforms.maximumLightLayerCount {
                if let layerTexture = resourceCache.resolveTexture(layerReference, stats: &stats) {
                    state.setFragmentTexture(layerTexture, index: Self.lightLayerTextureBaseSlot + 1 + offset, on: encoder)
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
            dynamicLightOverlay: material.surface.dynamicLightOverlay,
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

    private func bindPortalBackdropMaterial(
        _ material: RasterPortalBackdropMaterialSnapshot,
        state: MetalEncoderStateCache,
        encoder: MTLRenderCommandEncoder,
        stats: inout RendererStats
    ) {
        sanitizeStandardMaterialTextureSlots(state: state, encoder: encoder)
        let layer0Reference = material.layers.indices.contains(0) ? material.layers[0].texture : nil
        let layer1Reference = material.layers.indices.contains(1) ? material.layers[1].texture : nil
        let layer0Texture = resourceCache.resolveTexture(layer0Reference, stats: &stats)
        let layer1Texture = resourceCache.resolveTexture(layer1Reference, stats: &stats)

        if let layer0Texture {
            state.setFragmentTexture(layer0Texture, index: 14, on: encoder)
        }
        if let layer1Texture {
            state.setFragmentTexture(layer1Texture, index: 15, on: encoder)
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
        state: MetalEncoderStateCache,
        encoder: MTLRenderCommandEncoder,
        stats: inout RendererStats
    ) {
        bindBasicMaterial(material.fallback, state: state, encoder: encoder)

        var parameters = material.parameters
        encoder.setFragmentBytes(
            &parameters,
            length: MemoryLayout<ShaderMaterialParameters>.stride,
            index: 5
        )
        // Mirrored to the vertex stage at the same index so a material with a host vertex function
        // (GPU displacement — wind, waves) reads the same parameter block the fragment does. Bound
        // unconditionally: vertex buffer 5 is otherwise unused, and binding it for every shader
        // material keeps the slot contract identical whether or not this material displaces.
        encoder.setVertexBytes(
            &parameters,
            length: MemoryLayout<ShaderMaterialParameters>.stride,
            index: 5
        )

        // Empty custom slots get the 2D placeholder, not nil: these slots are shared with f_main's
        // baked-lighting layers (see `lightLayerTextureBaseSlot`), and a nil left here would turn a
        // later basic/texture draw on the same encoder into a missing-texture validation error now
        // that the placeholder sanitize runs once per encoder rather than once per draw.
        for slot in 0..<ShaderMaterial.maximumTextureCount {
            state.setFragmentTexture(placeholderTexture2D, index: 18 + slot, on: encoder)
        }
        for (slot, reference) in material.textures.prefix(ShaderMaterial.maximumTextureCount).enumerated() {
            if let texture = resourceCache.resolveTexture(reference, stats: &stats) {
                state.setFragmentTexture(texture, index: 18 + slot, on: encoder)
            }
        }
    }

    private func bindDefaultMaterial(state: MetalEncoderStateCache, encoder: MTLRenderCommandEncoder) {
        sanitizeStandardMaterialTextureSlots(state: state, encoder: encoder)
        var uniforms = MaterialUniforms.surface()
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<MaterialUniforms>.stride, index: 0)
    }
}
