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
    /// Fills the named inputs of shader materials.
    let inputWriter: ShaderMaterialInputWriter
    /// Lighting channels of the draw being bound; set by ``bind(_:usage:lightingChannels:state:encoder:stats:)``.
    private var drawLightingChannels = LightingChannels.all
    /// Where the draw being bound lies in the scene lightmap (`MaterialUniforms.lightmap`); zero for none.
    private var drawLightmap = SIMD4<Float>.zero
    /// Whether every map the preparation under way resolved is the same texture every frame (no
    /// dynamic or animated texture), so the preparation may be kept for later frames.
    private var mapsAreFrameInvariant = true

    init(resourceCache: MetalResourceCache) {
        self.resourceCache = resourceCache
        self.placeholderTexture2D = Self.makePlaceholderTexture2D(device: resourceCache.device)
        self.inputWriter = ShaderMaterialInputWriter(device: resourceCache.device)
    }

    /// Forward `texture2d` material slots. Excludes the IBL cubes (8/9), the BRDF LUT (10), and the
    /// refraction slot (16) — the forward pass always binds slot 16 to a 2D texture itself.
    private static let standardMaterialTextureSlots = [
        0, 1, 2, 4, 5, 6, 7, 13, 17, 18, 19, 20, 21, opacityTextureSlot, subsurfaceTextureSlot
    ]

    /// Fragment texture slot of the dedicated alpha-cutout mask. Sits above the baked-lighting /
    /// shader-material range (18…21) and below the 32-slot window ``MetalEncoderStateCache`` dedups,
    /// so repeat binds still collapse.
    static let opacityTextureSlot = 30

    /// Fragment texture slot of the subsurface mask: the last slot of the 32-slot window
    /// ``MetalEncoderStateCache`` dedups. Apple-silicon GPUs (the only ones macOS 27 runs on) expose
    /// at least 96 fragment texture slots, so it sits above the 31 the forward pass used before.
    static let subsurfaceTextureSlot = 31

    /// Fragment texture slot of baked-lighting layer 0. Extra layers (1…) occupy the following slots.
    /// These share the numeric range used by ``ShaderMaterial`` custom textures, which is safe because
    /// the two material kinds are bound in separate draws and the sanitize pass resets the slots.
    static let lightLayerTextureBaseSlot = 18

    /// Fragment texture slot of a ``ShaderMaterial``'s first custom texture; the others follow.
    static let customTextureBaseSlot = 18

    /// Lays a 2D placeholder over every standard material texture slot so a texture a previous pass
    /// left bound (e.g. the sky's environment *cube* at slot 1) cannot leak into `f_main`/`f_main_oit`,
    /// whose material slots are declared `texture2d` — a type mismatch trips Metal API validation.
    /// Slots already populated by the current texture material are skipped; an absent map keeps the placeholder — or a
    /// previous item's 2D map, which is equally type-safe — because the shader never samples a slot
    /// its `has*Texture` uniform gates off. Runs once per encoder via the state cache's claim.
    ///
    /// A shader-material pipeline passes its reflected `usage`, and only the standard slots its
    /// fragment reads get the placeholder (a slot it never reads would be a bound-but-unread binding,
    /// which the debug layer reports). That partial pass does not take the encoder-wide claim — a
    /// later `f_main` draw must still be able to cover the rest — and is skipped entirely once the
    /// claim has run, because every standard slot then already holds a 2D texture. A specialized stock
    /// pipeline passes its `usage` with `claimsSlots`: it claims just those slots, once an encoder.
    private func sanitizeStandardMaterialTextureSlots(
        state: MetalEncoderStateCache,
        encoder: MTLRenderCommandEncoder,
        usage: RenderPipelineBindingUsage = .all,
        claimsSlots: Bool = false,
        populatedSlots: UInt32 = 0
    ) {
        if usage != .all, claimsSlots {
            // A specialized stock pipeline: the same once-per-encoder rule, for the slots it reads.
            var wanted: UInt64 = 0
            for index in Self.standardMaterialTextureSlots where usage.readsFragmentTexture(index) {
                wanted |= 1 << UInt64(index)
            }
            let pending = state.claimMaterialSlots(wanted, on: encoder)
            for index in Self.standardMaterialTextureSlots
            where pending & (1 << UInt64(index)) != 0 && populatedSlots & (1 << index) == 0 {
                state.setFragmentTexture(placeholderTexture2D, index: index, on: encoder)
            }
        } else if usage == .all {
            guard state.claimStandardMaterialSanitize(on: encoder) else { return }
            for index in Self.standardMaterialTextureSlots where populatedSlots & (1 << index) == 0 {
                state.setFragmentTexture(placeholderTexture2D, index: index, on: encoder)
            }
        } else {
            guard !state.hasSanitizedStandardMaterialSlots(on: encoder) else { return }
            for index in Self.standardMaterialTextureSlots where usage.readsFragmentTexture(index) {
                state.setFragmentTexture(placeholderTexture2D, index: index, on: encoder)
            }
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

    /// Binds `material` for the draw that follows.
    ///
    /// - Parameter usage: The slots the draw's pipeline reads. Stock materials draw with the stock
    ///   forward pipelines, which read the whole material binding set, so they ignore it (`.all`); a
    ///   ``ShaderMaterial`` passes its pipeline's reflected usage and gets only the slots its host
    ///   functions consume.
    ///   - inputLayout: The struct of named inputs the draw's pipeline reads; nil for a stock pipeline.
    ///   - lightingChannels: The drawn item's ``LightingChannels``, carried in the material payload so
    ///     the forward shader skips lights the item does not receive.
    func bind(
        _ material: RasterMaterialSnapshot,
        usage: RenderPipelineBindingUsage = .all,
        inputLayout: ShaderMaterialInputLayout? = nil,
        lightingChannels: LightingChannels = .all,
        lightmap: SIMD4<Float> = .zero,
        state: MetalEncoderStateCache,
        encoder: MTLRenderCommandEncoder,
        stats: inout RendererStats
    ) {
        drawLightingChannels = lightingChannels
        drawLightmap = lightmap
        switch material {
        case .basic(let material):
            bindBasicMaterial(material, usage: usage, claimsSlots: true, state: state, encoder: encoder)
        case .grid(let material):
            bindGridMaterial(material, usage: usage, state: state, encoder: encoder)
        case .texture(let material):
            bindTextureMaterial(material, usage: usage, state: state, encoder: encoder, stats: &stats)
        case .portalBackdrop(let material):
            bindPortalBackdropMaterial(material, usage: usage, state: state, encoder: encoder, stats: &stats)
        case .shader(let material):
            bindShaderMaterial(material, usage: usage, inputLayout: inputLayout, state: state, encoder: encoder,
                               stats: &stats)
        case .fallback:
            bindDefaultMaterial(usage: usage, state: state, encoder: encoder)
        }
    }

    /// Binds the captured `material` for the draw that follows: prepares it the first time the encoder
    /// draws it (see ``MetalPreparedMaterial``) and replays that for every later draw. Grid, portal and
    /// fallback materials bind straight from the snapshot.
    ///
    /// - Parameters: as for the snapshot overload.
    func bind(
        _ material: RasterMaterialBox,
        usage: RenderPipelineBindingUsage = .all,
        inputLayout: ShaderMaterialInputLayout? = nil,
        lightingChannels: LightingChannels = .all,
        lightmap: SIMD4<Float> = .zero,
        state: MetalEncoderStateCache,
        encoder: MTLRenderCommandEncoder,
        stats: inout RendererStats
    ) {
        drawLightingChannels = lightingChannels
        drawLightmap = lightmap
        let textureGeneration = state.textureGeneration(of: resourceCache, on: encoder)
        let kept = material.preparedBinding(for: resourceCache.bindingOwner, at: textureGeneration)
        if let kept = kept as? MetalPreparedMaterialBinding,
           Self.prepared(kept.prepared, covers: usage, inputLayout: inputLayout) {
            bind(kept.prepared, usage: usage, inputLayout: inputLayout, state: state, encoder: encoder)
            return
        }
        if let prepared = state.preparedMaterial(material, on: encoder),
           Self.prepared(prepared, covers: usage, inputLayout: inputLayout) {
            bind(prepared, usage: usage, inputLayout: inputLayout, state: state, encoder: encoder)
            return
        }

        mapsAreFrameInvariant = true
        let prepared: MetalPreparedMaterial
        switch material.value {
        case .basic(let basic):
            prepared = MetalPreparedMaterial(kind: .basic, uniforms: Self.makeSurfaceUniforms(for: basic), maps: [])
        case .texture(let texture):
            prepared = prepareTextureMaterial(texture, stats: &stats)
        case .shader(let shader):
            prepared = prepareShaderMaterial(shader, usage: usage, inputLayout: inputLayout, stats: &stats)
        case .grid, .portalBackdrop, .fallback:
            bind(material.value, usage: usage, lightingChannels: lightingChannels, lightmap: lightmap, state: state,
                 encoder: encoder, stats: &stats)
            return
        }
        // A preparation from textures that are the same every frame stays with the capture for later
        // frames; one with a dynamic or animated map is kept for this encoder only.
        if mapsAreFrameInvariant {
            material.storePreparedBinding(MetalPreparedMaterialBinding(prepared), for: resourceCache.bindingOwner,
                                          generation: textureGeneration)
        } else {
            state.storePreparedMaterial(prepared, for: material)
        }
        bind(prepared, usage: usage, inputLayout: inputLayout, state: state, encoder: encoder)
    }

    /// Resolves a material map for a preparation, noting a map that changes from frame to frame.
    private func resolveMap(_ reference: TextureReference?, stats: inout RendererStats) -> MTLTexture? {
        if let reference, !reference.isFrameInvariant { mapsAreFrameInvariant = false }
        return resourceCache.resolveTexture(reference, stats: &stats)
    }

    /// Whether `prepared` resolved every map a draw reading `usage` samples, and holds the named inputs for
    /// `inputLayout`. A draw that reads no named inputs is covered whatever block there is.
    private static func prepared(
        _ prepared: MetalPreparedMaterial,
        covers usage: RenderPipelineBindingUsage,
        inputLayout: ShaderMaterialInputLayout?
    ) -> Bool {
        guard case .shader(_, let resolvedSlots, let inputs) = prepared.kind else { return true }
        guard inputLayout == nil || inputs?.layout === inputLayout else { return false }
        return customTextureSlots(readBy: usage) & ~resolvedSlots == 0
    }

    /// Replays a prepared binding for a draw whose pipeline reads `usage` and the named inputs of `inputLayout`.
    private func bind(
        _ prepared: MetalPreparedMaterial,
        usage: RenderPipelineBindingUsage,
        inputLayout: ShaderMaterialInputLayout? = nil,
        state: MetalEncoderStateCache,
        encoder: MTLRenderCommandEncoder
    ) {
        var uniforms = prepared.uniforms
        switch prepared.kind {
        case .basic:
            sanitizeStandardMaterialTextureSlots(state: state, encoder: encoder, usage: usage, claimsSlots: true)
            // A shader-material fragment that never reads `MaterialUniforms` (buffer 0) gets no copy.
            guard usage.readsFragmentBuffer(0) else { return }
            setMaterialUniforms(&uniforms, encoder: encoder)

        case .texture:
            var populatedSlots: UInt32 = 0
            for map in prepared.maps where usage.readsFragmentTexture(map.index) {
                // A slot the pipeline's code was compiled out of is never bound.
                state.setFragmentTexture(map.texture, index: map.index, on: encoder)
                populatedSlots |= 1 << map.index
            }
            sanitizeStandardMaterialTextureSlots(state: state, encoder: encoder, usage: usage, claimsSlots: true,
                                                 populatedSlots: populatedSlots)
            setMaterialUniforms(&uniforms, encoder: encoder)

        case .shader(var parameters, _, let inputs):
            sanitizeStandardMaterialTextureSlots(state: state, encoder: encoder, usage: usage)
            if usage.readsFragmentBuffer(0) {
                setMaterialUniforms(&uniforms, encoder: encoder)
            }
            if usage.readsFragmentBuffer(5) {
                encoder.setFragmentBytes(&parameters, length: MemoryLayout<ShaderMaterialParameters>.stride, index: 5)
            }
            // Mirrored to the vertex stage at the same index for a material with a host vertex function
            // (GPU displacement — wind, waves), which reads the same parameter block the fragment does.
            // Only when that vertex function reads it: the stock `v_main` never does, and the slot is
            // otherwise unused.
            if usage.readsVertexBuffer(5) {
                encoder.setVertexBytes(&parameters, length: MemoryLayout<ShaderMaterialParameters>.stride, index: 5)
            }

            if inputLayout != nil, let inputs {
                state.setFragmentInputs(inputs, on: encoder)
            }

            // Custom texture slots the fragment reads: an empty one gets the 2D placeholder, not nil.
            // These slots are shared with f_main's baked-lighting layers (see `lightLayerTextureBaseSlot`),
            // and a nil left here would turn a later basic/texture draw on the same encoder into a
            // missing-texture validation error now that the placeholder sanitize runs once per encoder
            // rather than once per draw.
            for slot in 0..<ShaderMaterial.maximumTextureCount
            where usage.readsFragmentTexture(Self.customTextureBaseSlot + slot) {
                state.setFragmentTexture(placeholderTexture2D, index: Self.customTextureBaseSlot + slot, on: encoder)
            }
            for map in prepared.maps where usage.readsFragmentTexture(map.index) {
                state.setFragmentTexture(map.texture, index: map.index, on: encoder)
            }
        }
    }

    /// Binds a draw's material payload with the draw's lighting channels in `attenuation.w` and its place in
    /// the scene lightmap in `lightmap`.
    private func setMaterialUniforms(_ uniforms: inout MaterialUniforms, encoder: MTLRenderCommandEncoder) {
        uniforms.attenuation.w = drawLightingChannels.shaderValue
        uniforms.lightmap = drawLightmap
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<MaterialUniforms>.stride, index: 0)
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

    /// Resolves the alpha-cutout binding for a captured material, or `nil` when it does not
    /// alpha-test. Exposed here because the binder owns the resource cache the passes resolve
    /// textures through.
    func alphaCutoutBinding(
        for material: RasterMaterialSnapshot,
        stats: inout RendererStats
    ) -> MetalAlphaCutoutBinding? {
        MetalAlphaCutout.binding(for: material, resourceCache: resourceCache, stats: &stats)
    }

    private func bindBasicMaterial(
        _ material: RenderBasicMaterialSnapshot,
        usage: RenderPipelineBindingUsage = .all,
        claimsSlots: Bool = false,
        alphaCutoutEnabled: Bool = true,
        state: MetalEncoderStateCache,
        encoder: MTLRenderCommandEncoder
    ) {
        sanitizeStandardMaterialTextureSlots(state: state, encoder: encoder, usage: usage, claimsSlots: claimsSlots)
        // A shader-material fragment that never reads `MaterialUniforms` (buffer 0) gets no copy.
        guard usage.readsFragmentBuffer(0) else { return }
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
        if !alphaCutoutEnabled {
            uniforms.alphaMask = .zero
        }
        setMaterialUniforms(&uniforms, encoder: encoder)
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
            subsurfaceColor: material.surface.subsurfaceColor,
            subsurfaceRadius: material.surface.subsurfaceRadius,
            opacityThreshold: material.surface.opacityThreshold,
            blendMode: material.surface.blendMode
        )
    }

    private func bindGridMaterial(
        _ material: RenderGridMaterialSnapshot,
        usage: RenderPipelineBindingUsage,
        state: MetalEncoderStateCache,
        encoder: MTLRenderCommandEncoder
    ) {
        sanitizeStandardMaterialTextureSlots(state: state, encoder: encoder, usage: usage, claimsSlots: true)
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
            subsurfaceRadius: material.surface.subsurfaceRadius,
            grid: material.grid
        )
        setMaterialUniforms(&uniforms, encoder: encoder)
    }

    private func bindTextureMaterial(
        _ material: RenderTextureMaterialSnapshot,
        usage: RenderPipelineBindingUsage,
        state: MetalEncoderStateCache,
        encoder: MTLRenderCommandEncoder,
        stats: inout RendererStats
    ) {
        bind(prepareTextureMaterial(material, stats: &stats), usage: usage, state: state, encoder: encoder)
    }

    /// Resolves a texture material's maps and decodes its uniforms.
    private func prepareTextureMaterial(
        _ material: RenderTextureMaterialSnapshot,
        stats: inout RendererStats
    ) -> MetalPreparedMaterial {
        let diffuseTexture = resolveMap(material.diffuseTexture, stats: &stats)
        let specularTexture = resolveMap(material.specularTexture, stats: &stats)
        let normalTexture = resolveMap(material.normalTexture, stats: &stats)
        let roughnessTexture = resolveMap(material.roughnessTexture, stats: &stats)
        let metallicTexture = resolveMap(material.metallicTexture, stats: &stats)
        let ambientOcclusionTexture = resolveMap(material.ambientOcclusionTexture, stats: &stats)
        let occlusionRoughnessMetallicTexture = resolveMap(
            material.occlusionRoughnessMetallicTexture,
            stats: &stats
        )
        let emissionTexture = resolveMap(material.emissionTexture, stats: &stats)
        let lightmapTexture = resolveMap(material.lightmapTexture, stats: &stats)
        let displacementTexture = resolveMap(material.displacementTexture, stats: &stats)
        // The dedicated opacity map is only resolved (and only uploaded) for a material that actually
        // alpha-tests or blends; otherwise the slot keeps the sanitize placeholder and the shader never
        // reads it.
        let opacityTexture = material.surface.opacityThreshold > 0 || material.surface.blendMode != .opaque
            ? resolveMap(material.opacityTexture, stats: &stats)
            : nil
        // Likewise the subsurface mask: only a material that scatters reads (or uploads) it.
        let subsurfaceTexture = material.surface.subsurface > 0
            ? resolveMap(material.subsurfaceTexture, stats: &stats)
            : nil

        // Real maps bind first, then the sanitize covers only the remaining slots: a placeholder
        // immediately overwritten before the first draw is an unused binding under strict Metal
        // validation.
        var maps: [MetalPreparedMaterial.Map] = []
        func add(_ texture: MTLTexture?, index: Int) {
            if let texture {
                maps.append(MetalPreparedMaterial.Map(index: index, texture: texture))
            }
        }
        add(diffuseTexture, index: 0)
        add(specularTexture, index: 1)
        add(normalTexture, index: 2)
        add(roughnessTexture, index: 4)
        add(metallicTexture, index: 5)
        add(ambientOcclusionTexture, index: 6)
        add(occlusionRoughnessMetallicTexture, index: 7)
        add(displacementTexture, index: 13)
        add(emissionTexture, index: 17)
        add(opacityTexture, index: Self.opacityTextureSlot)
        add(subsurfaceTexture, index: Self.subsurfaceTextureSlot)
        // Baked-lighting layers: layer 0 is `lightmapTexture` at the base slot; extra layers follow.
        // Absent layers keep the sanitize placeholder, which the shader never samples (the layer loop
        // is bounded by `lightmapLayerCount`).
        var boundLightLayerCount = 0
        if let lightmapTexture {
            add(lightmapTexture, index: Self.lightLayerTextureBaseSlot)
            boundLightLayerCount = 1
            for (offset, layerReference) in material.lightmapLayerTextures.enumerated()
            where boundLightLayerCount < MaterialUniforms.maximumLightLayerCount {
                if let layerTexture = resolveMap(layerReference, stats: &stats) {
                    add(layerTexture, index: Self.lightLayerTextureBaseSlot + 1 + offset)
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
            normalTextureIsTwoChannel: normalTexture.map(TextureLoader.isTwoChannelNormalSource) ?? false,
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
            subsurfaceColor: material.surface.subsurfaceColor,
            subsurfaceRadius: material.surface.subsurfaceRadius,
            opacityThreshold: material.surface.opacityThreshold,
            blendMode: material.surface.blendMode,
            hasOpacityTexture: opacityTexture != nil,
            hasSubsurfaceTexture: subsurfaceTexture != nil
        )
        // `anisotropy.w`: the texture mapping `f_main` lays the maps on with.
        uniforms.anisotropy.w = Float(material.textureMapping.rawValue)
        // `emissionTextureOptions.w`: how rough the diffuse reflection is (Oren-Nayar), 0 for Lambert.
        uniforms.emissionTextureOptions.w = material.diffuseRoughness
        return MetalPreparedMaterial(kind: .texture, uniforms: uniforms, maps: maps)
    }

    private func bindPortalBackdropMaterial(
        _ material: RasterPortalBackdropMaterialSnapshot,
        usage: RenderPipelineBindingUsage,
        state: MetalEncoderStateCache,
        encoder: MTLRenderCommandEncoder,
        stats: inout RendererStats
    ) {
        sanitizeStandardMaterialTextureSlots(state: state, encoder: encoder, usage: usage, claimsSlots: true)
        let layer0Reference = material.layers.indices.contains(0) ? material.layers[0].texture : nil
        let layer1Reference = material.layers.indices.contains(1) ? material.layers[1].texture : nil
        let layer0Texture = resolveMap(layer0Reference, stats: &stats)
        let layer1Texture = resolveMap(layer1Reference, stats: &stats)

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
        setMaterialUniforms(&uniforms, encoder: encoder)
    }

    /// Binds a host shader material for the slots its pipeline reads (``RenderPipelineBindingUsage``,
    /// from build-time reflection). A surface shader (`ATOMIC_SURFACE_LIGHTING_BINDINGS`) reads the
    /// fallback `MaterialUniforms` and the standard material slots like `f_main`; a procedural fragment
    /// reads its parameter block alone, and every slot it does not read stays unbound — the debug
    /// layer reports each bound-but-unread slot, and the engine gates on zero of them.
    private func bindShaderMaterial(
        _ material: RasterShaderMaterialSnapshot,
        usage: RenderPipelineBindingUsage,
        inputLayout: ShaderMaterialInputLayout?,
        state: MetalEncoderStateCache,
        encoder: MTLRenderCommandEncoder,
        stats: inout RendererStats
    ) {
        let prepared = prepareShaderMaterial(material, usage: usage, inputLayout: inputLayout, stats: &stats)
        bind(prepared, usage: usage, inputLayout: inputLayout, state: state, encoder: encoder)
    }

    /// Decodes a shader material's fallback uniforms, resolves the maps of the custom slots `usage` reads and fills the
    /// named inputs of `inputLayout`. Slots the fragment never reads are left alone, and their maps are never resolved
    /// (no upload for a map nothing samples).
    private func prepareShaderMaterial(
        _ material: RasterShaderMaterialSnapshot,
        usage: RenderPipelineBindingUsage,
        inputLayout: ShaderMaterialInputLayout?,
        stats: inout RendererStats
    ) -> MetalPreparedMaterial {
        // The cutout channel is inert for shader materials (see
        // `RasterMaterialSnapshot.rasterOpacityThreshold`): the depth/shadow/velocity passes never
        // route them to a cutout pipeline, so the colour pass must not alpha-test them either.
        var uniforms = Self.makeSurfaceUniforms(for: material.fallback)
        uniforms.alphaMask = .zero
        let resolvedSlots = Self.customTextureSlots(readBy: usage)
        var maps: [MetalPreparedMaterial.Map] = []
        for (slot, reference) in material.textures.prefix(ShaderMaterial.maximumTextureCount).enumerated()
        where resolvedSlots & (1 << slot) != 0 {
            if let texture = resolveMap(reference, stats: &stats) {
                maps.append(MetalPreparedMaterial.Map(index: Self.customTextureBaseSlot + slot, texture: texture))
            }
        }
        let inputs = inputLayout.map { layout in
            inputWriter.block(for: material.inputs, layout: layout, shaderID: material.shaderID) {
                resolveMap($0, stats: &stats)
            }
        }
        return MetalPreparedMaterial(
            kind: .shader(parameters: material.parameters, resolvedSlots: resolvedSlots, inputs: inputs),
            uniforms: uniforms, maps: maps)
    }

    /// The custom texture slots (bit `n` for slot `customTextureBaseSlot + n`) whose maps `usage` reads.
    private static func customTextureSlots(readBy usage: RenderPipelineBindingUsage) -> UInt32 {
        var slots: UInt32 = 0
        for slot in 0..<ShaderMaterial.maximumTextureCount
        where usage.readsFragmentTexture(customTextureBaseSlot + slot) {
            slots |= 1 << slot
        }
        return slots
    }

    private func bindDefaultMaterial(
        usage: RenderPipelineBindingUsage,
        state: MetalEncoderStateCache,
        encoder: MTLRenderCommandEncoder
    ) {
        sanitizeStandardMaterialTextureSlots(state: state, encoder: encoder, usage: usage, claimsSlots: true)
        var uniforms = MaterialUniforms.surface()
        setMaterialUniforms(&uniforms, encoder: encoder)
    }
}
