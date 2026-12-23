import Metal

/// Per-encoder cache of the last-encoded render state, so per-item draw loops skip state the
/// encoder already holds.
///
/// Metal flags redundant state sets as API-validation performance warnings, and in loops over
/// hundreds of items the redundant calls also cost real driver time. The forward path routes its
/// pipeline/cull/fill-mode/depth-bias/fragment-texture sets through this cache; anything not routed here
/// (viewports, depth-stencil states, buffers, bytes) is either set once per pass or carries
/// per-draw payloads, so caching it would buy nothing.
///
/// One instance tracks exactly one `MTLRenderCommandEncoder` lifetime. `begin(_:)` must be called
/// when a pass starts encoding into a fresh encoder; as a safety net, every setter re-checks the
/// encoder identity and resets the cache if it doesn't match, so a missed `begin` degrades to
/// "no dedupe" rather than to skipped state on a new encoder.
final class MetalEncoderStateCache {
    /// Fragment texture slots tracked for dedupe. Slots at or above this index are set through
    /// unconditionally (none exist in the forward path today).
    private static let trackedFragmentSlots = 32

    /// Vertex buffer slots tracked for dedupe. The forward draw loop binds the mesh vertex buffer
    /// (0) and the shared instance-uniform buffer (2); the latter is identical for every instanced
    /// draw in a pass, so deduping collapses ~1,600 redundant `setVertexBuffer` calls to one.
    private static let trackedVertexSlots = 4

    private var encoderID: ObjectIdentifier?
    private var pipelineID: ObjectIdentifier?
    private var cullMode: MTLCullMode?
    private var fillMode: MTLTriangleFillMode?
    private var depthBias = MeshDepthBias.none
    private var depthStencilID: ObjectIdentifier?
    /// Fragment sampler slot 0, the material-texture sampler; switched per draw by texture filtering.
    private var fragmentSampler0ID: ObjectIdentifier?
    /// Outer `nil` = slot untouched on this encoder; inner value = identity of the bound texture
    /// (`.some(nil)` after an explicit nil bind).
    private var fragmentTextures = [ObjectIdentifier??](repeating: nil, count: trackedFragmentSlots)
    /// Bound vertex-buffer identity + offset per tracked slot (`nil` = slot untouched this encoder).
    private var vertexBuffers = [(id: ObjectIdentifier, offset: Int)?](repeating: nil, count: trackedVertexSlots)
    private var hasSanitizedStandardMaterialSlots = false
    /// Material texture slots a partial sanitize has already laid on this encoder, one bit a slot.
    private var sanitizedMaterialSlots: UInt64 = 0
    /// When set (by a pass whose fragment shader consumes no material textures — the SSR G-buffer
    /// prepass), `setFragmentTexture` becomes a no-op: the pipeline would never sample the slot,
    /// and every bind would be an unused-binding validation warning. Reset by `begin(_:)`.
    var suppressFragmentTextures = false

    /// Last basic-material snapshot bound on the current encoder and the `MaterialUniforms` it decoded
    /// to. Lets ``MetalMaterialBinder`` reuse the decode across a material-contiguous run of draws.
    /// Reset by ``begin(_:)`` with the rest of the encoder state.
    private var lastBasicMaterial: RenderBasicMaterialSnapshot?
    private var lastBasicMaterialUniforms: MaterialUniforms?
    /// Materials already prepared for binding on the current encoder, by their frame capture
    /// (``RasterMaterialBox``): their maps resolved and their uniforms decoded once, not once a draw.
    /// The frame snapshot keeps every box alive while its passes encode, so an identity cannot be
    /// reused within one encoder. Reset by ``begin(_:)`` with the rest of the encoder state.
    private var preparedMaterials: [ObjectIdentifier: MetalPreparedMaterial] = [:]
    /// The texture cache generation read once for the current encoder (``textureGeneration(of:on:)``).
    private var textureGeneration: UInt64?
    /// The block of named shader-material inputs bound on the current encoder.
    private var boundInputBlock: ShaderMaterialInputBlock?
    /// The input blocks whose textures the current encoder has been told about. ``inputHold`` keeps them alive,
    /// so an identity is not reused within one encoder.
    private var residentInputBlocks: Set<ObjectIdentifier> = []
    /// Keeps the drawn input blocks until the GPU has finished; made with the first block.
    private var inputHold: ShaderMaterialInputHold?
    /// The command buffer of the current encoder, which the frame owns.
    private weak var commandBuffer: MTLCommandBuffer?

    /// Starts tracking a fresh encoder, dropping all cached state.
    ///
    /// - Parameter commandBuffer: the buffer `encoder` records into. An encoder that draws shader materials with
    ///   named inputs needs it, to keep their textures alive until the GPU has finished.
    func begin(_ encoder: MTLRenderCommandEncoder, commandBuffer: MTLCommandBuffer? = nil) {
        self.commandBuffer = commandBuffer
        boundInputBlock = nil
        residentInputBlocks.removeAll(keepingCapacity: true)
        inputHold = nil
        encoderID = ObjectIdentifier(encoder)
        pipelineID = nil
        // Seed the fixed-function state with the fresh encoder's DEFAULTS (fill .fill, cull .none):
        // encoding the default value onto a fresh encoder is itself a redundant-state validation
        // warning (feature-sweep debug-view finding), so the first set of a default must dedupe
        // like any other repeat.
        cullMode = MTLCullMode.none
        fillMode = .fill
        depthBias = .none
        depthStencilID = nil
        fragmentSampler0ID = nil
        for index in fragmentTextures.indices {
            fragmentTextures[index] = nil
        }
        for index in vertexBuffers.indices {
            vertexBuffers[index] = nil
        }
        hasSanitizedStandardMaterialSlots = false
        sanitizedMaterialSlots = 0
        suppressFragmentTextures = false
        lastBasicMaterial = nil
        lastBasicMaterialUniforms = nil
        preparedMaterials.removeAll(keepingCapacity: true)
        textureGeneration = nil
    }

    /// `cache`'s ``MetalResourceCache/textureContentGeneration``, read once per encoder rather than per
    /// draw. Textures that load while the encoder draws only make later frames prepare once more.
    func textureGeneration(of cache: MetalResourceCache, on encoder: MTLRenderCommandEncoder) -> UInt64 {
        reuseOrBegin(encoder)
        if let textureGeneration { return textureGeneration }
        let generation = cache.textureContentGeneration
        textureGeneration = generation
        return generation
    }

    /// Binds a vertex buffer, skipping the call when the same buffer+offset is already bound at
    /// `index` on this encoder. Untracked indices (≥ `trackedVertexSlots`) always bind through.
    func setVertexBuffer(_ buffer: MTLBuffer, offset: Int, index: Int, on encoder: MTLRenderCommandEncoder) {
        reuseOrBegin(encoder)
        guard index >= 0, index < Self.trackedVertexSlots else {
            encoder.setVertexBuffer(buffer, offset: offset, index: index)
            return
        }
        let entry = (id: ObjectIdentifier(buffer), offset: offset)
        if let existing = vertexBuffers[index], existing == entry { return }
        vertexBuffers[index] = entry
        encoder.setVertexBuffer(buffer, offset: offset, index: index)
    }

    /// Invalidates the tracked vertex-buffer slot at `index` (e.g. after a `setVertexBytes` at the
    /// same index, which replaces the binding out of band).
    func invalidateVertexBuffer(index: Int) {
        guard index >= 0, index < Self.trackedVertexSlots else { return }
        vertexBuffers[index] = nil
    }

    /// One-shot claim used by the material binder to lay placeholder textures over the standard
    /// material slots once per encoder instead of once per draw.
    func claimStandardMaterialSanitize(on encoder: MTLRenderCommandEncoder) -> Bool {
        reuseOrBegin(encoder)
        if hasSanitizedStandardMaterialSlots { return false }
        hasSanitizedStandardMaterialSlots = true
        return true
    }

    /// The slots of `wanted` (one bit a slot) no stock draw has laid placeholders over on `encoder` yet;
    /// claims them. The once-per-encoder claim of a pipeline that reads only some slots.
    func claimMaterialSlots(_ wanted: UInt64, on encoder: MTLRenderCommandEncoder) -> UInt64 {
        reuseOrBegin(encoder)
        if hasSanitizedStandardMaterialSlots { return 0 }
        let pending = wanted & ~sanitizedMaterialSlots
        sanitizedMaterialSlots |= pending
        return pending
    }

    /// Whether the once-per-encoder standard-slot sanitize has already run on `encoder` — every
    /// standard material slot then holds a 2D texture, so a partial (per-slot) sanitize for a shader
    /// material that reads only some of them has nothing left to make type-safe.
    func hasSanitizedStandardMaterialSlots(on encoder: MTLRenderCommandEncoder) -> Bool {
        reuseOrBegin(encoder)
        return hasSanitizedStandardMaterialSlots
    }

    /// Returns the cached decoded uniforms for `material` if it is byte-for-byte the last basic
    /// material bound on this encoder, else `nil`. A cheap `Equatable` compare (~value fields) that
    /// avoids re-running the material's sRGB->linear colour decode on every draw of a run.
    func cachedBasicMaterialUniforms(for material: RenderBasicMaterialSnapshot) -> MaterialUniforms? {
        guard let last = lastBasicMaterial, last == material else { return nil }
        return lastBasicMaterialUniforms
    }

    /// Records the decoded uniforms for `material` so the next draw of the same material reuses them.
    func storeBasicMaterialUniforms(_ uniforms: MaterialUniforms, for material: RenderBasicMaterialSnapshot) {
        lastBasicMaterial = material
        lastBasicMaterialUniforms = uniforms
    }

    /// The binding of `material` prepared earlier on `encoder`, if any.
    func preparedMaterial(_ material: RasterMaterialBox, on encoder: MTLRenderCommandEncoder) -> MetalPreparedMaterial? {
        reuseOrBegin(encoder)
        return preparedMaterials[ObjectIdentifier(material)]
    }

    /// Keeps the prepared binding of `material` for the rest of the current encoder.
    func storePreparedMaterial(_ prepared: MetalPreparedMaterial, for material: RasterMaterialBox) {
        preparedMaterials[ObjectIdentifier(material)] = prepared
    }

    func setRenderPipelineState(_ pipeline: MTLRenderPipelineState, on encoder: MTLRenderCommandEncoder) {
        reuseOrBegin(encoder)
        let id = ObjectIdentifier(pipeline)
        guard pipelineID != id else { return }
        pipelineID = id
        encoder.setRenderPipelineState(pipeline)
    }

    func setCullMode(_ mode: MTLCullMode, on encoder: MTLRenderCommandEncoder) {
        reuseOrBegin(encoder)
        guard cullMode != mode else { return }
        cullMode = mode
        encoder.setCullMode(mode)
    }

    func setTriangleFillMode(_ mode: MTLTriangleFillMode, on encoder: MTLRenderCommandEncoder) {
        reuseOrBegin(encoder)
        guard fillMode != mode else { return }
        fillMode = mode
        encoder.setTriangleFillMode(mode)
    }

    /// Sets the rasterizer depth offset for the next draws, skipping a repeat of the current one. A
    /// fresh encoder starts unbiased, so unbiased draws never encode the call.
    func setDepthBias(_ bias: MeshDepthBias, on encoder: MTLRenderCommandEncoder) {
        reuseOrBegin(encoder)
        // Every zero-offset bias encodes the same state, whatever its clamp.
        let bias = bias.isNone ? .none : bias
        guard depthBias != bias else { return }
        depthBias = bias
        bias.encode(on: encoder)
    }

    func setDepthStencilState(_ state: MTLDepthStencilState?, on encoder: MTLRenderCommandEncoder) {
        reuseOrBegin(encoder)
        let id = state.map(ObjectIdentifier.init)
        if depthStencilID == id, id != nil { return }
        depthStencilID = id
        encoder.setDepthStencilState(state)
    }

    /// The textures bound on the tracked fragment slots of the current encoder, for tests that check which
    /// allocation a binding replayed.
    var boundFragmentTextures: [ObjectIdentifier] {
        fragmentTextures.compactMap { $0 ?? nil }
    }

    /// How many blocks of named inputs the current encoder has made resident, for tests that check it happens once
    /// per block rather than per draw.
    var residentInputBlockCount: Int { residentInputBlocks.count }

    /// The block of named inputs bound last on the current encoder, for tests that check how long it lives.
    var lastInputBlock: ShaderMaterialInputBlock? { boundInputBlock }

    func setFragmentTexture(_ texture: MTLTexture?, index: Int, on encoder: MTLRenderCommandEncoder) {
        reuseOrBegin(encoder)
        if suppressFragmentTextures { return }
        guard index < Self.trackedFragmentSlots else {
            encoder.setFragmentTexture(texture, index: index)
            return
        }
        let id = texture.map(ObjectIdentifier.init)
        if case .some(let cached) = fragmentTextures[index], cached == id { return }
        fragmentTextures[index] = .some(id)
        encoder.setFragmentTexture(texture, index: index)
    }

    /// Binds a shader material's named inputs, skipping a repeat of the bound block.
    ///
    /// The first bind of a block on an encoder also makes its textures resident and holds them until the command
    /// buffer completes. That costs a hundred times more than the bytes, so later draws must not repeat it.
    func setFragmentInputs(_ block: ShaderMaterialInputBlock, on encoder: MTLRenderCommandEncoder) {
        reuseOrBegin(encoder)
        if boundInputBlock === block { return }
        boundInputBlock = block

        if !block.textures.isEmpty, residentInputBlocks.insert(ObjectIdentifier(block)).inserted {
            encoder.useResources(block.textures, usage: .read, stages: .fragment)
            holdUntilCompleted(block)
        }
        encoder.setFragmentBytes(block.bytes, length: block.bytes.count, index: ShaderMaterialInputLayout.bufferIndex)
    }

    private func holdUntilCompleted(_ block: ShaderMaterialInputBlock) {
        guard let commandBuffer else {
            assertionFailure("An encoder that draws named shader-material inputs must begin with its command buffer")
            return
        }
        let hold = inputHold ?? ShaderMaterialInputHold(until: commandBuffer)
        inputHold = hold
        hold.add(block)
    }

    /// Binds the material-texture sampler at fragment slot 0, skipping a repeat of the bound one.
    /// Suppressed with the fragment textures (passes whose fragments read no material maps).
    func setMaterialTextureSampler(_ sampler: MTLSamplerState, on encoder: MTLRenderCommandEncoder) {
        reuseOrBegin(encoder)
        if suppressFragmentTextures { return }
        let id = ObjectIdentifier(sampler)
        if fragmentSampler0ID == id { return }
        fragmentSampler0ID = id
        encoder.setFragmentSamplerState(sampler, index: 0)
    }

    private func reuseOrBegin(_ encoder: MTLRenderCommandEncoder) {
        if encoderID != ObjectIdentifier(encoder) {
            begin(encoder)
        }
    }
}
