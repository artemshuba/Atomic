import Metal
import simd

/// Draws world-sized, camera-facing particle billboards (``ParticleBatchSnapshot``) into the forward
/// color target during the transparent stage.
///
/// Each batch is one GPU-instanced draw of a shared quad expanded on the camera plane (see
/// `Particles.metal`). Billboards are depth-tested against the scene but never write depth, so they
/// blend over opaque geometry without occluding one another. Render pipelines are built lazily per
/// (color format, depth format, sample count, blend mode) so the same pass serves the multisampled
/// live viewport and the single-sample offscreen still path.
///
/// The pass is `nonisolated`/`@unchecked Sendable` so encoding can run on the render worker; it only
/// touches the `Sendable` snapshot batches and the thread-safe ``MetalResourceCache``.
final class MetalParticlePass: @unchecked Sendable {
    /// Documented per-frame particle-instance budget. The pass draws at most this many instances per
    /// frame across all batches; this comfortably covers the bursty worst case (a ~1024-instance
    /// explosion plus concurrent trails and impacts, ~2–4k instances) with headroom.
    ///
    /// Overflow policy is **clamp, in batch-submission order**: batches are drawn in the order the
    /// collector submitted them until the budget is reached; the instances that would exceed it are
    /// dropped (later-submitted batches lose their tail first). This is deterministic and never
    /// corrupts the frame — it degrades gracefully to a partial effect rather than crashing or
    /// reading past a buffer. The count of dropped instances is reported in
    /// ``RendererStats/particleDroppedInstanceCount``.
    static let instanceBudgetPerFrame = 8192
    /// Documented per-frame source (batch) budget. At most this many ``ParticleSource`` batches are
    /// drawn per frame; batches beyond it are dropped whole (in submission order), which also removes
    /// their instances from ``RendererStats/particleDroppedInstanceCount`` accounting since they never
    /// enter the instance budget.
    static let sourceBudgetPerFrame = 16

    private let device: MTLDevice
    private var library: MTLLibrary?
    private var depthTestedState: MTLDepthStencilState?
    private var depthAlwaysState: MTLDepthStencilState?
    private var placeholderTexture: MTLTexture?

    private struct PipelineKey: Hashable {
        var colorFormat: UInt
        var depthFormat: UInt
        var sampleCount: Int
        var additive: Bool
    }

    private let lock = NSLock()
    private var pipelineCache: [PipelineKey: MTLRenderPipelineState] = [:]

    init(device: MTLDevice) {
        self.device = device
    }

    @MainActor
    func configure(library: MTLLibrary) {
        self.library = library

        let tested = MTLDepthStencilDescriptor()
        tested.depthCompareFunction = .less
        tested.isDepthWriteEnabled = false
        depthTestedState = device.makeDepthStencilState(descriptor: tested)

        let always = MTLDepthStencilDescriptor()
        always.depthCompareFunction = .always
        always.isDepthWriteEnabled = false
        depthAlwaysState = device.makeDepthStencilState(descriptor: always)

        placeholderTexture = makePlaceholderTexture()
    }

    /// Encodes every batch into `encoder`. Call inside the forward render encoder after opaque
    /// geometry; `colorFormat`/`depthFormat`/`sampleCount` must match that encoder's attachments.
    /// Returns false for pipeline or buffer allocation failure. Documented particle budget drops
    /// remain a successful, explicitly counted degradation.
    @discardableResult
    func encode(
        batches: [ParticleBatchSnapshot],
        frameUniforms: GPUFrameUniforms,
        cameraRight: Vector3,
        cameraUp: Vector3,
        colorFormat: MTLPixelFormat,
        depthFormat: MTLPixelFormat,
        sampleCount: Int,
        resourceCache: MetalResourceCache,
        stats: inout RendererStats,
        encoder: MTLRenderCommandEncoder
    ) -> Bool {
        guard !batches.isEmpty else { return true }
        var encodedAllBatches = true

        var frame = frameUniforms
        encoder.setCullMode(.none)
        encoder.setVertexBytes(&frame, length: MemoryLayout<GPUFrameUniforms>.stride, index: 2)
        encoder.setFragmentBytes(&frame, length: MemoryLayout<GPUFrameUniforms>.stride, index: 0)

        // Per-frame capacity clamp (documented budgets; see `instanceBudgetPerFrame`/`sourceBudgetPerFrame`).
        // Batches are drawn in submission order until the source and instance budgets are reached; any
        // instances that would exceed the instance budget are dropped from the tail of the batch that
        // crosses it, and later batches are skipped whole. This never corrupts the frame — it degrades
        // to a partial effect. `particleDroppedInstanceCount` reports the shortfall.
        var remainingInstanceBudget = Self.instanceBudgetPerFrame
        var drawnBatchCount = 0
        var droppedInstanceCount = 0
        // One encode-owned allocation: later batches write disjoint ranges and cannot overwrite
        // earlier GPU readers. A subsequent encode allocates independently, including offscreen work.
        var capacity = 0
        for batch in batches {
            capacity += min(batch.instances.count, Self.instanceBudgetPerFrame - capacity)
            if capacity == Self.instanceBudgetPerFrame { break }
        }
        var instanceBuffer: MTLBuffer?
        var writtenInstanceCount = 0

        for batch in batches where !batch.instances.isEmpty {
            // Source-count clamp: drop whole batches past the budget. Their instances are considered
            // out of scope (not counted as dropped instances), matching the documented policy.
            guard drawnBatchCount < Self.sourceBudgetPerFrame else { break }
            guard remainingInstanceBudget > 0 else {
                droppedInstanceCount += batch.instances.count
                continue
            }
            guard let pipeline = pipeline(
                colorFormat: colorFormat,
                depthFormat: depthFormat,
                sampleCount: sampleCount,
                additive: batch.blendMode == .additive
            ) else {
                encodedAllBatches = false
                continue
            }

            // Clamp this batch to the remaining budget, dropping its tail if it overflows.
            let drawableCount = min(batch.instances.count, remainingInstanceBudget)
            droppedInstanceCount += batch.instances.count - drawableCount
            if instanceBuffer == nil {
                instanceBuffer = device.makeBuffer(
                    length: capacity * MemoryLayout<GPUParticleInstance>.stride, options: [])
                if instanceBuffer != nil { stats.particleBufferAllocationCount += 1 }
            }
            guard let instanceBuffer else {
                encodedAllBatches = false
                continue
            }
            let instanceOffset = writtenInstanceCount * MemoryLayout<GPUParticleInstance>.stride
            let destination = instanceBuffer.contents().advanced(by: instanceOffset)
                .bindMemory(to: GPUParticleInstance.self, capacity: drawableCount)
            for index in 0..<drawableCount {
                destination.advanced(by: index).initialize(to: Self.makeGPUInstance(batch.instances[index]))
            }
            stats.particleBufferUploadByteCount += drawableCount * MemoryLayout<GPUParticleInstance>.stride

            // `.square` is the placeholder-free fast path: a solid tinted quad that ignores any
            // texture/sprite sheet, so it never resolves or binds a texture. Every other shape keeps
            // its existing texture resolution.
            let texture = batch.shape == .square
                ? nil
                : resourceCache.resolveTexture(batch.texture, stats: &stats)
            var uniforms = GPUParticleBatchUniforms(
                cameraRight: SIMD4<Float>(cameraRight.x, cameraRight.y, cameraRight.z, 0),
                cameraUp: SIMD4<Float>(cameraUp.x, cameraUp.y, cameraUp.z, 0),
                atlas: SIMD4<Float>(
                    Float(batch.spriteSheet?.columns ?? 1),
                    Float(batch.spriteSheet?.rows ?? 1),
                    texture != nil ? 1 : 0,
                    batch.shape == .softCircle ? 1 : 0
                )
            )

            encoder.setRenderPipelineState(pipeline)
            encoder.setDepthStencilState(batch.isDepthTested ? depthTestedState : depthAlwaysState)
            encoder.setVertexBuffer(instanceBuffer, offset: instanceOffset, index: 1)
            encoder.setVertexBytes(&uniforms, length: MemoryLayout<GPUParticleBatchUniforms>.stride, index: 3)
            // Textured batches (and non-square untextured shapes) bind the resolved texture or the 1×1
            // placeholder; `.square` batches sample nothing, so no texture is bound at all.
            if let textureToBind = texture ?? (batch.shape == .square ? nil : placeholderTexture) {
                encoder.setFragmentTexture(textureToBind, index: 0)
            }
            encoder.drawPrimitives(
                type: .triangle,
                vertexStart: 0,
                vertexCount: 6,
                instanceCount: drawableCount
            )

            stats.drawCallCount += 1
            stats.particleInstanceCount += drawableCount
            remainingInstanceBudget -= drawableCount
            writtenInstanceCount += drawableCount
            drawnBatchCount += 1
        }

        stats.particleBatchCount += drawnBatchCount
        stats.particleDroppedInstanceCount += droppedInstanceCount
        return encodedAllBatches
    }

    private static func makeGPUInstance(_ instance: ParticleInstance) -> GPUParticleInstance {
        GPUParticleInstance(
            worldPositionAndSize: SIMD4<Float>(
                instance.worldPosition.x,
                instance.worldPosition.y,
                instance.worldPosition.z,
                instance.size
            ),
            colorAndAlpha: SIMD4<Float>(
                instance.color.x,
                instance.color.y,
                instance.color.z,
                instance.alpha
            ),
            params: SIMD4<Float>(instance.rotationRadians, Float(instance.spriteFrame), 0, 0)
        )
    }

    private func pipeline(
        colorFormat: MTLPixelFormat,
        depthFormat: MTLPixelFormat,
        sampleCount: Int,
        additive: Bool
    ) -> MTLRenderPipelineState? {
        let key = PipelineKey(
            colorFormat: colorFormat.rawValue,
            depthFormat: depthFormat.rawValue,
            sampleCount: sampleCount,
            additive: additive
        )
        lock.lock()
        defer { lock.unlock() }
        if let cached = pipelineCache[key] { return cached }
        guard let library,
              let vertexFunction = library.makeFunction(name: "v_particle"),
              let fragmentFunction = library.makeFunction(name: "f_particle") else {
            return nil
        }

        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexFunction = vertexFunction
        descriptor.fragmentFunction = fragmentFunction
        descriptor.rasterSampleCount = sampleCount
        descriptor.colorAttachments[0].pixelFormat = colorFormat
        descriptor.colorAttachments[0].isBlendingEnabled = true
        descriptor.colorAttachments[0].rgbBlendOperation = .add
        descriptor.colorAttachments[0].alphaBlendOperation = .add
        descriptor.colorAttachments[0].sourceRGBBlendFactor = .sourceAlpha
        descriptor.colorAttachments[0].sourceAlphaBlendFactor = .sourceAlpha
        descriptor.colorAttachments[0].destinationRGBBlendFactor = additive ? .one : .oneMinusSourceAlpha
        descriptor.colorAttachments[0].destinationAlphaBlendFactor = additive ? .one : .oneMinusSourceAlpha
        descriptor.depthAttachmentPixelFormat = depthFormat

        let state = try? device.makeRenderPipelineState(descriptor: descriptor)
        pipelineCache[key] = state
        return state
    }

    /// 1×1 opaque-white texture bound when a batch has no texture, so the fragment function always has
    /// a valid binding even though it samples only when `hasTexture` is set.
    private func makePlaceholderTexture() -> MTLTexture? {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba8Unorm, width: 1, height: 1, mipmapped: false)
        descriptor.usage = [.shaderRead]
        let texture = device.makeTexture(descriptor: descriptor)
        var pixel: [UInt8] = [255, 255, 255, 255]
        texture?.replace(
            region: MTLRegionMake2D(0, 0, 1, 1),
            mipmapLevel: 0,
            withBytes: &pixel,
            bytesPerRow: 4
        )
        return texture
    }
}
