import Metal
import simd

/// Snapshot-only draw submission for the forward pass (extracted from `MetalForwardRenderPass`):
///  per-item mesh draws, the opaque/transparent/reduced main-layer split
/// and back-to-front transparent sort, render-layer ranges, the foreground-layer encode, and the
/// section-cut opaque grouping + cap pass. Owns the reusable split buckets so no per-frame layer
/// arrays are allocated.
///
/// `@unchecked Sendable` under the same discipline as `MetalForwardRenderPass`: all mutation
/// happens on the frame encoding path (main thread or render worker, never both concurrently for
/// one frame).
final class MetalForwardDrawEncoder: @unchecked Sendable {
    /// Whether draws bind fragment-stage frame/material resources. The SSR G-buffer prepass reuses
    /// the forward encoding with a fragment shader that consumes only MaterialUniforms — set false
    /// there so unused fragment binds never reach the encoder (validation-clean under the sweep).
    var bindsFragmentResources = true
    private let materialBinder: MetalMaterialBinder
    private let resourceCache: MetalResourceCache
    private let pipelines: MetalForwardPipelineStore

    /// Last-encoded state for the pass encoder currently being filled. The owning pass calls
    /// `encoderState.begin(_:)` when it starts a fresh encoder; every pipeline/cull/fill-mode/
    /// fragment-texture set below goes through it so per-item loops don't re-encode current state.
    let encoderState = MetalEncoderStateCache()

    /// Reusable main-layer split buckets, rewritten by `splitMainItemSnapshots` each encode. These
    /// hold hot POD items only; their `coldIndex` reaches the frame's cold material array at draw time.
    private(set) var opaqueMainItemSnapshots: [RasterRenderItemHot] = []
    private(set) var transparentMainItemSnapshots: [RasterRenderItemHot] = []
    /// Transparent main items flagged for reduced-resolution rendering, split out of
    /// `transparentMainItemSnapshots` only when `separateReducedResolution` is set for the pass.
    private(set) var reducedResolutionMainItemSnapshots: [RasterRenderItemHot] = []
    /// Opaque main items split by clip participation for the section-cut path (opted-out/background
    /// meshes render whole). Reused across frames like the other split buffers.
    private var clipParticipatingOpaqueItems: [RasterRenderItemHot] = []
    private var clipExemptOpaqueItems: [RasterRenderItemHot] = []

    /// The plane equation captured at the start of the current forward pass, restored by
    /// ``bindClipPlane(enabled:into:encoder:)`` when re-enabling the cut after a whole-mesh group.
    var activeClipPlaneEquation: SIMD4<Float> = .zero

    init(materialBinder: MetalMaterialBinder, resourceCache: MetalResourceCache, pipelines: MetalForwardPipelineStore) {
        self.materialBinder = materialBinder
        self.resourceCache = resourceCache
        self.pipelines = pipelines
    }

    enum ShaderPipelineMode {
        case opaque
        case alphaBlend
        /// In a weighted-OIT transparent pass: use the shader's OIT pipeline if it registered one, else
        /// keep the base `f_main_oit` fallback (so the draw still composites).
        case weightedOIT
        case disabled

        var isBlendingEnabled: Bool {
            switch self {
            case .alphaBlend: return true
            case .opaque, .weightedOIT, .disabled: return false
            }
        }
    }

    struct RenderLayerRanges {
        var background: Range<Int>
        var main: Range<Int>
        var foreground: Range<Int>
    }

    func layerRanges(for items: [RasterRenderItemHot]) -> RenderLayerRanges {
        let firstMainOrLater = items.firstIndex { $0.renderLayer.rawValue >= MeshRenderLayer.main.rawValue }
            ?? items.endIndex
        let firstForeground = items[firstMainOrLater...].firstIndex { $0.renderLayer == .foreground }
            ?? items.endIndex
        return RenderLayerRanges(
            background: items.startIndex..<firstMainOrLater,
            main: firstMainOrLater..<firstForeground,
            foreground: firstForeground..<items.endIndex
        )
    }

    func isRasterTransparent(_ item: RasterRenderItemHot) -> Bool {
        item.rasterTransmission > 0.001
    }

    /// A transparent shader material flagged for reduced-resolution rendering at `scale < 1`.
    func isReducedResolutionTransparent(_ item: RasterRenderItemHot) -> Bool {
        item.reducesResolution
    }

    func isRasterShaderAlphaBlendWithoutOIT(_ cold: RasterRenderItemCold) -> Bool {
        guard case .shader(let material) = cold.material, material.rasterBlendMode == .alphaBlend else {
            return false
        }
        return !pipelines.hasShaderMaterialOITFragment(shaderID: material.shaderID)
    }

    func splitMainItemSnapshots(
        _ items: ArraySlice<RasterRenderItemHot>,
        cameraPosition: SIMD4<Float>,
        separateReducedResolution: Bool = false
    ) {
        opaqueMainItemSnapshots.removeAll(keepingCapacity: true)
        transparentMainItemSnapshots.removeAll(keepingCapacity: true)
        reducedResolutionMainItemSnapshots.removeAll(keepingCapacity: true)

        for item in items {
            if isRasterTransparent(item) {
                if separateReducedResolution && isReducedResolutionTransparent(item) {
                    reducedResolutionMainItemSnapshots.append(item)
                } else {
                    transparentMainItemSnapshots.append(item)
                }
            } else {
                opaqueMainItemSnapshots.append(item)
            }
        }

        guard transparentMainItemSnapshots.count > 1 else { return }
        let camera = Vector3(cameraPosition.x, cameraPosition.y, cameraPosition.z)
        transparentMainItemSnapshots.sort { lhs, rhs in
            let lhsDistance = distanceSquared(from: camera, to: lhs)
            let rhsDistance = distanceSquared(from: camera, to: rhs)
            if lhsDistance != rhsDistance {
                return lhsDistance > rhsDistance
            }
            return lhs.traversalIndex < rhs.traversalIndex
        }
    }

    private func distanceSquared(from camera: Vector3, to item: RasterRenderItemHot) -> Float {
        let center = item.worldBounds?.center ?? transformPoint(Vector3(0, 0, 0), by: item.worldMatrix)
        let delta = center - camera
        return Vector3.dot(delta, delta)
    }

    private func transformPoint(_ point: Vector3, by matrix: Matrix4x4) -> Vector3 {
        let transformed = matrix * Vector4(point.x, point.y, point.z, 1)
        return Vector3(transformed.x, transformed.y, transformed.z)
    }

    // MARK: - Draw submission

    func drawRenderItemSnapshots(_ items: ArraySlice<RasterRenderItemHot>,
                                 cold: [RasterRenderItemCold],
                                 encoder: MTLRenderCommandEncoder,
                                 stats: inout RendererStats,
                                 basePipeline: MTLRenderPipelineState? = nil,
                                 shaderPipelineMode: ShaderPipelineMode = .opaque,
                                 sampleCount: Int = 1,
                                 shaderColorFormat: MTLPixelFormat? = nil,
                                 bindsMaterial: Bool = true) {
        for item in items {
            drawMesh(
                item: item,
                cold: cold,
                encoder: encoder,
                stats: &stats,
                basePipeline: basePipeline,
                shaderPipelineMode: shaderPipelineMode,
                sampleCount: sampleCount,
                shaderColorFormat: shaderColorFormat,
                bindsMaterial: bindsMaterial
            )
        }
    }

    func drawRenderItemSnapshots(_ items: [RasterRenderItemHot],
                                 cold: [RasterRenderItemCold],
                                 encoder: MTLRenderCommandEncoder,
                                 stats: inout RendererStats,
                                 basePipeline: MTLRenderPipelineState? = nil,
                                 shaderPipelineMode: ShaderPipelineMode = .opaque,
                                 sampleCount: Int = 1,
                                 shaderColorFormat: MTLPixelFormat? = nil,
                                 bindsMaterial: Bool = true) {
        for item in items {
            drawMesh(
                item: item,
                cold: cold,
                encoder: encoder,
                stats: &stats,
                basePipeline: basePipeline,
                shaderPipelineMode: shaderPipelineMode,
                sampleCount: sampleCount,
                shaderColorFormat: shaderColorFormat,
                bindsMaterial: bindsMaterial
            )
        }
    }

    func drawForegroundItemSnapshots(
        _ items: ArraySlice<RasterRenderItemHot>,
        cold: [RasterRenderItemCold],
        frameUniforms: GPUFrameUniforms,
        pipeline: MTLRenderPipelineState,
        transparentPipeline: MTLRenderPipelineState?,
        encoder: MTLRenderCommandEncoder,
        stats: inout RendererStats,
        options: MetalForwardRenderPass.RenderOptions,
        sampleCount: Int,
        usesWeightedOIT: Bool
    ) {
        guard !items.isEmpty else { return }
        var uniformBytes = frameUniforms
        encoderState.setRenderPipelineState(pipeline, on: encoder)
        encoderState.setTriangleFillMode(options.isWireframeModeEnabled ? .lines : .fill, on: encoder)
        encoder.setVertexBytes(&uniformBytes, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)
        if bindsFragmentResources {
            encoder.setFragmentBytes(&uniformBytes, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)
        }
        splitMainItemSnapshots(items, cameraPosition: frameUniforms.cameraPositionAndTime)

        switch options.foregroundLayer.depthMode {
        case .clearDepthBeforeLayer:
            encoderState.setDepthStencilState(pipelines.depthState, on: encoder)
        case .alwaysPassNoDepthWrite:
            encoderState.setDepthStencilState(pipelines.depthAlwaysReadOnlyState, on: encoder)
        }
        drawRenderItemSnapshots(
            opaqueMainItemSnapshots,
            cold: cold,
            encoder: encoder,
            stats: &stats,
            basePipeline: pipeline,
            sampleCount: sampleCount
        )

        guard !transparentMainItemSnapshots.isEmpty, let transparentPipeline else { return }
        encoderState.setRenderPipelineState(transparentPipeline, on: encoder)
        encoder.setVertexBytes(&uniformBytes, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)
        if bindsFragmentResources {
            encoder.setFragmentBytes(&uniformBytes, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)
        }
        switch options.foregroundLayer.depthMode {
        case .clearDepthBeforeLayer:
            encoderState.setDepthStencilState(pipelines.depthReadOnlyState, on: encoder)
        case .alwaysPassNoDepthWrite:
            encoderState.setDepthStencilState(pipelines.depthAlwaysReadOnlyState, on: encoder)
        }
        drawRenderItemSnapshots(
            transparentMainItemSnapshots,
            cold: cold,
            encoder: encoder,
            stats: &stats,
            basePipeline: transparentPipeline,
            shaderPipelineMode: usesWeightedOIT ? .weightedOIT : .alphaBlend,
            sampleCount: usesWeightedOIT ? 1 : sampleCount
        )
    }

    func drawOpaqueMainItemSnapshots(_ items: [RasterRenderItemHot],
                                     cold: [RasterRenderItemCold],
                                     culledObjectIDs: Set<UInt64>?,
                                     encoder: MTLRenderCommandEncoder,
                                     stats: inout RendererStats,
                                     basePipeline: MTLRenderPipelineState,
                                     sampleCount: Int,
                                     shaderColorFormat: MTLPixelFormat? = nil) {
        guard let culledObjectIDs, !culledObjectIDs.isEmpty else {
            drawRenderItemSnapshots(
                items,
                cold: cold,
                encoder: encoder,
                stats: &stats,
                basePipeline: basePipeline,
                sampleCount: sampleCount,
                shaderColorFormat: shaderColorFormat
            )
            return
        }
        for item in items {
            if culledObjectIDs.contains(item.visibilityObjectID) {
                stats.hizCulledDrawCount += 1
                continue
            }
            drawMesh(
                item: item,
                cold: cold,
                encoder: encoder,
                stats: &stats,
                basePipeline: basePipeline,
                sampleCount: sampleCount,
                shaderColorFormat: shaderColorFormat
            )
        }
    }

    /// Section-cut opaque main layer: draws opted-out opaque meshes whole (clip disabled), the
    /// remaining opaque meshes cut (clip enabled), then fills the exposed cut faces with the cap pass.
    /// Only called when a clip plane is active; the no-clip path stays on the single-group draw above,
    /// so a clip-free scene is byte-identical.
    func encodeClippedOpaqueMainItems(
        frameUniforms: inout GPUFrameUniforms,
        cold: [RasterRenderItemCold],
        pipeline: MTLRenderPipelineState,
        encoder: MTLRenderCommandEncoder,
        stats: inout RendererStats,
        sampleCount: Int,
        hiZCulledObjectIDs: Set<UInt64>?,
        shaderColorFormat: MTLPixelFormat? = nil
    ) {
        clipParticipatingOpaqueItems.removeAll(keepingCapacity: true)
        clipExemptOpaqueItems.removeAll(keepingCapacity: true)
        for item in opaqueMainItemSnapshots {
            // Background never reaches the main layer, so only the per-node opt-out matters here.
            if item.ignoresClipPlane {
                clipExemptOpaqueItems.append(item)
            } else {
                clipParticipatingOpaqueItems.append(item)
            }
        }

        // Cut geometry first, with the plane active (base bind already uploaded it).
        drawOpaqueMainItemSnapshots(
            clipParticipatingOpaqueItems,
            cold: cold,
            culledObjectIDs: hiZCulledObjectIDs,
            encoder: encoder,
            stats: &stats,
            basePipeline: pipeline,
            sampleCount: sampleCount,
            shaderColorFormat: shaderColorFormat
        )

        // Opted-out meshes render whole: disable the cut for their draw, then restore it.
        if !clipExemptOpaqueItems.isEmpty {
            bindClipPlane(enabled: false, into: &frameUniforms, encoder: encoder)
            encoderState.setRenderPipelineState(pipeline, on: encoder)
            drawOpaqueMainItemSnapshots(
                clipExemptOpaqueItems,
                cold: cold,
                culledObjectIDs: hiZCulledObjectIDs,
                encoder: encoder,
                stats: &stats,
                basePipeline: pipeline,
                sampleCount: sampleCount,
                shaderColorFormat: shaderColorFormat
            )
            bindClipPlane(enabled: true, into: &frameUniforms, encoder: encoder)
        }

        // Fill the exposed cut faces of the participating (closed) meshes.
        encodeClipCapPass(
            items: clipParticipatingOpaqueItems,
            frameUniforms: frameUniforms,
            encoder: encoder,
            stats: &stats,
            sampleCount: sampleCount,
            hiZCulledObjectIDs: hiZCulledObjectIDs,
            shaderColorFormat: shaderColorFormat
        )

        // Restore the standard forward pipeline for any layers drawn after the opaque block.
        encoderState.setRenderPipelineState(pipeline, on: encoder)
    }

    /// Draws the cap fill for `items` with front-face culling and `f_clip_cap`, filling the interior
    /// back-faces that the forward cut exposed so a sliced closed mesh reads as solid. The cap draw
    /// reads only hot geometry, so it needs no cold material lookup.
    private func encodeClipCapPass(
        items: [RasterRenderItemHot],
        frameUniforms: GPUFrameUniforms,
        encoder: MTLRenderCommandEncoder,
        stats: inout RendererStats,
        sampleCount: Int,
        hiZCulledObjectIDs: Set<UInt64>?,
        shaderColorFormat: MTLPixelFormat? = nil
    ) {
        guard !items.isEmpty,
              let capPipeline = pipelines.clipCapPipeline(sampleCount: sampleCount, colorFormat: shaderColorFormat) else { return }
        var frame = frameUniforms
        encoderState.setRenderPipelineState(capPipeline, on: encoder)
        encoderState.setCullMode(.front, on: encoder) // draw only interior back-faces; their fronts were cut away
        encoderState.setDepthStencilState(pipelines.depthState, on: encoder)
        encoder.setVertexBytes(&frame, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)
        if bindsFragmentResources {
            encoder.setFragmentBytes(&frame, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)
        }

        for item in items {
            if let hiZCulledObjectIDs, hiZCulledObjectIDs.contains(item.visibilityObjectID) { continue }
            guard item.vertexCount > 0,
                  let buffers = resourceCache.cachedBuffers(for: item.mesh) else { continue }
            var drawUniforms = GPUDrawUniforms(
                model: item.worldMatrix.metalSIMD,
                normalMatrix: item.normalMatrix,
                clipControl: SIMD4<Float>(1, 1, 0, 0)
            )
            encoder.setVertexBytes(&drawUniforms, length: MemoryLayout<GPUDrawUniforms>.stride, index: 2)
            encoder.setVertexBuffer(buffers.vertexBuffer, offset: 0, index: 0)
            if let indexBuffer = buffers.indexBuffer {
                encoder.drawIndexedPrimitives(
                    type: .triangle, indexCount: buffers.indexCount, indexType: .uint32,
                    indexBuffer: indexBuffer, indexBufferOffset: 0)
            } else {
                encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: buffers.vertexCount)
            }
            stats.drawCallCount += 1
        }
        encoderState.setCullMode(.back, on: encoder)
    }

    /// Patches the frame uniform's section-cut plane on or off and rebinds it. `enabled == false`
    /// zeroes the plane so the fragment keep-test always passes (the mesh renders whole); the cap flag
    /// is preserved so it is not consulted here (the cap pass binds its own frame copy).
    func bindClipPlane(enabled: Bool, into frameUniforms: inout GPUFrameUniforms, encoder: MTLRenderCommandEncoder) {
        frameUniforms.clipPlane = enabled ? activeClipPlaneEquation : .zero
        encoder.setVertexBytes(&frameUniforms, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)
        if bindsFragmentResources {
            encoder.setFragmentBytes(&frameUniforms, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)
        }
    }

    private func drawMesh(
        item: RasterRenderItemHot,
        cold: [RasterRenderItemCold],
        encoder: MTLRenderCommandEncoder,
        stats: inout RendererStats,
        basePipeline: MTLRenderPipelineState? = nil,
        shaderPipelineMode: ShaderPipelineMode = .opaque,
        sampleCount: Int = 1,
        shaderColorFormat: MTLPixelFormat? = nil,
        bindsMaterial: Bool = true
    ) {
        guard item.vertexCount > 0 else { return }

        if let basePipeline {
            encoderState.setRenderPipelineState(basePipeline, on: encoder)
        }
        encoderState.setCullMode(MetalMaterialBinder.metalCullMode(for: item.cullMode), on: encoder)
        // Reach the cold material only at bind time — and not at all for fragmentless targets (the
        // depth pre-pass): every fragment-stage bind would be dead there, and Metal validation
        // flags each one as an unused binding.
        if bindsMaterial {
            let material = cold[item.coldIndex].material
            applyShaderMaterialPipelineIfNeeded(
                material: material,
                mode: shaderPipelineMode,
                sampleCount: sampleCount,
                colorFormat: shaderColorFormat ?? pipelines.colorPixelFormat,
                encoder: encoder
            )
            materialBinder.bind(material, state: encoderState, encoder: encoder, stats: &stats)
        }

        var drawUniforms = GPUDrawUniforms(
            model: item.worldMatrix.metalSIMD,
            normalMatrix: item.normalMatrix
        )
        encoder.setVertexBytes(&drawUniforms, length: MemoryLayout<GPUDrawUniforms>.stride, index: 2)

        guard let buffers = resourceCache.cachedBuffers(for: item.mesh) else { return }
        encoder.setVertexBuffer(buffers.vertexBuffer, offset: 0, index: 0)

        if let indexBuffer = buffers.indexBuffer {
            encoder.drawIndexedPrimitives(
                type: .triangle,
                indexCount: buffers.indexCount,
                indexType: .uint32,
                indexBuffer: indexBuffer,
                indexBufferOffset: 0
            )
        } else {
            encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: buffers.vertexCount)
        }
        stats.drawCallCount += 1
        stats.drawnVertexCount += item.vertexCount
        stats.drawnTriangleCount += item.triangleCount
    }

    private func applyShaderMaterialPipelineIfNeeded(
        material: RasterMaterialSnapshot,
        mode: ShaderPipelineMode,
        sampleCount: Int,
        colorFormat: MTLPixelFormat,
        encoder: MTLRenderCommandEncoder
    ) {
        guard case .shader(let shaderMaterial) = material else { return }
        applyShaderMaterialPipeline(
            shaderID: shaderMaterial.shaderID,
            mode: mode,
            sampleCount: sampleCount,
            colorFormat: colorFormat,
            encoder: encoder
        )
    }

    private func applyShaderMaterialPipeline(
        shaderID: String,
        mode: ShaderPipelineMode,
        sampleCount: Int,
        colorFormat: MTLPixelFormat,
        encoder: MTLRenderCommandEncoder
    ) {
        switch mode {
        case .disabled:
            return
        case .weightedOIT:
            // Use the host's OIT fragment if registered; otherwise keep the base f_main_oit pipeline
            // already bound, so the transparent draw still composites (with fallback shading).
            guard let pipeline = pipelines.shaderMaterialOITPipeline(shaderID: shaderID) else {
                return
            }
            encoderState.setRenderPipelineState(pipeline, on: encoder)
        case .opaque, .alphaBlend:
            guard let pipeline = pipelines.shaderMaterialPipeline(
                shaderID: shaderID,
                colorFormat: colorFormat,
                sampleCount: max(1, sampleCount),
                isBlendingEnabled: mode.isBlendingEnabled
            ) else {
                return
            }
            encoderState.setRenderPipelineState(pipeline, on: encoder)
        }
    }
}
