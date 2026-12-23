// atomic-feature: renderer.draw_submission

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
    private let drawUniformRing: MetalDrawUniformRing

    /// Planner output is reused per caller-owned frame slot. Live worker frames and the dedicated
    /// offscreen slot may encode concurrently, but never mutate the same slot before GPU completion.
    private final class InstancePlanningSlot: @unchecked Sendable {
        var runs: [RasterInstanceBatchRun] = []
    }
    private let instancePlanningSlots: [InstancePlanningSlot]

    /// Immutable whole-snapshot draw-uniform binding used by every encode group in one pass call.
    /// When a clip plane is active a second, non-overlapping N-record region carries cap controls.
    struct InstanceFrameBinding {
        let ringBinding: MetalDrawUniformRing.Binding
        let capBaseInstance: Int?

        var buffer: MTLBuffer { ringBinding.buffer }
    }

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
    /// Additive main items (``SurfaceBlendMode/additive``), split out of
    /// `transparentMainItemSnapshots` only when `separateAdditive` is set: a weighted-OIT pass draws
    /// them into the scene colour on their own instead of into the OIT targets.
    private(set) var additiveMainItemSnapshots: [RasterRenderItemHot] = []
    /// Opaque main items split by clip participation for the section-cut path (opted-out/background
    /// meshes render whole). Reused across frames like the other split buffers.
    private var clipParticipatingOpaqueItems: [RasterRenderItemHot] = []
    private var clipExemptOpaqueItems: [RasterRenderItemHot] = []

    /// The plane equation captured at the start of the current forward pass, restored by
    /// ``setClipPlane(enabled:into:state:)`` when re-enabling the cut after a whole-mesh group.
    var activeClipPlaneEquation: SIMD4<Float> = .zero

    init(
        device: MTLDevice,
        materialBinder: MetalMaterialBinder,
        resourceCache: MetalResourceCache,
        pipelines: MetalForwardPipelineStore,
        frameSlotCount: Int
    ) {
        self.materialBinder = materialBinder
        self.resourceCache = resourceCache
        self.pipelines = pipelines
        let slotCount = max(1, frameSlotCount)
        self.drawUniformRing = MetalDrawUniformRing(device: device, frameSlotCount: slotCount)
        self.instancePlanningSlots = (0..<slotCount).map { _ in InstancePlanningSlot() }
    }

    enum ShaderPipelineMode {
        case opaque
        case alphaBlend
        case reducedCoverage
        /// In a weighted-OIT transparent pass: use the shader's OIT pipeline if it registered one, else
        /// keep the base `f_main_oit` fallback (so the draw still composites).
        case weightedOIT
        case disabled

        var isBlendingEnabled: Bool {
            switch self {
            case .alphaBlend, .reducedCoverage: return true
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
        separateReducedResolution: Bool = false,
        separateAdditive: Bool = false
    ) {
        opaqueMainItemSnapshots.removeAll(keepingCapacity: true)
        transparentMainItemSnapshots.removeAll(keepingCapacity: true)
        reducedResolutionMainItemSnapshots.removeAll(keepingCapacity: true)
        additiveMainItemSnapshots.removeAll(keepingCapacity: true)

        for item in items {
            if isRasterTransparent(item) {
                if separateReducedResolution && isReducedResolutionTransparent(item) {
                    reducedResolutionMainItemSnapshots.append(item)
                } else if separateAdditive && item.isAdditive {
                    // Addition commutes, so this bucket needs no depth order.
                    additiveMainItemSnapshots.append(item)
                } else {
                    transparentMainItemSnapshots.append(item)
                }
            } else {
                opaqueMainItemSnapshots.append(item)
            }
        }

        let camera = Vector3(cameraPosition.x, cameraPosition.y, cameraPosition.z)
        sortTransparentBackToFront(&transparentMainItemSnapshots, camera: camera)
        // The reduced bucket is rendered with ordinary source-over blending into its own side target.
        // It therefore needs the same deterministic back-to-front order even when the normal transparent
        // bucket is empty.
        sortTransparentBackToFront(&reducedResolutionMainItemSnapshots, camera: camera)
    }

    private func sortTransparentBackToFront(
        _ items: inout [RasterRenderItemHot],
        camera: Vector3
    ) {
        guard items.count > 1 else { return }
        // Each distance is computed once, not once per comparison. The sort is not stable, so the
        // final tie-break is the snapshot position: the per-instance items of one instance set share
        // a traversal index.
        var keyed = items.map { (distance: distanceSquared(from: camera, to: $0), item: $0) }
        keyed.sort { lhs, rhs in
            if lhs.distance != rhs.distance {
                return lhs.distance > rhs.distance
            }
            if lhs.item.traversalIndex != rhs.item.traversalIndex {
                return lhs.item.traversalIndex < rhs.item.traversalIndex
            }
            return lhs.item.coldIndex < rhs.item.coldIndex
        }
        for index in items.indices { items[index] = keyed[index].item }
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

    /// Uploads one immutable draw-uniform array for the complete visible snapshot. Every pass-local
    /// batch uses the item's stable `instanceBufferIndex` as its `baseInstance`; filtered holes split
    /// runs rather than compacting this array. A clip frame reserves a second whole-snapshot region
    /// up front so cap draws never overwrite normal uniforms or trigger a mid-command-buffer growth.
    func prepareInstanceFrame(
        items store: RasterRenderItemStore,
        frameSlot: Int,
        includesClipCapRegion: Bool,
        usesInstancing: Bool,
        stats: inout RendererStats
    ) -> InstanceFrameBinding? {
        let items = store.hot
        guard usesInstancing, !items.isEmpty else { return nil }
        // A manually assembled/corrupt snapshot cannot safely index one immutable upload. The scalar
        // path still draws every item (and every instance of a cluster) instead of guessing offsets.
        guard store.hasContiguousInstanceRecords else { return nil }
        // Instance-set clusters always draw instanced, even when no ordinary item is batchable.
        guard items.contains(where: { $0.isInstanceBatchEligible || $0.instanceCount > 1 }) else { return nil }

        let regionCount = includesClipCapRegion ? 2 : 1
        let records = store.instanceRecordCount
        let (uniformCount, overflow) = records.multipliedReportingOverflow(by: regionCount)
        guard !overflow,
              let binding = drawUniformRing.prepare(instanceCount: uniformCount, frameSlot: frameSlot) else {
            return nil
        }

        let destination = binding.buffer.contents().assumingMemoryBound(to: GPUDrawUniforms.self)
        let capBaseInstance = includesClipCapRegion ? records : nil
        store.writeDrawUniforms(to: destination) { _ in .zero }
        if let capBaseInstance {
            store.writeDrawUniforms(to: destination, offset: capBaseInstance) { _ in SIMD4<Float>(1, 1, 0, 0) }
        }
        stats.forwardDrawBufferAllocationCount += binding.didAllocate ? 1 : 0
        stats.instanceBufferByteCount = max(stats.instanceBufferByteCount, binding.usedByteCount)
        return InstanceFrameBinding(ringBinding: binding, capBaseInstance: capBaseInstance)
    }

    private func planningSlot(for frameSlot: Int) -> InstancePlanningSlot {
        let index = ((frameSlot % instancePlanningSlots.count) + instancePlanningSlots.count)
            % instancePlanningSlots.count
        return instancePlanningSlots[index]
    }

    // MARK: - Draw submission

    func drawRenderItemSnapshots(_ items: ArraySlice<RasterRenderItemHot>,
                                 cold: [RasterRenderItemCold],
                                 encoder: MTLRenderCommandEncoder,
                                 stats: inout RendererStats,
                                 frameSlot: Int,
                                 instanceFrame: InstanceFrameBinding?,
                                 basePipeline: MTLRenderPipelineState? = nil,
                                 alphaCutoutPipeline: MTLRenderPipelineState? = nil,
                                 shaderPipelineMode: ShaderPipelineMode = .opaque,
                                 sampleCount: Int = 1,
                                 shaderColorFormat: MTLPixelFormat? = nil,
                                 bindsMaterial: Bool = true,
                                 excludedObjectIDs: Set<UInt64>? = nil,
                                 instanceBaseOffset: Int = 0,
                                 bindsCullMode: Bool = true,
                                 scalarClipControl: SIMD4<Float> = .zero) {
        drawPlannedItemSnapshots(
            items,
            cold: cold,
            encoder: encoder,
            stats: &stats,
            frameSlot: frameSlot,
            instanceFrame: instanceFrame,
            basePipeline: basePipeline,
            alphaCutoutPipeline: alphaCutoutPipeline,
            shaderPipelineMode: shaderPipelineMode,
            sampleCount: sampleCount,
            shaderColorFormat: shaderColorFormat,
            bindsMaterial: bindsMaterial,
            excludedObjectIDs: excludedObjectIDs,
            instanceBaseOffset: instanceBaseOffset,
            bindsCullMode: bindsCullMode,
            scalarClipControl: scalarClipControl
        )
    }

    func drawRenderItemSnapshots(_ items: [RasterRenderItemHot],
                                 cold: [RasterRenderItemCold],
                                 encoder: MTLRenderCommandEncoder,
                                 stats: inout RendererStats,
                                 frameSlot: Int,
                                 instanceFrame: InstanceFrameBinding?,
                                 basePipeline: MTLRenderPipelineState? = nil,
                                 alphaCutoutPipeline: MTLRenderPipelineState? = nil,
                                 shaderPipelineMode: ShaderPipelineMode = .opaque,
                                 sampleCount: Int = 1,
                                 shaderColorFormat: MTLPixelFormat? = nil,
                                 bindsMaterial: Bool = true,
                                 excludedObjectIDs: Set<UInt64>? = nil,
                                 instanceBaseOffset: Int = 0,
                                 bindsCullMode: Bool = true,
                                 scalarClipControl: SIMD4<Float> = .zero) {
        drawPlannedItemSnapshots(
            items,
            cold: cold,
            encoder: encoder,
            stats: &stats,
            frameSlot: frameSlot,
            instanceFrame: instanceFrame,
            basePipeline: basePipeline,
            alphaCutoutPipeline: alphaCutoutPipeline,
            shaderPipelineMode: shaderPipelineMode,
            sampleCount: sampleCount,
            shaderColorFormat: shaderColorFormat,
            bindsMaterial: bindsMaterial,
            excludedObjectIDs: excludedObjectIDs,
            instanceBaseOffset: instanceBaseOffset,
            bindsCullMode: bindsCullMode,
            scalarClipControl: scalarClipControl
        )
    }

    private func drawPlannedItemSnapshots<Items: RandomAccessCollection>(
        _ items: Items,
        cold: [RasterRenderItemCold],
        encoder: MTLRenderCommandEncoder,
        stats: inout RendererStats,
        frameSlot: Int,
        instanceFrame: InstanceFrameBinding?,
        basePipeline: MTLRenderPipelineState?,
        alphaCutoutPipeline: MTLRenderPipelineState?,
        shaderPipelineMode: ShaderPipelineMode,
        sampleCount: Int,
        shaderColorFormat: MTLPixelFormat?,
        bindsMaterial: Bool,
        excludedObjectIDs: Set<UInt64>?,
        instanceBaseOffset: Int,
        bindsCullMode: Bool,
        scalarClipControl: SIMD4<Float>
    ) where Items.Element == RasterRenderItemHot, Items.Index == Int {
        guard !items.isEmpty else { return }
        // Draws after this bucket (overlays, particles, other passes' state) assume an unbiased
        // encoder; a no-op unless a biased mesh drew.
        defer { encoderState.setDepthBias(.none, on: encoder) }
        guard let instanceFrame else {
            for item in items where excludedObjectIDs?.contains(item.visibilityObjectID) != true {
                drawMesh(
                    item: item,
                    cold: cold,
                    encoder: encoder,
                    stats: &stats,
                    basePipeline: basePipeline,
                    alphaCutoutPipeline: alphaCutoutPipeline,
                    shaderPipelineMode: shaderPipelineMode,
                    sampleCount: sampleCount,
                    shaderColorFormat: shaderColorFormat,
                    bindsMaterial: bindsMaterial,
                    bindsCullMode: bindsCullMode,
                    clipControl: scalarClipControl,
                    isInstancingFallback: true
                )
            }
            return
        }

        let slot = planningSlot(for: frameSlot)
        RasterInstanceBatchPlanner.fillRuns(
            items: items,
            excludedObjectIDs: excludedObjectIDs,
            into: &slot.runs
        )
        for run in slot.runs {
            switch run.mode {
            case .scalar:
                for index in run.itemRange {
                    drawMesh(
                        item: items[index],
                        cold: cold,
                        encoder: encoder,
                        stats: &stats,
                        basePipeline: basePipeline,
                        alphaCutoutPipeline: alphaCutoutPipeline,
                        shaderPipelineMode: shaderPipelineMode,
                        sampleCount: sampleCount,
                        shaderColorFormat: shaderColorFormat,
                        bindsMaterial: bindsMaterial,
                        bindsCullMode: bindsCullMode,
                        clipControl: scalarClipControl,
                        isInstancingFallback: true
                    )
                }
            case .instanced:
                let (baseInstance, baseOverflow) = instanceBaseOffset.addingReportingOverflow(run.firstInstance)
                let (endInstance, endOverflow) = baseInstance.addingReportingOverflow(run.instanceCount)
                guard baseInstance >= 0,
                      !baseOverflow,
                      !endOverflow,
                      endInstance >= baseInstance,
                      endInstance <= instanceFrame.ringBinding.instanceCount else {
                    // A malformed offset can never drop geometry; degrade the complete run.
                    for index in run.itemRange {
                        drawMesh(
                            item: items[index],
                            cold: cold,
                            encoder: encoder,
                            stats: &stats,
                            basePipeline: basePipeline,
                            alphaCutoutPipeline: alphaCutoutPipeline,
                            shaderPipelineMode: shaderPipelineMode,
                            sampleCount: sampleCount,
                            shaderColorFormat: shaderColorFormat,
                            bindsMaterial: bindsMaterial,
                            bindsCullMode: bindsCullMode,
                            clipControl: scalarClipControl,
                            isInstancingFallback: true
                        )
                    }
                    continue
                }
                drawInstancedMesh(
                    item: items[run.itemRange.lowerBound],
                    instanceCount: run.instanceCount,
                    baseInstance: baseInstance,
                    instanceBuffer: instanceFrame.buffer,
                    cold: cold,
                    encoder: encoder,
                    stats: &stats,
                    basePipeline: basePipeline,
                    alphaCutoutPipeline: alphaCutoutPipeline,
                    shaderPipelineMode: shaderPipelineMode,
                    sampleCount: sampleCount,
                    shaderColorFormat: shaderColorFormat,
                    bindsMaterial: bindsMaterial,
                    bindsCullMode: bindsCullMode
                )
            }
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
        frameSlot: Int,
        instanceFrame: InstanceFrameBinding?,
        sampleCount: Int,
        usesWeightedOIT: Bool
    ) {
        guard !items.isEmpty else { return }
        var uniformBytes = frameUniforms
        var uniformBytesState = FrameUniformBytesState()
        encoderState.setTriangleFillMode(options.isWireframeModeEnabled ? .lines : .fill, on: encoder)
        splitMainItemSnapshots(items, cameraPosition: frameUniforms.cameraPositionAndTime)

        // Every draw binds its own pipeline (`drawMesh`), and the frame-uniform bytes bind per stage
        // for what each bucket's pipelines read — the transparent bucket adds only the stages the
        // opaque one left unbound (same bytes, so nothing is re-uploaded).
        if !opaqueMainItemSnapshots.isEmpty {
            let opaqueUsage = bindingUsage(
                of: opaqueMainItemSnapshots, cold: cold, mode: .opaque,
                sampleCount: sampleCount, colorFormat: pipelines.colorPixelFormat)
            bindFrameUniformBytes(&uniformBytes, usage: opaqueUsage, state: &uniformBytesState, encoder: encoder)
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
                frameSlot: frameSlot,
                instanceFrame: instanceFrame,
                basePipeline: pipeline,
                sampleCount: sampleCount
            )
        }

        guard !transparentMainItemSnapshots.isEmpty, let transparentPipeline else { return }
        let transparentMode: ShaderPipelineMode = usesWeightedOIT ? .weightedOIT : .alphaBlend
        let transparentSampleCount = usesWeightedOIT ? 1 : sampleCount
        let transparentUsage = bindingUsage(
            of: transparentMainItemSnapshots, cold: cold, mode: transparentMode,
            sampleCount: transparentSampleCount, colorFormat: pipelines.colorPixelFormat)
        bindFrameUniformBytes(&uniformBytes, usage: transparentUsage, state: &uniformBytesState, encoder: encoder)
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
            frameSlot: frameSlot,
            instanceFrame: instanceFrame,
            basePipeline: transparentPipeline,
            shaderPipelineMode: transparentMode,
            sampleCount: transparentSampleCount
        )
    }

    func drawOpaqueMainItemSnapshots(_ items: [RasterRenderItemHot],
                                     cold: [RasterRenderItemCold],
                                     culledObjectIDs: Set<UInt64>?,
                                     encoder: MTLRenderCommandEncoder,
                                     stats: inout RendererStats,
                                     frameSlot: Int,
                                     instanceFrame: InstanceFrameBinding?,
                                     basePipeline: MTLRenderPipelineState,
                                     sampleCount: Int,
                                     shaderColorFormat: MTLPixelFormat? = nil) {
        if let culledObjectIDs, !culledObjectIDs.isEmpty {
            for item in items where culledObjectIDs.contains(item.visibilityObjectID) {
                stats.hizCulledDrawCount += 1
            }
        }
        drawRenderItemSnapshots(
            items,
            cold: cold,
            encoder: encoder,
            stats: &stats,
            frameSlot: frameSlot,
            instanceFrame: instanceFrame,
            basePipeline: basePipeline,
            sampleCount: sampleCount,
            shaderColorFormat: shaderColorFormat,
            excludedObjectIDs: culledObjectIDs
        )
    }

    /// Section-cut opaque main layer: draws opted-out opaque meshes whole (clip disabled), the
    /// remaining opaque meshes cut (clip enabled), then fills the exposed cut faces with the cap pass.
    /// Only called when a clip plane is active; the no-clip path stays on the single-group draw above,
    /// so a clip-free scene is byte-identical.
    ///
    /// Owns the frame-uniform bytes for the whole block: each group binds them for exactly the stages
    /// its pipelines read (`frameUniformBytes` tracks what the encoder holds), so the caller must not
    /// bind them ahead of this call. On return `frameUniforms` carries the active plane again and
    /// `frameUniformBytes` says whether the encoder still holds it — `true` for both stages after the
    /// cap pass (it binds `frameUniforms` verbatim), cleared when opted-out meshes drew and no cap
    /// pass followed, so the caller's next layer rebinds for what it reads.
    func encodeClippedOpaqueMainItems(
        frameUniforms: inout GPUFrameUniforms,
        frameUniformBytes: inout FrameUniformBytesState,
        cold: [RasterRenderItemCold],
        pipeline: MTLRenderPipelineState,
        encoder: MTLRenderCommandEncoder,
        stats: inout RendererStats,
        frameSlot: Int,
        instanceFrame: InstanceFrameBinding?,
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
        let colorFormat = shaderColorFormat ?? pipelines.colorPixelFormat

        // Cut geometry first, with the plane active.
        if !clipParticipatingOpaqueItems.isEmpty {
            bindFrameUniformBytes(
                &frameUniforms,
                usage: bindingUsage(of: clipParticipatingOpaqueItems, cold: cold, mode: .opaque,
                                    sampleCount: sampleCount, colorFormat: colorFormat),
                state: &frameUniformBytes,
                encoder: encoder)
            drawOpaqueMainItemSnapshots(
                clipParticipatingOpaqueItems,
                cold: cold,
                culledObjectIDs: hiZCulledObjectIDs,
                encoder: encoder,
                stats: &stats,
                frameSlot: frameSlot,
                instanceFrame: instanceFrame,
                basePipeline: pipeline,
                sampleCount: sampleCount,
                shaderColorFormat: shaderColorFormat
            )
        }

        // Opted-out meshes render whole: disable the cut for their draw, then restore it on the CPU
        // copy. Re-uploading the restored plane here would be dead weight — the cap pass below binds
        // its own copy of the same bytes before anything else draws, and when the cap pass is skipped
        // the caller's next layer rebinds for what it reads. (Unconditionally rebinding it is what
        // tripped "unused vertex/fragment binding in render encoder at Buffer index 1", once per
        // section-cut encoder.)
        if !clipExemptOpaqueItems.isEmpty {
            setClipPlane(enabled: false, into: &frameUniforms, state: &frameUniformBytes)
            bindFrameUniformBytes(
                &frameUniforms,
                usage: bindingUsage(of: clipExemptOpaqueItems, cold: cold, mode: .opaque,
                                    sampleCount: sampleCount, colorFormat: colorFormat),
                state: &frameUniformBytes,
                encoder: encoder)
            drawOpaqueMainItemSnapshots(
                clipExemptOpaqueItems,
                cold: cold,
                culledObjectIDs: hiZCulledObjectIDs,
                encoder: encoder,
                stats: &stats,
                frameSlot: frameSlot,
                instanceFrame: instanceFrame,
                basePipeline: pipeline,
                sampleCount: sampleCount,
                shaderColorFormat: shaderColorFormat
            )
            setClipPlane(enabled: true, into: &frameUniforms, state: &frameUniformBytes)
        }

        // Fill the exposed cut faces of the participating (closed) meshes. It binds `frameUniforms`
        // verbatim at index 1 for both stages, which is exactly what the caller's next layer expects
        // to find there. No pipeline restore follows: every later draw binds its own.
        if encodeClipCapPass(
            items: clipParticipatingOpaqueItems,
            cold: cold,
            frameUniforms: frameUniforms,
            encoder: encoder,
            stats: &stats,
            frameSlot: frameSlot,
            instanceFrame: instanceFrame,
            sampleCount: sampleCount,
            hiZCulledObjectIDs: hiZCulledObjectIDs,
            shaderColorFormat: shaderColorFormat
        ) {
            frameUniformBytes = FrameUniformBytesState(vertex: true, fragment: bindsFragmentResources)
        }
    }

    /// Draws the cap fill for `items` with front-face culling and `f_clip_cap`, filling the interior
    /// back-faces that the forward cut exposed so a sliced closed mesh reads as solid. The cap draw
    /// binds no material; `cold` is read only for an instance-set cluster's transforms on the
    /// scalar path.
    ///
    /// - Returns: `true` when the pass encoded, having bound its own copy of `frameUniforms` at
    ///   vertex/fragment index 1.
    private func encodeClipCapPass(
        items: [RasterRenderItemHot],
        cold: [RasterRenderItemCold],
        frameUniforms: GPUFrameUniforms,
        encoder: MTLRenderCommandEncoder,
        stats: inout RendererStats,
        frameSlot: Int,
        instanceFrame: InstanceFrameBinding?,
        sampleCount: Int,
        hiZCulledObjectIDs: Set<UInt64>?,
        shaderColorFormat: MTLPixelFormat? = nil
    ) -> Bool {
        guard !items.isEmpty,
              let capPipeline = pipelines.clipCapPipeline(sampleCount: sampleCount, colorFormat: shaderColorFormat) else { return false }
        var frame = frameUniforms
        encoderState.setRenderPipelineState(capPipeline, on: encoder)
        encoderState.setCullMode(.front, on: encoder) // draw only interior back-faces; their fronts were cut away
        encoderState.setDepthStencilState(pipelines.depthState, on: encoder)
        encoder.setVertexBytes(&frame, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)
        if bindsFragmentResources {
            encoder.setFragmentBytes(&frame, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)
        }

        let capBaseInstance = instanceFrame?.capBaseInstance ?? 0
        let capInstanceFrame = instanceFrame?.capBaseInstance == nil ? nil : instanceFrame
        drawRenderItemSnapshots(
            items,
            cold: cold,
            encoder: encoder,
            stats: &stats,
            frameSlot: frameSlot,
            instanceFrame: capInstanceFrame,
            shaderPipelineMode: .disabled,
            sampleCount: sampleCount,
            shaderColorFormat: shaderColorFormat,
            bindsMaterial: false,
            excludedObjectIDs: hiZCulledObjectIDs,
            instanceBaseOffset: capBaseInstance,
            bindsCullMode: false,
            scalarClipControl: SIMD4<Float>(1, 1, 0, 0)
        )
        encoderState.setCullMode(.back, on: encoder)
        return true
    }

    /// Which stages of the current encoder hold the pass's current `frameUniforms` at buffer index 1.
    ///
    /// Passes bind those bytes lazily, per stage, for what the next draws' pipelines read
    /// (``bindFrameUniformBytes(_:usage:state:encoder:)``); whatever overwrites the slots (the
    /// viewport grid) or patches the uniforms (``setClipPlane(enabled:into:state:)``) resets this.
    struct FrameUniformBytesState {
        var vertex = false
        var fragment = false
    }

    /// Binds `frameUniforms` at vertex/fragment buffer index 1 for the stages `usage` reads that
    /// `state` does not already hold, and records them. The fragment copy also requires the pass to
    /// bind fragment resources at all (`bindsFragmentResources`; the SSR G-buffer prepass does not).
    /// A stage nothing in the following draws reads stays unbound — a bound-but-unread copy is an
    /// unused-binding validation warning.
    func bindFrameUniformBytes(
        _ frameUniforms: inout GPUFrameUniforms,
        usage: RenderPipelineBindingUsage,
        state: inout FrameUniformBytesState,
        encoder: MTLRenderCommandEncoder
    ) {
        if !state.vertex, usage.readsVertexBuffer(1) {
            encoder.setVertexBytes(&frameUniforms, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)
            state.vertex = true
        }
        if bindsFragmentResources, !state.fragment, usage.readsFragmentBuffer(1) {
            encoder.setFragmentBytes(&frameUniforms, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)
            state.fragment = true
        }
    }

    /// Patches the frame uniform's section-cut plane on or off on the CPU copy and drops the bound
    /// copies, so the next ``bindFrameUniformBytes(_:usage:state:encoder:)`` uploads the patched
    /// value for exactly the stages the following draws read. `enabled == false` zeroes the plane so
    /// the fragment keep-test always passes (the mesh renders whole); the cap flag is preserved so it
    /// is not consulted here (the cap pass binds its own frame copy).
    func setClipPlane(enabled: Bool, into frameUniforms: inout GPUFrameUniforms, state: inout FrameUniformBytesState) {
        frameUniforms.clipPlane = enabled ? activeClipPlaneEquation : .zero
        state = FrameUniformBytesState()
    }

    /// Resolves each distinct mesh's GPU buffers once per pass into a slot-indexed array, so the draw
    /// loop reads an array element instead of taking the resource-cache lock and hashing the mesh key
    /// on every draw (the profiled item-6 hotspot: 1,600 locked UUID-keyed lookups per grid10k frame
    /// collapse to one per distinct mesh). Reuses its storage across frames.
    /// Whether a draw loop over `items` would encode anything — that is, whether at least one item
    /// has non-degenerate geometry with GPU buffers currently resident in the resource cache.
    ///
    /// A pass that binds pass-wide state up front (frame uniforms, viewport, depth state) asks this
    /// before binding: when every item's buffers are missing the pass encodes no draw at all, and the
    /// debug layer reports each of those binds as an unused binding. The path-tracer preview's chrome
    /// depth prepass is the standing case — a PT-only session uploads raster mesh buffers only when
    /// particles or selection outlines need them.
    func hasDrawableMeshBuffers<Items: RandomAccessCollection>(_ items: Items) -> Bool
    where Items.Element == RasterRenderItemHot {
        items.contains { $0.vertexCount > 0 && resourceCache.cachedBuffers(for: $0.mesh) != nil }
    }

    /// Alpha-cutout state for an item when the caller supplied a cutout pipeline, else `nil`.
    ///
    /// Only the passes that pass a cutout pipeline (today the depth prepass) pay anything here: with
    /// `alphaCutoutPipeline == nil` this is one `nil` check per draw and the cold material is never
    /// touched, which is what keeps the fragment-less depth path free of dead fragment binds.
    /// The forward pass's opaque pipeline pair while it encodes: draws given `nonDiscarding` as their
    /// base pipeline bind `discarding` instead when their material has an alpha cutout, which needs the
    /// fragment discard. `nil` outside the forward pass and whenever it draws with a single pipeline.
    struct OpaquePipelines {
        let nonDiscarding: MTLRenderPipelineState
        let discarding: MTLRenderPipelineState
        /// The slots `nonDiscarding` reads; fewer than `.all` when it is specialized.
        let nonDiscardingUsage: RenderPipelineBindingUsage
    }
    var opaquePipelines: OpaquePipelines?

    /// The opaque scene depth the pass gives shader materials (`texture(32)`), or nil for the
    /// placeholder; set by the pass while it encodes.
    var sceneDepthTexture: MTLTexture?

    /// Where lightmapped draws lie in the scene lightmap, or nil when it is off; set by the pass while it
    /// encodes.
    var lightmapCharts: MetalLightmapPass.Charts?

    /// The draw's `uv1` scale and offset into the scene lightmap (`MaterialUniforms.lightmap`), zero when
    /// it reads none. Instanced draws never do: the lightmap covers single placed meshes.
    private func lightmapScaleOffset(for item: RasterRenderItemHot) -> SIMD4<Float> {
        guard let lightmapCharts, item.instanceCount <= 1 else { return .zero }
        if let source = item.lightmapSource { return lightmapCharts.scaleOffset(source: source) }
        return lightmapCharts.scaleOffset(mesh: item.mesh, world: item.worldMatrix)
    }

    /// Binds the scene depth for a shader material whose pipeline reads it. Per draw rather than with
    /// the frame resources: stock pipelines never read the slot, so a frame-wide bind would be unused.
    private func bindSceneDepth(for pipeline: ShaderMaterialPipeline?, encoder: MTLRenderCommandEncoder) {
        let index = MetalForwardRenderPass.sceneDepthTextureIndex
        guard let pipeline, pipeline.bindingUsage.readsFragmentTexture(index) else { return }
        encoderState.setFragmentTexture(sceneDepthTexture ?? pipelines.placeholderSceneDepthTexture(),
                                        index: index, on: encoder)
    }

    /// `basePipeline`, its discarding counterpart for a cutout draw (see ``opaquePipelines``), or its
    /// additive twin for an additive surface drawn with an alpha-blend pipeline.
    private func stockPipeline(for item: RasterRenderItemHot,
                               basePipeline: MTLRenderPipelineState?) -> MTLRenderPipelineState? {
        if item.isAdditive, let basePipeline {
            return pipelines.additiveTwin(of: basePipeline) ?? basePipeline
        }
        guard item.isAlphaCutout, let pair = opaquePipelines, let basePipeline,
              basePipeline === pair.nonDiscarding else { return basePipeline }
        return pair.discarding
    }

    /// The slots a stock draw's `pipeline` reads: the specialized opaque pipeline's own set, else all.
    private func stockUsage(of pipeline: MTLRenderPipelineState?) -> RenderPipelineBindingUsage {
        guard let pair = opaquePipelines, let pipeline, pipeline === pair.nonDiscarding else { return .all }
        return pair.nonDiscardingUsage
    }

    private func resolveAlphaCutout(
        item: RasterRenderItemHot,
        cold: [RasterRenderItemCold],
        alphaCutoutPipeline: MTLRenderPipelineState?,
        stats: inout RendererStats
    ) -> MetalAlphaCutoutBinding? {
        guard alphaCutoutPipeline != nil, item.isAlphaCutout, cold.indices.contains(item.coldIndex) else {
            return nil
        }
        return materialBinder.alphaCutoutBinding(for: cold[item.coldIndex].material, stats: &stats)
    }

    /// Binds the cutout mask and its uniform block on the slots the cutout fragments declare
    /// (fragment texture 0 and fragment buffer 0) — the only fragment-stage state those pipelines
    /// read, so nothing bound here goes unconsumed.
    private func bindAlphaCutout(_ cutout: MetalAlphaCutoutBinding, encoder: MTLRenderCommandEncoder) {
        var uniforms = cutout.uniforms
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<GPUAlphaCutoutUniforms>.stride, index: 0)
        encoderState.setFragmentTexture(cutout.texture, index: 0, on: encoder)
    }

    /// Points sampler slot 0 at the draw's texture filtering: nearest or bilinear (level 0) for a
    /// `.nearest` or `.bilinear` texture material, the default sampler for everything else that reads the slot (a host shader after a
    /// nearest draw must not inherit it). Deduplicated by the state cache, so a frame without
    /// nearest materials binds nothing beyond the frame resources.
    private func bindMaterialTextureSampler(
        for material: RasterMaterialBox,
        usage: RenderPipelineBindingUsage,
        encoder: MTLRenderCommandEncoder
    ) {
        guard usage.readsFragmentSampler(0) else { return }
        let sampler: MTLSamplerState?
        if let filtering = material.textureFiltering, filtering != .linear {
            sampler = filtering == .nearest ? pipelines.nearestSamplerState : pipelines.bilinearSamplerState
        } else {
            sampler = pipelines.defaultSamplerState
        }
        if let sampler {
            encoderState.setMaterialTextureSampler(sampler, on: encoder)
        }
    }

    private func drawMesh(
        item: RasterRenderItemHot,
        cold: [RasterRenderItemCold],
        encoder: MTLRenderCommandEncoder,
        stats: inout RendererStats,
        basePipeline: MTLRenderPipelineState? = nil,
        alphaCutoutPipeline: MTLRenderPipelineState? = nil,
        shaderPipelineMode: ShaderPipelineMode = .opaque,
        sampleCount: Int = 1,
        shaderColorFormat: MTLPixelFormat? = nil,
        bindsMaterial: Bool = true,
        bindsCullMode: Bool = true,
        clipControl: SIMD4<Float> = .zero,
        isInstancingFallback: Bool
    ) {
        // Resolve the geometry before binding anything. A mesh whose GPU buffers are not resident is
        // skipped, and every bind made ahead of that verdict is dead state on the encoder — which the
        // debug layer reports once per binding. Not hypothetical: the path-tracer preview's chrome
        // depth prepass runs over items the PT-only session deliberately never uploaded raster buffers
        // for (`MetalRenderer.encodePathTracerFrame`), so its whole item list resolves to nothing.
        guard item.vertexCount > 0, let buffers = resourceCache.cachedBuffers(for: item.mesh, slot: item.meshSlot) else { return }

        // Reach the cold material only at bind time — and not at all for fragmentless targets (the
        // depth pre-pass): every fragment-stage bind would be dead there, and Metal validation
        // flags each one as an unused binding. The capture stays in its shared box: copying the
        // material enum out of it per draw was a measurable share of the draw loop.
        let material: RasterMaterialBox? = bindsMaterial ? cold[item.coldIndex].materialBox : nil
        let shaderPipeline = resolveShaderMaterialPipeline(
            shaderID: material?.shaderID,
            mode: shaderPipelineMode,
            sampleCount: sampleCount,
            colorFormat: shaderColorFormat ?? pipelines.colorPixelFormat
        )
        // Fragment-less targets (the depth prepass) pass a cutout pipeline so masked casters do not
        // write depth across their holes. Resolved before the pipeline bind so the choice and the
        // mask bind stay in one place.
        let cutout = resolveAlphaCutout(
            item: item,
            cold: cold,
            alphaCutoutPipeline: alphaCutoutPipeline,
            stats: &stats
        )
        // Exactly one pipeline bind per draw: a registered shader material binds its own pipeline
        // directly, never the base pipeline it would replace before any draw consumed it ("previous
        // setRenderPipelineState was unused" — once per shader-material draw).
        let stock = shaderPipeline == nil && cutout == nil ? stockPipeline(for: item, basePipeline: basePipeline) : nil
        if let pipeline = shaderPipeline?.state ?? (cutout != nil ? alphaCutoutPipeline : stock) {
            encoderState.setRenderPipelineState(pipeline, on: encoder)
        }
        if let cutout {
            bindAlphaCutout(cutout, encoder: encoder)
        }
        if bindsCullMode {
            encoderState.setCullMode(MetalMaterialBinder.metalCullMode(for: item.cullMode), on: encoder)
        }
        encoderState.setDepthBias(item.depthBias, on: encoder)
        if let material {
            let usage = shaderPipeline?.bindingUsage ?? stockUsage(of: stock).withoutShaderMaterialParameters
            materialBinder.bind(material, usage: usage, inputLayout: shaderPipeline?.inputLayout,
                                lightingChannels: item.lightingChannels, lightmap: lightmapScaleOffset(for: item),
                                state: encoderState, encoder: encoder, stats: &stats)
            bindMaterialTextureSampler(for: material, usage: usage, encoder: encoder)
            bindSceneDepth(for: shaderPipeline, encoder: encoder)
        }

        encoderState.setVertexBuffer(buffers.vertexBuffer, offset: 0, index: 0, on: encoder)
        // An instance-set cluster on the scalar path draws each of its instances in turn.
        for copy in 0..<item.instanceCount {
            let transform = item.copyTransform(copy, cold: cold)
            var drawUniforms = GPUDrawUniforms(
                model: transform.world.metalSIMD,
                normalMatrix: transform.normal,
                clipControl: clipControl
            )
            encoder.setVertexBytes(&drawUniforms, length: MemoryLayout<GPUDrawUniforms>.stride, index: 2)
            // `setVertexBytes` replaces the index-2 binding out of band; drop the tracked instance
            // buffer so a following instanced draw re-binds it.
            encoderState.invalidateVertexBuffer(index: 2)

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
            recordGeometryDraw(
                item: item,
                instanceCount: 1,
                isInstanced: false,
                isInstancingFallback: isInstancingFallback,
                stats: &stats
            )
        }
    }

    private func drawInstancedMesh(
        item: RasterRenderItemHot,
        instanceCount: Int,
        baseInstance: Int,
        instanceBuffer: MTLBuffer,
        cold: [RasterRenderItemCold],
        encoder: MTLRenderCommandEncoder,
        stats: inout RendererStats,
        basePipeline: MTLRenderPipelineState?,
        alphaCutoutPipeline: MTLRenderPipelineState?,
        shaderPipelineMode: ShaderPipelineMode,
        sampleCount: Int,
        shaderColorFormat: MTLPixelFormat?,
        bindsMaterial: Bool,
        bindsCullMode: Bool
    ) {
        // Same ordering rule as `drawMesh`: no binds before the geometry is known to be drawable.
        guard item.vertexCount > 0, instanceCount > 1, let buffers = resourceCache.cachedBuffers(for: item.mesh, slot: item.meshSlot) else { return }

        // Same single-bind rule as `drawMesh`: the shader material's own pipeline, or the base one.
        let material: RasterMaterialBox? = bindsMaterial ? cold[item.coldIndex].materialBox : nil
        let shaderPipeline = resolveShaderMaterialPipeline(
            shaderID: material?.shaderID,
            mode: shaderPipelineMode,
            sampleCount: sampleCount,
            colorFormat: shaderColorFormat ?? pipelines.colorPixelFormat
        )
        // An instanced run is material-homogeneous, so this item's cutout state covers the run.
        let cutout = resolveAlphaCutout(
            item: item,
            cold: cold,
            alphaCutoutPipeline: alphaCutoutPipeline,
            stats: &stats
        )
        let stock = shaderPipeline == nil && cutout == nil ? stockPipeline(for: item, basePipeline: basePipeline) : nil
        if let pipeline = shaderPipeline?.state ?? (cutout != nil ? alphaCutoutPipeline : stock) {
            encoderState.setRenderPipelineState(pipeline, on: encoder)
        }
        if let cutout {
            bindAlphaCutout(cutout, encoder: encoder)
        }
        if bindsCullMode {
            encoderState.setCullMode(MetalMaterialBinder.metalCullMode(for: item.cullMode), on: encoder)
        }
        encoderState.setDepthBias(item.depthBias, on: encoder)
        if let material {
            let usage = shaderPipeline?.bindingUsage ?? stockUsage(of: stock).withoutShaderMaterialParameters
            materialBinder.bind(material, usage: usage, inputLayout: shaderPipeline?.inputLayout,
                                lightingChannels: item.lightingChannels, lightmap: lightmapScaleOffset(for: item),
                                state: encoderState, encoder: encoder, stats: &stats)
            bindMaterialTextureSampler(for: material, usage: usage, encoder: encoder)
            bindSceneDepth(for: shaderPipeline, encoder: encoder)
        }

        encoderState.setVertexBuffer(buffers.vertexBuffer, offset: 0, index: 0, on: encoder)
        // Identical for every instanced draw in the pass — deduped to a single bind by encoderState.
        encoderState.setVertexBuffer(instanceBuffer, offset: 0, index: 2, on: encoder)
        if let indexBuffer = buffers.indexBuffer {
            encoder.drawIndexedPrimitives(
                type: .triangle,
                indexCount: buffers.indexCount,
                indexType: .uint32,
                indexBuffer: indexBuffer,
                indexBufferOffset: 0,
                instanceCount: instanceCount,
                baseVertex: 0,
                baseInstance: baseInstance
            )
        } else {
            encoder.drawPrimitives(
                type: .triangle,
                vertexStart: 0,
                vertexCount: buffers.vertexCount,
                instanceCount: instanceCount,
                baseInstance: baseInstance
            )
        }
        recordGeometryDraw(
            item: item,
            instanceCount: instanceCount,
            isInstanced: true,
            isInstancingFallback: false,
            stats: &stats
        )
    }

    private func recordGeometryDraw(
        item: RasterRenderItemHot,
        instanceCount: Int,
        isInstanced: Bool,
        isInstancingFallback: Bool,
        stats: inout RendererStats
    ) {
        stats.drawCallCount += 1
        stats.forwardMeshDrawCallCount += 1
        if isInstanced {
            stats.instancedDrawCallCount += 1
        }
        stats.drawnMeshInstanceCount += instanceCount
        stats.largestInstanceBatch = max(stats.largestInstanceBatch, instanceCount)
        if isInstancingFallback {
            stats.instancingFallbackCount += instanceCount
        }
        stats.drawnVertexCount = saturatingGeometryCount(
            current: stats.drawnVertexCount,
            perInstance: item.vertexCount,
            instanceCount: instanceCount
        )
        stats.drawnTriangleCount = saturatingGeometryCount(
            current: stats.drawnTriangleCount,
            perInstance: item.triangleCount,
            instanceCount: instanceCount
        )
    }

    /// Renderer diagnostics must not turn an otherwise valid large instanced draw into an integer
    /// overflow trap. Normal workloads remain exact; only an unrepresentable diagnostic total clamps.
    private func saturatingGeometryCount(
        current: Int,
        perInstance: Int,
        instanceCount: Int
    ) -> Int {
        let (contribution, multiplyOverflow) = perInstance.multipliedReportingOverflow(by: instanceCount)
        guard !multiplyOverflow else { return Int.max }
        let (total, addOverflow) = current.addingReportingOverflow(contribution)
        return addOverflow ? Int.max : total
    }

    /// The registered pipeline a draw of `material` binds under `mode`, with the slots its functions
    /// read — or `nil` when the draw keeps the caller's base pipeline: a stock material, `.disabled`
    /// (fragmentless prepasses), a shader material with no pipeline for this mode (the weighted-OIT
    /// pass keeps `f_main_oit` so the draw still composites, with fallback shading), or an
    /// unregistered shader ID. The base pipelines read the whole forward set (`.all`).
    func resolveShaderMaterialPipeline(
        material: RasterMaterialSnapshot?,
        mode: ShaderPipelineMode,
        sampleCount: Int,
        colorFormat: MTLPixelFormat
    ) -> ShaderMaterialPipeline? {
        guard case .shader(let shaderMaterial)? = material else { return nil }
        return resolveShaderMaterialPipeline(shaderID: shaderMaterial.shaderID, mode: mode,
                                             sampleCount: sampleCount, colorFormat: colorFormat)
    }

    /// ``resolveShaderMaterialPipeline(material:mode:sampleCount:colorFormat:)`` for the registered
    /// shader `shaderID` names; `nil` for a material that is not a shader material.
    func resolveShaderMaterialPipeline(
        shaderID: String?,
        mode: ShaderPipelineMode,
        sampleCount: Int,
        colorFormat: MTLPixelFormat
    ) -> ShaderMaterialPipeline? {
        // A prepass that binds no fragment resources (the reflection G-buffer) draws every material with
        // its own pipeline: a host fragment would write its colour where the pass keeps surface data.
        guard bindsFragmentResources, let shaderID else { return nil }
        switch mode {
        case .disabled:
            return nil
        case .weightedOIT:
            return pipelines.shaderMaterialOITPipeline(shaderID: shaderID)
        case .opaque, .alphaBlend, .reducedCoverage:
            return pipelines.shaderMaterialPipeline(
                shaderID: shaderID,
                colorFormat: colorFormat,
                sampleCount: max(1, sampleCount),
                isBlendingEnabled: mode.isBlendingEnabled, writesCoverage: mode == .reducedCoverage
            )
        }
    }

    /// The union of the reflected binding usage of every item in `items` drawn under `mode` — what a
    /// pass must have bound before the bucket draws. Stock materials read the whole forward set, so
    /// the union is ``RenderPipelineBindingUsage/all`` as soon as one appears (the common case, and
    /// the early exit). Mesh residency is not consulted, matching the passes' existing "bind for a
    /// non-empty bucket" rule.
    ///
    /// - Performance: one registry lookup per shader-material item, the same lookup the draw
    ///   itself makes; a bucket of stock materials costs a single cold-material read.
    func bindingUsage<Items: Sequence>(
        of items: Items,
        cold: [RasterRenderItemCold],
        mode: ShaderPipelineMode,
        sampleCount: Int,
        colorFormat: MTLPixelFormat
    ) -> RenderPipelineBindingUsage where Items.Element == RasterRenderItemHot {
        var usage = RenderPipelineBindingUsage.none
        for item in items where item.vertexCount > 0 {
            guard let pipeline = resolveShaderMaterialPipeline(
                shaderID: cold[item.coldIndex].materialBox.shaderID,
                mode: mode,
                sampleCount: sampleCount,
                colorFormat: colorFormat
            ) else {
                // Stock draws: the specialized opaque pipeline where it draws them, else everything.
                if mode == .opaque, let pair = opaquePipelines, !item.isAlphaCutout {
                    usage.formUnion(pair.nonDiscardingUsage)
                    continue
                }
                return .all
            }
            usage.formUnion(pipeline.bindingUsage)
        }
        return usage
    }
}
