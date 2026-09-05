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
    /// Opaque main items split by clip participation for the section-cut path (opted-out/background
    /// meshes render whole). Reused across frames like the other split buffers.
    private var clipParticipatingOpaqueItems: [RasterRenderItemHot] = []
    private var clipExemptOpaqueItems: [RasterRenderItemHot] = []
    /// GPU buffers for each distinct mesh in the pass being encoded, indexed by
    /// ``RasterRenderItemHot/meshSlot``. Resolved once per pass by ``resolveMeshBufferSlots(for:)``;
    /// storage is reused across frames.
    private var meshBufferSlots: [GPUMeshBuffers?] = []

    /// The plane equation captured at the start of the current forward pass, restored by
    /// ``bindClipPlane(enabled:into:encoder:)`` when re-enabling the cut after a whole-mesh group.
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
        items.sort { lhs, rhs in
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

    /// Uploads one immutable draw-uniform array for the complete visible snapshot. Every pass-local
    /// batch uses the item's stable `instanceBufferIndex` as its `baseInstance`; filtered holes split
    /// runs rather than compacting this array. A clip frame reserves a second whole-snapshot region
    /// up front so cap draws never overwrite normal uniforms or trigger a mid-command-buffer growth.
    func prepareInstanceFrame(
        items: [RasterRenderItemHot],
        frameSlot: Int,
        includesClipCapRegion: Bool,
        usesInstancing: Bool,
        stats: inout RendererStats
    ) -> InstanceFrameBinding? {
        guard usesInstancing, !items.isEmpty else { return nil }
        var hasEligibleItem = false
        for (index, item) in items.enumerated() {
            guard item.instanceBufferIndex == index else {
                // A manually assembled/corrupt snapshot cannot safely index one immutable upload.
                // The scalar path still draws every item instead of guessing offsets.
                return nil
            }
            hasEligibleItem = hasEligibleItem || item.isInstanceBatchEligible
        }
        guard hasEligibleItem else { return nil }

        let regionCount = includesClipCapRegion ? 2 : 1
        let (uniformCount, overflow) = items.count.multipliedReportingOverflow(by: regionCount)
        guard !overflow,
              let binding = drawUniformRing.prepare(instanceCount: uniformCount, frameSlot: frameSlot) else {
            return nil
        }

        let destination = binding.buffer.contents().assumingMemoryBound(to: GPUDrawUniforms.self)
        let capBaseInstance = includesClipCapRegion ? items.count : nil
        for item in items {
            destination[item.instanceBufferIndex] = GPUDrawUniforms(
                model: item.worldMatrix.metalSIMD,
                normalMatrix: item.normalMatrix
            )
            if let capBaseInstance {
                destination[capBaseInstance + item.instanceBufferIndex] = GPUDrawUniforms(
                    model: item.worldMatrix.metalSIMD,
                    normalMatrix: item.normalMatrix,
                    clipControl: SIMD4<Float>(1, 1, 0, 0)
                )
            }
        }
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
        resolveMeshBufferSlots(for: items)
        // This is an encoding memo, not scene residency. Encoded commands retain their readers;
        // release CPU references on every exit, including an entirely excluded scalar pass.
        defer { meshBufferSlots.removeAll(keepingCapacity: true) }
        guard let instanceFrame else {
            for item in items where excludedObjectIDs?.contains(item.visibilityObjectID) != true {
                drawMesh(
                    item: item,
                    cold: cold,
                    encoder: encoder,
                    stats: &stats,
                    basePipeline: basePipeline,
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
            frameSlot: frameSlot,
            instanceFrame: instanceFrame,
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
            frameSlot: frameSlot,
            instanceFrame: instanceFrame,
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
    /// - Returns: `true` when the frame-uniform bytes still bound at vertex/fragment index 1 match
    ///   `frameUniforms` on return, so the caller's next layer can skip rebinding them. `false` after
    ///   the clip-disabled variant is left bound, which happens only when opted-out meshes drew and
    ///   the cap pass did not follow.
    @discardableResult
    func encodeClippedOpaqueMainItems(
        frameUniforms: inout GPUFrameUniforms,
        cold: [RasterRenderItemCold],
        pipeline: MTLRenderPipelineState,
        encoder: MTLRenderCommandEncoder,
        stats: inout RendererStats,
        frameSlot: Int,
        instanceFrame: InstanceFrameBinding?,
        sampleCount: Int,
        hiZCulledObjectIDs: Set<UInt64>?,
        shaderColorFormat: MTLPixelFormat? = nil
    ) -> Bool {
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
            frameSlot: frameSlot,
            instanceFrame: instanceFrame,
            basePipeline: pipeline,
            sampleCount: sampleCount,
            shaderColorFormat: shaderColorFormat
        )

        // Opted-out meshes render whole: disable the cut for their draw, then restore it on the CPU
        // copy. Re-uploading the restored plane here would be dead weight — the cap pass below binds
        // its own copy of the same bytes before anything else draws, and when the cap pass is skipped
        // the caller rebinds on the returned `false`. (Unconditionally rebinding it is what tripped
        // "unused vertex/fragment binding in render encoder at Buffer index 1", once per section-cut
        // encoder.)
        var frameUniformBytesCurrent = true
        if !clipExemptOpaqueItems.isEmpty {
            bindClipPlane(enabled: false, into: &frameUniforms, encoder: encoder)
            encoderState.setRenderPipelineState(pipeline, on: encoder)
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
            frameUniforms.clipPlane = activeClipPlaneEquation
            frameUniformBytesCurrent = false
        }

        // Fill the exposed cut faces of the participating (closed) meshes. It binds `frameUniforms`
        // verbatim at index 1, which is exactly what the caller's next layer expects to find there.
        if encodeClipCapPass(
            items: clipParticipatingOpaqueItems,
            frameUniforms: frameUniforms,
            encoder: encoder,
            stats: &stats,
            frameSlot: frameSlot,
            instanceFrame: instanceFrame,
            sampleCount: sampleCount,
            hiZCulledObjectIDs: hiZCulledObjectIDs,
            shaderColorFormat: shaderColorFormat
        ) {
            frameUniformBytesCurrent = true
        }

        // Restore the standard forward pipeline for any layers drawn after the opaque block.
        encoderState.setRenderPipelineState(pipeline, on: encoder)
        return frameUniformBytesCurrent
    }

    /// Draws the cap fill for `items` with front-face culling and `f_clip_cap`, filling the interior
    /// back-faces that the forward cut exposed so a sliced closed mesh reads as solid. The cap draw
    /// reads only hot geometry, so it needs no cold material lookup.
    ///
    /// - Returns: `true` when the pass encoded, having bound its own copy of `frameUniforms` at
    ///   vertex/fragment index 1.
    private func encodeClipCapPass(
        items: [RasterRenderItemHot],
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
            cold: [],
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

    /// Resolves each distinct mesh's GPU buffers once per pass into a slot-indexed array, so the draw
    /// loop reads an array element instead of taking the resource-cache lock and hashing the mesh key
    /// on every draw (the profiled item-6 hotspot: 1,600 locked UUID-keyed lookups per grid10k frame
    /// collapse to one per distinct mesh). Reuses its storage across frames.
    private func resolveMeshBufferSlots<Items: RandomAccessCollection>(
        for items: Items
    ) where Items.Element == RasterRenderItemHot {
        meshBufferSlots.removeAll(keepingCapacity: true)
        for item in items {
            let slot = Int(item.meshSlot)
            if slot >= meshBufferSlots.count {
                meshBufferSlots.append(
                    contentsOf: repeatElement(nil, count: slot - meshBufferSlots.count + 1)
                )
            }
            if meshBufferSlots[slot] == nil {
                meshBufferSlots[slot] = resourceCache.cachedBuffers(for: item.mesh)
            }
        }
    }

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

    /// Buffers resolved for `slot` this pass, or `nil` when the mesh has no cached GPU buffers — the
    /// draw is then skipped, exactly as the old per-draw cache lookup skipped a miss.
    private func meshBufferSlot(_ slot: UInt32) -> GPUMeshBuffers? {
        let index = Int(slot)
        guard index >= 0, index < meshBufferSlots.count else { return nil }
        return meshBufferSlots[index]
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
        guard item.vertexCount > 0, let buffers = meshBufferSlot(item.meshSlot) else { return }

        if let basePipeline {
            encoderState.setRenderPipelineState(basePipeline, on: encoder)
        }
        if bindsCullMode {
            encoderState.setCullMode(MetalMaterialBinder.metalCullMode(for: item.cullMode), on: encoder)
        }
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
            normalMatrix: item.normalMatrix,
            clipControl: clipControl
        )
        encoder.setVertexBytes(&drawUniforms, length: MemoryLayout<GPUDrawUniforms>.stride, index: 2)
        // `setVertexBytes` replaces the index-2 binding out of band; drop the tracked instance
        // buffer so a following instanced draw re-binds it.
        encoderState.invalidateVertexBuffer(index: 2)

        encoderState.setVertexBuffer(buffers.vertexBuffer, offset: 0, index: 0, on: encoder)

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

    private func drawInstancedMesh(
        item: RasterRenderItemHot,
        instanceCount: Int,
        baseInstance: Int,
        instanceBuffer: MTLBuffer,
        cold: [RasterRenderItemCold],
        encoder: MTLRenderCommandEncoder,
        stats: inout RendererStats,
        basePipeline: MTLRenderPipelineState?,
        shaderPipelineMode: ShaderPipelineMode,
        sampleCount: Int,
        shaderColorFormat: MTLPixelFormat?,
        bindsMaterial: Bool,
        bindsCullMode: Bool
    ) {
        // Same ordering rule as `drawMesh`: no binds before the geometry is known to be drawable.
        guard item.vertexCount > 0, instanceCount > 1, let buffers = meshBufferSlot(item.meshSlot) else { return }

        if let basePipeline {
            encoderState.setRenderPipelineState(basePipeline, on: encoder)
        }
        if bindsCullMode {
            encoderState.setCullMode(MetalMaterialBinder.metalCullMode(for: item.cullMode), on: encoder)
        }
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
