import Foundation
import Metal

/// Raster velocity / motion-vector pass.
///
/// Re-draws opaque scene geometry into an `rg16Float` motion target — screen-space pixel delta
/// current→previous (`prevPixel - curPixel`, y-down), the same encoding as the path tracer's
/// motion AOV and the MetalFX convention — with its own single-sample depth buffer, independent
/// of the multisampled forward pass (the SSR G-buffer prepass structure). The motion target is
/// shared temporal infrastructure: TAA reprojection consumes it now; SSGI/SSR history
/// stabilization consume it in later R-lane slices.
///
/// Motion sources:
/// - **Camera reprojection everywhere:** the pass tracks the previous frame's view-projection and
///   projects each fragment through both matrices. Callers must supply the **jitter-free**
///   view-projection (TAA jitters the projection it renders color with, but motion vectors stay
///   jitter-free — the PT/MetalFX convention, test-locked on the PT side).
/// - **Per-object motion for rigid movers:** previous world transforms are tracked by stable
///   ``RendererObjectID`` via the shared ``ObjectMotionTracker`` policy (one policy for the PT
///   AOV and this pass). New objects and deformers fall back to
///   camera-only motion; TAA's disocclusion/clamp rejects their stale history.
///
/// Pixels no geometry covers keep the clear value `(0, 0)` — background/sky is treated as static.
///
/// While screen-space GI runs, the pass also writes each opaque fragment's interpolated world normal
/// to a second target (``normalPixelFormat``, octahedral) for the SSGI gather; frames without SSGI
/// keep the motion-only pipelines and allocate no normal target.
///
/// While injected reflections run, it also writes the reflection surface to a third target
/// (``reflectionSurfaceTexture``): the world normal, the roughness of the material's smoothest lobe
/// and its metallic, the G-buffer the reflection trace reads. The trace then needs no geometry pass of
/// its own, so the scene is drawn once here for motion, normals and reflections together.
///
/// Encoded only while a temporal consumer (TAA) is active, so a build with TAA off encodes
/// nothing and stays byte-identical. Targets are renderer-owned render targets, **not uploads** —
/// the static-scene zero-upload assertions (`LiveRenderPathSmokeTests`) are unaffected.
///
/// - Important: Rendering and tracking are nonisolated so the render worker can own the encode;
///   callers must serialize access (single in-flight frame, like the other raster passes). Call
///   ``encode(items:viewProjection:resourceCache:hiZCulledObjectIDs:commandBuffer:stats:)``
///   exactly once per rendered live frame while active — it advances the per-object tracking.
final class MetalVelocityPass: @unchecked Sendable {
    /// Motion target format: `rg` = screen-space pixel delta current→previous.
    static let motionPixelFormat: MTLPixelFormat = .rg16Float
    /// Private depth buffer format for the velocity re-draw.
    static let depthPixelFormat: MTLPixelFormat = .depth32Float
    /// Screen-space GI normal target: the world normal, octahedral-encoded (`Velocity.metal`).
    static let normalPixelFormat: MTLPixelFormat = .rg16Snorm

    /// Which outputs a pipeline set writes, and whether it clips to the section plane.
    private struct PipelineVariant: Hashable {
        var clipped = false
        var normals = false
        var reflections = false
    }

    /// The four draw shapes' pipelines for one ``PipelineVariant``.
    private struct PipelineSet {
        let opaque: MTLRenderPipelineState
        /// Instanced vertex variant (`v_velocity_instanced`); reads the per-object uniforms as a
        /// buffer indexed by `instance_id`. Adjacent same-mesh opaque runs draw as one call.
        let instanced: MTLRenderPipelineState
        /// Alpha-tested variants, used only for masked items so opaque geometry keeps the leaner
        /// vertex input.
        let cutout: MTLRenderPipelineState
        let instancedCutout: MTLRenderPipelineState

        static func make(device: MTLDevice, library: MTLLibrary, variant: PipelineVariant) throws -> PipelineSet {
            let (clipped, normals, reflections) = (variant.clipped, variant.normals, variant.reflections)
            return try PipelineSet(
                opaque: MetalPipelineFactory.makeVelocityPipelineState(
                    device: device, library: library, sectionClipping: clipped, writesNormals: normals,
                    writesReflections: reflections),
                instanced: MetalPipelineFactory.makeVelocityPipelineState(
                    device: device, library: library, instanced: true, sectionClipping: clipped,
                    writesNormals: normals, writesReflections: reflections),
                cutout: MetalPipelineFactory.makeVelocityCutoutPipelineState(
                    device: device, library: library, sectionClipping: clipped, writesNormals: normals,
                    writesReflections: reflections),
                instancedCutout: MetalPipelineFactory.makeVelocityCutoutPipelineState(
                    device: device, library: library, instanced: true, sectionClipping: clipped,
                    writesNormals: normals, writesReflections: reflections))
        }
    }

    /// The reflection surface a material without one writes: fully rough, so nothing is traced there.
    private static let roughReflectionSurface = SIMD2<Float>(1, 0)

    private let device: MTLDevice
    /// Pipeline sets by variant. ``configure(library:)`` builds every variant but the one writing
    /// normals and reflections together, which the first frame that needs it builds.
    private var pipelineSets: [PipelineVariant: PipelineSet] = [:]
    private var library: MTLLibrary?
    /// Frame-slot-isolated draw-uniform ring for the instanced path (velocity carries model +
    /// prevModel, so it cannot share the forward `MetalDrawUniformRing`).
    private var uniformRing: MetalVelocityUniformRing?
    /// Reused planning + packing scratch (caller-owned like the forward encoder's slots).
    private var runsScratch: [RasterInstanceBatchRun] = []
    private var uniformScratch: [GPUVelocityDrawUniforms] = []
    /// Index of each item's first record in ``uniformScratch`` (an instance-set cluster has several).
    private var recordBaseScratch: [Int] = []
    private var depthState: MTLDepthStencilState?
    /// The motion target written by the last ``encode`` (valid after a successful encode).
    private(set) var motionTexture: MTLTexture?
    /// The velocity re-draw's depth (valid after a successful encode). TAA samples it for
    /// closest-depth velocity dilation.
    private(set) var depthTexture: MTLTexture?
    /// The world-normal target, allocated on the first encode that writes normals.
    private var normalTargetStorage: MTLTexture?
    /// Whether the last encode wrote ``normalTexture``.
    private var lastEncodeWroteNormals = false
    /// The reflection surface target, allocated on the first encode that writes it.
    private var reflectionSurfaceStorage: MTLTexture?
    /// Whether the last encode wrote ``reflectionSurfaceTexture``.
    private var lastEncodeWroteReflections = false
    /// The reflection surface bound at fragment buffer 3 in the encoder being filled; `nil` while the
    /// pass writes none.
    private var boundReflectionSurface: SIMD2<Float>?
    private var motionTracker = ObjectMotionTracker()
    private let motionFlagLock = NSLock()
    private var hadObjectMotionStorage = false
    /// Previous frame's (jitter-free) view-projection; `nil` until the first encoded frame — the
    /// first frame reprojects with the current matrix, i.e. zero camera motion.
    private var previousViewProjection: Matrix4x4?

    init(device: MTLDevice) {
        self.device = device
        // Made here: the main actor may reset it while `configure` runs on another thread.
        uniformRing = MetalVelocityUniformRing(device: device, frameSlotCount: MetalDrawUniformRing.liveFrameSlotCount)
    }

    /// Whether the pipeline is ready (set once the shader library is configured).
    var isReady: Bool { pipelineSets[PipelineVariant()] != nil }

    /// The world normals the last encode wrote (`nil` when it wrote none): octahedral-encoded
    /// ``normalPixelFormat``, same size and depth as ``motionTexture``.
    var normalTexture: MTLTexture? { lastEncodeWroteNormals ? normalTargetStorage : nil }

    /// The reflection surface the last encode wrote (`nil` when it wrote none): the
    /// `MetalScreenSpaceReflectionPass.gBufferPixelFormat` G-buffer, same size and depth as
    /// ``motionTexture``.
    var reflectionSurfaceTexture: MTLTexture? { lastEncodeWroteReflections ? reflectionSurfaceStorage : nil }

    func configure(library: MTLLibrary) throws {
        self.library = library
        var sets: [PipelineVariant: PipelineSet] = [:]
        for clipped in [false, true] {
            for (normals, reflections) in [(false, false), (true, false), (false, true)] {
                let variant = PipelineVariant(clipped: clipped, normals: normals, reflections: reflections)
                sets[variant] = try PipelineSet.make(device: device, library: library, variant: variant)
            }
        }
        pipelineSets = sets
        let depthDescriptor = MTLDepthStencilDescriptor()
        depthDescriptor.depthCompareFunction = .less
        depthDescriptor.isDepthWriteEnabled = true
        depthState = device.makeDepthStencilState(descriptor: depthDescriptor)
    }

    /// Releases targets and drops all temporal tracking.
    func reset() {
        motionTexture = nil
        depthTexture = nil
        normalTargetStorage = nil
        lastEncodeWroteNormals = false
        reflectionSurfaceStorage = nil
        lastEncodeWroteReflections = false
        uniformRing?.reset()
        invalidateHistory()
    }

    /// Drops temporal tracking (previous object transforms + previous view-projection) without
    /// releasing targets: the next frame reprojects onto itself (zero motion). Call on content
    /// discontinuities that invalidate temporal history (scene swap, camera teleport, resize).
    func invalidateHistory() {
        motionTracker.reset()
        previousViewProjection = nil
        motionFlagLock.lock()
        hadObjectMotionStorage = false
        motionFlagLock.unlock()
    }

    /// Whether the last encoded frame carried any per-object motion (a tracked rigid mover).
    /// The renderer's TAA settle logic reads this on the main actor one frame later to keep the
    /// on-demand viewport awake while movers leave unconverged history; the lock covers the
    /// worker-write/main-read handoff (frames are already serialized one-in-flight).
    var hadObjectMotionLastEncode: Bool {
        motionFlagLock.lock()
        defer { motionFlagLock.unlock() }
        return hadObjectMotionStorage
    }

    /// Ensures the motion + depth targets exist at `width`×`height`. Returns `nil` on allocation
    /// failure or a degenerate size.
    func targets(width: Int, height: Int) -> (motion: MTLTexture, depth: MTLTexture)? {
        guard width > 0, height > 0 else { return nil }
        if let motion = motionTexture, let depth = depthTexture,
           motion.width == width, motion.height == height {
            return (motion, depth)
        }

        let motionDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: Self.motionPixelFormat, width: width, height: height, mipmapped: false)
        motionDescriptor.storageMode = .private
        motionDescriptor.usage = [.renderTarget, .shaderRead]

        let depthDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: Self.depthPixelFormat, width: width, height: height, mipmapped: false)
        depthDescriptor.storageMode = .private
        // `.shaderRead` so TAA disocclusion can compare against the velocity-pass depth.
        depthDescriptor.usage = [.renderTarget, .shaderRead]

        guard let motion = device.makeTexture(descriptor: motionDescriptor),
              let depth = device.makeTexture(descriptor: depthDescriptor) else {
            motionTexture = nil
            depthTexture = nil
            return nil
        }
        motion.label = "Velocity Motion"
        depth.label = "Velocity Depth"
        motionTexture = motion
        depthTexture = depth
        return (motion, depth)
    }

    /// Ensures the world-normal target exists at `width`×`height`; `nil` on allocation failure.
    private func normalTarget(width: Int, height: Int) -> MTLTexture? {
        if let normals = normalTargetStorage, normals.width == width, normals.height == height {
            return normals
        }
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: Self.normalPixelFormat, width: width, height: height, mipmapped: false)
        descriptor.storageMode = .private
        descriptor.usage = [.renderTarget, .shaderRead]
        normalTargetStorage = device.makeTexture(descriptor: descriptor)
        normalTargetStorage?.label = "Velocity Normals"
        return normalTargetStorage
    }

    /// Ensures the reflection surface target exists at `width`×`height`; `nil` on allocation failure.
    private func reflectionSurfaceTarget(width: Int, height: Int) -> MTLTexture? {
        if let surface = reflectionSurfaceStorage, surface.width == width, surface.height == height {
            return surface
        }
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: MetalScreenSpaceReflectionPass.gBufferPixelFormat, width: width, height: height,
            mipmapped: false)
        descriptor.storageMode = .private
        descriptor.usage = [.renderTarget, .shaderRead]
        reflectionSurfaceStorage = device.makeTexture(descriptor: descriptor)
        reflectionSurfaceStorage?.label = "Velocity Reflection Surface"
        return reflectionSurfaceStorage
    }

    /// The pipeline set for `variant`, building it on first use when ``configure(library:)`` did not.
    private func pipelineSet(_ variant: PipelineVariant) -> PipelineSet? {
        if let set = pipelineSets[variant] { return set }
        guard let library, let set = try? PipelineSet.make(device: device, library: library, variant: variant) else {
            return nil
        }
        pipelineSets[variant] = set
        return set
    }

    /// Encodes the velocity re-draw for one frame and advances the per-object motion tracking.
    ///
    /// - Parameters:
    ///   - items: The **opaque** items to draw (the caller applies the same layer/transparency
    ///     split as the forward pass; transparent surfaces carry no meaningful single-layer motion).
    ///   - clipPlane: Captured section plane. Main-layer participants match the forward cut and
    ///     kept back-face cap; background and opted-out objects remain whole.
    ///   - viewProjection: This frame's **jitter-free** view-projection (see the type docs).
    ///   - width:/height: Motion target size in pixels (the render — not drawable — resolution).
    ///   - resourceCache: Mesh buffer cache shared with the forward pass (read-only here; the
    ///     buffers were uploaded for the forward draw, so this pass never uploads).
    ///   - hiZCulledObjectIDs: Objects Hi-Z visibility culled this frame (skipped, matching forward).
    ///   - writesNormals: Also write world normals to ``normalTexture`` (screen-space GI). Falls back
    ///     to motion only when the normal target cannot be allocated.
    ///   - writesReflections: Also write the reflection surface to ``reflectionSurfaceTexture``
    ///     (injected reflections). Left out when its target cannot be allocated.
    ///   - commandBuffer: The live frame's command buffer.
    ///   - stats: Frame stats (draw calls accumulate).
    /// - Returns: `true` if the pass encoded (targets + pipeline ready), `false` otherwise.
    @discardableResult
    func encode(
        items: [RasterRenderItemHot],
        cold: [RasterRenderItemCold] = [],
        clipPlane: ClipPlane? = nil,
        viewProjection: Matrix4x4,
        width: Int,
        height: Int,
        resourceCache: MetalResourceCache,
        hiZCulledObjectIDs: Set<UInt64>? = nil,
        frameSlot: Int = 0,
        usesInstancing: Bool = false,
        writesNormals: Bool = false,
        writesReflections: Bool = false,
        commandBuffer: MTLCommandBuffer,
        stats: inout RendererStats
    ) -> Bool {
        lastEncodeWroteNormals = false
        lastEncodeWroteReflections = false
        boundReflectionSurface = nil
        guard let depthState, let targets = targets(width: width, height: height) else {
            return false
        }
        let normals = writesNormals ? normalTarget(width: width, height: height) : nil
        let reflectionSurface = writesReflections ? reflectionSurfaceTarget(width: width, height: height) : nil
        let variant = PipelineVariant(clipped: clipPlane != nil, normals: normals != nil,
                                      reflections: reflectionSurface != nil)
        guard let pipelineSet = pipelineSet(variant) else {
            return false
        }

        // Advance tracking first so the policy sees every frame exactly once, then resolve the
        // matrices this frame reprojects with.
        let deltas = motionTracker.advanceAndComputeDeltas(itemCount: items.count) { index in
            let item = items[index]
            return ObjectMotionTracker.Item(
                objectID: item.objectID,
                worldMatrix: item.worldMatrix,
                meshContentVersion: item.mesh.contentVersion
            )
        }
        let previous = previousViewProjection ?? viewProjection
        previousViewProjection = viewProjection
        motionFlagLock.lock()
        hadObjectMotionStorage = !deltas.isEmpty
        motionFlagLock.unlock()

        let descriptor = MTLRenderPassDescriptor()
        descriptor.colorAttachments[0].texture = targets.motion
        descriptor.colorAttachments[0].loadAction = .clear
        descriptor.colorAttachments[0].storeAction = .store
        descriptor.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
        if let normals {
            // Pixels no geometry covers have no normal; the gather skips them by depth.
            descriptor.colorAttachments[1].texture = normals
            descriptor.colorAttachments[1].loadAction = .dontCare
            descriptor.colorAttachments[1].storeAction = .store
        }
        if let reflectionSurface {
            // Pixels no geometry covers read as fully rough; the trace skips them by depth anyway.
            descriptor.colorAttachments[2].texture = reflectionSurface
            descriptor.colorAttachments[2].loadAction = .clear
            descriptor.colorAttachments[2].storeAction = .store
            descriptor.colorAttachments[2].clearColor = MTLClearColor(
                red: 0.5, green: 0.5, blue: Double(Self.roughReflectionSurface.x), alpha: 0)
        }
        descriptor.depthAttachment.texture = targets.depth
        descriptor.depthAttachment.loadAction = .clear
        descriptor.depthAttachment.clearDepth = 1
        descriptor.depthAttachment.storeAction = .store

        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: descriptor) else {
            return false
        }
        encoder.label = "Velocity"
        // Each draw path sets its own pipeline (the instanced path switches per run), so this pass
        // does not pre-bind one here — that would be a redundant-state validation warning when the
        // first run rebinds the same scalar pipeline.
        encoder.setDepthStencilState(depthState)
        encoder.setFrontFacing(.counterClockwise) // engine-wide winding (matches the forward pass)
        // One memo per encoder — this pass opens exactly one.
        var cutoutState = MetalAlphaCutoutEncoderState()

        var frameUniforms = GPUVelocityFrameUniforms(
            viewProj: viewProjection.metalSIMD,
            prevViewProj: previous.metalSIMD,
            viewport: SIMD4<Float>(Float(width), Float(height), 0, 0)
        )
        encoder.setVertexBytes(&frameUniforms, length: MemoryLayout<GPUVelocityFrameUniforms>.stride, index: 1)
        encoder.setFragmentBytes(&frameUniforms, length: MemoryLayout<GPUVelocityFrameUniforms>.stride, index: 1)

        // Instanced path (mirrors the forward encoder): pack the per-object uniforms once, plan
        // maximal same-mesh runs, and draw each run as one instanced call. Any precondition failure
        // (no ring, no eligible item, over-limit upload) falls through to the scalar loop, so
        // motion is never dropped — the output is byte-identical either way (same per-vertex math).
        lastEncodeWroteNormals = normals != nil
        lastEncodeWroteReflections = reflectionSurface != nil
        if reflectionSurface != nil {
            bindReflectionSurface(Self.roughReflectionSurface, encoder: encoder)
        }
        if usesInstancing,
           encodeInstancedRuns(
               items: items, cold: cold, deltas: deltas, frameSlot: frameSlot, clipPlane: clipPlane,
               pipelineSet: pipelineSet, cutoutState: &cutoutState,
               encoder: encoder, resourceCache: resourceCache,
               hiZCulledObjectIDs: hiZCulledObjectIDs, stats: &stats) {
            encoder.endEncoding()
            return true
        }

        var boundPipelineID: ObjectIdentifier?
        var boundVertexBufferID: ObjectIdentifier?
        var encodedCullMode: MTLCullMode?
        var encodedDepthBias = MeshDepthBias.none
        // The forward cap is the kept back-face surface, not an analytic plane intersection.
        // Reuse its clipping and front-cull policy, without applying the material's alpha mask.
        for phase in 0 ..< (clipPlane == nil ? 1 : 2) {
            let isCap = phase == 1
            for (index, item) in items.enumerated() {
                if isCap && !participatesInClip(item) { continue }
                if let hiZCulledObjectIDs, hiZCulledObjectIDs.contains(item.visibilityObjectID) { continue }
                guard item.vertexCount > 0,
                      let buffers = resourceCache.cachedBuffers(for: item.mesh, slot: item.meshSlot) else { continue }

                selectPipeline(
                    for: item,
                    cold: cold,
                    opaquePipeline: pipelineSet.opaque,
                    cutoutVariant: isCap ? nil : pipelineSet.cutout,
                    boundPipelineID: &boundPipelineID,
                    cutoutState: &cutoutState,
                    encoder: encoder,
                    resourceCache: resourceCache,
                    stats: &stats
                )
                bindReflectionSurface(of: item, cold: cold, encoder: encoder)
                let cullMode: MTLCullMode = isCap ? .front : MetalMaterialBinder.metalCullMode(for: item.cullMode)
                if cullMode != encodedCullMode {
                    encoder.setCullMode(cullMode)
                    encodedCullMode = cullMode
                }
                setDepthBias(item.depthBias, encoded: &encodedDepthBias, encoder: encoder)
                if boundVertexBufferID != ObjectIdentifier(buffers.vertexBuffer) {
                    encoder.setVertexBuffer(buffers.vertexBuffer, offset: 0, index: 0)
                    boundVertexBufferID = ObjectIdentifier(buffers.vertexBuffer)
                }
                // An instance-set cluster draws each instance in turn.
                for copy in 0..<item.instanceCount {
                    var drawUniforms = velocityUniforms(item: item, copy: copy, cold: cold,
                                                        delta: deltas[index], clipPlane: clipPlane)
                    encoder.setVertexBytes(&drawUniforms, length: MemoryLayout<GPUVelocityDrawUniforms>.stride,
                                           index: 2)
                    if let indexBuffer = buffers.indexBuffer {
                        encoder.drawIndexedPrimitives(
                            type: .triangle, indexCount: buffers.indexCount, indexType: .uint32,
                            indexBuffer: indexBuffer, indexBufferOffset: 0)
                    } else {
                        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: buffers.vertexCount)
                    }
                    stats.drawCallCount += 1
                }
            }
        }
        encoder.endEncoding()
        return true
    }

    /// One copy's velocity uniforms. `prevModel = delta * model` reconstructs the previous world
    /// transform for tracked rigid movers (an instance set's delta is its node's, which moves every
    /// instance rigidly); everything else reprojects with its current transform (camera-only).
    private func velocityUniforms(item: RasterRenderItemHot, copy: Int, cold: [RasterRenderItemCold],
                                  delta: Matrix4x4?, clipPlane: ClipPlane?) -> GPUVelocityDrawUniforms {
        let model = item.copyTransform(copy, cold: cold).world
        let prevModel = delta.map { $0 * model } ?? model
        let participates = participatesInClip(item)
        return GPUVelocityDrawUniforms(model: model.metalSIMD, prevModel: prevModel.metalSIMD,
                                       clipPlane: participates ? (clipPlane?.equation ?? .zero) : .zero,
                                       clipBound: participates ? (clipPlane?.boundEquation ?? .zero) : .zero)
    }

    /// Encodes `bias` when it differs from what the encoder holds, so the velocity depth test resolves
    /// overlapping surfaces exactly as the forward pass does. A fresh encoder starts unbiased.
    private func setDepthBias(_ bias: MeshDepthBias, encoded: inout MeshDepthBias, encoder: MTLRenderCommandEncoder) {
        let bias = bias.isNone ? MeshDepthBias.none : bias
        guard bias != encoded else { return }
        encoded = bias
        bias.encode(on: encoder)
    }

    /// Binds the reflection surface of `item`'s material when this encode writes one and it differs
    /// from the bound value. Instanced runs share a material, so their first item speaks for them.
    private func bindReflectionSurface(of item: RasterRenderItemHot, cold: [RasterRenderItemCold],
                                       encoder: MTLRenderCommandEncoder) {
        guard boundReflectionSurface != nil else { return }
        let surface = cold.indices.contains(item.coldIndex)
            ? cold[item.coldIndex].materialBox.reflectionSurface : Self.roughReflectionSurface
        bindReflectionSurface(surface, encoder: encoder)
    }

    private func bindReflectionSurface(_ surface: SIMD2<Float>, encoder: MTLRenderCommandEncoder) {
        guard surface != boundReflectionSurface else { return }
        var value = surface
        encoder.setFragmentBytes(&value, length: MemoryLayout<SIMD2<Float>>.stride, index: 3)
        boundReflectionSurface = surface
    }

    /// Background geometry is never section-clipped; main-layer opt-outs match forward drawing.
    private func participatesInClip(_ item: RasterRenderItemHot) -> Bool {
        item.renderLayer == .main && !item.ignoresClipPlane
    }

    /// Points the encoder at the alpha-tested velocity pipeline (binding the mask) for a masked item
    /// and at the ordinary one otherwise, skipping redundant pipeline switches. A scene with no
    /// cutout material encodes exactly the pipeline sequence it did before the channel existed.
    private func selectPipeline(
        for item: RasterRenderItemHot,
        cold: [RasterRenderItemCold],
        opaquePipeline: MTLRenderPipelineState,
        cutoutVariant: MTLRenderPipelineState?,
        boundPipelineID: inout ObjectIdentifier?,
        cutoutState: inout MetalAlphaCutoutEncoderState,
        encoder: MTLRenderCommandEncoder,
        resourceCache: MetalResourceCache,
        stats: inout RendererStats
    ) {
        var cutout: MetalAlphaCutoutBinding?
        if item.isAlphaCutout, cutoutVariant != nil, cold.indices.contains(item.coldIndex) {
            cutout = MetalAlphaCutout.binding(
                for: cold[item.coldIndex].material,
                resourceCache: resourceCache,
                stats: &stats
            )
        }
        let pipelineForItem = cutout != nil ? (cutoutVariant ?? opaquePipeline) : opaquePipeline
        let id = ObjectIdentifier(pipelineForItem)
        if boundPipelineID != id {
            encoder.setRenderPipelineState(pipelineForItem)
            boundPipelineID = id
        }
        if let cutout {
            cutoutState.bind(cutout, on: encoder)
        }
    }

    /// Packs the per-object velocity uniforms once and draws the planner's runs (instanced runs as
    /// one call, ineligible/singleton runs scalar). Returns `false` — having drawn nothing — when a
    /// precondition fails (no ring/pipeline, no eligible item, or an over-limit upload), so the
    /// caller runs the scalar loop; `true` after
    /// drawing every non-culled item. The per-vertex math is identical to the scalar path, so the
    /// motion output is byte-identical.
    private func encodeInstancedRuns(
        items: [RasterRenderItemHot],
        cold: [RasterRenderItemCold],
        deltas: [Int: Matrix4x4],
        frameSlot: Int,
        clipPlane: ClipPlane?,
        pipelineSet: PipelineSet,
        cutoutState: inout MetalAlphaCutoutEncoderState,
        encoder: MTLRenderCommandEncoder,
        resourceCache: MetalResourceCache,
        hiZCulledObjectIDs: Set<UInt64>?,
        stats: inout RendererStats
    ) -> Bool {
        guard let uniformRing, !items.isEmpty else { return false }
        // This pass owns a compact uniform store: run.itemRange indexes that store, while
        // coldIndex and instanceBufferIndex keep their original snapshot identities. Filtering
        // transparent items must not turn a valid subset into a scalar-only frame.
        var hasEligibleItem = false
        for item in items {
            hasEligibleItem = hasEligibleItem || item.isInstanceBatchEligible || item.instanceCount > 1
        }
        guard hasEligibleItem else { return false }

        // One record per drawn copy, items in order: consecutive items stay consecutive here, so a
        // planner run (consecutive items) is one contiguous record range starting at its first item's base.
        uniformScratch.removeAll(keepingCapacity: true)
        recordBaseScratch.removeAll(keepingCapacity: true)
        uniformScratch.reserveCapacity(items.count)
        recordBaseScratch.reserveCapacity(items.count)
        for (index, item) in items.enumerated() {
            recordBaseScratch.append(uniformScratch.count)
            if deltas[index] == nil, clipPlane == nil, cold.indices.contains(item.coldIndex),
               let block = cold[item.coldIndex].instances {
                // A still set without a clip plane: its records are built once per block.
                uniformScratch.append(contentsOf: block.stillVelocityUniforms[cold[item.coldIndex].instanceRange])
                continue
            }
            for copy in 0..<item.instanceCount {
                uniformScratch.append(velocityUniforms(item: item, copy: copy, cold: cold, delta: deltas[index],
                                                       clipPlane: clipPlane))
            }
        }
        guard let binding = uniformRing.upload(uniformScratch, frameSlot: frameSlot) else { return false }

        RasterInstanceBatchPlanner.fillRuns(items: items, excludedObjectIDs: hiZCulledObjectIDs, into: &runsScratch)

        var encodedCullMode: MTLCullMode?
        var encodedDepthBias = MeshDepthBias.none
        var boundPipelineID: ObjectIdentifier?
        var boundVertexBufferID: ObjectIdentifier?
        var instanceUniformsBound = false
        for phase in 0 ..< (clipPlane == nil ? 1 : 2) {
            let isCap = phase == 1
            for run in runsScratch {
                let firstItem = items[run.itemRange.lowerBound]
                if isCap && !participatesInClip(firstItem) { continue }
                let cullMode: MTLCullMode = isCap ? .front : MetalMaterialBinder.metalCullMode(for: firstItem.cullMode)
                if cullMode != encodedCullMode {
                    encoder.setCullMode(cullMode)
                    encodedCullMode = cullMode
                }
                // The batch key makes a run bias-homogeneous, and a scalar run is one item.
                setDepthBias(firstItem.depthBias, encoded: &encodedDepthBias, encoder: encoder)
                switch run.mode {
                case .instanced:
                    guard firstItem.vertexCount > 0,
                          let buffers = resourceCache.cachedBuffers(for: firstItem.mesh, slot: firstItem.meshSlot) else { continue }
                    // Runs are material-homogeneous, so the first item decides the run's pipeline.
                    selectPipeline(
                        for: firstItem,
                        cold: cold,
                        opaquePipeline: pipelineSet.instanced,
                        cutoutVariant: isCap ? nil : pipelineSet.instancedCutout,
                        boundPipelineID: &boundPipelineID,
                        cutoutState: &cutoutState,
                        encoder: encoder,
                        resourceCache: resourceCache,
                        stats: &stats
                    )
                    bindReflectionSurface(of: firstItem, cold: cold, encoder: encoder)
                    // instance_id indexes this pass's compact upload, not the owning snapshot.
                    // The planner still splits source-index holes to preserve deterministic runs.
                    if !instanceUniformsBound {
                        encoder.setVertexBuffer(binding.buffer, offset: 0, index: 2)
                        instanceUniformsBound = true
                    }
                    if boundVertexBufferID != ObjectIdentifier(buffers.vertexBuffer) {
                        encoder.setVertexBuffer(buffers.vertexBuffer, offset: 0, index: 0)
                        boundVertexBufferID = ObjectIdentifier(buffers.vertexBuffer)
                    }
                    if let indexBuffer = buffers.indexBuffer {
                        encoder.drawIndexedPrimitives(
                            type: .triangle, indexCount: buffers.indexCount, indexType: .uint32,
                            indexBuffer: indexBuffer, indexBufferOffset: 0,
                            instanceCount: run.instanceCount, baseVertex: 0,
                            baseInstance: recordBaseScratch[run.itemRange.lowerBound])
                    } else {
                        encoder.drawPrimitives(
                            type: .triangle, vertexStart: 0, vertexCount: firstItem.vertexCount,
                            instanceCount: run.instanceCount, baseInstance: recordBaseScratch[run.itemRange.lowerBound])
                    }
                    stats.drawCallCount += 1
                case .scalar:
                    for index in run.itemRange {
                        let item = items[index]
                        guard item.vertexCount > 0,
                              let buffers = resourceCache.cachedBuffers(for: item.mesh, slot: item.meshSlot) else { continue }
                        selectPipeline(
                            for: item,
                            cold: cold,
                            opaquePipeline: pipelineSet.opaque,
                            cutoutVariant: isCap ? nil : pipelineSet.cutout,
                            boundPipelineID: &boundPipelineID,
                            cutoutState: &cutoutState,
                            encoder: encoder,
                            resourceCache: resourceCache,
                            stats: &stats
                        )
                        bindReflectionSurface(of: item, cold: cold, encoder: encoder)
                        if boundVertexBufferID != ObjectIdentifier(buffers.vertexBuffer) {
                            encoder.setVertexBuffer(buffers.vertexBuffer, offset: 0, index: 0)
                            boundVertexBufferID = ObjectIdentifier(buffers.vertexBuffer)
                        }
                        instanceUniformsBound = false
                        for copy in 0..<item.instanceCount {
                            var draw = uniformScratch[recordBaseScratch[index] + copy]
                            encoder.setVertexBytes(&draw, length: MemoryLayout<GPUVelocityDrawUniforms>.stride,
                                                   index: 2)
                            if let indexBuffer = buffers.indexBuffer {
                                encoder.drawIndexedPrimitives(
                                    type: .triangle, indexCount: buffers.indexCount, indexType: .uint32,
                                    indexBuffer: indexBuffer, indexBufferOffset: 0)
                            } else {
                                encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: item.vertexCount)
                            }
                            stats.drawCallCount += 1
                        }
                    }
                }
            }
        }
        return true
    }
}
