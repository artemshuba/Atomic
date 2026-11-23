import MetalKit
import simd

struct OverlayClipSegment: Equatable {
    var start: SIMD4<Float>
    var end: SIMD4<Float>
    var startWasClipped: Bool
    var endWasClipped: Bool
}

private struct ProjectedOverlayLineSegment {
    var start: SIMD2<Float>
    var end: SIMD2<Float>
    var endWasClipped: Bool
}

private struct CachedBillboardBatchBuffer {
    var revision: Int
    var instanceCount: Int
    var buffer: MTLBuffer
}

/// Draws viewport editor overlay lines and icons from value-type overlay settings.
///
/// The pass mutates per-frame and cached Metal buffers, so renderer code must serialize access.
/// Rendering itself is nonisolated to allow editor chrome encoding on the render worker.
final class MetalViewportOverlayPass: @unchecked Sendable {
    private let device: MTLDevice
    private var linePipeline: MTLRenderPipelineState?
    private var iconPipeline: MTLRenderPipelineState?
    private var instancedIconPipeline: MTLRenderPipelineState?
    private var billboardAlphaPipeline: MTLRenderPipelineState?
    private var billboardAdditivePipeline: MTLRenderPipelineState?
    private var iconVertexBuffers: [MTLBuffer?]
    private var handleVertexBuffers: [MTLBuffer?]
    private var billboardTemplateBuffer: MTLBuffer?
    private let frameSlotCount: Int

    // Instanced icon rendering: each glyph's geometry is built once into a local template
    // (`iconTemplateBuffers`) and drawn once per gizmo via per-instance center/size/colour
    // (`iconInstanceBuffers`), instead of regenerating every icon's circle/line geometry on the CPU
    // every frame (which dominated editor-chrome cost with many light gizmos).
    private var iconTemplateBuffers: [RendererOverlayIconGlyph: (buffer: MTLBuffer, vertexCount: Int)] = [:]
    private var iconInstanceBuffers: [RendererOverlayIconGlyph: [MTLBuffer?]] = [:]
    private var billboardTransientInstanceBuffers: [Int: [MTLBuffer?]] = [:]
    private var cachedBillboardBatchBuffers: [Int: CachedBillboardBatchBuffer] = [:]

    // World-line geometry cache. lines3D is world-space (projected in the vertex shader), so the built
    // vertex buffer is camera-independent and only changes when the lines do (the host bumps
    // `lines3DRevision`). Reuse the buffer while the revision is unchanged; rebuild every frame when the
    // host doesn't track a revision (revision 0).
    private var cachedLineBuffer: MTLBuffer?
    private var cachedLineRevision = 0
    private var cachedLineDepthTestedCount = 0
    private var cachedLineAlwaysVisibleCount = 0

    /// Depth-stencil state last encoded on the current overlay encoder. The sub-stages flip between
    /// the read-only and always-pass states per bucket; deduplicating here keeps a stage from
    /// re-encoding the state the previous stage already left bound (a validation warning). Reset at
    /// every `render(...)` — one call encodes exactly one encoder.
    private var encodedDepthStateID: ObjectIdentifier?

    private func setDepthStencilState(_ state: MTLDepthStencilState?, on encoder: MTLRenderCommandEncoder) {
        guard let state else { return }
        let id = ObjectIdentifier(state)
        guard id != encodedDepthStateID else { return }
        encodedDepthStateID = id
        encoder.setDepthStencilState(state)
    }

    init(device: MTLDevice, frameSlotCount: Int) {
        self.device = device
        self.frameSlotCount = frameSlotCount
        self.iconVertexBuffers = Array(repeating: nil, count: frameSlotCount)
        self.handleVertexBuffers = Array(repeating: nil, count: frameSlotCount)
        for glyph in RendererOverlayIconGlyph.allCases {
            iconInstanceBuffers[glyph] = Array(repeating: nil, count: frameSlotCount)
        }
    }

    @MainActor
    func configure(library: MTLLibrary, view: MTKView) throws {
        try configure(library: library, formats: MetalViewFormats(view: view))
    }

    func configure(library: MTLLibrary, formats: MetalViewFormats) throws {
        // Overlay lines render into the resolved single-sample drawable, not the MSAA pass.
        linePipeline = try MetalPipelineFactory.makeViewportGridPipelineState(
            device: device,
            library: library,
            formats: formats,
            sampleCount: 1
        )
        iconPipeline = try MetalPipelineFactory.makeViewportIconPipelineState(
            device: device,
            library: library,
            formats: formats
        )
        instancedIconPipeline = try MetalPipelineFactory.makeViewportIconInstancedPipelineState(
            device: device,
            library: library,
            formats: formats
        )
        billboardAlphaPipeline = try MetalPipelineFactory.makeViewportBillboardPipelineState(
            device: device,
            library: library,
            formats: formats,
            blendMode: .alpha
        )
        billboardAdditivePipeline = try MetalPipelineFactory.makeViewportBillboardPipelineState(
            device: device,
            library: library,
            formats: formats,
            blendMode: .additive
        )
    }

    /// Whether `render(...)` would emit any draw call for these inputs. The caller consults this
    /// before creating the overlay encoder — headless frames with no editor chrome (e.g. offscreen
    /// CLI rendering) must not end an encoder that encoded no GPU work (a Metal validation warning).
    /// Mirrors the top-level emptiness guards of the render sub-stages.
    func hasWork(settings: RendererViewportOverlaySettings?, handles: HandleSet?) -> Bool {
        if let handles, handles.isActive {
            return true
        }
        guard let settings, settings.isEnabled else { return false }
        return !settings.lines3D.isEmpty
            || settings.billboardBatches.contains { !$0.instances.isEmpty }
            || !settings.icons.isEmpty
            || !settings.screenLines.isEmpty
            || !settings.projectedQuads.isEmpty
            || !settings.projectedLines.isEmpty
    }

    func render(
        settings: RendererViewportOverlaySettings?,
        handles: HandleSet?,
        frameUniforms: GPUFrameUniforms,
        viewProjectionMatrix: Matrix4x4,
        drawableSize: CGSize,
        frameSlot: Int,
        depthReadOnlyState: MTLDepthStencilState?,
        depthAlwaysReadOnlyState: MTLDepthStencilState?,
        encoder: MTLRenderCommandEncoder
    ) {
        // One encoder per render() call: every overlay stage draws two-sided filled geometry, so cull
        // and fill mode are encoded once here and the per-bucket depth state is deduplicated below.
        encodedDepthStateID = nil
        encoder.setCullMode(.none)
        // No fill-mode set: fresh encoder, .fill is the default (see the selection wire pass).

        // Manipulation handles are chrome in the same category as the overlays below; draw them even
        // when `settings` is absent so a host can register handles without a full overlay settings block.
        drawHandlesIfNeeded(
            handles: handles,
            viewProjectionMatrix: viewProjectionMatrix,
            drawableSize: drawableSize,
            frameSlot: frameSlot,
            depthAlwaysReadOnlyState: depthAlwaysReadOnlyState,
            encoder: encoder
        )

        guard let settings, settings.isEnabled else {
            return
        }

        drawWorldLinesIfNeeded(
            lines: settings.lines3D,
            revision: settings.lines3DRevision,
            frameUniforms: frameUniforms,
            depthReadOnlyState: depthReadOnlyState,
            depthAlwaysReadOnlyState: depthAlwaysReadOnlyState,
            encoder: encoder
        )
        drawBillboardBatchesIfNeeded(
            batches: settings.billboardBatches,
            frameUniforms: frameUniforms,
            drawableSize: drawableSize,
            frameSlot: frameSlot,
            depthReadOnlyState: depthReadOnlyState,
            depthAlwaysReadOnlyState: depthAlwaysReadOnlyState,
            encoder: encoder
        )
        drawScreenPrimitivesIfNeeded(
            settings: settings,
            viewProjectionMatrix: viewProjectionMatrix,
            drawableSize: drawableSize,
            frameSlot: frameSlot,
            depthAlwaysReadOnlyState: depthAlwaysReadOnlyState,
            encoder: encoder
        )
    }

    private func drawWorldLinesIfNeeded(
        lines: [RendererOverlayLine3D],
        revision: Int,
        frameUniforms: GPUFrameUniforms,
        depthReadOnlyState: MTLDepthStencilState?,
        depthAlwaysReadOnlyState: MTLDepthStencilState?,
        encoder: MTLRenderCommandEncoder
    ) {
        guard !lines.isEmpty, let linePipeline else { return }

        let vertexStride = MemoryLayout<GPUViewportGridVertex>.stride

        let buffer: MTLBuffer
        let depthTestedCount: Int
        let alwaysVisibleCount: Int

        if revision != 0, revision == cachedLineRevision, let cached = cachedLineBuffer {
            // Lines unchanged since last build (world-space, camera-independent) — reuse the buffer and
            // skip the per-frame filter / vertex build / upload. (revision 0 = host not tracking → rebuild.)
            buffer = cached
            depthTestedCount = cachedLineDepthTestedCount
            alwaysVisibleCount = cachedLineAlwaysVisibleCount
        } else {
            // Both depth-mode groups share one buffer at different offsets.
            let depthTestedVertices = makeLineVertices(
                lines: lines.filter { $0.depthMode == .depthTested }
            )
            let alwaysVisibleVertices = makeLineVertices(
                lines: lines.filter { $0.depthMode == .alwaysVisible }
            )
            let vertices = depthTestedVertices + alwaysVisibleVertices
            guard !vertices.isEmpty else { return }
            let byteCount = vertices.count * vertexStride
            // Fresh dedicated buffer per rebuild (rare — only when the lines change). Cache hits only
            // read it, so it is never CPU-written while in-flight frames read it; Metal keeps a prior
            // buffer alive until its command buffers complete.
            guard let rebuilt = device.makeBuffer(length: byteCount, options: []) else {
                return
            }
            vertices.withUnsafeBytes { bytes in
                guard let source = bytes.baseAddress else { return }
                memcpy(rebuilt.contents(), source, byteCount)
            }
            buffer = rebuilt
            depthTestedCount = depthTestedVertices.count
            alwaysVisibleCount = alwaysVisibleVertices.count
            cachedLineBuffer = rebuilt
            cachedLineRevision = revision
            cachedLineDepthTestedCount = depthTestedCount
            cachedLineAlwaysVisibleCount = alwaysVisibleCount
        }

        guard depthTestedCount + alwaysVisibleCount > 0 else { return }

        var frameUniforms = frameUniforms
        encoder.setRenderPipelineState(linePipeline)
        encoder.setVertexBytes(&frameUniforms, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)

        if depthTestedCount > 0 {
            setDepthStencilState(depthReadOnlyState, on: encoder)
            encoder.setVertexBuffer(buffer, offset: 0, index: 0)
            encoder.drawPrimitives(type: .line, vertexStart: 0, vertexCount: depthTestedCount)
        }
        if alwaysVisibleCount > 0 {
            setDepthStencilState(depthAlwaysReadOnlyState, on: encoder)
            encoder.setVertexBuffer(buffer, offset: depthTestedCount * vertexStride, index: 0)
            encoder.drawPrimitives(type: .line, vertexStart: 0, vertexCount: alwaysVisibleCount)
        }
    }

    private func makeLineVertices(lines: [RendererOverlayLine3D]) -> [GPUViewportGridVertex] {
        var vertices: [GPUViewportGridVertex] = []
        vertices.reserveCapacity(lines.count * 2)

        for line in lines {
            let color = SIMD4<Float>(line.color.x, line.color.y, line.color.z, line.alpha)
            vertices.append(GPUViewportGridVertex(
                position: SIMD3<Float>(line.start.x, line.start.y, line.start.z),
                color: color
            ))
            vertices.append(GPUViewportGridVertex(
                position: SIMD3<Float>(line.end.x, line.end.y, line.end.z),
                color: color
            ))
        }

        return vertices
    }

    /// Draws manipulation handles as constant-size screen-space markers, always on top of the scene
    /// (depth-always). Handle geometry is CPU-built into the same `GPUViewportIconVertex` NDC-triangle
    /// buffer + alpha-blend `iconPipeline` the projected-quad/screen-line overlays use — no new pipeline.
    private func drawHandlesIfNeeded(
        handles: HandleSet?,
        viewProjectionMatrix: Matrix4x4,
        drawableSize: CGSize,
        frameSlot: Int,
        depthAlwaysReadOnlyState: MTLDepthStencilState?,
        encoder: MTLRenderCommandEncoder
    ) {
        guard let handles, handles.isActive,
              drawableSize.width > 0, drawableSize.height > 0,
              let iconPipeline else {
            return
        }

        let projector = ScreenSpaceProjector(
            viewProjectionMatrix: viewProjectionMatrix,
            width: max(1, Int(drawableSize.width.rounded())),
            height: max(1, Int(drawableSize.height.rounded()))
        )
        let vertices = HandleOverlayGeometry.makeVertices(
            handles: handles,
            projector: projector,
            drawableSize: SIMD2<Float>(Float(drawableSize.width), Float(drawableSize.height))
        )
        guard !vertices.isEmpty else { return }

        let byteCount = vertices.count * MemoryLayout<GPUViewportIconVertex>.stride
        guard let buffer = overlayVertexBuffer(in: &handleVertexBuffers, slot: frameSlot, byteCount: byteCount) else {
            return
        }
        vertices.withUnsafeBytes { bytes in
            if let source = bytes.baseAddress {
                memcpy(buffer.contents(), source, byteCount)
            }
        }

        setDepthStencilState(depthAlwaysReadOnlyState, on: encoder)
        encoder.setRenderPipelineState(iconPipeline)
        encoder.setVertexBuffer(buffer, offset: 0, index: 0)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: vertices.count)
    }

    private func drawScreenPrimitivesIfNeeded(
        settings: RendererViewportOverlaySettings,
        viewProjectionMatrix: Matrix4x4,
        drawableSize: CGSize,
        frameSlot: Int,
        depthAlwaysReadOnlyState: MTLDepthStencilState?,
        encoder: MTLRenderCommandEncoder
    ) {
        guard (!settings.icons.isEmpty
            || !settings.screenLines.isEmpty
            || !settings.projectedQuads.isEmpty
            || !settings.projectedLines.isEmpty),
              drawableSize.width > 0,
              drawableSize.height > 0,
              let iconPipeline,
              let instancedIconPipeline else {
            return
        }

        let geometry = collectOverlayGeometry(
            settings: settings,
            viewProjectionMatrix: viewProjectionMatrix,
            drawableSize: drawableSize
        )

        setDepthStencilState(depthAlwaysReadOnlyState, on: encoder)

        // CPU-built geometry: screen/projected lines + the (rare) highlighted icons.
        if !geometry.lineVertices.isEmpty {
            let byteCount = geometry.lineVertices.count * MemoryLayout<GPUViewportIconVertex>.stride
            if let buffer = overlayVertexBuffer(in: &iconVertexBuffers, slot: frameSlot, byteCount: byteCount) {
                geometry.lineVertices.withUnsafeBytes { bytes in
                    if let source = bytes.baseAddress {
                        memcpy(buffer.contents(), source, byteCount)
                    }
                }
                encoder.setRenderPipelineState(iconPipeline)
                encoder.setVertexBuffer(buffer, offset: 0, index: 0)
                encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: geometry.lineVertices.count)
            }
        }

        // Instanced icons: one draw per glyph, shared template geometry, per-instance center/size/colour.
        if !geometry.instances.isEmpty {
            var drawableSizeF = SIMD2<Float>(Float(drawableSize.width), Float(drawableSize.height))
            encoder.setRenderPipelineState(instancedIconPipeline)
            encoder.setVertexBytes(&drawableSizeF, length: MemoryLayout<SIMD2<Float>>.stride, index: 2)
            for (glyph, glyphInstances) in geometry.instances where !glyphInstances.isEmpty {
                guard let template = iconTemplate(for: glyph) else { continue }
                let instanceByteCount = glyphInstances.count * MemoryLayout<GPUViewportIconInstance>.stride
                guard var slotBuffers = iconInstanceBuffers[glyph] else { continue }
                let instanceBuffer = overlayVertexBuffer(in: &slotBuffers, slot: frameSlot, byteCount: instanceByteCount)
                iconInstanceBuffers[glyph] = slotBuffers
                guard let instanceBuffer else { continue }
                glyphInstances.withUnsafeBytes { bytes in
                    if let source = bytes.baseAddress {
                        memcpy(instanceBuffer.contents(), source, instanceByteCount)
                    }
                }
                encoder.setVertexBuffer(template.buffer, offset: 0, index: 0)
                encoder.setVertexBuffer(instanceBuffer, offset: 0, index: 1)
                encoder.drawPrimitives(
                    type: .triangle,
                    vertexStart: 0,
                    vertexCount: template.vertexCount,
                    instanceCount: glyphInstances.count
                )
            }
        }
    }

    private func drawBillboardBatchesIfNeeded(
        batches: [RendererOverlayBillboardBatch],
        frameUniforms: GPUFrameUniforms,
        drawableSize: CGSize,
        frameSlot: Int,
        depthReadOnlyState: MTLDepthStencilState?,
        depthAlwaysReadOnlyState: MTLDepthStencilState?,
        encoder: MTLRenderCommandEncoder
    ) {
        guard !batches.isEmpty,
              drawableSize.width > 0,
              drawableSize.height > 0,
              let template = billboardTemplate(),
              let billboardAlphaPipeline,
              let billboardAdditivePipeline else {
            return
        }

        pruneBillboardCaches(keepingBatchCount: batches.count)

        var frameUniforms = frameUniforms
        encoder.setVertexBuffer(template.buffer, offset: 0, index: 0)
        encoder.setVertexBytes(&frameUniforms, length: MemoryLayout<GPUFrameUniforms>.stride, index: 2)

        var encodedPipelineID: ObjectIdentifier?
        for (batchIndex, batch) in batches.enumerated() where !batch.instances.isEmpty {
            guard let instanceBuffer = billboardInstanceBuffer(
                for: batch,
                batchIndex: batchIndex,
                frameSlot: frameSlot
            ) else {
                continue
            }

            var uniforms = GPUViewportBillboardUniforms(
                drawableSizeAndShape: SIMD4<Float>(
                    Float(drawableSize.width),
                    Float(drawableSize.height),
                    Float(batch.shape.rawValue),
                    0
                )
            )

            let pipeline = batch.blendMode == .additive ? billboardAdditivePipeline : billboardAlphaPipeline
            if ObjectIdentifier(pipeline) != encodedPipelineID {
                encodedPipelineID = ObjectIdentifier(pipeline)
                encoder.setRenderPipelineState(pipeline)
            }
            setDepthStencilState(
                batch.depthMode == .alwaysVisible ? depthAlwaysReadOnlyState : depthReadOnlyState,
                on: encoder
            )
            encoder.setVertexBuffer(instanceBuffer, offset: 0, index: 1)
            encoder.setVertexBytes(
                &uniforms,
                length: MemoryLayout<GPUViewportBillboardUniforms>.stride,
                index: 3
            )
            encoder.drawPrimitives(
                type: .triangle,
                vertexStart: 0,
                vertexCount: template.vertexCount,
                instanceCount: batch.instances.count
            )
        }
    }

    private func pruneBillboardCaches(keepingBatchCount batchCount: Int) {
        cachedBillboardBatchBuffers = cachedBillboardBatchBuffers.filter { $0.key < batchCount }
        billboardTransientInstanceBuffers = billboardTransientInstanceBuffers.filter { $0.key < batchCount }
    }

    private func billboardTemplate() -> (buffer: MTLBuffer, vertexCount: Int)? {
        if let billboardTemplateBuffer {
            return (billboardTemplateBuffer, 6)
        }
        let vertices = [
            GPUViewportBillboardTemplateVertex(localPosition: SIMD2<Float>(-0.5, -0.5)),
            GPUViewportBillboardTemplateVertex(localPosition: SIMD2<Float>(0.5, -0.5)),
            GPUViewportBillboardTemplateVertex(localPosition: SIMD2<Float>(0.5, 0.5)),
            GPUViewportBillboardTemplateVertex(localPosition: SIMD2<Float>(-0.5, -0.5)),
            GPUViewportBillboardTemplateVertex(localPosition: SIMD2<Float>(0.5, 0.5)),
            GPUViewportBillboardTemplateVertex(localPosition: SIMD2<Float>(-0.5, 0.5))
        ]
        let byteCount = vertices.count * MemoryLayout<GPUViewportBillboardTemplateVertex>.stride
        guard let buffer = device.makeBuffer(bytes: vertices, length: byteCount, options: []) else {
            return nil
        }
        billboardTemplateBuffer = buffer
        return (buffer, vertices.count)
    }

    private func billboardInstanceBuffer(
        for batch: RendererOverlayBillboardBatch,
        batchIndex: Int,
        frameSlot: Int
    ) -> MTLBuffer? {
        let byteCount = batch.instances.count * MemoryLayout<GPUViewportBillboardInstance>.stride
        guard byteCount > 0 else { return nil }

        if batch.revision != 0,
           let cached = cachedBillboardBatchBuffers[batchIndex],
           cached.revision == batch.revision,
           cached.instanceCount == batch.instances.count {
            return cached.buffer
        }

        let instances = makeBillboardInstances(from: batch.instances)

        if batch.revision != 0 {
            guard let buffer = device.makeBuffer(length: byteCount, options: []) else {
                return nil
            }
            instances.withUnsafeBytes { bytes in
                guard let source = bytes.baseAddress else { return }
                memcpy(buffer.contents(), source, byteCount)
            }
            cachedBillboardBatchBuffers[batchIndex] = CachedBillboardBatchBuffer(
                revision: batch.revision,
                instanceCount: batch.instances.count,
                buffer: buffer
            )
            return buffer
        }

        var slotBuffers = billboardTransientInstanceBuffers[batchIndex]
            ?? Array(repeating: nil, count: frameSlotCount)
        let buffer = overlayVertexBuffer(in: &slotBuffers, slot: frameSlot, byteCount: byteCount)
        billboardTransientInstanceBuffers[batchIndex] = slotBuffers
        guard let buffer else { return nil }
        instances.withUnsafeBytes { bytes in
            guard let source = bytes.baseAddress else { return }
            memcpy(buffer.contents(), source, byteCount)
        }
        return buffer
    }

    private func makeBillboardInstances(
        from billboards: [RendererOverlayBillboard]
    ) -> [GPUViewportBillboardInstance] {
        billboards.map { billboard in
            GPUViewportBillboardInstance(
                worldPositionAndSize: SIMD4<Float>(
                    billboard.worldPosition.x,
                    billboard.worldPosition.y,
                    billboard.worldPosition.z,
                    max(0.5, billboard.sizeInPixels)
                ),
                colorAndAlpha: SIMD4<Float>(
                    billboard.color.x,
                    billboard.color.y,
                    billboard.color.z,
                    max(0, min(billboard.alpha, 1))
                ),
                options: SIMD4<Float>(billboard.rotationRadians, 0, 0, 0)
            )
        }
    }

    private func overlayVertexBuffer(
        in buffers: inout [MTLBuffer?],
        slot: Int,
        byteCount: Int
    ) -> MTLBuffer? {
        guard buffers.indices.contains(slot) else { return nil }
        if let buffer = buffers[slot], buffer.length >= byteCount {
            return buffer
        }

        let length = max(byteCount, (buffers[slot]?.length ?? 0) * 2, 4096)
        let buffer = device.makeBuffer(length: length, options: [])
        buffers[slot] = buffer
        return buffer
    }

    private func collectOverlayGeometry(
        settings: RendererViewportOverlaySettings,
        viewProjectionMatrix: Matrix4x4,
        drawableSize: CGSize
    ) -> (lineVertices: [GPUViewportIconVertex], instances: [RendererOverlayIconGlyph: [GPUViewportIconInstance]]) {
        var vertices: [GPUViewportIconVertex] = []
        vertices.reserveCapacity(
            settings.projectedQuads.count * 6
                + settings.screenLines.count * 6
                + settings.projectedLines.count * 18
                + 64
        )
        var instances: [RendererOverlayIconGlyph: [GPUViewportIconInstance]] = [:]

        for icon in settings.icons {
            guard let screenPosition = project(
                worldPosition: icon.worldPosition,
                viewProjectionMatrix: viewProjectionMatrix,
                drawableSize: drawableSize
            ) else {
                continue
            }

            // Highlighted icons add a per-icon ring (variable geometry) and are rare, so keep them on
            // the CPU path; plain light/camera gizmos go through instancing.
            if icon.isHighlighted {
                appendViewportIcon(
                    icon,
                    at: screenPosition,
                    drawableSize: drawableSize,
                    vertices: &vertices
                )
            } else {
                let color = SIMD4<Float>(icon.color.x, icon.color.y, icon.color.z, 0.95)
                instances[icon.glyph, default: []].append(
                    GPUViewportIconInstance(center: screenPosition, size: icon.sizeInPixels, pad: 0, color: color)
                )
            }
        }

        for line in settings.screenLines {
            appendLine(
                from: SIMD2<Float>(line.start.x, line.start.y),
                to: SIMD2<Float>(line.end.x, line.end.y),
                color: SIMD4<Float>(line.color.x, line.color.y, line.color.z, line.alpha),
                thicknessInPixels: line.thicknessInPixels,
                drawableSize: drawableSize,
                vertices: &vertices
            )
        }

        for quad in settings.projectedQuads {
            appendProjectedQuad(
                quad,
                viewProjectionMatrix: viewProjectionMatrix,
                drawableSize: drawableSize,
                vertices: &vertices
            )
        }

        for line in settings.projectedLines {
            guard let segment = projectedLineSegment(
                line,
                viewProjectionMatrix: viewProjectionMatrix,
                drawableSize: drawableSize
            ) else {
                continue
            }

            let color = SIMD4<Float>(line.color.x, line.color.y, line.color.z, line.alpha)
            appendLine(
                from: segment.start,
                to: segment.end,
                color: color,
                thicknessInPixels: line.thicknessInPixels,
                drawableSize: drawableSize,
                vertices: &vertices
            )
            if !segment.endWasClipped {
                appendArrowHeadIfNeeded(
                    at: segment.end,
                    from: segment.start,
                    lengthInPixels: line.arrowHeadLengthInPixels,
                    widthInPixels: line.arrowHeadWidthInPixels,
                    color: color,
                    thicknessInPixels: line.thicknessInPixels,
                    drawableSize: drawableSize,
                    vertices: &vertices
                )
            }
        }

        return (vertices, instances)
    }

    /// Returns (building once, then caching) the GPU vertex buffer for a glyph's local-space template.
    private func iconTemplate(for glyph: RendererOverlayIconGlyph) -> (buffer: MTLBuffer, vertexCount: Int)? {
        if let cached = iconTemplateBuffers[glyph] {
            return cached
        }
        let vertices = iconTemplateVertices(for: glyph)
        guard !vertices.isEmpty else { return nil }
        let byteCount = vertices.count * MemoryLayout<GPUViewportIconTemplateVertex>.stride
        guard let buffer = device.makeBuffer(bytes: vertices, length: byteCount, options: []) else { return nil }
        let template = (buffer: buffer, vertexCount: vertices.count)
        iconTemplateBuffers[glyph] = template
        return template
    }

    /// Builds a glyph's geometry once in icon-local pixels at unit size (`size = 1`, `center = 0`). The
    /// instanced vertex shader scales `base` by the per-instance size and adds the constant-thickness
    /// `normal`, reproducing exactly what the CPU path emitted per icon per frame.
    private func iconTemplateVertices(for glyph: RendererOverlayIconGlyph) -> [GPUViewportIconTemplateVertex] {
        var vertices: [GPUViewportIconTemplateVertex] = []
        switch glyph {
        case .lightbulb:
            appendLightbulbTemplate(into: &vertices)
        case .camera:
            appendCameraTemplate(into: &vertices)
        }
        return vertices
    }

    private func appendTemplateLine(
        from start: SIMD2<Float>,
        to end: SIMD2<Float>,
        thicknessInPixels: Float = 2.3,
        into vertices: inout [GPUViewportIconTemplateVertex]
    ) {
        let delta = end - start
        let length = simd_length(delta)
        guard length > 0.0001 else { return }
        let normal = SIMD2<Float>(-delta.y, delta.x) / length
        let offset = normal * max(0.5, thicknessInPixels * 0.5)
        vertices.append(GPUViewportIconTemplateVertex(base: start, normal: -offset))
        vertices.append(GPUViewportIconTemplateVertex(base: start, normal: offset))
        vertices.append(GPUViewportIconTemplateVertex(base: end, normal: offset))
        vertices.append(GPUViewportIconTemplateVertex(base: start, normal: -offset))
        vertices.append(GPUViewportIconTemplateVertex(base: end, normal: offset))
        vertices.append(GPUViewportIconTemplateVertex(base: end, normal: -offset))
    }

    private func appendTemplateCircle(
        center: SIMD2<Float>,
        radius: Float,
        segments: Int,
        into vertices: inout [GPUViewportIconTemplateVertex]
    ) {
        guard segments >= 3 else { return }
        for index in 0..<segments {
            let a0 = Float(index) / Float(segments) * Float.pi * 2
            let a1 = Float(index + 1) / Float(segments) * Float.pi * 2
            appendTemplateLine(
                from: center + SIMD2<Float>(cos(a0), sin(a0)) * radius,
                to: center + SIMD2<Float>(cos(a1), sin(a1)) * radius,
                into: &vertices
            )
        }
    }

    private func appendTemplatePolyline(
        _ points: [SIMD2<Float>],
        into vertices: inout [GPUViewportIconTemplateVertex]
    ) {
        guard points.count >= 2 else { return }
        for index in 0..<(points.count - 1) {
            appendTemplateLine(from: points[index], to: points[index + 1], into: &vertices)
        }
    }

    /// A solid (filled) disc as a triangle fan. `normal` is zero so the instanced vertex shader leaves these
    /// vertices at `base * size` with no constant-pixel offset (offsets are for stroke thickness only) — the
    /// disc scales cleanly with the icon size. Used to give the light gizmo a filled body for viewport
    /// legibility (B4).
    private func appendTemplateFilledCircle(
        center: SIMD2<Float>,
        radius: Float,
        segments: Int,
        into vertices: inout [GPUViewportIconTemplateVertex]
    ) {
        guard segments >= 3 else { return }
        let zero = SIMD2<Float>(0, 0)
        for index in 0..<segments {
            let a0 = Float(index) / Float(segments) * Float.pi * 2
            let a1 = Float(index + 1) / Float(segments) * Float.pi * 2
            vertices.append(GPUViewportIconTemplateVertex(base: center, normal: zero))
            vertices.append(GPUViewportIconTemplateVertex(base: center + SIMD2<Float>(cos(a0), sin(a0)) * radius, normal: zero))
            vertices.append(GPUViewportIconTemplateVertex(base: center + SIMD2<Float>(cos(a1), sin(a1)) * radius, normal: zero))
        }
    }

    /// A solid (filled) convex polygon as a triangle fan around `points[0]`. Companion to
    /// ``appendTemplateFilledCircle`` for the light gizmo's filled base (B4).
    private func appendTemplateFilledPolygon(
        _ points: [SIMD2<Float>],
        into vertices: inout [GPUViewportIconTemplateVertex]
    ) {
        guard points.count >= 3 else { return }
        let zero = SIMD2<Float>(0, 0)
        for index in 1..<(points.count - 1) {
            vertices.append(GPUViewportIconTemplateVertex(base: points[0], normal: zero))
            vertices.append(GPUViewportIconTemplateVertex(base: points[index], normal: zero))
            vertices.append(GPUViewportIconTemplateVertex(base: points[index + 1], normal: zero))
        }
    }

    private func appendLightbulbTemplate(into vertices: inout [GPUViewportIconTemplateVertex]) {
        let center = SIMD2<Float>(0, 0)
        let half: Float = 0.5 // unit size
        let bulbCenter = center + SIMD2<Float>(0, -half * 0.12)
        let bulbRadius = half * 0.42
        let base: [SIMD2<Float>] = [
            center + SIMD2<Float>(-half * 0.22, half * 0.28),
            center + SIMD2<Float>(half * 0.22, half * 0.28),
            center + SIMD2<Float>(half * 0.16, half * 0.56),
            center + SIMD2<Float>(-half * 0.16, half * 0.56),
            center + SIMD2<Float>(-half * 0.22, half * 0.28)
        ]
        // Filled body first (B4): a solid bulb + base so the light gizmo reads as a filled glyph, with the
        // outline + rays layered on top to keep the shape crisp against bright/busy viewports.
        appendTemplateFilledCircle(center: bulbCenter, radius: bulbRadius, segments: 22, into: &vertices)
        appendTemplateFilledPolygon(base, into: &vertices)
        appendTemplateCircle(center: bulbCenter, radius: bulbRadius, segments: 22, into: &vertices)
        appendTemplatePolyline(base, into: &vertices)
        let rayInner = half * 0.62
        let rayOuter = half * 0.86
        for angle in stride(from: Float.pi * 0.05, through: Float.pi * 0.95, by: Float.pi / 5) {
            let direction = SIMD2<Float>(cos(angle), -sin(angle))
            appendTemplateLine(
                from: center + direction * rayInner,
                to: center + direction * rayOuter,
                into: &vertices
            )
        }
    }

    private func appendCameraTemplate(into vertices: inout [GPUViewportIconTemplateVertex]) {
        let center = SIMD2<Float>(0, 0)
        let half: Float = 0.5 // unit size
        let left = center.x - half * 0.65
        let right = center.x + half * 0.28
        let top = center.y - half * 0.35
        let bottom = center.y + half * 0.35
        let lensTip = center + SIMD2<Float>(half * 0.78, 0)
        appendTemplatePolyline(
            [
                SIMD2<Float>(left, top),
                SIMD2<Float>(right, top),
                SIMD2<Float>(right, bottom),
                SIMD2<Float>(left, bottom),
                SIMD2<Float>(left, top)
            ],
            into: &vertices
        )
        appendTemplateLine(from: SIMD2<Float>(right, top), to: lensTip, into: &vertices)
        appendTemplateLine(from: lensTip, to: SIMD2<Float>(right, bottom), into: &vertices)
        appendTemplateLine(from: center + SIMD2<Float>(-half * 0.35, -half * 0.35), to: center + SIMD2<Float>(-half * 0.15, -half * 0.65), into: &vertices)
        appendTemplateLine(from: center + SIMD2<Float>(-half * 0.05, -half * 0.35), to: center + SIMD2<Float>(half * 0.15, -half * 0.65), into: &vertices)
    }

    private func projectedLineSegment(
        _ line: RendererOverlayProjectedLine,
        viewProjectionMatrix: Matrix4x4,
        drawableSize: CGSize
    ) -> ProjectedOverlayLineSegment? {
        guard let clipped = Self.clipLineSegmentToClipVolume(
            start: clipPosition(line.start, viewProjectionMatrix: viewProjectionMatrix),
            end: clipPosition(line.end, viewProjectionMatrix: viewProjectionMatrix)
        ) else {
            return nil
        }

        guard let start = screenPosition(fromClipPosition: clipped.start, drawableSize: drawableSize),
              let end = screenPosition(fromClipPosition: clipped.end, drawableSize: drawableSize) else {
            return nil
        }

        return ProjectedOverlayLineSegment(
            start: start,
            end: end,
            endWasClipped: clipped.endWasClipped
        )
    }

    private func appendProjectedQuad(
        _ quad: RendererOverlayProjectedQuad,
        viewProjectionMatrix: Matrix4x4,
        drawableSize: CGSize,
        vertices: inout [GPUViewportIconVertex]
    ) {
        guard let p0 = project(
            worldPosition: quad.p0,
            viewProjectionMatrix: viewProjectionMatrix,
            drawableSize: drawableSize
        ),
        let p1 = project(
            worldPosition: quad.p1,
            viewProjectionMatrix: viewProjectionMatrix,
            drawableSize: drawableSize
        ),
        let p2 = project(
            worldPosition: quad.p2,
            viewProjectionMatrix: viewProjectionMatrix,
            drawableSize: drawableSize
        ),
        let p3 = project(
            worldPosition: quad.p3,
            viewProjectionMatrix: viewProjectionMatrix,
            drawableSize: drawableSize
        ) else {
            return
        }

        appendQuad(
            p0,
            p1,
            p2,
            p3,
            color: SIMD4<Float>(quad.color.x, quad.color.y, quad.color.z, quad.alpha),
            drawableSize: drawableSize,
            vertices: &vertices
        )
    }

    nonisolated static func clipLineSegmentToClipVolume(
        start: SIMD4<Float>,
        end: SIMD4<Float>
    ) -> OverlayClipSegment? {
        var t0: Float = 0
        var t1: Float = 1
        let delta = end - start

        let planes: [(SIMD4<Float>) -> Float] = [
            { $0.x + $0.w },
            { -$0.x + $0.w },
            { $0.y + $0.w },
            { -$0.y + $0.w },
            { $0.z },
            { -$0.z + $0.w }
        ]

        for distance in planes {
            let startDistance = distance(start)
            let endDistance = distance(end)

            if startDistance < 0, endDistance < 0 {
                return nil
            }

            guard startDistance < 0 || endDistance < 0 else {
                continue
            }

            let denominator = startDistance - endDistance
            guard abs(denominator) > 0.000001 else {
                return nil
            }

            let t = startDistance / denominator
            if startDistance < 0 {
                t0 = max(t0, t)
            } else {
                t1 = min(t1, t)
            }

            if t0 > t1 {
                return nil
            }
        }

        let clippedStart = start + delta * t0
        let clippedEnd = start + delta * t1
        guard clippedStart.w > 0.000001, clippedEnd.w > 0.000001 else {
            return nil
        }

        return OverlayClipSegment(
            start: clippedStart,
            end: clippedEnd,
            startWasClipped: t0 > 0.000001,
            endWasClipped: t1 < 0.999999
        )
    }

    private func project(
        worldPosition: Vector3,
        viewProjectionMatrix: Matrix4x4,
        drawableSize: CGSize
    ) -> SIMD2<Float>? {
        let clip = viewProjectionMatrix * Vector4(worldPosition.x, worldPosition.y, worldPosition.z, 1)
        guard clip.w > 0.000001 else { return nil }

        let ndcX = clip.x / clip.w
        let ndcY = clip.y / clip.w
        guard ndcX >= -1.05, ndcX <= 1.05, ndcY >= -1.05, ndcY <= 1.05 else {
            return nil
        }

        return SIMD2<Float>(
            (ndcX + 1) * 0.5 * Float(drawableSize.width),
            (1 - ndcY) * 0.5 * Float(drawableSize.height)
        )
    }

    private func clipPosition(_ worldPosition: Vector3, viewProjectionMatrix: Matrix4x4) -> SIMD4<Float> {
        let clip = viewProjectionMatrix * Vector4(worldPosition.x, worldPosition.y, worldPosition.z, 1)
        return SIMD4<Float>(clip.x, clip.y, clip.z, clip.w)
    }

    private func screenPosition(fromClipPosition clip: SIMD4<Float>, drawableSize: CGSize) -> SIMD2<Float>? {
        guard clip.w > 0.000001 else { return nil }
        let ndcX = clip.x / clip.w
        let ndcY = clip.y / clip.w
        return SIMD2<Float>(
            (ndcX + 1) * 0.5 * Float(drawableSize.width),
            (1 - ndcY) * 0.5 * Float(drawableSize.height)
        )
    }

    private func appendViewportIcon(
        _ icon: RendererOverlayIcon,
        at center: SIMD2<Float>,
        drawableSize: CGSize,
        vertices: inout [GPUViewportIconVertex]
    ) {
        let color = SIMD4<Float>(icon.color.x, icon.color.y, icon.color.z, 0.95)
        let selectedColor = SIMD4<Float>(1, 1, 1, 0.92)
        let size = icon.sizeInPixels
        let half = size * 0.5

        if icon.isHighlighted {
            appendCircle(
                center: center,
                radius: half + 6,
                segments: 28,
                color: selectedColor,
                drawableSize: drawableSize,
                vertices: &vertices
            )
        }

        switch icon.glyph {
        case .camera:
            appendCameraIcon(center: center, size: size, color: color, drawableSize: drawableSize, vertices: &vertices)
        case .lightbulb:
            appendLightbulbIcon(center: center, size: size, color: color, drawableSize: drawableSize, vertices: &vertices)
        }
    }

    private func appendCameraIcon(
        center: SIMD2<Float>,
        size: Float,
        color: SIMD4<Float>,
        drawableSize: CGSize,
        vertices: inout [GPUViewportIconVertex]
    ) {
        let half = size * 0.5
        let left = center.x - half * 0.65
        let right = center.x + half * 0.28
        let top = center.y - half * 0.35
        let bottom = center.y + half * 0.35
        let lensTip = center + SIMD2<Float>(half * 0.78, 0)

        appendPolyline(
            [
                SIMD2<Float>(left, top),
                SIMD2<Float>(right, top),
                SIMD2<Float>(right, bottom),
                SIMD2<Float>(left, bottom),
                SIMD2<Float>(left, top)
            ],
            color: color,
            drawableSize: drawableSize,
            vertices: &vertices
        )
        appendLine(from: SIMD2<Float>(right, top), to: lensTip, color: color, drawableSize: drawableSize, vertices: &vertices)
        appendLine(from: lensTip, to: SIMD2<Float>(right, bottom), color: color, drawableSize: drawableSize, vertices: &vertices)
        appendLine(from: center + SIMD2<Float>(-half * 0.35, -half * 0.35), to: center + SIMD2<Float>(-half * 0.15, -half * 0.65), color: color, drawableSize: drawableSize, vertices: &vertices)
        appendLine(from: center + SIMD2<Float>(-half * 0.05, -half * 0.35), to: center + SIMD2<Float>(half * 0.15, -half * 0.65), color: color, drawableSize: drawableSize, vertices: &vertices)
    }

    private func appendLightbulbIcon(
        center: SIMD2<Float>,
        size: Float,
        color: SIMD4<Float>,
        drawableSize: CGSize,
        vertices: inout [GPUViewportIconVertex]
    ) {
        let half = size * 0.5
        let bulbCenter = center + SIMD2<Float>(0, -half * 0.12)
        let bulbRadius = half * 0.42
        let base: [SIMD2<Float>] = [
            center + SIMD2<Float>(-half * 0.22, half * 0.28),
            center + SIMD2<Float>(half * 0.22, half * 0.28),
            center + SIMD2<Float>(half * 0.16, half * 0.56),
            center + SIMD2<Float>(-half * 0.16, half * 0.56),
            center + SIMD2<Float>(-half * 0.22, half * 0.28)
        ]
        // Filled body first (B4) — mirrors the instanced template path so both renderers draw the same
        // filled light gizmo; the stroked outline + rays layer on top.
        appendFilledCircle(center: bulbCenter, radius: bulbRadius, segments: 22, color: color, drawableSize: drawableSize, vertices: &vertices)
        appendFilledPolygon(base, color: color, drawableSize: drawableSize, vertices: &vertices)
        appendCircle(center: bulbCenter, radius: bulbRadius, segments: 22, color: color, drawableSize: drawableSize, vertices: &vertices)
        appendPolyline(base, color: color, drawableSize: drawableSize, vertices: &vertices)

        let rayInner = half * 0.62
        let rayOuter = half * 0.86
        for angle in stride(from: Float.pi * 0.05, through: Float.pi * 0.95, by: Float.pi / 5) {
            let direction = SIMD2<Float>(cos(angle), -sin(angle))
            appendLine(
                from: center + direction * rayInner,
                to: center + direction * rayOuter,
                color: color,
                drawableSize: drawableSize,
                vertices: &vertices
            )
        }
    }

    private func appendCircle(
        center: SIMD2<Float>,
        radius: Float,
        segments: Int,
        color: SIMD4<Float>,
        drawableSize: CGSize,
        vertices: inout [GPUViewportIconVertex]
    ) {
        guard segments >= 3 else { return }
        for index in 0..<segments {
            let a0 = Float(index) / Float(segments) * Float.pi * 2
            let a1 = Float(index + 1) / Float(segments) * Float.pi * 2
            appendLine(
                from: center + SIMD2<Float>(cos(a0), sin(a0)) * radius,
                to: center + SIMD2<Float>(cos(a1), sin(a1)) * radius,
                color: color,
                drawableSize: drawableSize,
                vertices: &vertices
            )
        }
    }

    private func appendPolyline(
        _ points: [SIMD2<Float>],
        color: SIMD4<Float>,
        drawableSize: CGSize,
        vertices: inout [GPUViewportIconVertex]
    ) {
        guard points.count >= 2 else { return }
        for index in 0..<(points.count - 1) {
            appendLine(from: points[index], to: points[index + 1], color: color, drawableSize: drawableSize, vertices: &vertices)
        }
    }

    /// A solid (filled) disc as a triangle fan (CPU icon path). Companion to the stroked ``appendCircle``,
    /// used for the light gizmo's filled body (B4).
    private func appendFilledCircle(
        center: SIMD2<Float>,
        radius: Float,
        segments: Int,
        color: SIMD4<Float>,
        drawableSize: CGSize,
        vertices: inout [GPUViewportIconVertex]
    ) {
        guard segments >= 3 else { return }
        for index in 0..<segments {
            let a0 = Float(index) / Float(segments) * Float.pi * 2
            let a1 = Float(index + 1) / Float(segments) * Float.pi * 2
            vertices.append(GPUViewportIconVertex(position: normalizedDevicePosition(from: center, drawableSize: drawableSize), color: color))
            vertices.append(GPUViewportIconVertex(position: normalizedDevicePosition(from: center + SIMD2<Float>(cos(a0), sin(a0)) * radius, drawableSize: drawableSize), color: color))
            vertices.append(GPUViewportIconVertex(position: normalizedDevicePosition(from: center + SIMD2<Float>(cos(a1), sin(a1)) * radius, drawableSize: drawableSize), color: color))
        }
    }

    /// A solid (filled) convex polygon as a triangle fan around `points[0]` (CPU icon path). Used for the
    /// light gizmo's filled base (B4).
    private func appendFilledPolygon(
        _ points: [SIMD2<Float>],
        color: SIMD4<Float>,
        drawableSize: CGSize,
        vertices: inout [GPUViewportIconVertex]
    ) {
        guard points.count >= 3 else { return }
        for index in 1..<(points.count - 1) {
            vertices.append(GPUViewportIconVertex(position: normalizedDevicePosition(from: points[0], drawableSize: drawableSize), color: color))
            vertices.append(GPUViewportIconVertex(position: normalizedDevicePosition(from: points[index], drawableSize: drawableSize), color: color))
            vertices.append(GPUViewportIconVertex(position: normalizedDevicePosition(from: points[index + 1], drawableSize: drawableSize), color: color))
        }
    }

    private func appendArrowHeadIfNeeded(
        at tip: SIMD2<Float>,
        from start: SIMD2<Float>,
        lengthInPixels: Float,
        widthInPixels: Float,
        color: SIMD4<Float>,
        thicknessInPixels: Float,
        drawableSize: CGSize,
        vertices: inout [GPUViewportIconVertex]
    ) {
        guard lengthInPixels > 0, widthInPixels > 0 else { return }

        let delta = tip - start
        let length = simd_length(delta)
        guard length > 0.0001 else { return }

        let direction = delta / length
        let perpendicular = SIMD2<Float>(-direction.y, direction.x)
        let base = tip - direction * lengthInPixels
        appendLine(
            from: tip,
            to: base + perpendicular * widthInPixels,
            color: color,
            thicknessInPixels: thicknessInPixels,
            drawableSize: drawableSize,
            vertices: &vertices
        )
        appendLine(
            from: tip,
            to: base - perpendicular * widthInPixels,
            color: color,
            thicknessInPixels: thicknessInPixels,
            drawableSize: drawableSize,
            vertices: &vertices
        )
    }

    private func appendLine(
        from start: SIMD2<Float>,
        to end: SIMD2<Float>,
        color: SIMD4<Float>,
        thicknessInPixels: Float = 2.3,
        drawableSize: CGSize,
        vertices: inout [GPUViewportIconVertex]
    ) {
        let delta = end - start
        let length = simd_length(delta)
        guard length > 0.0001 else { return }

        let normal = SIMD2<Float>(-delta.y, delta.x) / length
        let halfThickness = max(0.5, thicknessInPixels * 0.5)
        let offset = normal * halfThickness
        appendQuad(
            start - offset,
            start + offset,
            end + offset,
            end - offset,
            color: color,
            drawableSize: drawableSize,
            vertices: &vertices
        )
    }

    private func appendQuad(
        _ p0: SIMD2<Float>,
        _ p1: SIMD2<Float>,
        _ p2: SIMD2<Float>,
        _ p3: SIMD2<Float>,
        color: SIMD4<Float>,
        drawableSize: CGSize,
        vertices: inout [GPUViewportIconVertex]
    ) {
        let v0 = GPUViewportIconVertex(position: normalizedDevicePosition(from: p0, drawableSize: drawableSize), color: color)
        let v1 = GPUViewportIconVertex(position: normalizedDevicePosition(from: p1, drawableSize: drawableSize), color: color)
        let v2 = GPUViewportIconVertex(position: normalizedDevicePosition(from: p2, drawableSize: drawableSize), color: color)
        let v3 = GPUViewportIconVertex(position: normalizedDevicePosition(from: p3, drawableSize: drawableSize), color: color)
        vertices.append(contentsOf: [v0, v1, v2, v0, v2, v3])
    }

    private func normalizedDevicePosition(from screenPosition: SIMD2<Float>, drawableSize: CGSize) -> SIMD2<Float> {
        SIMD2<Float>(
            screenPosition.x / max(Float(drawableSize.width), 1) * 2 - 1,
            1 - screenPosition.y / max(Float(drawableSize.height), 1) * 2
        )
    }
}
