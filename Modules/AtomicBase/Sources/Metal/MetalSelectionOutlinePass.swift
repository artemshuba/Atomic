import CoreGraphics
import Metal
import MetalKit

/// Snapshot-backed marks on chosen objects, each a mask of the objects composited over the finished
/// image: the selection outline and the object highlight.
///
/// Rendering is nonisolated for the render worker migration. The pass owns a reusable mask texture,
/// so renderer code must serialize access and resize calls with rendering.
final class MetalSelectionOutlinePass: @unchecked Sendable {
    /// Nudges a highlight's mask towards the camera: the objects are tested against the depth they drew
    /// themselves, which a multisampled resolve may have taken from elsewhere in the pixel.
    private static let highlightDepthBias: Float = -4
    private static let highlightDepthSlopeScale: Float = -2

    private let device: MTLDevice
    private var maskPipeline: MTLRenderPipelineState?
    private var outlinePipeline: MTLRenderPipelineState?
    private var highlightPipeline: MTLRenderPipelineState?
    private var depthReadOnlyState: MTLDepthStencilState?
    private var depthAlwaysReadOnlyState: MTLDepthStencilState?
    private var maskTexture: MTLTexture?
    private var maskTextureSize: CGSize = .zero

    init(device: MTLDevice) {
        self.device = device
    }

    var memoryByteCount: Int {
        maskTexture?.allocatedSize ?? 0
    }

    @MainActor
    func configure(library: MTLLibrary, view: MTKView) throws {
        try configure(library: library, formats: MetalViewFormats(view: view))
        updateDrawableSize(to: view.drawableSize)
    }

    func configure(library: MTLLibrary, formats: MetalViewFormats) throws {
        maskPipeline = try MetalPipelineFactory.makeSelectionOutlineMaskPipelineState(
            device: device,
            library: library,
            depthPixelFormat: formats.depthStencilPixelFormat
        )
        outlinePipeline = try MetalPipelineFactory.makeSelectionOutlineCompositePipelineState(
            device: device,
            library: library,
            colorPixelFormat: formats.colorPixelFormat
        )
        highlightPipeline = try MetalPipelineFactory.makeObjectHighlightPipelineState(
            device: device,
            library: library,
            colorPixelFormat: formats.colorPixelFormat
        )
        depthReadOnlyState = MetalPipelineFactory.makeDepthReadOnlyState(device: device)
        depthAlwaysReadOnlyState = MetalPipelineFactory.makeDepthAlwaysReadOnlyState(device: device)
    }

    func updateDrawableSize(to size: CGSize) {
        guard size.width > 0, size.height > 0 else { return }
        guard maskTexture == nil || maskTextureSize != size else { return }

        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r8Unorm,
            width: Int(size.width),
            height: Int(size.height),
            mipmapped: false
        )
        descriptor.storageMode = .private
        descriptor.usage = [.renderTarget, .shaderRead]
        maskTexture = device.makeTexture(descriptor: descriptor)
        maskTextureSize = size
    }

    /// Encodes the selection mask + outline composite for the current selection.
    ///
    /// - Parameter forcesFullScreenScissor: test-only seam. When `true`, the scissor optimization is
    ///   bypassed and both draws run over the full attachment (today's behavior), so a byte-identity
    ///   test can compare the scissored path against the full-screen path with an identical mask.
    ///   Not part of the public renderer surface.
    func render(
        settings: RendererObjectOutlineSettings?,
        snapshot: RenderFrameSnapshot,
        frameUniforms: GPUFrameUniforms,
        drawableTexture: MTLTexture,
        depthTexture: MTLTexture?,
        drawableSize: CGSize,
        commandBuffer: MTLCommandBuffer,
        resourceCache: MetalResourceCache,
        stats: inout RendererStats,
        forcesFullScreenScissor: Bool = false
    ) {
        guard let settings,
              settings.isEnabled,
              !settings.targetIDs.isEmpty,
              let depthTexture,
              let maskPipeline,
              let outlinePipeline,
              let depthReadOnlyState,
              let depthAlwaysReadOnlyState else {
            return
        }

        updateDrawableSize(to: drawableSize)
        guard let maskTexture else { return }

        let outlineItems = Self.items(settings.targetIDs, in: snapshot)
        guard !outlineItems.isEmpty else { return }

        // Fill-cost optimization: the mask draws only the target meshes, so every outline pixel lies
        // within the selection's projected screen rect inflated by the dilation radius. Scissoring the
        // composite (and the mask) to that rect skips the full-drawable neighborhood sampling over the
        // empty region — which produces no outline anyway, keeping output byte-identical. A `nil` rect
        // (near-plane straddle, missing bound, or empty intersection with the drawable) falls back to
        // the full attachment, preserving today's behavior. See `outlineScissorRect`.
        let scissorRect = forcesFullScreenScissor ? nil : outlineScissorRect(
            items: outlineItems,
            frameUniforms: frameUniforms,
            drawableSize: drawableSize,
            thicknessInPixels: settings.thicknessInPixels
        )

        renderMask(
            items: outlineItems,
            maskTexture: maskTexture,
            depthTexture: depthTexture,
            pipeline: maskPipeline,
            depthState: depthState(
                occlusionMode: settings.occlusionMode,
                depthReadOnlyState: depthReadOnlyState,
                depthAlwaysReadOnlyState: depthAlwaysReadOnlyState
            ),
            frameUniforms: frameUniforms,
            scissorRect: scissorRect,
            commandBuffer: commandBuffer,
            resourceCache: resourceCache,
            stats: &stats
        )

        compositeOutline(
            settings: settings,
            maskTexture: maskTexture,
            drawableTexture: drawableTexture,
            pipeline: outlinePipeline,
            drawableSize: drawableSize,
            scissorRect: scissorRect,
            commandBuffer: commandBuffer
        )
    }

    /// Encodes the mask of the highlighted objects' visible pixels and the wash of colour over them.
    func renderHighlight(
        settings: RendererObjectHighlightSettings?,
        snapshot: RenderFrameSnapshot,
        frameUniforms: GPUFrameUniforms,
        drawableTexture: MTLTexture,
        depthTexture: MTLTexture?,
        drawableSize: CGSize,
        commandBuffer: MTLCommandBuffer,
        resourceCache: MetalResourceCache,
        stats: inout RendererStats
    ) {
        guard let settings,
              settings.isVisible,
              let depthTexture,
              let maskPipeline,
              let highlightPipeline,
              let depthReadOnlyState else {
            return
        }

        updateDrawableSize(to: drawableSize)
        guard let maskTexture else { return }
        let items = Self.items(settings.targetIDs, in: snapshot)
        guard !items.isEmpty else { return }

        let scissorRect = outlineScissorRect(
            items: items,
            frameUniforms: frameUniforms,
            drawableSize: drawableSize,
            thicknessInPixels: 0
        )
        renderMask(
            items: items,
            maskTexture: maskTexture,
            depthTexture: depthTexture,
            pipeline: maskPipeline,
            depthState: depthReadOnlyState,
            depthBias: (Self.highlightDepthBias, Self.highlightDepthSlopeScale),
            frameUniforms: frameUniforms,
            scissorRect: scissorRect,
            commandBuffer: commandBuffer,
            resourceCache: resourceCache,
            stats: &stats
        )

        var uniforms = GPUObjectHighlightUniforms(
            color: SIMD4<Float>(settings.color.x, settings.color.y, settings.color.z, settings.opacity))
        compositeMask(
            maskTexture: maskTexture,
            drawableTexture: drawableTexture,
            pipeline: highlightPipeline,
            drawableSize: drawableSize,
            scissorRect: scissorRect,
            commandBuffer: commandBuffer
        ) { encoder in
            encoder.setFragmentBytes(&uniforms, length: MemoryLayout<GPUObjectHighlightUniforms>.stride, index: 0)
        }
    }

    /// The visible items of `targetIDs`. Scans the hot POD array, materializing the full snapshot façade
    /// only for the (few) matches the mask actually draws.
    private static func items(_ targetIDs: Set<RendererObjectID>, in snapshot: RenderFrameSnapshot) -> [RasterRenderItemSnapshot] {
        let store = snapshot.visibleItems
        var items: [RasterRenderItemSnapshot] = []
        for (index, item) in store.hot.enumerated() where targetIDs.contains(item.objectID) {
            items.append(RasterRenderItemSnapshot(hot: item, cold: store.cold[index]))
        }
        return items
    }

    /// The inflated, clamped scissor rect covering the selection's projected screen footprint, or
    /// `nil` when the pass must fall back to the full drawable (any item missing a world bound, any
    /// item straddling the near plane, or an empty intersection with the drawable).
    ///
    /// The mask rasterizes only the target meshes, whose pixels all lie inside the union of the items'
    /// projected world-space AABBs; the composite dilates that mask by `ceil(thicknessInPixels)`
    /// pixels. Inflating the union by `ceil(thicknessInPixels) + 1` (one extra pixel of safety margin)
    /// therefore covers every pixel the composite can write, so restricting the pass to this rect is
    /// byte-identical to the full-screen composite.
    private func outlineScissorRect(
        items: [RasterRenderItemSnapshot],
        frameUniforms: GPUFrameUniforms,
        drawableSize: CGSize,
        thicknessInPixels: Float
    ) -> MTLScissorRect? {
        let width = Int(drawableSize.width)
        let height = Int(drawableSize.height)
        guard width > 0, height > 0 else { return nil }

        let inflatePixels = ceil(thicknessInPixels) + 1
        return ScreenProjectedBounds.selectionScissorRect(
            forAABBs: items.map(\.worldBounds),
            viewProjection: frameUniforms.viewProj,
            inflatePixels: inflatePixels,
            width: width,
            height: height
        )
    }

    private func depthState(
        occlusionMode: RendererObjectOcclusionMode,
        depthReadOnlyState: MTLDepthStencilState,
        depthAlwaysReadOnlyState: MTLDepthStencilState
    ) -> MTLDepthStencilState {
        switch occlusionMode {
        case .depthTested:
            return depthReadOnlyState
        case .visibleThroughScene:
            return depthAlwaysReadOnlyState
        }
    }

    private func renderMask(
        items: [RasterRenderItemSnapshot],
        maskTexture: MTLTexture,
        depthTexture: MTLTexture,
        pipeline: MTLRenderPipelineState,
        depthState: MTLDepthStencilState,
        depthBias: (constant: Float, slopeScale: Float)? = nil,
        frameUniforms: GPUFrameUniforms,
        scissorRect: MTLScissorRect?,
        commandBuffer: MTLCommandBuffer,
        resourceCache: MetalResourceCache,
        stats: inout RendererStats
    ) {
        let descriptor = MTLRenderPassDescriptor()
        descriptor.colorAttachments[0].texture = maskTexture
        descriptor.colorAttachments[0].loadAction = .clear
        descriptor.colorAttachments[0].storeAction = .store
        descriptor.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
        descriptor.depthAttachment.texture = depthTexture
        descriptor.depthAttachment.loadAction = .load
        descriptor.depthAttachment.storeAction = .store

        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: descriptor) else { return }
        encoder.setRenderPipelineState(pipeline)
        encoder.setDepthStencilState(depthState)
        if let depthBias {
            encoder.setDepthBias(depthBias.constant, slopeScale: depthBias.slopeScale, clamp: 0)
        }
        encoder.setFrontFacing(.counterClockwise)
        encoder.setCullMode(.back)
        encoder.setViewport(MTLViewport(
            originX: 0,
            originY: 0,
            width: Double(maskTexture.width),
            height: Double(maskTexture.height),
            znear: 0,
            zfar: 1
        ))
        // The mask only ever writes inside the selection rect, so scissoring it is a free raster
        // narrowing; a `nil` rect keeps the default full-attachment scissor (today's behavior).
        if let scissorRect {
            encoder.setScissorRect(scissorRect)
        }

        var frameUniforms = frameUniforms
        encoder.setVertexBytes(&frameUniforms, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)

        for item in items {
            drawMaskMesh(item: item, encoder: encoder, resourceCache: resourceCache, stats: &stats)
        }

        encoder.endEncoding()
    }

    private func drawMaskMesh(
        item: RasterRenderItemSnapshot,
        encoder: MTLRenderCommandEncoder,
        resourceCache: MetalResourceCache,
        stats: inout RendererStats
    ) {
        guard item.vertexCount > 0 else { return }

        guard let buffers = resourceCache.cachedBuffers(for: item.mesh, stats: &stats) else { return }
        encoder.setCullMode(MetalMaterialBinder.metalCullMode(for: item.material.cullMode))
        encoder.setVertexBuffer(buffers.vertexBuffer, offset: 0, index: 0)
        for transform in item.copyTransforms {
            var drawUniforms = GPUDrawUniforms(model: transform.world.metalSIMD, normalMatrix: transform.normal)
            encoder.setVertexBytes(&drawUniforms, length: MemoryLayout<GPUDrawUniforms>.stride, index: 2)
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
        }
    }

    private func compositeOutline(
        settings: RendererObjectOutlineSettings,
        maskTexture: MTLTexture,
        drawableTexture: MTLTexture,
        pipeline: MTLRenderPipelineState,
        drawableSize: CGSize,
        scissorRect: MTLScissorRect?,
        commandBuffer: MTLCommandBuffer
    ) {
        var uniforms = GPUSelectionOutlineUniforms(
            color: SIMD4<Float>(
                settings.color.x,
                settings.color.y,
                settings.color.z,
                settings.alpha
            ),
            options: SIMD4<Float>(
                1.0 / max(Float(maskTexture.width), 1),
                1.0 / max(Float(maskTexture.height), 1),
                settings.thicknessInPixels,
                0
            )
        )
        compositeMask(
            maskTexture: maskTexture,
            drawableTexture: drawableTexture,
            pipeline: pipeline,
            drawableSize: drawableSize,
            scissorRect: scissorRect,
            commandBuffer: commandBuffer
        ) { encoder in
            encoder.setFragmentBytes(&uniforms, length: MemoryLayout<GPUSelectionOutlineUniforms>.stride, index: 0)
        }
    }

    /// Draws `pipeline` over the drawable with the mask bound, within the mask's rect.
    private func compositeMask(
        maskTexture: MTLTexture,
        drawableTexture: MTLTexture,
        pipeline: MTLRenderPipelineState,
        drawableSize: CGSize,
        scissorRect: MTLScissorRect?,
        commandBuffer: MTLCommandBuffer,
        bindUniforms: (MTLRenderCommandEncoder) -> Void
    ) {
        let descriptor = MTLRenderPassDescriptor()
        descriptor.colorAttachments[0].texture = drawableTexture
        descriptor.colorAttachments[0].loadAction = .load
        descriptor.colorAttachments[0].storeAction = .store

        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: descriptor) else { return }
        encoder.setRenderPipelineState(pipeline)
        encoder.setCullMode(.none)
        encoder.setViewport(MTLViewport(
            originX: 0,
            originY: 0,
            width: Double(drawableSize.width),
            height: Double(drawableSize.height),
            znear: 0,
            zfar: 1
        ))
        // The full-screen triangle rasterizes only inside the scissor rect: a mark can only appear within
        // its objects' inflated screen footprint, so the skipped region would sample an empty mask and
        // emit nothing. A `nil` rect keeps the default full-drawable scissor.
        if let scissorRect {
            encoder.setScissorRect(scissorRect)
        }
        encoder.setFragmentTexture(maskTexture, index: 0)
        bindUniforms(encoder)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        encoder.endEncoding()
    }
}
