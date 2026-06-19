import CoreGraphics
import Metal
import MetalKit

@MainActor
final class MetalSelectionOutlinePass {
    private let device: MTLDevice
    private var maskPipeline: MTLRenderPipelineState?
    private var outlinePipeline: MTLRenderPipelineState?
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

    func configure(library: MTLLibrary, view: MTKView) throws {
        maskPipeline = try MetalPipelineFactory.makeSelectionOutlineMaskPipelineState(
            device: device,
            library: library,
            depthPixelFormat: view.depthStencilPixelFormat
        )
        outlinePipeline = try MetalPipelineFactory.makeSelectionOutlineCompositePipelineState(
            device: device,
            library: library,
            colorPixelFormat: view.colorPixelFormat
        )
        depthReadOnlyState = MetalPipelineFactory.makeDepthReadOnlyState(device: device)
        depthAlwaysReadOnlyState = MetalPipelineFactory.makeDepthAlwaysReadOnlyState(device: device)
        updateDrawableSize(to: view.drawableSize)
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

    func render(
        settings: RendererObjectOutlineSettings?,
        submission: SceneRenderSubmission,
        frameUniforms: GPUFrameUniforms,
        drawableTexture: MTLTexture,
        depthTexture: MTLTexture?,
        drawableSize: CGSize,
        commandBuffer: MTLCommandBuffer,
        resourceCache: MetalResourceCache,
        stats: inout RendererStats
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

        let outlineItems = submission.renderItems.filter { item in
            settings.targetIDs.contains(RendererObjectID(node: item.node))
        }
        guard !outlineItems.isEmpty else { return }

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
            commandBuffer: commandBuffer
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
        items: [RenderItem],
        maskTexture: MTLTexture,
        depthTexture: MTLTexture,
        pipeline: MTLRenderPipelineState,
        depthState: MTLDepthStencilState,
        frameUniforms: GPUFrameUniforms,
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

        var frameUniforms = frameUniforms
        encoder.setVertexBytes(&frameUniforms, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)

        for item in items {
            drawMaskMesh(item: item, encoder: encoder, resourceCache: resourceCache, stats: &stats)
        }

        encoder.endEncoding()
    }

    private func drawMaskMesh(
        item: RenderItem,
        encoder: MTLRenderCommandEncoder,
        resourceCache: MetalResourceCache,
        stats: inout RendererStats
    ) {
        let mesh = item.mesh
        guard !mesh.vertices.isEmpty else { return }

        encoder.setCullMode(MetalMaterialBinder.metalCullMode(for: item.material?.cullMode ?? .back))
        var drawUniforms = GPUDrawUniforms(
            model: item.worldMatrix.metalSIMD,
            normalMatrix: item.normalMatrix
        )
        encoder.setVertexBytes(&drawUniforms, length: MemoryLayout<GPUDrawUniforms>.stride, index: 2)

        guard let buffers = resourceCache.buffers(for: mesh, stats: &stats) else { return }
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
    }

    private func compositeOutline(
        settings: RendererObjectOutlineSettings,
        maskTexture: MTLTexture,
        drawableTexture: MTLTexture,
        pipeline: MTLRenderPipelineState,
        drawableSize: CGSize,
        commandBuffer: MTLCommandBuffer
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
        encoder.setFragmentTexture(maskTexture, index: 0)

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
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<GPUSelectionOutlineUniforms>.stride, index: 0)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        encoder.endEncoding()
    }
}
