//
//  Renderer.swift
//  DemoApp
//
//  Created by Artem Shuba on 19/08/2025.
//


import MetalKit
import simd

// MARK: - Errors

enum RendererError: Error {
    case noDevice
    case makeQueueFailed
    case makeLibraryFailed
    case makePipelineFailed(String)
    case makeBufferFailed(String)
    case makeDepthStateFailed
    case assetNotFound(String)
    case vertexDescriptorFailed
    case meshLoadFailed(String)
}

// MARK: - Renderer (tiny, safe)

final class Renderer {
    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private let pipeline: MTLRenderPipelineState
    private let vbuf: MTLBuffer

    struct Vertex { var pos: SIMD2<Float>; var color: SIMD4<Float> } // 16B-aligned, safe

    init(device: MTLDevice, backbufferFormat: MTLPixelFormat) throws {
        self.device = device
        guard let q = device.makeCommandQueue() else { throw RendererError.makeQueueFailed }
        self.queue = q

        guard let lib = try? device.makeDefaultLibrary(bundle: .main) else { throw RendererError.makeLibraryFailed }

        let desc = MTLRenderPipelineDescriptor()
        desc.vertexFunction   = lib.makeFunction(name: "vertex_main")
        desc.fragmentFunction = lib.makeFunction(name: "fragment_main")
        desc.colorAttachments[0].pixelFormat = backbufferFormat

        do {
            self.pipeline = try device.makeRenderPipelineState(descriptor: desc)
        } catch {
            throw RendererError.makePipelineFailed("BasicPipeline")
        }

        // A simple triangle in clip space
        let verts: [Vertex] = [
            Vertex(pos: [-0.6, -0.6], color: [1, 0, 0, 1]),
            Vertex(pos: [ 0.0,  0.6], color: [0, 1, 0, 1]),
            Vertex(pos: [ 0.6, -0.6], color: [0, 0, 1, 1]),
        ]

        let len = MemoryLayout<Vertex>.stride * verts.count
        guard let vb = device.makeBuffer(bytes: verts, length: len, options: .storageModeShared)
        else { throw RendererError.makeBufferFailed("VertexBuffer") }
        vb.label = "TriangleVB"
        self.vbuf = vb
    }

    func draw(into view: MTKView) {
        guard let drawable = view.currentDrawable else { return }
        guard let cb = queue.makeCommandBuffer() else { return }

        let rp = MTLRenderPassDescriptor()
        rp.colorAttachments[0].texture = drawable.texture
        rp.colorAttachments[0].loadAction = .clear
        rp.colorAttachments[0].clearColor = MTLClearColorMake(0.08, 0.09, 0.11, 1)
        rp.colorAttachments[0].storeAction = .store

        if let enc = cb.makeRenderCommandEncoder(descriptor: rp) {
            enc.setRenderPipelineState(pipeline)
            enc.setVertexBuffer(vbuf, offset: 0, index: 0)
            enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
            enc.endEncoding()
        }

        cb.present(drawable)
        cb.commit()
    }
}
