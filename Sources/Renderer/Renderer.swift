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
    private let depthStencilState: MTLDepthStencilState
    private let vbuf: MTLBuffer
    private let ibuf: MTLBuffer
    private let uniformBuffer: MTLBuffer
    
    // Updated vertex structure for 3D
    struct Vertex { 
        var pos: SIMD3<Float>      // 3D position
        var color: SIMD4<Float>    // Color
    }

    init(device: MTLDevice, backbufferFormat: MTLPixelFormat) throws {
        self.device = device
        guard let q = device.makeCommandQueue() else { throw RendererError.makeQueueFailed }
        self.queue = q

        guard let lib = try? device.makeDefaultLibrary(bundle: .main) else { throw RendererError.makeLibraryFailed }

        let desc = MTLRenderPipelineDescriptor()
        desc.vertexFunction   = lib.makeFunction(name: "vertex_main")
        desc.fragmentFunction = lib.makeFunction(name: "fragment_main")
        desc.colorAttachments[0].pixelFormat = backbufferFormat
        
        // Enable depth testing for 3D rendering
        desc.depthAttachmentPixelFormat = .depth32Float

        do {
            self.pipeline = try device.makeRenderPipelineState(descriptor: desc)
        } catch {
            throw RendererError.makePipelineFailed("BasicPipeline")
        }
        
        // Create depth stencil state for proper 3D rendering
        let depthDesc = MTLDepthStencilDescriptor()
        depthDesc.depthCompareFunction = .less  // Closer objects win
        depthDesc.isDepthWriteEnabled = true    // Write to depth buffer
        
        guard let depthState = device.makeDepthStencilState(descriptor: depthDesc)
        else { throw RendererError.makeDepthStateFailed }
        self.depthStencilState = depthState

        // Create cube vertices - each face has 4 vertices with proper winding
        // Each face has completely separate vertices to avoid color interpolation
        let verts: [Vertex] = [
            // Front face (red) - facing +Z
            Vertex(pos: [-0.5, -0.5,  0.5], color: [1, 0, 0, 1]),
            Vertex(pos: [ 0.5, -0.5,  0.5], color: [1, 0, 0, 1]),
            Vertex(pos: [ 0.5,  0.5,  0.5], color: [1, 0, 0, 1]),
            Vertex(pos: [-0.5,  0.5,  0.5], color: [1, 0, 0, 1]),
            
            // Back face (green) - facing -Z
            Vertex(pos: [ 0.5, -0.5, -0.5], color: [0, 1, 0, 1]),
            Vertex(pos: [-0.5, -0.5, -0.5], color: [0, 1, 0, 1]),
            Vertex(pos: [-0.5,  0.5, -0.5], color: [0, 1, 0, 1]),
            Vertex(pos: [ 0.5,  0.5, -0.5], color: [0, 1, 0, 1]),
            
            // Left face (blue) - facing -X
            Vertex(pos: [-0.5, -0.5, -0.5], color: [0, 0, 1, 1]),
            Vertex(pos: [-0.5, -0.5,  0.5], color: [0, 0, 1, 1]),
            Vertex(pos: [-0.5,  0.5,  0.5], color: [0, 0, 1, 1]),
            Vertex(pos: [-0.5,  0.5, -0.5], color: [0, 0, 1, 1]),
            
            // Right face (yellow) - facing +X
            Vertex(pos: [ 0.5, -0.5,  0.5], color: [1, 1, 0, 1]),
            Vertex(pos: [ 0.5, -0.5, -0.5], color: [1, 1, 0, 1]),
            Vertex(pos: [ 0.5,  0.5, -0.5], color: [1, 1, 0, 1]),
            Vertex(pos: [ 0.5,  0.5,  0.5], color: [1, 1, 0, 1]),
            
            // Top face (magenta) - facing +Y
            Vertex(pos: [-0.5,  0.5,  0.5], color: [1, 0, 1, 1]),
            Vertex(pos: [ 0.5,  0.5,  0.5], color: [1, 0, 1, 1]),
            Vertex(pos: [ 0.5,  0.5, -0.5], color: [1, 0, 1, 1]),
            Vertex(pos: [-0.5,  0.5, -0.5], color: [1, 0, 1, 1]),
            
            // Bottom face (cyan) - facing -Y
            Vertex(pos: [-0.5, -0.5, -0.5], color: [0, 1, 1, 1]),
            Vertex(pos: [ 0.5, -0.5, -0.5], color: [0, 1, 1, 1]),
            Vertex(pos: [ 0.5, -0.5,  0.5], color: [0, 1, 1, 1]),
            Vertex(pos: [-0.5, -0.5,  0.5], color: [0, 1, 1, 1]),
        ]

        let len = MemoryLayout<Vertex>.stride * verts.count
        guard let vb = device.makeBuffer(bytes: verts, length: len, options: .storageModeShared)
        else { throw RendererError.makeBufferFailed("VertexBuffer") }
        vb.label = "CubeVB"
        self.vbuf = vb
        
        // Create index buffer for cube faces (each face is 2 triangles)
        // Using proper winding order for each face
        let indices: [UInt16] = [
            // Front face (red) - facing +Z - fixed winding order
            0, 2, 1,    0, 3, 2,
            // Back face (green) - facing -Z - already correct
            4, 6, 5,    4, 7, 6,
            // Left face (blue) - facing -X - already correct
            8, 10, 9,   8, 11, 10,
            // Right face (yellow) - facing +X - fixed winding order
            12, 14, 13, 12, 15, 14,
            // Top face (magenta) - facing +Y - fixed winding order
            16, 17, 18, 16, 18, 19,
            // Bottom face (cyan) - facing -Y - fixed winding order
            20, 22, 21, 20, 23, 22
        ]
        
        let indexLen = MemoryLayout<UInt16>.stride * indices.count
        guard let ib = device.makeBuffer(bytes: indices, length: indexLen, options: .storageModeShared)
        else { throw RendererError.makeBufferFailed("IndexBuffer") }
        ib.label = "CubeIB"
        self.ibuf = ib
        
        // Create uniform buffer for transformation matrices
        let uniformLen = MemoryLayout<Uniforms>.stride
        guard let ub = device.makeBuffer(length: uniformLen, options: .storageModeShared)
        else { throw RendererError.makeBufferFailed("UniformBuffer") }
        ub.label = "UniformBuffer"
        self.uniformBuffer = ub
    }

    func draw(into view: MTKView) {
        guard let drawable = view.currentDrawable else { return }
        guard let cb = queue.makeCommandBuffer() else { return }

        let rp = MTLRenderPassDescriptor()
        rp.colorAttachments[0].texture = drawable.texture
        rp.colorAttachments[0].loadAction = .clear
        rp.colorAttachments[0].clearColor = MTLClearColorMake(0.08, 0.09, 0.11, 1)
        rp.colorAttachments[0].storeAction = .store
        
        // Enable depth testing
        rp.depthAttachment.texture = view.depthStencilTexture
        rp.depthAttachment.loadAction = .clear
        rp.depthAttachment.clearDepth = 1.0
        rp.depthAttachment.storeAction = .store

        if let enc = cb.makeRenderCommandEncoder(descriptor: rp) {
            enc.setRenderPipelineState(pipeline)
            enc.setDepthStencilState(depthStencilState)  // Enable depth testing
            enc.setCullMode(.back)  // Enable back face culling for better performance
            enc.setVertexBuffer(vbuf, offset: 0, index: 0)
            enc.setVertexBuffer(uniformBuffer, offset: 0, index: 1)
            
            // Update uniforms with rotation animation
            let time = Float(CACurrentMediaTime())
            // First rotate around center, then translate to camera view
            let modelMatrix = float4x4.translation([0, 0, -3]) * float4x4.rotationZ(time * 0.3) * float4x4.rotationY(time * 0.5)
            let viewMatrix = float4x4.lookAt(eye: [0, 0, 0], center: [0, 0, -1], up: [0, 1, 0])
            let projMatrix = float4x4.perspective(fovY: 65 * .pi / 180, aspect: Float(view.bounds.width / view.bounds.height), near: 0.1, far: 100)
            
            let uniforms = Uniforms(
                mvp: projMatrix * viewMatrix * modelMatrix,
                normalMatrix: (modelMatrix.upperLeft3x3),
                lightDir: normalize([1, 1, 1]),
                baseColor: [1, 1, 1]
            )
            
            let uniformData = uniformBuffer.contents().assumingMemoryBound(to: Uniforms.self)
            uniformData.pointee = uniforms
            
            // Set uniform buffer for fragment shader as well
            enc.setFragmentBuffer(uniformBuffer, offset: 0, index: 1)
            
            // Draw cube using indexed rendering
            enc.drawIndexedPrimitives(type: .triangle, indexCount: 36, indexType: .uint16, indexBuffer: ibuf, indexBufferOffset: 0)
            enc.endEncoding()
        }

        cb.present(drawable)
        cb.commit()
    }
}
