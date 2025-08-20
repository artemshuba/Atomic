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
    private let indexCount: Int
    
    // Model scaling - easily adjustable for different model sizes
    private let modelScale: Float = 0.3  // Scale down teapot to fit window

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

        // Load mesh from OBJ file (can be cube or teapot)
        let mesh: OBJLoader.LoadedMesh
        let meshFileName = "teapot"  // Change to "cube" to test cube
        // Note: Adjust modelScale above for different model sizes:
        // - cube: use 1.0 (default size)
        // - teapot: use 0.3 (scaled down to fit window)
        do {
            mesh = try OBJLoader.loadMesh(from: meshFileName)
        } catch {
            print("Failed to load \(meshFileName): \(error)")
            throw RendererError.assetNotFound(meshFileName)
        }

        let len = MemoryLayout<Vertex>.stride * mesh.vertices.count
        guard let vb = device.makeBuffer(bytes: mesh.vertices, length: len, options: .storageModeShared)
        else { throw RendererError.makeBufferFailed("VertexBuffer") }
        vb.label = "CubeVB"
        self.vbuf = vb
        
        let indexLen = MemoryLayout<UInt16>.stride * mesh.indices.count
        guard let ib = device.makeBuffer(bytes: mesh.indices, length: indexLen, options: .storageModeShared)
        else { throw RendererError.makeBufferFailed("IndexBuffer") }
        ib.label = "CubeIB"
        self.ibuf = ib
        self.indexCount = mesh.indices.count
        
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
            enc.setCullMode(.back)  // Re-enable back face culling now that normals are fixed
            enc.setVertexBuffer(vbuf, offset: 0, index: 0)
            enc.setVertexBuffer(uniformBuffer, offset: 0, index: 1)
            
            // Update uniforms with rotation animation
            let time = Float(CACurrentMediaTime())
            // Scale, rotate around center, then translate to camera view
            let modelMatrix = float4x4.translation([0, 0, -3]) * 
                            float4x4.rotationZ(time * 0.3) * 
                            float4x4.rotationY(time * 0.5) * 
                            float4x4.scale(modelScale)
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
            enc.drawIndexedPrimitives(type: .triangle, indexCount: indexCount, indexType: .uint16, indexBuffer: ibuf, indexBufferOffset: 0)
            enc.endEncoding()
        }

        cb.present(drawable)
        cb.commit()
    }
}
