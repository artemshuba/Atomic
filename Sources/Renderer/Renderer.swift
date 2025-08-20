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
    
    // Model properties - automatically calculated from loaded model
    private let modelScale: Float  // Automatically calculated scale to fit in viewport
    private let modelCenter: SIMD3<Float>  // Center of the model for proper rotation
    private let modelName: String  // Name of the loaded model for debugging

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
        let meshFileName = "ships_propeller"  // Change to "cube" to test different models
        do {
            mesh = try OBJLoader.loadMesh(from: meshFileName)
        } catch {
            print("Failed to load \(meshFileName): \(error)")
            throw RendererError.assetNotFound(meshFileName)
        }
        
        // Calculate center and scale of the model automatically
        self.modelCenter = Renderer.calculateModelCenter(from: mesh.vertices)
        self.modelScale = Renderer.calculateOptimalScale(from: mesh.vertices)
        self.modelName = meshFileName
        
        print("Loaded '\(meshFileName)': \(mesh.vertices.count) vertices, center: \(modelCenter), scale: \(modelScale)")

        let len = MemoryLayout<Vertex>.stride * mesh.vertices.count
        guard let vb = device.makeBuffer(bytes: mesh.vertices, length: len, options: .storageModeShared)
        else { throw RendererError.makeBufferFailed("VertexBuffer") }
        vb.label = "CubeVB"
        self.vbuf = vb
        
        let indexLen = MemoryLayout<UInt32>.stride * mesh.indices.count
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
            // Center the model at origin, then apply transformations, then move to camera
            // This ensures the model rotates around its actual center
            let modelMatrix = float4x4.translation([0, 0, -3]) * 
                            float4x4.rotationZ(time * 0.3) *        // Rotate around origin (model center)
                            float4x4.rotationY(time * 0.5) *        // Rotate around origin (model center)
                            float4x4.scale(modelScale) *             // Scale around origin (model center)
                            float4x4.translation(-modelCenter)       // Center model at origin first
            
            // Debug: print transformation info occasionally
            if Int(time) % 10 == 0 && Int(time * 10) % 10 == 0 {
                print("Rendering: center=\(modelCenter), scale=\(modelScale)")
            }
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
            
            // Draw model using indexed rendering
            enc.drawIndexedPrimitives(type: .triangle, indexCount: indexCount, indexType: .uint32, indexBuffer: ibuf, indexBufferOffset: 0)
            enc.endEncoding()
        }

        cb.present(drawable)
        cb.commit()
    }
    
    // Calculate the center of the model based on vertex positions
    private static func calculateModelCenter(from vertices: [Vertex]) -> SIMD3<Float> {
        guard !vertices.isEmpty else { return SIMD3<Float>(0, 0, 0) }
        
        // Calculate bounding box for more stable center calculation
        var minPos = vertices[0].pos
        var maxPos = vertices[0].pos
        for vertex in vertices {
            minPos = min(minPos, vertex.pos)
            maxPos = max(maxPos, vertex.pos)
        }
        
        // Use bounding box center for more stable rotation
        return (minPos + maxPos) * 0.5
    }
    
    // Calculate optimal scale to fit model in viewport (target size ~2 units)
    private static func calculateOptimalScale(from vertices: [Vertex]) -> Float {
        guard !vertices.isEmpty else { return 1.0 }
        
        // Calculate bounding box size
        var minPos = vertices[0].pos
        var maxPos = vertices[0].pos
        for vertex in vertices {
            minPos = min(minPos, vertex.pos)
            maxPos = max(maxPos, vertex.pos)
        }
        
        // Find the largest dimension
        let size = maxPos - minPos
        let maxDimension = max(size.x, max(size.y, size.z))
        
        // Scale to fit within ~2 units (nice size for viewport)
        let targetSize: Float = 2.0
        return maxDimension > 0 ? targetSize / maxDimension : 1.0
    }
}
