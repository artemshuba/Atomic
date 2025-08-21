import Metal
import MetalKit

/// Simple texture viewer for debugging - displays a single texture fullscreen
class TextureViewer {
    private let device: MTLDevice
    private var renderPipelineState: MTLRenderPipelineState?
    private var depthStencilState: MTLDepthStencilState?
    private var vertexBuffer: MTLBuffer?
    
    init(device: MTLDevice) {
        self.device = device
        setupPipeline()
        setupQuad()
    }
    
    private func setupPipeline() {
        guard let library = device.makeDefaultLibrary() else {
            print("Failed to create Metal library for TextureViewer")
            return
        }
        
        let vertexFunction = library.makeFunction(name: "texture_viewer_vertex")
        let fragmentFunction = library.makeFunction(name: "texture_viewer_fragment")
        
        let pipelineDescriptor = MTLRenderPipelineDescriptor()
        pipelineDescriptor.vertexFunction = vertexFunction
        pipelineDescriptor.fragmentFunction = fragmentFunction
        pipelineDescriptor.colorAttachments[0].pixelFormat = .bgra8Unorm
        pipelineDescriptor.depthAttachmentPixelFormat = .depth32Float  // Match the depth buffer format
        
        // Setup vertex descriptor
        let vertexDescriptor = MTLVertexDescriptor()
        vertexDescriptor.attributes[0].format = .float2  // position
        vertexDescriptor.attributes[0].offset = 0
        vertexDescriptor.attributes[0].bufferIndex = 0
        
        vertexDescriptor.attributes[1].format = .float2  // uv
        vertexDescriptor.attributes[1].offset = MemoryLayout<Float>.size * 2
        vertexDescriptor.attributes[1].bufferIndex = 0
        
        vertexDescriptor.layouts[0].stride = MemoryLayout<Float>.size * 4  // 2 floats for position + 2 floats for UV
        vertexDescriptor.layouts[0].stepRate = 1
        vertexDescriptor.layouts[0].stepFunction = .perVertex
        
        pipelineDescriptor.vertexDescriptor = vertexDescriptor
        
        do {
            renderPipelineState = try device.makeRenderPipelineState(descriptor: pipelineDescriptor)
        } catch {
            print("Failed to create TextureViewer pipeline state: \(error)")
        }
        
        // Setup depth stencil state (disable depth testing for fullscreen quad)
        let depthDescriptor = MTLDepthStencilDescriptor()
        depthDescriptor.depthCompareFunction = .always  // Always pass depth test
        depthDescriptor.isDepthWriteEnabled = false     // Don't write to depth buffer
        depthStencilState = device.makeDepthStencilState(descriptor: depthDescriptor)
    }
    
    private func setupQuad() {
        // Fullscreen quad vertices: position (x,y) + UV (u,v)
        let vertices: [Float] = [
            // Triangle 1
            -1.0, -1.0,  0.0, 1.0,  // bottom-left
             1.0, -1.0,  1.0, 1.0,  // bottom-right  
            -1.0,  1.0,  0.0, 0.0,  // top-left
            
            // Triangle 2
             1.0, -1.0,  1.0, 1.0,  // bottom-right
             1.0,  1.0,  1.0, 0.0,  // top-right
            -1.0,  1.0,  0.0, 0.0,  // top-left
        ]
        
        vertexBuffer = device.makeBuffer(bytes: vertices, length: vertices.count * MemoryLayout<Float>.size, options: [])
    }
    
    /// Draw a texture fullscreen
    func drawTexture(_ texture: MTLTexture, in renderEncoder: MTLRenderCommandEncoder) {
        guard let renderPipelineState = renderPipelineState,
              let depthStencilState = depthStencilState,
              let vertexBuffer = vertexBuffer else {
            print("TextureViewer not properly initialized")
            return
        }
        
        renderEncoder.setRenderPipelineState(renderPipelineState)
        renderEncoder.setDepthStencilState(depthStencilState)
        renderEncoder.setVertexBuffer(vertexBuffer, offset: 0, index: 0)
        renderEncoder.setFragmentTexture(texture, index: 0)
        renderEncoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 6)
    }
}
