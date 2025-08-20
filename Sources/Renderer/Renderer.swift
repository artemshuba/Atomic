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
    private let uniformBuffer: MTLBuffer
    private let texture: MTLTexture!
    
    // Scene and model management
    private let scene: GameScene
    private let modelManager: ModelManager
    
    // Camera properties
    private var cameraPosition: SIMD3<Float> = SIMD3<Float>(0, 0, 0)
    private var cameraTarget: SIMD3<Float> = SIMD3<Float>(0, 0, -1)
    private var cameraUp: SIMD3<Float> = SIMD3<Float>(0, 1, 0)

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

        // Create uniform buffer for transformation matrices
        let uniformLen = MemoryLayout<Uniforms>.stride
        guard let ub = device.makeBuffer(length: uniformLen, options: .storageModeShared)
        else { throw RendererError.makeBufferFailed("UniformBuffer") }
        ub.label = "UniformBuffer"
        self.uniformBuffer = ub
        
        // Initialize scene and model manager
        self.scene = GameScene()
        self.modelManager = ModelManager(device: device)
        
        // Load crate texture from Assets
        guard let tex = Self.loadTexture(named: "crate", device: device) else {
            throw RendererError.makeBufferFailed("Texture")
        }
        tex.label = "CrateTexture"
        self.texture = tex
    }
    

    
    /// Add a model to the scene
    func addModel(named fileName: String, at position: SIMD3<Float> = SIMD3<Float>(0, 0, 0)) async throws {
        let model = try await modelManager.loadModel(named: fileName)
        let sceneObject = SceneObject(transform: Transform(position: position), model: model)
        
        await MainActor.run {
            scene.addObject(sceneObject)
        }
    }
    
    /// Remove an object from the scene
    func removeObject(withId id: UUID) {
        scene.removeObject(withId: id)
    }
    
    /// Load texture from Assets
    private static func loadTexture(named name: String, device: MTLDevice) -> MTLTexture? {
        // Use MTKTextureLoader to load from Assets catalog
        let textureLoader = MTKTextureLoader(device: device)
        let options: [MTKTextureLoader.Option: Any] = [
            .textureUsage: MTLTextureUsage.shaderRead.rawValue,
            .generateMipmaps: true
        ]
        
        do {
            let texture = try textureLoader.newTexture(name: name, scaleFactor: 1.0, bundle: Bundle.main, options: options)
            return texture
        } catch {
            print("Failed to create texture from \(name): \(error)")
            return nil
        }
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
            enc.setDepthStencilState(depthStencilState)
            enc.setCullMode(.back)
            
            // Get all objects from scene
            let objects = scene.allObjects
            
            // Only render if we have objects
            guard !objects.isEmpty else {
                // Clear screen while loading
                enc.endEncoding()
                cb.present(drawable)
                cb.commit()
                return
            }
            
            // Render each object in the scene
            for object in objects {
                guard let model = object.model else { continue }
                
                                   enc.setVertexBuffer(model.vertexBuffer, offset: 0, index: 0)
                   enc.setVertexBuffer(uniformBuffer, offset: 0, index: 1)
                   
                   // Set texture
                   enc.setFragmentTexture(texture, index: 0)
                
                // Update uniforms with animation
                let time = Float(CACurrentMediaTime())
                
                // Animate rotation
                var animatedTransform = object.transform
                animatedTransform.rotation.y = time * 0.5
                animatedTransform.rotation.z = time * 0.3
                
                let modelMatrix = animatedTransform.matrix
                let viewMatrix = float4x4.lookAt(eye: cameraPosition, center: cameraTarget, up: cameraUp)
                let projMatrix = float4x4.perspective(fovY: 65 * .pi / 180, aspect: Float(view.bounds.width / view.bounds.height), near: 0.1, far: 100)
                
                let uniforms = Uniforms(
                    mvp: projMatrix * viewMatrix * modelMatrix,
                    normalMatrix: animatedTransform.normalMatrix,
                    lightDir: normalize([1, 1, 1]),
                    baseColor: [1, 1, 1]
                )
                
                let uniformData = uniformBuffer.contents().assumingMemoryBound(to: Uniforms.self)
                uniformData.pointee = uniforms
                
                // Set uniform buffer for fragment shader
                enc.setFragmentBuffer(uniformBuffer, offset: 0, index: 1)
                
                // Draw model
                enc.drawIndexedPrimitives(type: .triangle, 
                                        indexCount: model.indexCount, 
                                        indexType: .uint32, 
                                        indexBuffer: model.indexBuffer, 
                                        indexBufferOffset: 0)
            }
            
            enc.endEncoding()
        }

        cb.present(drawable)
        cb.commit()
    }
    

}
