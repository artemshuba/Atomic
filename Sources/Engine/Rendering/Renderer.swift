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
    let device: MTLDevice  // Made public for asset loading
    private let commandQueue: MTLCommandQueue
    private let pipelineState: MTLRenderPipelineState
    private let depthStencilState: MTLDepthStencilState
    private let uniformBuffer: MTLBuffer

    
    // Scene and model management
    let scene: Scene
    
    // Debug options
    private var wireframeMode: Bool = false  // Disable wireframe to see lighting

    init(device: MTLDevice, backbufferFormat: MTLPixelFormat) throws {
        self.device = device
        guard let q = device.makeCommandQueue() else { throw RendererError.makeQueueFailed }
        self.commandQueue = q

        guard let lib = try? device.makeDefaultLibrary(bundle: .main) else { throw RendererError.makeLibraryFailed }

        let desc = MTLRenderPipelineDescriptor()
        desc.vertexFunction   = lib.makeFunction(name: "vertex_main")
        desc.fragmentFunction = lib.makeFunction(name: "fragment_main")
        desc.colorAttachments[0].pixelFormat = backbufferFormat
        
        // Enable depth testing for 3D rendering
        desc.depthAttachmentPixelFormat = .depth32Float

        do {
            self.pipelineState = try device.makeRenderPipelineState(descriptor: desc)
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
        
        // Initialize scene with default camera
        self.scene = Scene()
    }
    

    
    /// Add a mesh to the scene
    func addMesh(_ mesh: Mesh, at position: Vector3 = Vector3.zero, materials: [Material] = [Material.default]) {
        let sceneObject = SceneObject(transform: Transform(position: position), mesh: mesh, materials: materials)
        scene.addObject(sceneObject)
    }
    

    
    /// Remove an object from the scene
    func removeObject(withId id: UUID) {
        scene.removeObject(withId: id)
    }
    
    // MARK: - Camera Control (delegated to Scene.camera)
    
    func handleKeyPress(_ key: String) {
        let camera = scene.camera
        let speed: Float = 0.05
        
        switch key.lowercased() {
        case "w":
            camera.moveForward(speed)
        case "s":
            camera.moveForward(-speed)
        case "a":
            camera.moveRight(-speed)
        case "d":
            camera.moveRight(speed)
        case "q":
            camera.moveUp(speed)
        case "e":
            camera.moveUp(-speed)
        default:
            break
        }
    }
    
    func handleMouseMovement(deltaX: Float, deltaY: Float) {
        let sensitivity: Float = 0.0005
        scene.camera.rotate(pitch: -deltaY * sensitivity, yaw: deltaX * sensitivity)
    }
    


    func draw(in view: MTKView) {
        guard let drawable = view.currentDrawable,
              let renderPassDescriptor = view.currentRenderPassDescriptor else { return }
        
        let commandBuffer = commandQueue.makeCommandBuffer()!
        let renderEncoder = commandBuffer.makeRenderCommandEncoder(descriptor: renderPassDescriptor)!
        
        renderEncoder.setRenderPipelineState(pipelineState)
        renderEncoder.setDepthStencilState(depthStencilState)
        renderEncoder.setCullMode(MTLCullMode.back)
        

        
        // Render all objects in the scene
        let objectCount = scene.allObjects.count
        print("Rendering \(objectCount) objects")
        
        for (i, object) in scene.allObjects.enumerated() {
            guard let mesh = object.mesh else { 
                print("  Object \(i): no mesh")
                continue 
            }
            
            print("  Object \(i): mesh '\(mesh.name)', indices: \(mesh.indices.count)")
            
            // Calculate MVP matrix using camera from Scene
            let camera = scene.camera
            let mvp = camera.viewProjectionMatrix * object.transform.matrix
            let normalMatrix = object.transform.normalMatrix
            
            // Debug: print transformation matrices
            if i == 0 { // Only print for first object to avoid spam
                print("  Camera position: \(camera.position)")
                print("  Camera rotation: \(camera.rotation)")
                print("  Object position: \(object.transform.position)")
                print("  Object scale: \(object.transform.scale)")
                print("  View matrix: \(camera.viewMatrix)")
                print("  Projection matrix: \(camera.projectionMatrix)")
                print("  Object world matrix: \(object.transform.matrix)")
                print("  MVP matrix: \(mvp)")
                
                // Additional debug info
                print("  Camera forward: \(camera.forward)")
                print("  Camera right: \(camera.right)")
                print("  Camera up: \(camera.up)")
                print("  Object bounds: \(mesh.boundingBox)")
                print("  Object center: \(mesh.center)")
                print("  Object size: \(mesh.size)")
            }
            
            // Update uniform buffer
            var uniforms = Uniforms(
                mvp: mvp.toSIMD,
                normalMatrix: normalMatrix.simd,
                lightDir: normalize(Vector3(1, 1, 1)).toSIMD,  // Light from diagonal direction
                baseColor: Vector3(1, 1, 1).toSIMD,
                pad: 0
            )
            uniformBuffer.contents().copyMemory(from: &uniforms, byteCount: MemoryLayout<Uniforms>.size)
            
            // Create Metal buffers for this mesh
            let (vertexBuffer, indexBuffer) = try! mesh.createMetalBuffers(device: device)
            
            // Set buffers
            renderEncoder.setVertexBuffer(vertexBuffer, offset: 0, index: 0)
            renderEncoder.setVertexBuffer(uniformBuffer, offset: 0, index: 1)
            renderEncoder.setFragmentBuffer(uniformBuffer, offset: 0, index: 1)
            
            // Set material texture if available
            if let firstMaterial = object.materials.first,
               let texture = firstMaterial.texture {
                renderEncoder.setFragmentTexture(texture, index: 0)
            }
            
            // Draw
            if wireframeMode {
                // Wireframe mode - draw lines instead of triangles
                renderEncoder.drawIndexedPrimitives(
                    type: MTLPrimitiveType.line,
                    indexCount: mesh.indices.count,
                    indexType: MTLIndexType.uint32,
                    indexBuffer: indexBuffer,
                    indexBufferOffset: 0
                )
            } else {
                // Normal triangle mode
                renderEncoder.drawIndexedPrimitives(
                    type: MTLPrimitiveType.triangle,
                    indexCount: mesh.indices.count,
                    indexType: MTLIndexType.uint32,
                    indexBuffer: indexBuffer,
                    indexBufferOffset: 0
                )
            }
        }
        
        renderEncoder.endEncoding()
        commandBuffer.present(drawable)
        commandBuffer.commit()
    }
    

}
