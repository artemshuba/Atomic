//
//  Renderer.swift
//  DemoApp
//
//  Created by Artem Shuba on 19/08/2025.
//


import Metal
import MetalKit
import Foundation
import simd

/// Abstract renderer protocol - engine can work with any renderer implementation
protocol Renderer {
    func draw(in view: MTKView)
    func setScene(_ scene: Scene)
    var device: MTLDevice { get } // Need device for asset loading
}

/// Metal-specific renderer implementation
class MetalRenderer: Renderer {
    let device: MTLDevice  // Made public for asset loading
    private let commandQueue: MTLCommandQueue
    private let pipelineState: MTLRenderPipelineState
    private let depthStencilState: MTLDepthStencilState
    private let uniformBuffer: MTLBuffer

    // Scene and model management
    private var scene: Scene
    
    // Debug options
    private var wireframeMode: Bool = false  // Disable wireframe

    init(device: MTLDevice, scene: Scene) throws {
        self.device = device
        self.scene = scene
        
        guard let q = device.makeCommandQueue() else { throw RendererError.makeQueueFailed }
        self.commandQueue = q

        guard let lib = try? device.makeDefaultLibrary(bundle: .main) else { throw RendererError.makeLibraryFailed }

        let desc = MTLRenderPipelineDescriptor()
        desc.vertexFunction   = lib.makeFunction(name: "vertex_main")
        desc.fragmentFunction = lib.makeFunction(name: "fragment_main")
        desc.colorAttachments[0].pixelFormat = .bgra8Unorm  // Use default format
        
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

    func draw(in view: MTKView) {
        guard let drawable = view.currentDrawable,
              let renderPassDescriptor = view.currentRenderPassDescriptor else { return }
        
        let commandBuffer = commandQueue.makeCommandBuffer()!
        let renderEncoder = commandBuffer.makeRenderCommandEncoder(descriptor: renderPassDescriptor)!
        
        renderEncoder.setRenderPipelineState(pipelineState)
        renderEncoder.setDepthStencilState(depthStencilState)
        renderEncoder.setCullMode(MTLCullMode.back)
        
        // Log camera and map positions every frame
        let camera = scene.camera
        print("Camera position: \(camera.position)")
        print("Camera rotation: \(camera.rotation)")
        print("Camera forward: \(camera.forward)")
        
        // Log map bounds and center if we have objects
        if !scene.allObjects.isEmpty {
            let firstObject = scene.allObjects[0]
            if let mesh = firstObject.mesh {
                let bounds = mesh.boundingBox
                let center = mesh.center
                print("Map bounds: min(\(bounds.min.x), \(bounds.min.y), \(bounds.min.z)) max(\(bounds.max.x), \(bounds.max.y), \(bounds.max.z))")
                print("Map center: \(center)")
            }
        }
        
        // Render all objects in the scene
        for (_, object) in scene.allObjects.enumerated() {
            guard let mesh = object.mesh else {
                continue 
            }
            
            // Calculate MVP matrix using camera from Scene
            let camera = scene.camera
            let mvp = camera.viewProjectionMatrix * object.transform.matrix
            let normalMatrix = object.transform.normalMatrix
            
            // Update uniform buffer
            var uniforms = Uniforms(
                mvp: mvp.toSIMD,
                normalMatrix: normalMatrix.simd,
                lightDir: normalize(Vector3(1, 1, 1)).toSIMD,  // Light from diagonal direction
                baseColor: Vector3(1, 1, 1).toSIMD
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
    
    // MARK: - Renderer Protocol Implementation
    
    func setScene(_ scene: Scene) {
        self.scene = scene
    }
}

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
