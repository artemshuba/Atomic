//
//  Renderer.swift
//  DemoApp
//
//  Created by Artem Shuba on 19/08/2025.
//

import Foundation
import Metal
import MetalKit
import HardcoreCore
import HardcoreRender

/// Abstract renderer protocol - engine can work with any renderer implementation
protocol Renderer {
    func draw(in view: MTKView)
    func setScene(_ scene: Scene)
    var device: MTLDevice { get } // Need device for asset loading
}

/// Metal-specific renderer implementation
/// This renderer uses MetalGraphicsDevice for all graphics operations
public class MetalRenderer: GraphicsRenderer {
    private let metalGraphicsDevice: MetalGraphicsDevice
    private var scene: Scene?
    
    // Metal-specific resources
    private let commandQueue: MTLCommandQueue
    private let pipelineState: MTLRenderPipelineState
    private let depthStencilState: MTLDepthStencilState
    private let uniformBuffer: MTLBuffer
    
    public var graphicsDevice: GraphicsDevice {
        metalGraphicsDevice
    }
    
    public init(device: MetalGraphicsDevice) throws {
        self.metalGraphicsDevice = device
        
        // Get the underlying Metal device
        guard let metalDevice = device.metalDevice else {
            throw MetalRendererError.noMetalDevice
        }
        
        // Create Metal command queue
        guard let commandQueue = metalDevice.makeCommandQueue() else {
            throw MetalRendererError.failedToCreateCommandQueue
        }
        self.commandQueue = commandQueue
        
        // Create Metal library and shaders
        guard let library = try? metalDevice.makeDefaultLibrary(bundle: .main) else {
            throw MetalRendererError.failedToCreateLibrary
        }
        
        guard let vertexFunction = library.makeFunction(name: "vertex_main"),
              let fragmentFunction = library.makeFunction(name: "fragment_main") else {
            throw MetalRendererError.failedToCreateShaders
        }
        
        // Create render pipeline state
        let pipelineDescriptor = MTLRenderPipelineDescriptor()
        pipelineDescriptor.vertexFunction = vertexFunction
        pipelineDescriptor.fragmentFunction = fragmentFunction
        pipelineDescriptor.colorAttachments[0].pixelFormat = .bgra8Unorm
        pipelineDescriptor.depthAttachmentPixelFormat = .depth32Float
        
        do {
            self.pipelineState = try metalDevice.makeRenderPipelineState(descriptor: pipelineDescriptor)
        } catch {
            throw MetalRendererError.failedToCreatePipelineState
        }
        
        // Create depth stencil state
        let depthDescriptor = MTLDepthStencilDescriptor()
        depthDescriptor.depthCompareFunction = .less
        depthDescriptor.isDepthWriteEnabled = true
        
        guard let depthState = metalDevice.makeDepthStencilState(descriptor: depthDescriptor) else {
            throw MetalRendererError.failedToCreateDepthState
        }
        self.depthStencilState = depthState
        
        // Create uniform buffer
        let uniformSize = MemoryLayout<Uniforms>.stride
        guard let uniformBuffer = metalDevice.makeBuffer(length: uniformSize, options: .storageModeShared) else {
            throw MetalRendererError.failedToCreateUniformBuffer
        }
        self.uniformBuffer = uniformBuffer
    }
    
    // MARK: - Renderer Protocol Implementation
    
    public func setScene(_ scene: Scene) {
        self.scene = scene
    }
    
    public func draw(in view: MTKView) {
        guard let scene = scene,
              let drawable = view.currentDrawable,
              let renderPassDescriptor = view.currentRenderPassDescriptor else { return }
        
        // Log camera and map positions every frame
        let camera = scene.component(ofType: Camera.self)
//        print("Camera position: \(camera.position)")
//        print("Camera rotation: \(camera.rotation)")
//        print("Camera forward: \(camera.forward)")
        
        // Log map bounds and center if we have geometry
//        if !scene.geometry.isEmpty {
//            let firstGeometry = scene.geometry[0]
//            let bounds = firstGeometry.bounds
//            let center = bounds.center
//            print("Map bounds: min(\(bounds.min.x), \(bounds.min.y), \(bounds.min.z)) max(\(bounds.max.x), \(bounds.max.y), \(bounds.max.z))")
//            print("Map center: \(center)")
//        }
        
        // Create command buffer and render encoder
        let commandBuffer = commandQueue.makeCommandBuffer()!
        let renderEncoder = commandBuffer.makeRenderCommandEncoder(descriptor: renderPassDescriptor)!
        
        renderEncoder.setRenderPipelineState(pipelineState)
        renderEncoder.setDepthStencilState(depthStencilState)
        renderEncoder.setCullMode(.back)
        
        // Get visible geometry from scene (uses spatial indexing)
        let visibleGeometry = scene.geometry //scene.getVisibleGeometry(from: camera)
        
        // Render all visible geometry
        for geometry in visibleGeometry {
            let mesh = geometry.mesh
            
            // Calculate MVP matrix
            let mvp = (camera?.viewProjectionMatrix ?? .identity) * geometry.transform.matrix
            let normalMatrix = geometry.transform.normalMatrix
            
            // Update uniform buffer
            var uniforms = Uniforms(
                mvp: metalGraphicsDevice.convert(mvp),
                normalMatrix: metalGraphicsDevice.convert(normalMatrix),
                lightDir: metalGraphicsDevice.convert(Vector3(1, 1, 1).normalized),
                baseColor: metalGraphicsDevice.convert(Vector3(1, 1, 1))
            )
            uniformBuffer.contents().copyMemory(from: &uniforms, byteCount: MemoryLayout<Uniforms>.size)
            
            // Create Metal buffers for this mesh
            guard let (vertexBuffer, indexBuffer) = metalGraphicsDevice.createMeshBuffers(from: mesh) else { continue }
            
            renderEncoder.setVertexBuffer(vertexBuffer, offset: 0, index: 0)
            renderEncoder.setVertexBuffer(uniformBuffer, offset: 0, index: 1)
            renderEncoder.setFragmentBuffer(uniformBuffer, offset: 0, index: 1)
            
            // Set material texture if available
            if let texture = geometry.material.texture as? MetalTexture,
               let metalTexture = texture.metalTexture {
                renderEncoder.setFragmentTexture(metalTexture, index: 0)
            }
            
            // Draw the mesh
            renderEncoder.drawIndexedPrimitives(
                type: .triangle,
                indexCount: mesh.indices.count,
                indexType: .uint32,
                indexBuffer: indexBuffer,
                indexBufferOffset: 0
            )
        }
        
        renderEncoder.endEncoding()
        commandBuffer.present(drawable)
        commandBuffer.commit()
    }
}

/// Uniforms structure for Metal shaders
/// This must use SIMD types for Metal compatibility and match Metal's memory layout exactly
struct Uniforms {
    var mvp: simd_float4x4           // 64 bytes (4x4 float)
    var normalMatrix: simd_float3x3  // 48 bytes (3x3 float with padding)
    var lightDir: SIMD3<Float>       // 12 bytes
    var baseColor: SIMD3<Float>      // 12 bytes
}

// MARK: - Errors

enum MetalRendererError: Error {
    case noMetalDevice
    case failedToCreateCommandQueue
    case failedToCreateLibrary
    case failedToCreateShaders
    case failedToCreatePipelineState
    case failedToCreateDepthState
    case failedToCreateUniformBuffer
}
