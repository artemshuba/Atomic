//
//  MetalRenderer.swift
//  Hardcore.Engine
//
//  Created by Artem Shuba on 31/08/2025.
//

import Foundation
import MetalKit

public enum MetalRendererError: Error {
    case deviceInitFailed
}

@MainActor
public final class MetalRenderer: @MainActor Renderer {
    public var isWireframeModeEnabled = false
    
    private struct GPUVertex {
        var position: SIMD3<Float>
        var color:    SIMD3<Float>
        var normal:   SIMD3<Float>
        var uv:       SIMD2<Float>
    }
    
    private struct GPUFrameUniforms {
        var viewProj: simd_float4x4
        var time: Float
        var padding: SIMD3<Float> // Align to 16 bytes if needed, but float4x4 is 64 bytes (aligned).
        // float is 4 bytes. Total 68.
        // Metal buffer struct alignment rules usually require 16-byte alignment for float4, etc.
        // Let's just add padding to be safe, or check Metal alignment.
        // float4x4 is 64 bytes.
        // float is 4 bytes.
        // Total 68. Next 16-byte boundary is 80.
        // Padding of 12 bytes (3 floats) makes it 80.
    }
    
    private struct GPUDrawUniforms  {
        var model:   simd_float4x4
    }

    public let device: MTLDevice
    private let queue:  MTLCommandQueue
    
    private var pipeline: MTLRenderPipelineState?
    private var depthState: MTLDepthStencilState?
    private var depthTexture: MTLTexture?
    private var defaultSamplerState: MTLSamplerState?
    
    private weak var view: MTKView?
    private var time: Float = 0.0
    
    public init() throws {
        guard let device = MTLCreateSystemDefaultDevice(),
              let commandQueue = device.makeCommandQueue() else { throw MetalRendererError.deviceInitFailed }
        
        self.device = device
        self.queue = commandQueue
    }

    public func attachTo(view: MTKView) throws {
        self.view = view
        
        view.device = device
        view.colorPixelFormat = .bgra8Unorm
        view.depthStencilPixelFormat = .depth32Float
        view.clearColor = MTLClearColor(red: 0.07, green: 0.07, blue: 0.09, alpha: 1)

        let lib = try device.makeDefaultLibrary(bundle: .module)
        
        let vdesc = MTLVertexDescriptor()
        vdesc.attributes[0].format = .float3
        vdesc.attributes[0].offset = 0
        vdesc.attributes[0].bufferIndex = 0

        vdesc.attributes[1].format = .float3
        vdesc.attributes[1].offset = 12 // MemoryLayout<Vector3>.stride
        vdesc.attributes[1].bufferIndex = 0

        vdesc.attributes[2].format = .float3
        vdesc.attributes[2].offset = 24 // MemoryLayout<Vector3>.stride * 2
        vdesc.attributes[2].bufferIndex = 0

        vdesc.attributes[3].format = .float2
        vdesc.attributes[3].offset = 36 // MemoryLayout<Vector3>.stride * 3
        vdesc.attributes[3].bufferIndex = 0

        vdesc.layouts[0].stride = 44 // MemoryLayout<Vertex>.stride
        vdesc.layouts[0].stepRate = 1
        vdesc.layouts[0].stepFunction = .perVertex
        
        let desc = MTLRenderPipelineDescriptor()
        desc.vertexDescriptor = vdesc
        desc.vertexFunction   = lib.makeFunction(name: "v_main")
        desc.fragmentFunction = lib.makeFunction(name: "f_main")
        desc.colorAttachments[0].pixelFormat = view.colorPixelFormat
        desc.depthAttachmentPixelFormat      = view.depthStencilPixelFormat
        self.pipeline = try device.makeRenderPipelineState(descriptor: desc)

        let depthDesc = MTLDepthStencilDescriptor()
        depthDesc.depthCompareFunction = .less
        depthDesc.isDepthWriteEnabled  = true
        self.depthState = device.makeDepthStencilState(descriptor: depthDesc)
        
        // Create Default Sampler State
        let samplerDesc = MTLSamplerDescriptor()
        samplerDesc.minFilter = .linear
        samplerDesc.magFilter = .linear
        samplerDesc.mipFilter = .linear
        samplerDesc.sAddressMode = .repeat
        samplerDesc.tAddressMode = .repeat
        self.defaultSamplerState = device.makeSamplerState(descriptor: samplerDesc)

        resizeDepthTexture(to: view.drawableSize)
    }

    public func updateDrawableSize(to size: CGSize) {
        resizeDepthTexture(to: size)
    }

    public func render(scene: Scene) {
        guard let drawable = view?.currentDrawable,
              let rpd = view?.currentRenderPassDescriptor,
              let cmd = queue.makeCommandBuffer(),
              let enc = cmd.makeRenderCommandEncoder(descriptor: rpd),
              let pipeline
        else { return }

        enc.setRenderPipelineState(pipeline)
        enc.setDepthStencilState(depthState)
        enc.setFrontFacing(.counterClockwise)
        enc.setCullMode(.back)
        
        // Set Default Sampler State (Repeat, Linear)
        if let sampler = defaultSamplerState {
            enc.setFragmentSamplerState(sampler, index: 0)
        }
        
        // Set Viewport
        enc.setViewport(MTLViewport(
            originX: 0, originY: 0,
            width: Double(view?.drawableSize.width ?? 0),
            height: Double(view?.drawableSize.height ?? 0),
            znear: 0, zfar: 1
        ))
        enc.setTriangleFillMode(isWireframeModeEnabled ? .lines : .fill)
        
        guard let cameraNode = scene.activeCamera,
              let camera = cameraNode.getComponent(CameraComponent.self) else { return }
        
        // Update aspect ratio
        let aspect = Float(view?.drawableSize.width ?? 1) / Float(view?.drawableSize.height ?? 1)
        camera.aspect = aspect
        
        // Update time
        time += 0.01 // Simple increment per frame
        
        let p = toSIMD(camera.projectionMatrix)
        let v = toSIMD(camera.viewMatrix)
        let vp = p * v
        var frameU = GPUFrameUniforms(viewProj: vp, time: time, padding: SIMD3<Float>(0,0,0))
        enc.setVertexBytes(&frameU, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)
        // Also set for Fragment Shader if needed?
        // Usually FrameUniforms are constant across the frame.
        // Let's bind it to buffer 1 for Fragment as well if we want to access it there.
        // But Shaders.metal v_main uses buffer(1).
        // f_main uses buffer(0) for Material.
        // We can add FrameUniforms to f_main at buffer(1) as well.
        enc.setFragmentBytes(&frameU, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)
        
        // Traverse scene graph
        var stack: [Node] = [scene.root]
        while !stack.isEmpty {
            let node = stack.removeLast()
            
            if let meshComponent = node.getComponent(MeshComponent.self) {
                drawMesh(component: meshComponent, encoder: enc)
            }
            
            stack.append(contentsOf: node.children)
        }

        enc.endEncoding()
        cmd.present(drawable)
        cmd.commit()
    }
    
    private func drawMesh(component: MeshComponent, encoder: MTLRenderCommandEncoder) {
        guard let node = component.node else { return }
        let mesh = component.mesh
        guard !mesh.vertices.isEmpty else { return }
        
        // Bind Material
        if let material = component.material {
            material.bind(encoder: encoder)
        } else {
            // Fallback default material
            var uniforms = MaterialUniforms(
                color: SIMD4<Float>(1, 1, 1, 1),
                flags: SIMD4<Float>(0, 0, 0, 0),
                extra: SIMD4<Float>(0, 0, 0, 0)
            )
            encoder.setFragmentBytes(&uniforms, length: MemoryLayout<MaterialUniforms>.stride, index: 0)
        }
        
        var modelMatrix = toSIMD(node.worldMatrix)
        var drawU = GPUDrawUniforms(model: modelMatrix)
        encoder.setVertexBytes(&drawU, length: MemoryLayout<GPUDrawUniforms>.stride, index: 2)
        
        if let vertexBuffer = device.makeBuffer(bytes: mesh.vertices, length: mesh.vertices.count * MemoryLayout<Vertex>.stride, options: .storageModeShared) {
            encoder.setVertexBuffer(vertexBuffer, offset: 0, index: 0)
        }
        
        if !mesh.indices.isEmpty {
            let indexCount = mesh.indices.count
            let indexBuffer = device.makeBuffer(bytes: mesh.indices, length: indexCount * MemoryLayout<UInt16>.stride, options: [])
            encoder.drawIndexedPrimitives(type: .triangle, indexCount: indexCount, indexType: .uint16, indexBuffer: indexBuffer!, indexBufferOffset: 0)
        } else {
            encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: mesh.vertices.count)
        }
    }
    
    private func resizeDepthTexture(to size: CGSize) {
        guard let view, size.width > 0, size.height > 0 else { return }
        
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: view.depthStencilPixelFormat,
            width: Int(size.width), height: Int(size.height), mipmapped: false
        )
        
        desc.storageMode = .private
        desc.usage = .renderTarget
        
        depthTexture = device.makeTexture(descriptor: desc)
    }
}

extension MetalRenderer {
    func toSIMD(_ m: Matrix4x4) -> simd_float4x4 {
        let rows = simd_float4x4(rows: [
            SIMD4(m.m[0],  m.m[1],  m.m[2],  m.m[3]),
            SIMD4(m.m[4],  m.m[5],  m.m[6],  m.m[7]),
            SIMD4(m.m[8],  m.m[9],  m.m[10], m.m[11]),
            SIMD4(m.m[12], m.m[13], m.m[14], m.m[15]),
        ])
        return rows
    }
}
