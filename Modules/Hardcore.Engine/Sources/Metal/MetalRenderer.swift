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
    private struct GPUVertex {
        var position: SIMD3<Float>
        var color:    SIMD3<Float>
    }
    
    private struct GPUFrameUniforms {
        var viewProj: simd_float4x4
    }
    
    private struct GPUDrawUniforms  {
        var model:   simd_float4x4
    }

    private let device: MTLDevice
    private let queue:  MTLCommandQueue
    
    private var pipeline: MTLRenderPipelineState?
    private var depthState: MTLDepthStencilState?
    private var depthTexture: MTLTexture?
    
    private weak var view: MTKView?
    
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
        vdesc.attributes[1].offset = MemoryLayout<SIMD3<Float>>.stride // 12
        vdesc.attributes[1].bufferIndex = 0

        vdesc.layouts[0].stride = MemoryLayout<GPUVertex>.stride       // 24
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
        
        // Явно очищаем цвет и depth
         rpd.colorAttachments[0].loadAction = .clear
         rpd.colorAttachments[0].storeAction = .store
         rpd.depthAttachment.texture = depthTexture
         rpd.depthAttachment.loadAction  = .clear
         rpd.depthAttachment.clearDepth  = 1.0
         rpd.depthAttachment.storeAction = .dontCare  // можно .store, но не обязательно

        enc.setRenderPipelineState(pipeline)
        enc.setDepthStencilState(depthState)
        
        enc.setCullMode(.none)

        let p = toSIMD(scene.camera.projection)   // transpose(P_row) → P_col
        let v = toSIMD(scene.camera.view)         // transpose(V_row) → V_col
        let vp = p * v
        var frameU = GPUFrameUniforms(viewProj: p * v)
        enc.setVertexBytes(&frameU, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)

        for item in scene.items {
            let gpuVerts: [GPUVertex] = item.mesh.vertices.map {
                GPUVertex(position: .init($0.position.x, $0.position.y, $0.position.z),
                          color:    .init($0.color.x,    $0.color.y,    $0.color.z))
            }
            let vbuf = device.makeBuffer(bytes: gpuVerts,
                                         length: MemoryLayout<GPUVertex>.stride * gpuVerts.count,
                                         options: .storageModeShared)
            enc.setVertexBuffer(vbuf, offset: 0, index: 0)

            var drawU = GPUDrawUniforms(model: toSIMD(item.transform.localMatrix))
            enc.setVertexBytes(&drawU, length: MemoryLayout<GPUDrawUniforms>.stride, index: 2)

            if item.mesh.indices.isEmpty {
                enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: gpuVerts.count)
            } else {
                let ibuf = device.makeBuffer(bytes: item.mesh.indices,
                                             length: MemoryLayout<UInt16>.stride * item.mesh.indices.count,
                                             options: .storageModeShared)
                enc.drawIndexedPrimitives(type: .triangle,
                                          indexCount: item.mesh.indices.count,
                                          indexType: .uint16,
                                          indexBuffer: ibuf!, indexBufferOffset: 0)
            }
        }

        enc.endEncoding()
        cmd.present(drawable)
        cmd.commit()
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
        return rows.transpose
    }
}
