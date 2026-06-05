//
//  RayTracingRenderer.swift
//  Hardcore.Engine
//
//  Created by Artem Shuba on 27/11/2025.
//

import Foundation
import MetalKit
import MetalPerformanceShaders

@MainActor
@available(macOS 13.0, *)
public final class RayTracingRenderer: @MainActor Renderer {
    public var isWireframeModeEnabled: Bool = false
    
    public let device: MTLDevice
    private let queue: MTLCommandQueue
    
    private var pipeline: MTLComputePipelineState?
    private var accelerationStructure: MTLAccelerationStructure?
    private var instanceBuffer: MTLBuffer?
    
    private weak var view: MTKView?
    private var outputTexture: MTLTexture?
    
    // Cache for BLAS and Buffers
    private var blasMap: [UUID: MTLAccelerationStructure] = [:]
    private var resourceCache: [UUID: (vertex: MTLBuffer, index: MTLBuffer?)] = [:]
    private var textureCache: [MTLTexture] = [] // Keep textures alive
    
    private var instanceDataBuffer: MTLBuffer?
    
    public init() throws {
        guard let device = MTLCreateSystemDefaultDevice(),
              let commandQueue = device.makeCommandQueue() else { throw MetalRendererError.deviceInitFailed }
        
        self.device = device
        self.queue = commandQueue
        
        // Check for Ray Tracing support
        if !device.supportsFamily(.metal3) {
            print("Warning: Ray Tracing might not be fully supported on this device.")
        }
    }
    
    public func attachTo(view: MTKView) throws {
        self.view = view
        view.device = device
        view.colorPixelFormat = .bgra8Unorm
        view.depthStencilPixelFormat = .depth32Float
        view.clearColor = MTLClearColor(red: 0.0, green: 0.0, blue: 0.0, alpha: 1)
        view.framebufferOnly = false // Required for blit to drawable
        
        // Load Compute Pipeline
        let lib = try device.makeDefaultLibrary(bundle: .module)
        guard let kernel = lib.makeFunction(name: "rt_kernel") else {
            print("Error: Could not find rt_kernel function")
            return
        }
        self.pipeline = try device.makeComputePipelineState(function: kernel)
        // Initial resize
        updateDrawableSize(to: view.drawableSize)
    }
    
    public func updateDrawableSize(to size: CGSize) {
        guard size.width > 0, size.height > 0 else { return }
        
        // Resize output texture if needed
        if outputTexture?.width != Int(size.width) || outputTexture?.height != Int(size.height) {
            let desc = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: view?.colorPixelFormat ?? .bgra8Unorm, // Match drawable format
                width: Int(size.width),
                height: Int(size.height),
                mipmapped: false
            )
            desc.usage = [.shaderWrite, .shaderRead]
            outputTexture = device.makeTexture(descriptor: desc)
        }
    }
    
    public func render(scene: Scene) {
        // Lazy init
        if outputTexture == nil, let size = view?.drawableSize {
            updateDrawableSize(to: size)
        }
        
        guard let drawable = view?.currentDrawable,
              let cmd = queue.makeCommandBuffer(),
              let pipeline = pipeline,
              let outputTexture = outputTexture
        else { return }
        
        // 1. Build Acceleration Structures and Instance Data
        buildAccelerationStructures(scene: scene, commandBuffer: cmd)
        
        // 2. Dispatch Ray Tracing Kernel
        guard let accStruct = accelerationStructure,
              let instanceDataBuffer = instanceDataBuffer else {
            cmd.commit()
            return
        }
        
        let enc = cmd.makeComputeCommandEncoder()!
        enc.setComputePipelineState(pipeline)
        
        enc.setTexture(outputTexture, index: 0)
        enc.setAccelerationStructure(accStruct, bufferIndex: 1)
        enc.setBuffer(instanceDataBuffer, offset: 0, index: 2)
        
        // Bind Textures (Bindless array)
        if !textureCache.isEmpty {
            let count = min(textureCache.count, 32)
            let texturesToBind = Array(textureCache.prefix(count))
            enc.setTextures(texturesToBind, range: 1..<(1 + count))
        }
        
        // Mark resources as used
        for (_, (v, i)) in resourceCache {
            enc.useResource(v, usage: .read)
            if let i = i { enc.useResource(i, usage: .read) }
        }
        
        // Camera Uniforms
        var lightCount: UInt32 = 0
        if let cameraNode = scene.activeCamera,
           let camera = cameraNode.getComponent(CameraComponent.self) {
            
            // Collect Lights
            var lights: [LightData] = []
            var stack: [Node] = [scene.root]
            while !stack.isEmpty {
                let node = stack.removeLast()
                if let lightComp = node.getComponent(LightComponent.self) {
                    let pos = node.worldPosition
                    let col = lightComp.color
                    let light = LightData(
                        position: SIMD4<Float>(pos.x, pos.y, pos.z, 1.0),
                        color: SIMD4<Float>(col.x, col.y, col.z, 1.0),
                        intensity: lightComp.intensity,
                        range: lightComp.range
                    )
                    lights.append(light)
                }
                stack.append(contentsOf: node.children)
            }
            
            // Add Test Light above Camera
            let camPos = cameraNode.worldPosition + Vector3(0, 20, 0)
            let testLight = LightData(
                position: SIMD4<Float>(camPos.x, camPos.y, camPos.z, 1.0),
                color: SIMD4<Float>(1, 1, 1, 1),
                intensity: 1000.0,
                range: 500.0
            )
            lights.append(testLight)
            
            // Sort by distance to camera and limit
            let cameraPosSIMD = toSIMD(cameraNode.worldPosition)
            lights.sort { a, b in
                let distA = simd_distance(a.position.xyz, cameraPosSIMD)
                let distB = simd_distance(b.position.xyz, cameraPosSIMD)
                return distA < distB
            }
            
            let maxLights = 32
            if lights.count > maxLights {
                lights = Array(lights.prefix(maxLights))
            }
            
            lightCount = UInt32(lights.count)
            
            // Bind Light Buffer
            if !lights.isEmpty {
                let bufferSize = lights.count * MemoryLayout<LightData>.stride
                if let buffer = device.makeBuffer(bytes: lights, length: bufferSize, options: .storageModeShared) {
                    enc.setBuffer(buffer, offset: 0, index: 3)
                }
            }
            
            var uniforms = RayTracingUniforms(
                viewInverse: toSIMD(cameraNode.worldMatrix), // Camera to World
                projectionInverse: toSIMD(camera.projectionMatrix.inverse),
                resolution: SIMD2<UInt32>(UInt32(outputTexture.width), UInt32(outputTexture.height)),
                lightCount: lightCount,
                debugMode: 0 // 0: Lit, 1: Normals, 2: Heatmap, 3: Shadow
            )
            
            // Print light count for debugging FPS
            if lightCount > 100 {
                print("Warning: High light count: \(lightCount)")
            }
            enc.setBytes(&uniforms, length: MemoryLayout<RayTracingUniforms>.stride, index: 0)
        }
        
        let w = pipeline.threadExecutionWidth
        let h = pipeline.maxTotalThreadsPerThreadgroup / w
        let threadsPerThreadgroup = MTLSize(width: w, height: h, depth: 1)
        let threadsPerGrid = MTLSize(width: outputTexture.width, height: outputTexture.height, depth: 1)
        
        enc.dispatchThreads(threadsPerGrid, threadsPerThreadgroup: threadsPerThreadgroup)
        enc.endEncoding()
        
        // 3. Blit to Drawable
        let blit = cmd.makeBlitCommandEncoder()!
        blit.copy(from: outputTexture, to: drawable.texture)
        blit.endEncoding()
        
        cmd.present(drawable)
        cmd.commit()
    }
    
    private var blasCache: [MTLAccelerationStructure] = []
    
    private func buildAccelerationStructures(scene: Scene, commandBuffer: MTLCommandBuffer) {
        // Collect all meshes and instances
        var instances: [MTLAccelerationStructureInstanceDescriptor] = []
        var blasList: [MTLAccelerationStructure] = []
        var instanceDataList: [InstanceData] = []
        
        textureCache.removeAll() // Clear texture cache for this frame
        
        // Simple traversal
        var stack: [Node] = [scene.root]
        while !stack.isEmpty {
            let node = stack.removeLast()
            
            if let meshComp = node.getComponent(MeshComponent.self) {
                let mesh = meshComp.mesh
                let meshID = mesh.id
                
                // Build or Retrieve BLAS and Buffers
                if let (blas, buffers) = getOrCreateBLAS(mesh: mesh, commandBuffer: commandBuffer) {
                    blasList.append(blas)
                    
                    // Texture Handling
                    var textureIndex: Int32 = -1
                    if let mat = meshComp.material as? TextureMaterial, let tex = mat.diffuseTexture {
                        // Check if texture already in cache
                        if let existingIndex = textureCache.firstIndex(where: { $0 === tex }) {
                            textureIndex = Int32(existingIndex)
                        } else if textureCache.count < 32 {
                            textureIndex = Int32(textureCache.count)
                            textureCache.append(tex)
                        } else {
                            print("Warning: Texture cache full (32 textures). Texture ignored for mesh \(meshID).")
                        }
                    }
                    
                    // Instance Data
                    let data = InstanceData(
                        transformationMatrix: toSIMD(node.worldMatrix),
                        vertexBuffer: buffers.vertex.gpuAddress,
                        indexBuffer: buffers.index?.gpuAddress ?? 0,
                        textureIndex: textureIndex
                    )
                    instanceDataList.append(data)
                    
                    // Create Instance Descriptor
                    var instance = MTLAccelerationStructureInstanceDescriptor()
                    instance.accelerationStructureIndex = UInt32(blasList.count - 1)
                    instance.options = .opaque
                    instance.mask = 0xFF
                    instance.intersectionFunctionTableOffset = 0
                    
                    // Transform
                    let transform = node.worldMatrix
                    // Matrix4x4 is Row-Major. We need to extract columns for Metal.
                    instance.transformationMatrix = MTLPackedFloat4x3(
                        columns: (
                            packed(SIMD3<Float>(transform.m[0], transform.m[4], transform.m[8])),
                            packed(SIMD3<Float>(transform.m[1], transform.m[5], transform.m[9])),
                            packed(SIMD3<Float>(transform.m[2], transform.m[6], transform.m[10])),
                            packed(SIMD3<Float>(transform.m[3], transform.m[7], transform.m[11]))
                        )
                    )
                    
                    instances.append(instance)
                }
            }
            
            stack.append(contentsOf: node.children)
        }
        
        self.blasCache = blasList // Keep alive
        
        // Build TLAS
        buildTLAS(instances: instances, blasList: blasList, commandBuffer: commandBuffer)
        
        // Upload Instance Data
        if !instanceDataList.isEmpty {
            let bufferSize = instanceDataList.count * MemoryLayout<InstanceData>.stride
            if instanceDataBuffer == nil || instanceDataBuffer!.length < bufferSize {
                instanceDataBuffer = device.makeBuffer(length: bufferSize, options: .storageModeShared)
            }
            instanceDataBuffer?.contents().copyMemory(from: instanceDataList, byteCount: bufferSize)
        }
    }
    
    private func getOrCreateBLAS(mesh: Mesh, commandBuffer: MTLCommandBuffer) -> (MTLAccelerationStructure, (vertex: MTLBuffer, index: MTLBuffer?))? {
        let id = mesh.id
        
        // Check cache
        if let blas = blasMap[id], let buffers = resourceCache[id] {
            return (blas, buffers)
        }
        
        // Build new
        guard !mesh.vertices.isEmpty else { return nil }
        
        let geometryDesc = MTLAccelerationStructureTriangleGeometryDescriptor()
        
        // Vertex Buffer
        guard let vertexBuffer = device.makeBuffer(bytes: mesh.vertices, length: mesh.vertices.count * MemoryLayout<Vertex>.stride, options: .storageModeShared) else { return nil }
        geometryDesc.vertexBuffer = vertexBuffer
        geometryDesc.vertexStride = MemoryLayout<Vertex>.stride
        geometryDesc.vertexFormat = .float3 // Position is first attribute
        
        // Index Buffer
        var indexBuffer: MTLBuffer?
        if !mesh.indices.isEmpty {
            guard let ib = device.makeBuffer(bytes: mesh.indices, length: mesh.indices.count * MemoryLayout<UInt16>.stride, options: .storageModeShared) else { return nil }
            geometryDesc.indexBuffer = ib
            geometryDesc.indexType = .uint16
            geometryDesc.triangleCount = mesh.indices.count / 3
            indexBuffer = ib
        } else {
            geometryDesc.triangleCount = mesh.vertices.count / 3
        }
        
        geometryDesc.opaque = true
        
        let blasDesc = MTLPrimitiveAccelerationStructureDescriptor()
        blasDesc.geometryDescriptors = [geometryDesc]
        
        let sizes = device.accelerationStructureSizes(descriptor: blasDesc)
        guard let scratchBuffer = device.makeBuffer(length: sizes.buildScratchBufferSize, options: .storageModePrivate),
              let asBuffer = device.makeAccelerationStructure(size: sizes.accelerationStructureSize),
              let enc = commandBuffer.makeAccelerationStructureCommandEncoder()
        else { return nil }
        
        enc.build(accelerationStructure: asBuffer, descriptor: blasDesc, scratchBuffer: scratchBuffer, scratchBufferOffset: 0)
        enc.endEncoding()
        
        // Cache
        blasMap[id] = asBuffer
        resourceCache[id] = (vertexBuffer, indexBuffer)
        
        return (asBuffer, (vertexBuffer, indexBuffer))
    }
    
    private func packed(_ v: SIMD3<Float>) -> MTLPackedFloat3 {
        var p = MTLPackedFloat3()
        p.x = v.x
        p.y = v.y
        p.z = v.z
        return p
    }
    
    private func buildTLAS(instances: [MTLAccelerationStructureInstanceDescriptor], blasList: [MTLAccelerationStructure], commandBuffer: MTLCommandBuffer) {
        guard !instances.isEmpty else { return }
        
        let instanceDesc = MTLInstanceAccelerationStructureDescriptor()
        
        // Instance Buffer
        guard let instanceBuffer = device.makeBuffer(bytes: instances, length: instances.count * MemoryLayout<MTLAccelerationStructureInstanceDescriptor>.stride, options: .storageModeShared) else { return }
        self.instanceBuffer = instanceBuffer // Keep alive
        
        instanceDesc.instanceDescriptorBuffer = instanceBuffer
        instanceDesc.instanceCount = instances.count
        instanceDesc.instancedAccelerationStructures = blasList
        
        // Allocate Scratch Buffer
        let sizes = device.accelerationStructureSizes(descriptor: instanceDesc)
        guard let scratchBuffer = device.makeBuffer(length: sizes.buildScratchBufferSize, options: .storageModePrivate) else { return }
        
        // Allocate AS Buffer
        guard let asBuffer = device.makeAccelerationStructure(size: sizes.accelerationStructureSize) else { return }
        self.accelerationStructure = asBuffer
        
        // Build
        guard let enc = commandBuffer.makeAccelerationStructureCommandEncoder() else { return }
        enc.build(accelerationStructure: asBuffer, descriptor: instanceDesc, scratchBuffer: scratchBuffer, scratchBufferOffset: 0)
        enc.endEncoding()
    }
    
    private func toSIMD(_ m: Matrix4x4) -> simd_float4x4 {
        return simd_float4x4(rows: [
            SIMD4(m.m[0],  m.m[1],  m.m[2],  m.m[3]),
            SIMD4(m.m[4],  m.m[5],  m.m[6],  m.m[7]),
            SIMD4(m.m[8],  m.m[9],  m.m[10], m.m[11]),
            SIMD4(m.m[12], m.m[13], m.m[14], m.m[15]),
        ])
    }
    
    private func toSIMD(_ v: Vector3) -> SIMD3<Float> {
        return SIMD3<Float>(v.x, v.y, v.z)
    }
}

struct RayTracingUniforms {
    var viewInverse: simd_float4x4
    var projectionInverse: simd_float4x4
    var resolution: SIMD2<UInt32>
    var lightCount: UInt32
    var debugMode: UInt32
}

struct InstanceData {
    var transformationMatrix: simd_float4x4
    var vertexBuffer: UInt64
    var indexBuffer: UInt64
    var textureIndex: Int32
    var padding: Int32 = 0
}

struct LightData {
    var position: SIMD4<Float>
    var color: SIMD4<Float>
    var intensity: Float
    var range: Float
    var padding: SIMD2<Float> = SIMD2(0, 0)
}

extension SIMD4 where Scalar == Float {
    var xyz: SIMD3<Float> {
        return SIMD3<Float>(x, y, z)
    }
}
