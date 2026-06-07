//
//  MetalRenderer.swift
//  Hardcore.Engine
//
//  Created by Artem Shuba on 31/08/2025.
//

import Foundation
import MetalKit
import QuartzCore

public enum MetalRendererError: Error {
    case deviceInitFailed
}

@MainActor
public final class MetalRenderer: @MainActor Renderer {
    public var isWireframeModeEnabled = false
    public private(set) var stats = RendererStats()
    private static let maxLights = 8
    
    private struct GPUVertex {
        var position: SIMD3<Float>
        var color:    SIMD3<Float>
        var normal:   SIMD3<Float>
        var uv:       SIMD2<Float>
    }
    
    private struct GPUFrameUniforms {
        var viewProj: simd_float4x4
        var cameraPositionAndTime: SIMD4<Float>
        var ambientColorAndLightCount: SIMD4<Float>
    }
    
    private struct GPUDrawUniforms  {
        var model:   simd_float4x4
        var normalMatrix: simd_float3x3
    }

    private struct GPULight {
        var positionAndType: SIMD4<Float>
        var directionAndRange: SIMD4<Float>
        var colorAndIntensity: SIMD4<Float>

        static let empty = GPULight(
            positionAndType: SIMD4<Float>(0, 0, 0, 0),
            directionAndRange: SIMD4<Float>(0, -1, 0, 1),
            colorAndIntensity: SIMD4<Float>(0, 0, 0, 0)
        )
    }

    private struct GPUMeshBuffers {
        var vertexBuffer: MTLBuffer
        var indexBuffer: MTLBuffer?
        var vertexCount: Int
        var indexCount: Int
        var memoryByteCount: Int
    }

    private struct CPUFrameTimeAggregate {
        var average: Double
        var minimum: Double
        var maximum: Double
    }

    public let device: MTLDevice
    private let queue:  MTLCommandQueue
    private let configuration: RenderConfiguration
    
    private var pipeline: MTLRenderPipelineState?
    private var depthState: MTLDepthStencilState?
    private var depthTexture: MTLTexture?
    private var defaultSamplerState: MTLSamplerState?
    
    private weak var view: MTKView?
    private var time: Float = 0.0
    private var meshBufferCache: [UUID: GPUMeshBuffers] = [:]
    private var meshBufferCacheIndex = MeshBufferCacheIndex()
    private var textureResourceCache: [TextureReference: MTLTexture] = [:]
    private var failedTextureReferences: Set<TextureReference> = []
    private var previousFrameStartTime: CFTimeInterval?
    private var cpuFrameTimeSamples: [(timestamp: CFTimeInterval, duration: Double)] = []
    private let cpuFrameTimeSampleWindowSeconds: CFTimeInterval = 1.0
    
    public init(configuration: RenderConfiguration = RenderConfiguration()) throws {
        guard let device = MTLCreateSystemDefaultDevice(),
              let commandQueue = device.makeCommandQueue() else { throw MetalRendererError.deviceInitFailed }
        
        self.device = device
        self.queue = commandQueue
        self.configuration = configuration
    }

    public func attachTo(view: MTKView) throws {
        self.view = view

        configure(view: view)
        let lib = try device.makeDefaultLibrary(bundle: .module)
        pipeline = try makePipelineState(library: lib, view: view)
        depthState = makeDepthState()
        defaultSamplerState = makeDefaultSamplerState()
        resizeDepthTexture(to: view.drawableSize)
    }

    private func configure(view: MTKView) {
        view.device = device
        view.colorPixelFormat = .bgra8Unorm
        view.depthStencilPixelFormat = .depth32Float
        view.clearColor = configuration.clearColor
    }

    private func makePipelineState(library: MTLLibrary, view: MTKView) throws -> MTLRenderPipelineState {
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
        desc.vertexFunction   = library.makeFunction(name: "v_main")
        desc.fragmentFunction = library.makeFunction(name: "f_main")
        desc.colorAttachments[0].pixelFormat = view.colorPixelFormat
        desc.depthAttachmentPixelFormat      = view.depthStencilPixelFormat
        return try device.makeRenderPipelineState(descriptor: desc)
    }

    private func makeDepthState() -> MTLDepthStencilState? {
        let depthDesc = MTLDepthStencilDescriptor()
        depthDesc.depthCompareFunction = .less
        depthDesc.isDepthWriteEnabled  = true
        return device.makeDepthStencilState(descriptor: depthDesc)
    }

    private func makeDefaultSamplerState() -> MTLSamplerState? {
        let samplerDesc = MTLSamplerDescriptor()
        samplerDesc.minFilter = .linear
        samplerDesc.magFilter = .linear
        samplerDesc.mipFilter = .linear
        samplerDesc.sAddressMode = .repeat
        samplerDesc.tAddressMode = .repeat
        return device.makeSamplerState(descriptor: samplerDesc)
    }

    public func updateDrawableSize(to size: CGSize) {
        resizeDepthTexture(to: size)
    }

    public func clearResourceCache() {
        meshBufferCache.removeAll()
        meshBufferCacheIndex.removeAll()
        textureResourceCache.removeAll()
        failedTextureReferences.removeAll()
        stats.meshBufferCacheCount = 0
        stats.meshBufferMemoryByteCount = 0
        stats.textureResourceCacheCount = 0
        stats.textureResourceMemoryByteCount = 0
    }

    public func render(scene: Scene) {
        let frameStart = CACurrentMediaTime()
        let framesPerSecond = measuredFramesPerSecond(at: frameStart)
        var frameStats = RendererStats(frameIndex: stats.frameIndex + 1, framesPerSecond: framesPerSecond)
        defer {
            let frameEnd = CACurrentMediaTime()
            frameStats.cpuFrameTimeSeconds = frameEnd - frameStart
            updateCPUFrameTimeAggregate(for: &frameStats, at: frameEnd)
            frameStats.meshBufferCacheCount = meshBufferCacheIndex.count
            frameStats.meshBufferMemoryByteCount = meshBufferCacheIndex.memoryByteCount
            frameStats.textureResourceCacheCount = textureResourceCache.count
            frameStats.textureResourceMemoryByteCount = textureResourceMemoryByteCount()
            stats = frameStats
        }

        guard let cameraNode = scene.activeCamera,
              let camera = cameraNode.getComponent(CameraComponent.self) else {
            frameStats.frameStatus = .skippedNoActiveCamera
            return
        }

        guard let pipeline else {
            frameStats.frameStatus = .skippedRendererNotReady
            return
        }

        guard let drawable = view?.currentDrawable,
              let rpd = view?.currentRenderPassDescriptor,
              let cmd = queue.makeCommandBuffer(),
              let enc = cmd.makeRenderCommandEncoder(descriptor: rpd)
        else {
            frameStats.frameStatus = .skippedDrawableUnavailable
            return
        }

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

        // Update time
        time += 0.01 // Simple increment per frame
        
        let p = toSIMD(camera.projectionMatrix)
        let v = toSIMD(camera.viewMatrix)
        let vp = p * v
        let cullingFrustum = Frustum(viewProjectionMatrix: camera.projectionMatrix * camera.viewMatrix)
        let cameraPosition = cameraNode.worldPosition
        let lighting = collectLights(in: scene)
        frameStats.lightCount = lighting.lights.count
        var frameU = GPUFrameUniforms(
            viewProj: vp,
            cameraPositionAndTime: SIMD4<Float>(cameraPosition.x, cameraPosition.y, cameraPosition.z, time),
            ambientColorAndLightCount: SIMD4<Float>(
                lighting.ambient.x,
                lighting.ambient.y,
                lighting.ambient.z,
                Float(lighting.lights.count)
            )
        )
        enc.setVertexBytes(&frameU, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)
        enc.setFragmentBytes(&frameU, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)

        let gpuLights = lighting.lights.isEmpty ? [GPULight.empty] : lighting.lights
        gpuLights.withUnsafeBytes { bytes in
            if let baseAddress = bytes.baseAddress {
                enc.setFragmentBytes(baseAddress, length: bytes.count, index: 2)
            }
        }
        
        var activeMeshIDs = Set<UUID>()

        // Traverse scene graph
        var stack: [Node] = [scene.root]
        while !stack.isEmpty {
            let node = stack.removeLast()
            frameStats.visitedNodeCount += 1
            
            if let meshComponent = node.getComponent(MeshComponent.self) {
                activeMeshIDs.insert(meshComponent.mesh.id)
                recordSceneGeometry(for: meshComponent.mesh, stats: &frameStats)
                if isCulled(meshComponent, by: cullingFrustum) {
                    frameStats.culledMeshCount += 1
                } else {
                    drawMesh(component: meshComponent, encoder: enc, stats: &frameStats)
                }
            }
            
            stack.append(contentsOf: node.children)
        }

        pruneMeshBufferCache(retaining: activeMeshIDs)

        frameStats.didRenderFrame = true
        frameStats.frameStatus = .rendered
        enc.endEncoding()
        cmd.present(drawable)
        cmd.commit()
    }

    private func updateCPUFrameTimeAggregate(for stats: inout RendererStats, at timestamp: CFTimeInterval) {
        guard stats.didRenderFrame else {
            stats.cpuAverageFrameTimeSeconds = self.stats.cpuAverageFrameTimeSeconds
            stats.cpuMinimumFrameTimeSeconds = self.stats.cpuMinimumFrameTimeSeconds
            stats.cpuMaximumFrameTimeSeconds = self.stats.cpuMaximumFrameTimeSeconds
            return
        }

        let cutoff = timestamp - cpuFrameTimeSampleWindowSeconds
        cpuFrameTimeSamples.append((timestamp, stats.cpuFrameTimeSeconds))
        cpuFrameTimeSamples.removeAll { $0.timestamp < cutoff }

        let aggregate = cpuFrameTimeAggregate()
        stats.cpuAverageFrameTimeSeconds = aggregate.average
        stats.cpuMinimumFrameTimeSeconds = aggregate.minimum
        stats.cpuMaximumFrameTimeSeconds = aggregate.maximum
    }

    private func cpuFrameTimeAggregate() -> CPUFrameTimeAggregate {
        guard let first = cpuFrameTimeSamples.first else {
            return CPUFrameTimeAggregate(average: 0, minimum: 0, maximum: 0)
        }

        var total = 0.0
        var minimum = first.duration
        var maximum = first.duration

        for sample in cpuFrameTimeSamples {
            total += sample.duration
            minimum = min(minimum, sample.duration)
            maximum = max(maximum, sample.duration)
        }

        return CPUFrameTimeAggregate(
            average: total / Double(cpuFrameTimeSamples.count),
            minimum: minimum,
            maximum: maximum
        )
    }

    private func measuredFramesPerSecond(at frameStart: CFTimeInterval) -> Double {
        defer {
            previousFrameStartTime = frameStart
        }

        guard let previousFrameStartTime else {
            return 0
        }

        let frameInterval = frameStart - previousFrameStartTime
        guard frameInterval > 0 else {
            return stats.framesPerSecond
        }

        let instantaneousFramesPerSecond = 1 / frameInterval
        guard stats.framesPerSecond > 0 else {
            return instantaneousFramesPerSecond
        }

        return stats.framesPerSecond * 0.9 + instantaneousFramesPerSecond * 0.1
    }
    
    private func drawMesh(component: MeshComponent, encoder: MTLRenderCommandEncoder, stats: inout RendererStats) {
        guard let node = component.node else { return }
        let mesh = component.mesh
        guard !mesh.vertices.isEmpty else { return }
        
        encoder.setCullMode(metalCullMode(for: component.material?.cullMode ?? .back))
        bindMaterial(component.material, encoder: encoder, stats: &stats)
        
        let worldMatrix = node.worldMatrix
        var drawU = GPUDrawUniforms(
            model: toSIMD(worldMatrix),
            normalMatrix: worldMatrix.normalMatrix
        )
        encoder.setVertexBytes(&drawU, length: MemoryLayout<GPUDrawUniforms>.stride, index: 2)
        
        guard let buffers = buffers(for: mesh, stats: &stats) else { return }
        encoder.setVertexBuffer(buffers.vertexBuffer, offset: 0, index: 0)
        
        if let indexBuffer = buffers.indexBuffer {
            encoder.drawIndexedPrimitives(type: .triangle, indexCount: buffers.indexCount, indexType: .uint16, indexBuffer: indexBuffer, indexBufferOffset: 0)
        } else {
            encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: buffers.vertexCount)
        }
        stats.drawCallCount += 1
        stats.drawnVertexCount += mesh.vertices.count
        stats.drawnTriangleCount += triangleCount(for: mesh)
    }

    private func isCulled(_ component: MeshComponent, by frustum: Frustum) -> Bool {
        guard let node = component.node,
              let localBounds = component.mesh.bounds else {
            return false
        }

        let worldBounds = localBounds.transformed(by: node.worldMatrix)
        return !frustum.intersects(worldBounds)
    }

    private func recordSceneGeometry(for mesh: Mesh, stats: inout RendererStats) {
        stats.sceneVertexCount += mesh.vertices.count
        stats.sceneTriangleCount += triangleCount(for: mesh)
    }

    private func triangleCount(for mesh: Mesh) -> Int {
        if mesh.indices.isEmpty {
            return mesh.vertices.count / 3
        }
        return mesh.indices.count / 3
    }

    private func bindMaterial(_ material: (any Material)?, encoder: MTLRenderCommandEncoder, stats: inout RendererStats) {
        guard let material else {
            bindDefaultMaterial(encoder: encoder)
            return
        }

        switch material {
        case let material as BasicMaterial:
            bindBasicMaterial(material, encoder: encoder)
        case let material as TextureMaterial:
            bindTextureMaterial(material, encoder: encoder, stats: &stats)
        default:
            bindDefaultMaterial(encoder: encoder)
        }
    }

    private func bindBasicMaterial(_ material: BasicMaterial, encoder: MTLRenderCommandEncoder) {
        var uniforms = MaterialUniforms.surface(
            color: material.color,
            lightingEnabled: material.lightingEnabled,
            isEmissive: material.isEmissive,
            usesVertexColor: material.usesVertexColor,
            specularStrength: material.specularStrength,
            shininess: material.shininess
        )
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<MaterialUniforms>.stride, index: 0)
    }

    private func bindTextureMaterial(_ material: TextureMaterial, encoder: MTLRenderCommandEncoder, stats: inout RendererStats) {
        let diffuseTexture = resolveTexture(material.diffuseTexture, stats: &stats)
        let specularTexture = resolveTexture(material.specularTexture, stats: &stats)
        let normalTexture = resolveTexture(material.normalTexture, stats: &stats)

        if let diffuseTexture {
            encoder.setFragmentTexture(diffuseTexture, index: 0)
        }
        if let specularTexture {
            encoder.setFragmentTexture(specularTexture, index: 1)
        }
        if let normalTexture {
            encoder.setFragmentTexture(normalTexture, index: 2)
        }

        var uniforms = MaterialUniforms.surface(
            color: material.color,
            hasDiffuseTexture: diffuseTexture != nil,
            hasSpecularTexture: specularTexture != nil,
            hasNormalTexture: normalTexture != nil,
            lightingEnabled: material.lightingEnabled,
            specularStrength: material.specularStrength,
            shininess: material.shininess
        )
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<MaterialUniforms>.stride, index: 0)
    }

    private func bindDefaultMaterial(encoder: MTLRenderCommandEncoder) {
        var uniforms = MaterialUniforms.surface()
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<MaterialUniforms>.stride, index: 0)
    }

    private func metalCullMode(for mode: MaterialCullMode) -> MTLCullMode {
        switch mode {
        case .none:
            return .none
        case .front:
            return .front
        case .back:
            return .back
        }
    }

    private func resolveTexture(_ reference: TextureReference?, stats: inout RendererStats) -> MTLTexture? {
        guard let reference else { return nil }
        guard !failedTextureReferences.contains(reference) else { return nil }

        if let cached = textureResourceCache[reference] {
            stats.textureCacheHitCount += 1
            return cached
        }

        stats.textureCacheMissCount += 1
        let loader = TextureLoader(device: device)
        guard let texture = try? loader.loadTexture(from: reference.url) else {
            failedTextureReferences.insert(reference)
            return nil
        }

        textureResourceCache[reference] = texture
        stats.textureUploadCount += 1
        return texture
    }

    private func buffers(for mesh: Mesh, stats: inout RendererStats) -> GPUMeshBuffers? {
        if let cached = meshBufferCache[mesh.id] {
            stats.meshCacheHitCount += 1
            return cached
        }
        stats.meshCacheMissCount += 1

        guard let vertexBuffer = device.makeBuffer(
            bytes: mesh.vertices,
            length: mesh.vertices.count * MemoryLayout<Vertex>.stride,
            options: .storageModeShared
        ) else {
            return nil
        }

        let indexBuffer: MTLBuffer?
        if mesh.indices.isEmpty {
            indexBuffer = nil
        } else {
            indexBuffer = device.makeBuffer(
                bytes: mesh.indices,
                length: mesh.indices.count * MemoryLayout<UInt16>.stride,
                options: .storageModeShared
            )
        }

        let buffers = GPUMeshBuffers(
            vertexBuffer: vertexBuffer,
            indexBuffer: indexBuffer,
            vertexCount: mesh.vertices.count,
            indexCount: mesh.indices.count,
            memoryByteCount: vertexBuffer.length + (indexBuffer?.length ?? 0)
        )
        meshBufferCache[mesh.id] = buffers
        meshBufferCacheIndex.insert(mesh.id, memoryByteCount: buffers.memoryByteCount)
        stats.meshUploadCount += 1
        return buffers
    }

    private func textureResourceMemoryByteCount() -> Int {
        textureResourceCache.values.reduce(0) { $0 + $1.allocatedSize }
    }

    private func pruneMeshBufferCache(retaining activeMeshIDs: Set<UUID>) {
        let staleIDs = meshBufferCacheIndex.prune(retaining: activeMeshIDs)
        for id in staleIDs {
            meshBufferCache.removeValue(forKey: id)
        }
    }

    private func collectLights(in scene: Scene) -> (lights: [GPULight], ambient: SIMD3<Float>) {
        var lights: [GPULight] = []
        var ambient = SIMD3<Float>(repeating: 0.08)
        var stack: [Node] = [scene.root]

        while let node = stack.popLast() {
            if let light = node.getComponent(LightComponent.self) {
                switch light.type {
                case .ambient:
                    ambient += SIMD3<Float>(
                        light.color.x * light.intensity,
                        light.color.y * light.intensity,
                        light.color.z * light.intensity
                    )
                case .point, .directional:
                    if lights.count < Self.maxLights {
                        lights.append(gpuLight(from: light, node: node))
                    }
                }
            }

            stack.append(contentsOf: node.children)
        }

        return (
            lights,
            SIMD3<Float>(
                min(ambient.x, 1.0),
                min(ambient.y, 1.0),
                min(ambient.z, 1.0)
            )
        )
    }

    private func gpuLight(from light: LightComponent, node: Node) -> GPULight {
        let position = node.worldPosition
        let direction = node.forward
        let type: Float = light.type == .directional ? 1.0 : 0.0

        return GPULight(
            positionAndType: SIMD4<Float>(position.x, position.y, position.z, type),
            directionAndRange: SIMD4<Float>(direction.x, direction.y, direction.z, max(light.range, 0.001)),
            colorAndIntensity: SIMD4<Float>(light.color.x, light.color.y, light.color.z, light.intensity)
        )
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
