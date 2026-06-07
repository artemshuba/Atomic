//
//  MetalRenderer.swift
//  AtomicFoundation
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
    public var debugViewMode: RendererDebugViewMode
    public var qualityPreset: RendererQualityPreset?
    public var exposure: Float
    public var toneMappingMode: RendererToneMappingMode
    public var shadowSettings: RendererShadowSettings {
        didSet {
            let previousMapSize = oldValue.mapSize
            shadowSettings = shadowSettings.sanitized()
            if shadowSettings.mapSize != previousMapSize {
                resizeShadowDepthTexture()
            }
        }
    }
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
        var rendererOptions: SIMD4<Float>
        var environmentLighting: SIMD4<Float>
        var environmentSpecularLighting: SIMD4<Float>
        var shadowViewProj: simd_float4x4
        var shadowOptions: SIMD4<Float>
        var shadowParameters: SIMD4<Float>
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

    private struct ShadowFrame {
        var lightViewProjection: Matrix4x4
        var isEnabled: Bool
        var lightIndex: Int
    }

    public let device: MTLDevice
    private let queue:  MTLCommandQueue
    private let configuration: RenderConfiguration
    
    private var pipeline: MTLRenderPipelineState?
    private var shadowPipeline: MTLRenderPipelineState?
    private var depthState: MTLDepthStencilState?
    private var shadowDepthState: MTLDepthStencilState?
    private var depthTexture: MTLTexture?
    private var defaultSamplerState: MTLSamplerState?
    private var shadowSamplerState: MTLSamplerState?
    private var shadowDepthTexture: MTLTexture?
    
    private weak var view: MTKView?
    private var time: Float = 0.0
    private var meshBufferCache: [UUID: GPUMeshBuffers] = [:]
    private var meshBufferCacheIndex = MeshBufferCacheIndex()
    private var textureResourceCache: [TextureReference: MTLTexture] = [:]
    private var failedTextureReferences: Set<TextureReference> = []
    private var previousFrameStartTime: CFTimeInterval?
    private var cpuFrameTimeSamples: [(timestamp: CFTimeInterval, duration: Double)] = []
    private let cpuFrameTimeSampleWindowSeconds: CFTimeInterval = 1.0
    private let sceneRenderCollector: SceneRenderCollector
    
    public init(configuration: RenderConfiguration = RenderConfiguration()) throws {
        guard let device = MTLCreateSystemDefaultDevice(),
              let commandQueue = device.makeCommandQueue() else { throw MetalRendererError.deviceInitFailed }
        
        self.device = device
        self.queue = commandQueue
        self.configuration = configuration
        self.debugViewMode = configuration.debugViewMode
        self.qualityPreset = configuration.qualityPreset
        self.exposure = configuration.exposure
        self.toneMappingMode = configuration.toneMappingMode
        self.shadowSettings = configuration.shadowSettings.sanitized()
        self.sceneRenderCollector = SceneRenderCollector(maxLights: Self.maxLights)
    }

    public func attachTo(view: MTKView) throws {
        self.view = view

        configure(view: view)
        let lib = try device.makeDefaultLibrary(bundle: .module)
        pipeline = try makePipelineState(library: lib, view: view)
        shadowPipeline = try makeShadowPipelineState(library: lib)
        depthState = makeDepthState()
        shadowDepthState = makeShadowDepthState()
        defaultSamplerState = makeDefaultSamplerState()
        shadowSamplerState = makeShadowSamplerState()
        resizeDepthTexture(to: view.drawableSize)
        resizeShadowDepthTexture()
    }

    private func configure(view: MTKView) {
        view.device = device
        view.colorPixelFormat = configuration.colorPixelFormat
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

    private func makeShadowPipelineState(library: MTLLibrary) throws -> MTLRenderPipelineState {
        let vdesc = MTLVertexDescriptor()
        vdesc.attributes[0].format = .float3
        vdesc.attributes[0].offset = 0
        vdesc.attributes[0].bufferIndex = 0

        vdesc.attributes[1].format = .float3
        vdesc.attributes[1].offset = 12
        vdesc.attributes[1].bufferIndex = 0

        vdesc.attributes[2].format = .float3
        vdesc.attributes[2].offset = 24
        vdesc.attributes[2].bufferIndex = 0

        vdesc.attributes[3].format = .float2
        vdesc.attributes[3].offset = 36
        vdesc.attributes[3].bufferIndex = 0

        vdesc.layouts[0].stride = 44
        vdesc.layouts[0].stepRate = 1
        vdesc.layouts[0].stepFunction = .perVertex

        let desc = MTLRenderPipelineDescriptor()
        desc.vertexDescriptor = vdesc
        desc.vertexFunction = library.makeFunction(name: "v_shadow")
        desc.fragmentFunction = nil
        desc.depthAttachmentPixelFormat = .depth32Float
        return try device.makeRenderPipelineState(descriptor: desc)
    }

    private func makeDepthState() -> MTLDepthStencilState? {
        let depthDesc = MTLDepthStencilDescriptor()
        depthDesc.depthCompareFunction = .less
        depthDesc.isDepthWriteEnabled  = true
        return device.makeDepthStencilState(descriptor: depthDesc)
    }

    private func makeShadowDepthState() -> MTLDepthStencilState? {
        let depthDesc = MTLDepthStencilDescriptor()
        depthDesc.depthCompareFunction = .less
        depthDesc.isDepthWriteEnabled = true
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

    private func makeShadowSamplerState() -> MTLSamplerState? {
        let samplerDesc = MTLSamplerDescriptor()
        samplerDesc.minFilter = .linear
        samplerDesc.magFilter = .linear
        samplerDesc.mipFilter = .notMipmapped
        samplerDesc.sAddressMode = .clampToEdge
        samplerDesc.tAddressMode = .clampToEdge
        samplerDesc.compareFunction = .lessEqual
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

        // Update time
        time += 0.01 // Simple increment per frame
        
        let p = toSIMD(camera.projectionMatrix)
        let v = toSIMD(camera.viewMatrix)
        let vp = p * v
        let cameraPosition = cameraNode.worldPosition
        let submission = sceneRenderCollector.collect(scene: scene, camera: camera)
        frameStats.visitedNodeCount = submission.visitedNodeCount
        frameStats.culledMeshCount = submission.culledMeshCount
        frameStats.sceneVertexCount = submission.sceneVertexCount
        frameStats.sceneTriangleCount = submission.sceneTriangleCount
        frameStats.lightCount = submission.lights.count
        let shadowFrame = makeShadowFrame(from: submission)

        guard let drawable = view?.currentDrawable,
              let rpd = view?.currentRenderPassDescriptor,
              let cmd = queue.makeCommandBuffer()
        else {
            frameStats.frameStatus = .skippedDrawableUnavailable
            return
        }

        rpd.colorAttachments[0].clearColor = clearColor(for: submission.environment.background)

        let environmentUniforms = environmentLightingUniforms(from: submission.environment)
        var frameU = GPUFrameUniforms(
            viewProj: vp,
            cameraPositionAndTime: SIMD4<Float>(cameraPosition.x, cameraPosition.y, cameraPosition.z, time),
            ambientColorAndLightCount: SIMD4<Float>(
                submission.ambientLight.x,
                submission.ambientLight.y,
                submission.ambientLight.z,
                Float(submission.lights.count)
            ),
            rendererOptions: SIMD4<Float>(
                Float(debugViewMode.rawValue),
                exposure,
                Float(toneMappingMode.rawValue),
                Float(shadowFrame.lightIndex)
            ),
            environmentLighting: environmentUniforms.diffuse,
            environmentSpecularLighting: environmentUniforms.specular,
            shadowViewProj: toSIMD(shadowFrame.lightViewProjection),
            shadowOptions: SIMD4<Float>(
                shadowFrame.isEnabled && shadowSettings.isEnabled ? 1.0 : 0.0,
                1.0 / Float(shadowSettings.mapSize),
                shadowSettings.bias,
                shadowSettings.slopeBias
            ),
            shadowParameters: SIMD4<Float>(
                shadowSettings.strength,
                0,
                0,
                0
            )
        )

        if shadowFrame.isEnabled && shadowSettings.isEnabled {
            renderShadowMap(
                submission: submission,
                frameUniforms: frameU,
                commandBuffer: cmd,
                stats: &frameStats
            )
        }

        guard let enc = cmd.makeRenderCommandEncoder(descriptor: rpd) else {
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
        if let shadowSamplerState {
            enc.setFragmentSamplerState(shadowSamplerState, index: 1)
        }
        if let shadowDepthTexture {
            enc.setFragmentTexture(shadowDepthTexture, index: 3)
        }
        
        // Set Viewport
        enc.setViewport(MTLViewport(
            originX: 0, originY: 0,
            width: Double(view?.drawableSize.width ?? 0),
            height: Double(view?.drawableSize.height ?? 0),
            znear: 0, zfar: 1
        ))
        enc.setTriangleFillMode(isWireframeModeEnabled ? .lines : .fill)

        enc.setVertexBytes(&frameU, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)
        enc.setFragmentBytes(&frameU, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)

        let gpuLights = submission.lights.isEmpty ? [GPULight.empty] : submission.lights.map(gpuLight(from:))
        gpuLights.withUnsafeBytes { bytes in
            if let baseAddress = bytes.baseAddress {
                enc.setFragmentBytes(baseAddress, length: bytes.count, index: 2)
            }
        }
        
        for item in submission.renderItems {
            drawMesh(item: item, encoder: enc, stats: &frameStats)
        }

        pruneMeshBufferCache(retaining: submission.activeMeshIDs)

        frameStats.didRenderFrame = true
        frameStats.frameStatus = .rendered
        enc.endEncoding()
        cmd.present(drawable)
        cmd.commit()
    }

    private func renderShadowMap(
        submission: SceneRenderSubmission,
        frameUniforms: GPUFrameUniforms,
        commandBuffer: MTLCommandBuffer,
        stats: inout RendererStats
    ) {
        guard let shadowPipeline,
              let shadowDepthState,
              let shadowDepthTexture
        else { return }

        let descriptor = MTLRenderPassDescriptor()
        descriptor.depthAttachment.texture = shadowDepthTexture
        descriptor.depthAttachment.loadAction = .clear
        descriptor.depthAttachment.storeAction = .store
        descriptor.depthAttachment.clearDepth = 1.0

        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: descriptor) else { return }
        encoder.setRenderPipelineState(shadowPipeline)
        encoder.setDepthStencilState(shadowDepthState)
        encoder.setFrontFacing(.counterClockwise)
        encoder.setCullMode(.none)
        encoder.setViewport(MTLViewport(
            originX: 0,
            originY: 0,
            width: Double(shadowSettings.mapSize),
            height: Double(shadowSettings.mapSize),
            znear: 0,
            zfar: 1
        ))

        var shadowFrameUniforms = frameUniforms
        encoder.setVertexBytes(&shadowFrameUniforms, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)

        for item in submission.shadowItems where castsShadow(item) {
            drawShadowMesh(item: item, encoder: encoder, stats: &stats)
        }

        encoder.endEncoding()
    }

    private func drawShadowMesh(item: RenderItem, encoder: MTLRenderCommandEncoder, stats: inout RendererStats) {
        let mesh = item.mesh
        guard !mesh.vertices.isEmpty else { return }

        encoder.setCullMode(.none)
        var drawU = GPUDrawUniforms(
            model: toSIMD(item.worldMatrix),
            normalMatrix: item.normalMatrix
        )
        encoder.setVertexBytes(&drawU, length: MemoryLayout<GPUDrawUniforms>.stride, index: 2)

        guard let buffers = buffers(for: mesh, stats: &stats) else { return }
        encoder.setVertexBuffer(buffers.vertexBuffer, offset: 0, index: 0)

        if let indexBuffer = buffers.indexBuffer {
            encoder.drawIndexedPrimitives(type: .triangle, indexCount: buffers.indexCount, indexType: .uint16, indexBuffer: indexBuffer, indexBufferOffset: 0)
        } else {
            encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: buffers.vertexCount)
        }
    }

    private func castsShadow(_ item: RenderItem) -> Bool {
        switch item.material {
        case let material as BasicMaterial:
            return material.lightingEnabled && !material.isEmissive
        case let material as TextureMaterial:
            return material.lightingEnabled
        case nil:
            return true
        default:
            return true
        }
    }

    private func makeShadowFrame(from submission: SceneRenderSubmission) -> ShadowFrame {
        guard let lightIndex = submission.lights.firstIndex(where: { $0.type == .directional }),
              let sceneBounds = shadowSceneBounds(from: submission.shadowItems)
        else {
            return ShadowFrame(lightViewProjection: .identity(), isEnabled: false, lightIndex: 0)
        }

        let directionalLight = submission.lights[lightIndex]
        let lightDirection = sanitizedLightDirection(directionalLight.direction)
        let sceneCenter = sceneBounds.center
        let sceneSize = sceneBounds.max - sceneBounds.min
        let sceneRadius = max(sceneSize.length() * 0.5, 1.0)
        let eye = sceneCenter - lightDirection * max(sceneRadius * 2.5, 6.0)
        let up = abs(Vector3.dot(lightDirection, Vector3(0, 1, 0))) > 0.92
            ? Vector3(0, 0, 1)
            : Vector3(0, 1, 0)
        let lightView = Matrix4x4.lookAt(eye: eye, target: sceneCenter, up: up)
        let lightSpaceBounds = sceneBounds.transformed(by: lightView)
        let padding = max(sceneRadius * 0.08, 0.25)

        let left = lightSpaceBounds.min.x - padding
        let right = lightSpaceBounds.max.x + padding
        let bottom = lightSpaceBounds.min.y - padding
        let top = lightSpaceBounds.max.y + padding
        let nearDistance = max(0.01, -lightSpaceBounds.max.z - padding)
        let farDistance = max(nearDistance + 1.0, -lightSpaceBounds.min.z + padding)

        let lightProjection = orthographicProjection(
            left: left,
            right: right,
            bottom: bottom,
            top: top,
            near: nearDistance,
            far: farDistance
        )

        return ShadowFrame(lightViewProjection: lightProjection * lightView, isEnabled: true, lightIndex: lightIndex)
    }

    private func shadowSceneBounds(from items: [RenderItem]) -> AxisAlignedBoundingBox? {
        let points = items
            .filter(castsShadow)
            .compactMap(\.worldBounds)
            .flatMap(\.corners)
        return AxisAlignedBoundingBox.enclosing(points: points)
    }

    private func sanitizedLightDirection(_ direction: Vector3) -> Vector3 {
        let normalized = direction.normalized()
        return normalized.length() > 0.0001 ? normalized : Vector3(0, -1, 0)
    }

    private func orthographicProjection(
        left: Float,
        right: Float,
        bottom: Float,
        top: Float,
        near: Float,
        far: Float
    ) -> Matrix4x4 {
        let safeWidth = max(right - left, 0.001)
        let safeHeight = max(top - bottom, 0.001)
        let safeDepth = max(far - near, 0.001)

        return Matrix4x4([
            2 / safeWidth, 0, 0, -(right + left) / safeWidth,
            0, 2 / safeHeight, 0, -(top + bottom) / safeHeight,
            0, 0, -1 / safeDepth, -near / safeDepth,
            0, 0, 0, 1
        ])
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
    
    private func drawMesh(item: RenderItem, encoder: MTLRenderCommandEncoder, stats: inout RendererStats) {
        let mesh = item.mesh
        guard !mesh.vertices.isEmpty else { return }
        
        encoder.setCullMode(metalCullMode(for: item.material?.cullMode ?? .back))
        bindMaterial(item.material, encoder: encoder, stats: &stats)
        
        var drawU = GPUDrawUniforms(
            model: toSIMD(item.worldMatrix),
            normalMatrix: item.normalMatrix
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
            colorEncoding: material.colorEncoding,
            roughness: material.roughness,
            metallic: material.metallic,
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
        let roughnessTexture = resolveTexture(material.roughnessTexture, stats: &stats)
        let metallicTexture = resolveTexture(material.metallicTexture, stats: &stats)

        if let diffuseTexture {
            encoder.setFragmentTexture(diffuseTexture, index: 0)
        }
        if let specularTexture {
            encoder.setFragmentTexture(specularTexture, index: 1)
        }
        if let normalTexture {
            encoder.setFragmentTexture(normalTexture, index: 2)
        }
        if let roughnessTexture {
            encoder.setFragmentTexture(roughnessTexture, index: 4)
        }
        if let metallicTexture {
            encoder.setFragmentTexture(metallicTexture, index: 5)
        }

        var uniforms = MaterialUniforms.surface(
            color: material.color,
            colorEncoding: material.colorEncoding,
            roughness: material.roughness,
            metallic: material.metallic,
            hasDiffuseTexture: diffuseTexture != nil,
            hasSpecularTexture: specularTexture != nil,
            hasNormalTexture: normalTexture != nil,
            hasRoughnessTexture: roughnessTexture != nil,
            hasMetallicTexture: metallicTexture != nil,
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

    private func clearColor(for background: SceneBackground) -> MTLClearColor {
        switch background {
        case .rendererDefault:
            return configuration.clearColor
        case .color(let color, let colorEncoding):
            let linearColor = colorEncoding.decodeToLinear(color)
            return MTLClearColor(
                red: Double(linearColor.x),
                green: Double(linearColor.y),
                blue: Double(linearColor.z),
                alpha: 1
            )
        }
    }

    private func environmentLightingUniforms(from environment: SceneEnvironment) -> (diffuse: SIMD4<Float>, specular: SIMD4<Float>) {
        if let imageBasedLighting = environment.imageBasedLighting {
            let diffuse = imageBasedLighting.colorEncoding.decodeToLinear(imageBasedLighting.diffuseColor)
            let specular = imageBasedLighting.colorEncoding.decodeToLinear(imageBasedLighting.specularColor)
            let diffuseIntensity = max(0, imageBasedLighting.diffuseIntensity)
            let specularIntensity = max(0, imageBasedLighting.specularIntensity)
            return (
                SIMD4<Float>(
                    diffuse.x * diffuseIntensity,
                    diffuse.y * diffuseIntensity,
                    diffuse.z * diffuseIntensity,
                    diffuseIntensity
                ),
                SIMD4<Float>(
                    specular.x * specularIntensity,
                    specular.y * specularIntensity,
                    specular.z * specularIntensity,
                    specularIntensity
                )
            )
        }

        guard let lighting = environment.lighting, lighting.intensity > 0 else {
            return (SIMD4<Float>(0, 0, 0, 0), SIMD4<Float>(0, 0, 0, 0))
        }

        let linearColor = lighting.colorEncoding.decodeToLinear(lighting.color)
        let intensity = max(0, lighting.intensity)
        let radiance = SIMD4<Float>(
            linearColor.x * intensity,
            linearColor.y * intensity,
            linearColor.z * intensity,
            intensity
        )
        return (radiance, radiance)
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
        guard let texture = try? loader.loadTexture(from: reference.url, colorEncoding: reference.colorEncoding) else {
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
        textureResourceCache.values.reduce(shadowDepthTexture?.allocatedSize ?? 0) { $0 + $1.allocatedSize }
    }

    private func pruneMeshBufferCache(retaining activeMeshIDs: Set<UUID>) {
        let staleIDs = meshBufferCacheIndex.prune(retaining: activeMeshIDs)
        for id in staleIDs {
            meshBufferCache.removeValue(forKey: id)
        }
    }

    private func gpuLight(from light: RenderLight) -> GPULight {
        let type: Float = light.type == .directional ? 1.0 : 0.0

        return GPULight(
            positionAndType: SIMD4<Float>(light.position.x, light.position.y, light.position.z, type),
            directionAndRange: SIMD4<Float>(light.direction.x, light.direction.y, light.direction.z, max(light.range, 0.001)),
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

    private func resizeShadowDepthTexture() {
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float,
            width: shadowSettings.mapSize,
            height: shadowSettings.mapSize,
            mipmapped: false
        )
        desc.storageMode = .private
        desc.usage = [.renderTarget, .shaderRead]
        shadowDepthTexture = device.makeTexture(descriptor: desc)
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
