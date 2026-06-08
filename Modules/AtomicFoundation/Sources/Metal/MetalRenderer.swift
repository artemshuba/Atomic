//
//  MetalRenderer.swift
//  AtomicFoundation
//
//  Created by Artem Shuba on 31/08/2025.
//

import Foundation
import MetalKit
import OSLog
import QuartzCore

public enum MetalRendererError: Error {
    case deviceInitFailed
}

@MainActor
public final class MetalRenderer: @MainActor Renderer {
    private static let logger = Logger(subsystem: "com.ashuba.AtomicFoundation", category: "MetalRenderer")

    public var isWireframeModeEnabled = false
    public var debugViewMode: RendererDebugViewMode
    public var qualityPreset: RendererQualityPreset?
    public var exposure: Float
    public var toneMappingMode: RendererToneMappingMode
    public var viewportGrid: RendererViewportGridSettings?
    public var shadowSettings: RendererShadowSettings {
        didSet {
            let previousMapSize = oldValue.mapSize
            shadowSettings = shadowSettings.sanitized()
            if shadowSettings.mapSize != previousMapSize {
                shadowPass.updateMapSize(shadowSettings.mapSize)
            }
        }
    }
    public private(set) var stats = RendererStats()
    private static let maxLights = 8

    public let device: MTLDevice
    private let queue:  MTLCommandQueue
    private let configuration: RenderConfiguration
    
    private var pipeline: MTLRenderPipelineState?
    private var viewportGridPipeline: MTLRenderPipelineState?
    private var depthState: MTLDepthStencilState?
    private var depthReadOnlyState: MTLDepthStencilState?
    private var depthTexture: MTLTexture?
    private var defaultSamplerState: MTLSamplerState?
    private var shadowSamplerState: MTLSamplerState?
    private var viewportGridVertexBuffer: MTLBuffer?
    private var viewportGridVertexCount = 0
    private var viewportGridBufferSettings: RendererViewportGridSettings?
    
    private weak var view: MTKView?
    private var time: Float = 0.0
    private let sceneRenderCollector: SceneRenderCollector
    private let resourceCache: MetalResourceCache
    private let materialBinder: MetalMaterialBinder
    private let shadowPass: MetalShadowPass
    private var frameTiming = MetalFrameTiming()
    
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
        self.viewportGrid = nil
        self.shadowSettings = configuration.shadowSettings.sanitized()
        self.sceneRenderCollector = SceneRenderCollector(maxLights: Self.maxLights)
        self.resourceCache = MetalResourceCache(device: device)
        self.materialBinder = MetalMaterialBinder(resourceCache: resourceCache)
        self.shadowPass = MetalShadowPass(device: device)
    }

    public func attachTo(view: MTKView) throws {
        self.view = view

        configure(view: view)
        let lib = try device.makeDefaultLibrary(bundle: .module)
        pipeline = try MetalPipelineFactory.makeForwardPipelineState(device: device, library: lib, view: view)
        viewportGridPipeline = try MetalPipelineFactory.makeViewportGridPipelineState(device: device, library: lib, view: view)
        try shadowPass.configure(library: lib)
        depthState = MetalPipelineFactory.makeDepthState(device: device)
        depthReadOnlyState = MetalPipelineFactory.makeDepthReadOnlyState(device: device)
        defaultSamplerState = MetalPipelineFactory.makeDefaultSamplerState(device: device)
        shadowSamplerState = MetalPipelineFactory.makeShadowSamplerState(device: device)
        resizeDepthTexture(to: view.drawableSize)
        shadowPass.updateMapSize(shadowSettings.mapSize)
    }

    private func configure(view: MTKView) {
        view.device = device
        view.colorPixelFormat = configuration.colorPixelFormat
        view.depthStencilPixelFormat = .depth32Float
        view.clearColor = configuration.clearColor
    }

    public func updateDrawableSize(to size: CGSize) {
        resizeDepthTexture(to: size)
    }

    public func clearResourceCache() {
        resourceCache.clear()
        stats.meshBufferCacheCount = 0
        stats.meshBufferMemoryByteCount = 0
        stats.textureResourceCacheCount = 0
        stats.textureResourceMemoryByteCount = 0
    }

    public func render(scene: Scene) {
        render(scene: scene, cameraOverride: nil)
    }

    public func render(scene: Scene, cameraOverride: Node?) {
        let frameStart = CACurrentMediaTime()
        let previousStats = stats
        let framesPerSecond = frameTiming.measuredFramesPerSecond(
            at: frameStart,
            previousFPS: previousStats.framesPerSecond
        )
        var frameStats = RendererStats(frameIndex: stats.frameIndex + 1, framesPerSecond: framesPerSecond)
        defer {
            let frameEnd = CACurrentMediaTime()
            frameStats.cpuFrameTimeSeconds = frameEnd - frameStart
            frameTiming.updateCPUFrameTimeAggregate(for: &frameStats, previousStats: previousStats, at: frameEnd)
            frameStats.meshBufferCacheCount = resourceCache.meshBufferCacheCount
            frameStats.meshBufferMemoryByteCount = resourceCache.meshBufferMemoryByteCount
            frameStats.textureResourceCacheCount = resourceCache.textureResourceCacheCount
            frameStats.textureResourceMemoryByteCount = resourceCache.textureResourceMemoryByteCount(
                additionalByteCount: shadowPass.depthTexture?.allocatedSize ?? 0
            )
            stats = frameStats
        }

        guard let cameraNode = cameraOverride ?? scene.activeCamera,
              let camera = cameraNode.getComponent(CameraComponent.self) else {
            if previousStats.frameIndex.isMultiple(of: 120) {
                Self.logger.warning(
                    "Skipping frame without camera override='\(cameraOverride?.name ?? "nil", privacy: .public)' sceneActiveCamera='\(scene.activeCamera?.name ?? "nil", privacy: .public)'"
                )
            }
            frameStats.frameStatus = .skippedNoActiveCamera
            return
        }

        guard let pipeline else {
            frameStats.frameStatus = .skippedRendererNotReady
            return
        }

        // Update time
        time += 0.01 // Simple increment per frame
        
        let p = camera.projectionMatrix.metalSIMD
        let v = camera.viewMatrix.metalSIMD
        let vp = p * v
        let cameraPosition = cameraNode.worldPosition
        let submission = sceneRenderCollector.collect(scene: scene, camera: camera)
        frameStats.visitedNodeCount = submission.visitedNodeCount
        frameStats.culledMeshCount = submission.culledMeshCount
        frameStats.sceneVertexCount = submission.sceneVertexCount
        frameStats.sceneTriangleCount = submission.sceneTriangleCount
        frameStats.lightCount = submission.lights.count
        let shadowFrame = shadowPass.makeFrame(from: submission)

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
            shadowViewProj: shadowFrame.lightViewProjection.metalSIMD,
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
            shadowPass.render(
                submission: submission,
                frameUniforms: frameU,
                settings: shadowSettings,
                commandBuffer: cmd,
                resourceCache: resourceCache,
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
        if let shadowDepthTexture = shadowPass.depthTexture {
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

        drawViewportGridIfNeeded(frameUniforms: frameU, encoder: enc)

        resourceCache.pruneMeshBufferCache(retaining: submission.activeMeshIDs)

        frameStats.didRenderFrame = true
        frameStats.frameStatus = .rendered
        enc.endEncoding()
        cmd.present(drawable)
        cmd.commit()
    }

    private func drawMesh(item: RenderItem, encoder: MTLRenderCommandEncoder, stats: inout RendererStats) {
        let mesh = item.mesh
        guard !mesh.vertices.isEmpty else { return }
        
        encoder.setCullMode(MetalMaterialBinder.metalCullMode(for: item.material?.cullMode ?? .back))
        materialBinder.bind(item.material, encoder: encoder, stats: &stats)
        
        var drawUniforms = GPUDrawUniforms(
            model: item.worldMatrix.metalSIMD,
            normalMatrix: item.normalMatrix
        )
        encoder.setVertexBytes(&drawUniforms, length: MemoryLayout<GPUDrawUniforms>.stride, index: 2)
        
        guard let buffers = resourceCache.buffers(for: mesh, stats: &stats) else { return }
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

    private func drawViewportGridIfNeeded(
        frameUniforms: GPUFrameUniforms,
        encoder: MTLRenderCommandEncoder
    ) {
        guard let settings = viewportGrid, settings.isEnabled else { return }
        ensureViewportGridVertexBuffer(for: settings)

        guard let viewportGridPipeline,
              let viewportGridVertexBuffer,
              viewportGridVertexCount > 0 else {
            return
        }

        var frameUniforms = frameUniforms
        encoder.setRenderPipelineState(viewportGridPipeline)
        encoder.setDepthStencilState(depthReadOnlyState)
        encoder.setCullMode(.none)
        encoder.setTriangleFillMode(.fill)
        encoder.setVertexBuffer(viewportGridVertexBuffer, offset: 0, index: 0)
        encoder.setVertexBytes(&frameUniforms, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)
        encoder.drawPrimitives(type: .line, vertexStart: 0, vertexCount: viewportGridVertexCount)
    }

    private func ensureViewportGridVertexBuffer(for settings: RendererViewportGridSettings) {
        guard viewportGridVertexBuffer == nil || viewportGridBufferSettings != settings else { return }

        let vertices = makeViewportGridVertices(settings: settings)
        viewportGridVertexCount = vertices.count
        viewportGridVertexBuffer = vertices.withUnsafeBytes { bytes in
            guard let baseAddress = bytes.baseAddress else { return nil }
            return device.makeBuffer(bytes: baseAddress, length: bytes.count, options: [])
        }
        viewportGridBufferSettings = settings
    }

    private func makeViewportGridVertices(settings: RendererViewportGridSettings) -> [GPUViewportGridVertex] {
        let lineCount = Int(floor(settings.extent / settings.spacing))
        var vertices: [GPUViewportGridVertex] = []
        vertices.reserveCapacity((lineCount * 2 + 1) * 4)

        for index in -lineCount...lineCount {
            let coordinate = Float(index) * settings.spacing
            let lineColor = viewportGridLineColor(for: index, settings: settings)

            let xAxisColor = index == 0
                ? SIMD4<Float>(settings.xAxisColor.x, settings.xAxisColor.y, settings.xAxisColor.z, settings.axisAlpha)
                : lineColor
            appendViewportGridLine(
                from: SIMD3<Float>(-settings.extent, 0, coordinate),
                to: SIMD3<Float>(settings.extent, 0, coordinate),
                color: xAxisColor,
                vertices: &vertices
            )

            let zAxisColor = index == 0
                ? SIMD4<Float>(settings.zAxisColor.x, settings.zAxisColor.y, settings.zAxisColor.z, settings.axisAlpha)
                : lineColor
            appendViewportGridLine(
                from: SIMD3<Float>(coordinate, 0, -settings.extent),
                to: SIMD3<Float>(coordinate, 0, settings.extent),
                color: zAxisColor,
                vertices: &vertices
            )
        }

        return vertices
    }

    private func viewportGridLineColor(
        for index: Int,
        settings: RendererViewportGridSettings
    ) -> SIMD4<Float> {
        if index.isMultiple(of: settings.majorLineEvery) {
            return SIMD4<Float>(
                settings.majorColor.x,
                settings.majorColor.y,
                settings.majorColor.z,
                settings.majorAlpha
            )
        }

        return SIMD4<Float>(
            settings.minorColor.x,
            settings.minorColor.y,
            settings.minorColor.z,
            settings.minorAlpha
        )
    }

    private func appendViewportGridLine(
        from start: SIMD3<Float>,
        to end: SIMD3<Float>,
        color: SIMD4<Float>,
        vertices: inout [GPUViewportGridVertex]
    ) {
        vertices.append(GPUViewportGridVertex(position: start, color: color))
        vertices.append(GPUViewportGridVertex(position: end, color: color))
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

}
