import Metal
import simd

@MainActor
final class MetalRealisticPreviewCoordinator {
    private let device: MTLDevice
    private let pass: MetalRealisticPreviewPass
    private let metalRTBuilder: MetalRTAccelerationStructureBuilder
    private let worker: RealisticPreviewWorker
    private var cpuTextures: [MTLTexture?]
    private var cpuAttributeTextures: [MTLTexture?]
    private var cpuTextureWriteIndex = 0
    private var cpuAttributeTextureWriteIndex = 0
    private var cpuDisplayedTexture: MTLTexture?
    private var cpuDisplayedAttributeTexture: MTLTexture?
    private var cpuUploadedFrameKey: RealisticPreviewUploadedFrameKey?
    private var cpuUploadedAttributeFrameKey: RealisticPreviewUploadedFrameKey?

    init(
        device: MTLDevice,
        maximumDimension: Int,
        frameSlotCount: Int,
        qualitySettings: RendererRealisticPreviewSettings = RendererRealisticPreviewSettings()
    ) {
        let sanitizedFrameSlotCount = max(1, frameSlotCount)
        self.device = device
        self.pass = MetalRealisticPreviewPass(
            device: device,
            maximumDimension: maximumDimension,
            frameSlotCount: sanitizedFrameSlotCount,
            qualitySettings: qualitySettings
        )
        self.metalRTBuilder = MetalRTAccelerationStructureBuilder(device: device)
        self.worker = RealisticPreviewWorker(renderer: FirstHitPreviewRenderer(maximumDimension: maximumDimension))
        self.cpuTextures = Array(repeating: nil, count: sanitizedFrameSlotCount)
        self.cpuAttributeTextures = Array(repeating: nil, count: sanitizedFrameSlotCount)
    }

    var configuredMaximumDimension: Int {
        pass.configuredMaximumDimension
    }

    var transientMemory: RendererTransientMemoryStats {
        pass.transientMemory
    }

    var cpuTextureMemoryByteCount: Int {
        cpuTextures.reduce(0) { $0 + ($1?.allocatedSize ?? 0) }
            + cpuAttributeTextures.reduce(0) { $0 + ($1?.allocatedSize ?? 0) }
    }

    var metalRTAccelerationMemoryByteCount: Int {
        metalRTBuilder.memoryByteCount
    }

    var hasPendingRenderResources: Bool {
        pass.hasPendingRenderResources
    }

    func configure(library: MTLLibrary) throws {
        try pass.configure(library: library)
    }

    func setMaximumDimension(_ dimension: Int) {
        pass.setMaximumDimension(dimension)
        worker.setMaximumDimension(dimension)
    }

    func setQualitySettings(_ settings: RendererRealisticPreviewSettings) {
        pass.setQualitySettings(settings)
    }

    func reset() {
        pass.reset()
        metalRTBuilder.reset()
        worker.reset()
        cpuTextures = Array(repeating: nil, count: cpuTextures.count)
        cpuAttributeTextures = Array(repeating: nil, count: cpuAttributeTextures.count)
        cpuTextureWriteIndex = 0
        cpuAttributeTextureWriteIndex = 0
        cpuDisplayedTexture = nil
        cpuDisplayedAttributeTexture = nil
        cpuUploadedFrameKey = nil
        cpuUploadedAttributeFrameKey = nil
    }

    func shouldUseGPU(for backend: RealisticPreviewBackendKind) -> Bool {
        Self.shouldUseGPUBackend(backend)
    }

    func shouldUseCPU(
        for backend: RealisticPreviewBackendKind,
        gpuFrame: MetalRealisticPreviewFrame?
    ) -> Bool {
        Self.shouldUseCPUBackend(backend, gpuFrameAvailable: gpuFrame != nil)
    }

    func renderGPUFrame(
        snapshot: SceneRenderSnapshot,
        requestedWidth: Int,
        requestedHeight: Int,
        exposure: Float,
        toneMappingMode: RendererToneMappingMode,
        frameSlot: Int,
        commandBuffer: MTLCommandBuffer,
        resourceCache: MetalResourceCache,
        stats: inout RendererStats
    ) -> MetalRealisticPreviewFrame? {
        pass.render(
            snapshot: snapshot,
            requestedWidth: requestedWidth,
            requestedHeight: requestedHeight,
            exposure: exposure,
            toneMappingMode: toneMappingMode,
            frameSlot: frameSlot,
            commandBuffer: commandBuffer,
            resourceCache: resourceCache,
            stats: &stats
        )
    }

    func renderMetalRTFrame(
        snapshot: SceneRenderSnapshot,
        requestedWidth: Int,
        requestedHeight: Int,
        exposure: Float,
        toneMappingMode: RendererToneMappingMode,
        frameSlot: Int,
        commandBuffer: MTLCommandBuffer,
        resourceCache: MetalResourceCache,
        accelerationFrame: MetalRTAccelerationStructureFrame,
        stats: inout RendererStats
    ) -> MetalRealisticPreviewFrame? {
        pass.renderMetalRT(
            snapshot: snapshot,
            requestedWidth: requestedWidth,
            requestedHeight: requestedHeight,
            exposure: exposure,
            toneMappingMode: toneMappingMode,
            frameSlot: frameSlot,
            commandBuffer: commandBuffer,
            resourceCache: resourceCache,
            accelerationFrame: accelerationFrame,
            stats: &stats
        )
    }

    @discardableResult
    func prepareMetalRTAccelerationIfNeeded(
        for backend: RealisticPreviewBackendKind,
        snapshot: SceneRenderSnapshot,
        commandBuffer: MTLCommandBuffer,
        stats: inout RendererStats
    ) -> MetalRTAccelerationStructureFrame? {
        guard backend == .metalRT else { return nil }
        let result = metalRTBuilder.makeFrameResult(snapshot: snapshot, commandBuffer: commandBuffer)
        stats.realisticPreviewAccelerationBuildTimeSeconds = result.buildTimeSeconds
        stats.realisticPreviewAccelerationDidReuse = result.didReuseCachedFrame
        if let frame = result.frame {
            stats.realisticPreviewAccelerationPrimitiveCount = frame.primitiveCount
            stats.realisticPreviewAccelerationInstanceCount = frame.instanceCount
        }
        return result.frame
    }

    func requestCPUFrame(
        snapshot: SceneRenderSnapshot,
        requestedWidth: Int,
        requestedHeight: Int,
        exposure: Float,
        toneMappingMode: RendererToneMappingMode
    ) -> RealisticPreviewWorker.CompletedFrame? {
        let requestKey = worker.request(
            snapshot: snapshot,
            requestedWidth: requestedWidth,
            requestedHeight: requestedHeight,
            exposure: exposure,
            toneMappingMode: toneMappingMode
        )
        return worker.completedFrame(for: requestKey) ?? worker.latestCompletedFrame()
    }

    func displayTexture(for frame: RealisticPreviewWorker.CompletedFrame) -> MTLTexture? {
        let uploadKey = RealisticPreviewUploadedFrameKey(frame: frame)
        if uploadKey == cpuUploadedFrameKey, let cpuDisplayedTexture {
            return cpuDisplayedTexture
        }

        let image = frame.image
        let textureIndex = cpuTextureWriteIndex
        cpuTextureWriteIndex = (cpuTextureWriteIndex + 1) % cpuTextures.count
        let needsNewTexture = cpuTextures[textureIndex]?.width != image.width
            || cpuTextures[textureIndex]?.height != image.height
            || cpuTextures[textureIndex]?.pixelFormat != .rgba8Unorm_srgb
        if needsNewTexture {
            let descriptor = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .rgba8Unorm_srgb,
                width: image.width,
                height: image.height,
                mipmapped: false
            )
            descriptor.storageMode = .shared
            descriptor.usage = [.shaderRead]
            cpuTextures[textureIndex] = device.makeTexture(descriptor: descriptor)
        }

        guard let texture = cpuTextures[textureIndex] else { return nil }
        image.rgba8Pixels.withUnsafeBytes { bytes in
            guard let baseAddress = bytes.baseAddress else { return }
            texture.replace(
                region: MTLRegionMake2D(0, 0, image.width, image.height),
                mipmapLevel: 0,
                withBytes: baseAddress,
                bytesPerRow: image.width * 4
            )
        }
        cpuDisplayedTexture = texture
        cpuUploadedFrameKey = uploadKey
        return texture
    }

    func displayFrame(
        for frame: RealisticPreviewWorker.CompletedFrame,
        snapshot: SceneRenderSnapshot
    ) -> MetalRealisticPreviewFrame? {
        guard let texture = displayTexture(for: frame),
              let attributesTexture = displayAttributeTexture(for: frame) else {
            return nil
        }

        return MetalRealisticPreviewFrame(
            texture: texture,
            attributesTexture: attributesTexture,
            uniforms: cpuDepthUniforms(for: frame, snapshot: snapshot),
            width: frame.image.width,
            height: frame.image.height
        )
    }

    private func displayAttributeTexture(for frame: RealisticPreviewWorker.CompletedFrame) -> MTLTexture? {
        let uploadKey = RealisticPreviewUploadedFrameKey(frame: frame)
        if uploadKey == cpuUploadedAttributeFrameKey, let cpuDisplayedAttributeTexture {
            return cpuDisplayedAttributeTexture
        }

        let image = frame.image
        guard frame.attributes.count == image.width * image.height else { return nil }
        let textureIndex = cpuAttributeTextureWriteIndex
        cpuAttributeTextureWriteIndex = (cpuAttributeTextureWriteIndex + 1) % cpuAttributeTextures.count
        let needsNewTexture = cpuAttributeTextures[textureIndex]?.width != image.width
            || cpuAttributeTextures[textureIndex]?.height != image.height
            || cpuAttributeTextures[textureIndex]?.pixelFormat != .rgba32Float
        if needsNewTexture {
            let descriptor = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .rgba32Float,
                width: image.width,
                height: image.height,
                mipmapped: false
            )
            descriptor.storageMode = .shared
            descriptor.usage = [.shaderRead]
            cpuAttributeTextures[textureIndex] = device.makeTexture(descriptor: descriptor)
        }

        guard let texture = cpuAttributeTextures[textureIndex] else { return nil }
        var packed = [Float]()
        packed.reserveCapacity(frame.attributes.count * 4)
        for attribute in frame.attributes {
            packed.append(attribute.normal.x)
            packed.append(attribute.normal.y)
            packed.append(attribute.normal.z)
            packed.append(attribute.hitDistance)
        }
        packed.withUnsafeBytes { bytes in
            guard let baseAddress = bytes.baseAddress else { return }
            texture.replace(
                region: MTLRegionMake2D(0, 0, image.width, image.height),
                mipmapLevel: 0,
                withBytes: baseAddress,
                bytesPerRow: image.width * 4 * MemoryLayout<Float>.stride
            )
        }
        cpuDisplayedAttributeTexture = texture
        cpuUploadedAttributeFrameKey = uploadKey
        return texture
    }

    private func cpuDepthUniforms(
        for frame: RealisticPreviewWorker.CompletedFrame,
        snapshot: SceneRenderSnapshot
    ) -> GPURealisticPreviewUniforms {
        let camera = snapshot.camera
        let tanHalfFOV = tan(camera.fieldOfViewYRadians * 0.5)
        return GPURealisticPreviewUniforms(
            cameraPosition: SIMD4<Float>(camera.position.x, camera.position.y, camera.position.z, 0),
            cameraForward: SIMD4<Float>(camera.forward.x, camera.forward.y, camera.forward.z, 0),
            cameraRight: SIMD4<Float>(camera.right.x, camera.right.y, camera.right.z, 0),
            cameraUp: SIMD4<Float>(camera.up.x, camera.up.y, camera.up.z, 0),
            viewport: SIMD4<Float>(
                Float(frame.image.width),
                Float(frame.image.height),
                tanHalfFOV,
                camera.aspectRatio
            ),
            principalPointAndCounts: SIMD4<Float>(
                camera.principalPointOffset.x,
                camera.principalPointOffset.y,
                0,
                0
            ),
            ambient: .zero,
            backgroundZenith: .zero,
            backgroundHorizon: .zero,
            backgroundGround: .zero,
            viewOptions: .zero,
            acceleration: .zero,
            accumulation: SIMD4<UInt32>(UInt32(max(frame.sampleCount - 1, 0)), 0, 0, 0),
            viewProjection: camera.viewProjectionMatrix.metalSIMD,
            volumetricParams: .zero,
            volumetricAmbient: .zero,
            volumetricOptions: .zero
        )
    }

    static func shouldUseGPUBackend(_ backend: RealisticPreviewBackendKind) -> Bool {
        switch backend {
        case .automatic, .gpuCompute:
            return true
        case .cpuBVH, .metalRT:
            return false
        }
    }

    static func shouldUseCPUBackend(
        _ backend: RealisticPreviewBackendKind,
        gpuFrameAvailable: Bool
    ) -> Bool {
        switch backend {
        case .cpuBVH:
            return true
        case .automatic, .gpuCompute, .metalRT:
            return !gpuFrameAvailable
        }
    }
}

private struct RealisticPreviewUploadedFrameKey: Equatable {
    var requestKey: RealisticPreviewRequestKey
    var sampleCount: Int

    init(frame: RealisticPreviewWorker.CompletedFrame) {
        self.requestKey = frame.key
        self.sampleCount = frame.sampleCount
    }
}
