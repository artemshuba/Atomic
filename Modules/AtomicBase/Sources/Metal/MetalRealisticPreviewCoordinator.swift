import Metal

@MainActor
final class MetalRealisticPreviewCoordinator {
    private let device: MTLDevice
    private let pass: MetalRealisticPreviewPass
    private let metalRTBuilder: MetalRTAccelerationStructureBuilder
    private let worker: RealisticPreviewWorker
    private var cpuTextures: [MTLTexture?]
    private var cpuTextureWriteIndex = 0
    private var cpuDisplayedTexture: MTLTexture?
    private var cpuUploadedFrameKey: RealisticPreviewUploadedFrameKey?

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
        self.worker = RealisticPreviewWorker(renderer: FirstHitPreviewRenderer(maximumDimension: 360))
        self.cpuTextures = Array(repeating: nil, count: sanitizedFrameSlotCount)
    }

    var configuredMaximumDimension: Int {
        pass.configuredMaximumDimension
    }

    var transientMemory: RendererTransientMemoryStats {
        pass.transientMemory
    }

    var cpuTextureMemoryByteCount: Int {
        cpuTextures.reduce(0) { $0 + ($1?.allocatedSize ?? 0) }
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
    }

    func setQualitySettings(_ settings: RendererRealisticPreviewSettings) {
        pass.setQualitySettings(settings)
    }

    func reset() {
        pass.reset()
        metalRTBuilder.reset()
        worker.reset()
        cpuTextures = Array(repeating: nil, count: cpuTextures.count)
        cpuTextureWriteIndex = 0
        cpuDisplayedTexture = nil
        cpuUploadedFrameKey = nil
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
        requestedHeight: Int
    ) -> RealisticPreviewWorker.CompletedFrame? {
        let requestKey = worker.request(
            snapshot: snapshot,
            requestedWidth: requestedWidth,
            requestedHeight: requestedHeight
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
