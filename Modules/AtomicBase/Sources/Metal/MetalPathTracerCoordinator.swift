import Metal
import simd

final class MetalPathTracerCoordinator {
    private let device: MTLDevice
    private let pass: MetalPathTracerPass
    private let metalRTBuilder: MetalRTAccelerationStructureBuilder

    init(
        device: MTLDevice,
        maximumDimension: Int,
        frameSlotCount: Int,
        qualitySettings: RendererPathTracerSettings = RendererPathTracerSettings()
    ) {
        let sanitizedFrameSlotCount = max(1, frameSlotCount)
        self.device = device
        self.pass = MetalPathTracerPass(
            device: device,
            maximumDimension: maximumDimension,
            frameSlotCount: sanitizedFrameSlotCount,
            qualitySettings: qualitySettings
        )
        self.metalRTBuilder = MetalRTAccelerationStructureBuilder(device: device)
    }

    var configuredMaximumDimension: Int {
        pass.configuredMaximumDimension
    }

    var transientMemory: RendererTransientMemoryStats {
        pass.transientMemory
    }

    var metalRTAccelerationMemoryByteCount: Int {
        metalRTBuilder.memoryByteCount
    }

    var hasPendingRenderResources: Bool {
        pass.hasPendingRenderResources
    }

    /// See ``MetalPathTracerPass/prepareMaterialTextures(for:settings:resourceCache:)``.
    func prepareMaterialTextures(
        for snapshot: SceneRenderSnapshot,
        settings: RendererPathTracerSettings,
        resourceCache: MetalResourceCache
    ) -> Bool {
        pass.prepareMaterialTextures(for: snapshot, settings: settings, resourceCache: resourceCache)
    }

    func configure(library: MTLLibrary) throws {
        try pass.configure(library: library)
    }

    func setMaximumDimension(_ dimension: Int) {
        pass.setMaximumDimension(dimension)
    }

    /// Fixes how many slices each sample is cut into while a frame budget is set, in place of the measured
    /// cost (tests: the measured cost depends on the machine).
    var sliceCountForTesting: Int? {
        get { pass.sliceCountForTesting }
        set { pass.sliceCountForTesting = newValue }
    }

    func setQualitySettings(_ settings: RendererPathTracerSettings) {
        pass.setQualitySettings(settings)
    }

    func setEnvironmentCube(_ cube: MetalPathTracerPass.EnvironmentCube?) {
        pass.setEnvironmentCube(cube)
    }

    func reset() {
        pass.reset()
        metalRTBuilder.reset()
        rasterReflectionTriangleBuffer = nil
        rasterReflectionTriangleKey = nil
    }

    /// Releases everything for good on renderer teardown (document/window close): drops the pass's
    /// compute pipeline states (the GPU compute context surfaced by `leaks`) and the acceleration
    /// structures. After this the coordinator must be `configure`d again before use.
    func teardown() {
        pass.teardown()
        metalRTBuilder.reset()
    }

    /// Whether the device supports hardware ray tracing (shared with the RT-shadow raster path).
    var supportsHardwareRayTracing: Bool {
        metalRTBuilder.isSupported
    }

    /// Builds (or reuses the cached) hardware acceleration frame for the raster ray-traced-shadow
    /// path, using the *same* cached ``MetalRTAccelerationStructureBuilder`` as the path tracer so
    /// the two paths never duplicate acceleration structures. Returns `nil` when the device lacks
    /// ray tracing or the scene has no traceable geometry. Reuses the cache on an unchanged scene, so
    /// a static scene with a moving camera pays nothing after the first build.
    ///
    /// - Note: The raster path and the path-tracer preview are mutually exclusive per frame, so a
    ///   single shared builder is correct: whichever path is active this frame owns the cache.
    func prepareRasterRTAccelerationIfNeeded(
        snapshot: SceneRenderSnapshot,
        commandBuffer: MTLCommandBuffer,
        stats: inout RendererStats
    ) -> MetalRTAccelerationStructureFrame? {
        guard metalRTBuilder.isSupported else { return nil }
        // The lifecycle counters are published here too, not only on the path-tracer path: the raster
        // RT consumers (ray-traced shadows, the SSR miss fallback) share this builder, and without
        // these a host cannot tell "the structure rebuilds every frame" from "the trace is simply
        // expensive" — an ambiguity hosts have hit in practice.
        let result = metalRTBuilder.makeFrameResult(snapshot: snapshot, commandBuffer: commandBuffer)
        stats.pathTracerAccelerationBuildTimeSeconds = result.buildTimeSeconds
        stats.pathTracerAccelerationDidReuse = result.didReuseCachedFrame
        stats.pathTracerBottomLevelBuildCount = result.buildStats.bottomLevelBuilt
        stats.pathTracerBottomLevelReuseCount = result.buildStats.bottomLevelReused
        stats.pathTracerTopLevelOnlyRebuild =
            result.buildStats.topLevelRebuilt && result.buildStats.bottomLevelBuilt == 0
        if let frame = result.frame {
            stats.pathTracerAccelerationPrimitiveCount = frame.primitiveCount
            stats.pathTracerAccelerationInstanceCount = frame.instanceCount
        }
        return result.frame
    }

    /// Everything the SSR ray-traced miss fallback binds per frame: the shared acceleration frame
    /// plus the world-space material triangles the hit shader indexes with
    /// `instancePrimitiveOffsets[instance_id] + primitive_id` (the builder appends instances in
    /// snapshot-item order — the same order ``MetalPathTracerPass/packTriangles(from:)`` flattens,
    /// so no extra primitive map is needed, unlike the path tracer's BVH-reordered array).
    struct RasterRTReflectionResources {
        var accelerationFrame: MetalRTAccelerationStructureFrame
        var triangleBuffer: MTLBuffer
        var triangleCount: Int
    }

    private var rasterReflectionTriangleBuffer: MTLBuffer?

    /// The shared hardware acceleration frame for `snapshot`, built (or reused) on `commandBuffer`, for
    /// raster passes that pack their own triangle attributes (the scene lightmap bake).
    func prepareRasterRTAccelerationFrameIfNeeded(
        snapshot: SceneRenderSnapshot,
        commandBuffer: MTLCommandBuffer
    ) -> MetalRTAccelerationStructureFrame? {
        guard metalRTBuilder.isSupported else { return nil }
        return metalRTBuilder.makeFrame(snapshot: snapshot, commandBuffer: commandBuffer)
    }

    /// The acceleration structure the surface shadow atlas traces `snapshot` through. `inPortions`, each call
    /// builds a frame's share of the meshes it lacks, and the structure is ready once there are none.
    func prepareSurfaceShadowAcceleration(
        snapshot: SceneRenderSnapshot,
        inPortions: Bool,
        commandBuffer: MTLCommandBuffer
    ) -> MetalSurfaceShadowCache.Acceleration {
        guard metalRTBuilder.isSupported else { return .unavailable }

        if inPortions {
            switch metalRTBuilder.buildMissingMeshes(of: snapshot, commandBuffer: commandBuffer) {
            case .complete: break
            case .partial: return .building
            case .failed: return .unavailable
            }
        }
        return metalRTBuilder.makeFrame(snapshot: snapshot, commandBuffer: commandBuffer).map { .ready($0) }
            ?? .unavailable
    }

    private var rasterReflectionTriangleKey: PathTracerAccelerationKey?

    /// Builds (or reuses) the acceleration frame + material-triangle buffer for the SSR ray-traced
    /// miss fallback. The triangle buffer is content-cached on the same key the path tracer uses
    /// for its triangle uploads (geometry + transforms + materials), so a static scene pays one
    /// pack; the acceleration frame shares the builder cache with RT shadows and the path tracer.
    func prepareRasterRTReflectionResourcesIfNeeded(
        snapshot: SceneRenderSnapshot,
        commandBuffer: MTLCommandBuffer
    ) -> RasterRTReflectionResources? {
        guard metalRTBuilder.isSupported,
              let frame = metalRTBuilder.makeFrame(snapshot: snapshot, commandBuffer: commandBuffer) else {
            return nil
        }
        let key = PathTracerAccelerationKey(snapshot: snapshot)
        if key != rasterReflectionTriangleKey || rasterReflectionTriangleBuffer == nil {
            let triangles = MetalPathTracerPass.packTriangles(from: snapshot)
            guard !triangles.isEmpty else { return nil }
            let buffer: MTLBuffer? = triangles.withUnsafeBytes { bytes in
                guard let baseAddress = bytes.baseAddress else { return nil }
                return device.makeBuffer(bytes: baseAddress, length: bytes.count, options: .storageModeShared)
            }
            guard let buffer else { return nil }
            buffer.label = "SSR RT Fallback Triangles"
            rasterReflectionTriangleBuffer = buffer
            rasterReflectionTriangleKey = key
        }
        guard let triangleBuffer = rasterReflectionTriangleBuffer else { return nil }
        return RasterRTReflectionResources(
            accelerationFrame: frame,
            triangleBuffer: triangleBuffer,
            triangleCount: triangleBuffer.length / MemoryLayout<GPUPathTracerTriangle>.stride
        )
    }

    func shouldAttemptMetalRT(for backend: RayTracingBackend) -> Bool {
        Self.shouldAttemptMetalRTBackend(backend, deviceSupportsRaytracing: metalRTBuilder.isSupported)
    }

    func shouldUseComputeFallback(for backend: RayTracingBackend) -> Bool {
        Self.shouldUseComputeFallbackBackend(backend)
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
        stats: inout RendererStats,
        defersDisplayTransform: Bool = false
    ) -> MetalPathTracerFrame? {
        pass.render(
            snapshot: snapshot,
            requestedWidth: requestedWidth,
            requestedHeight: requestedHeight,
            exposure: exposure,
            toneMappingMode: toneMappingMode,
            frameSlot: frameSlot,
            commandBuffer: commandBuffer,
            resourceCache: resourceCache,
            stats: &stats,
            defersDisplayTransform: defersDisplayTransform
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
        stats: inout RendererStats,
        defersDisplayTransform: Bool = false
    ) -> MetalPathTracerFrame? {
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
            stats: &stats,
            defersDisplayTransform: defersDisplayTransform
        )
    }

    @discardableResult
    func prepareMetalRTAccelerationIfNeeded(
        for backend: RayTracingBackend,
        snapshot: SceneRenderSnapshot,
        commandBuffer: MTLCommandBuffer,
        stats: inout RendererStats
    ) -> MetalRTAccelerationStructureFrame? {
        guard shouldAttemptMetalRT(for: backend) else { return nil }
        let result = metalRTBuilder.makeFrameResult(snapshot: snapshot, commandBuffer: commandBuffer)
        stats.pathTracerAccelerationBuildTimeSeconds = result.buildTimeSeconds
        stats.pathTracerAccelerationDidReuse = result.didReuseCachedFrame
        stats.pathTracerBottomLevelBuildCount = result.buildStats.bottomLevelBuilt
        stats.pathTracerBottomLevelReuseCount = result.buildStats.bottomLevelReused
        stats.pathTracerTopLevelOnlyRebuild =
            result.buildStats.topLevelRebuilt && result.buildStats.bottomLevelBuilt == 0
        if let frame = result.frame {
            stats.pathTracerAccelerationPrimitiveCount = frame.primitiveCount
            stats.pathTracerAccelerationInstanceCount = frame.instanceCount
        }
        return result.frame
    }

    static func shouldAttemptMetalRTBackend(
        _ backend: RayTracingBackend,
        deviceSupportsRaytracing: Bool
    ) -> Bool {
        guard deviceSupportsRaytracing else { return false }
        switch backend {
        case .automatic, .hardware:
            return true
        case .compute:
            return false
        }
    }

    static func shouldUseComputeFallbackBackend(_ backend: RayTracingBackend) -> Bool {
        switch backend {
        case .automatic, .compute, .hardware:
            return true
        }
    }
}
