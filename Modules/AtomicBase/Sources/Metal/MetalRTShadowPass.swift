import Foundation
import Metal
import simd

/// Ray-traced shadow mask pass (first slice).
///
/// Given scene depth (from an early depth prepass) and the shared hardware acceleration structure,
/// this pass traces any-hit occlusion rays toward each ray-traced light and writes an r8Unorm
/// visibility mask, one texture-array layer per light (`1` = lit, `0` = fully occluded). Soft
/// penumbrae come from cone/area jitter (directional sun-disk angular radius; point/spot source
/// radius) with `RendererShadowSettings.rayTracedShadowSamplesPerLight` rays per pixel per light. An
/// optional edge-aware spatial blur (`rayTracedShadowDenoise`) reduces penumbra noise before forward
/// shading samples the mask. Temporal accumulation is the documented upgrade path once a history/TAA
/// path exists.
///
/// The forward fragment binds the mask array at `texture(23)` and, for a light whose
/// `GPULight.rtShadowData.x` is a valid layer index, samples the mask instead of its shadow map.
///
/// - Important: This pass owns no acceleration structure — it uses the frame produced by the
///   renderer's shared ``MetalRTAccelerationStructureBuilder`` (the same builder the path tracer
///   uses). A scene with zero ray-traced lights never invokes it, so it costs nothing.
final class MetalRTShadowPass {
    private let device: MTLDevice
    let surfaceCache: MetalSurfaceShadowCache
    private let tracePipeline: MTLComputePipelineState
    private let denoisePipeline: MTLComputePipelineState

    /// Timestamp counter set used to time the trace and denoise dispatches, when the device exposes
    /// one. Sampling is attached to the *compute pass descriptors* (start/end of each encoder), not to
    /// the frame graph's stage boundaries: a boundary-sampled bucket cannot attribute an async compute
    /// dispatch (see `rayTracedShadowRayCount`'s note), whereas an encoder's own start/end timestamps
    /// bracket exactly that encoder no matter what overlaps it.
    private let timestampCounterSet: MTLCounterSet?
    /// GPU-tick → nanosecond scale, from a CPU/GPU timestamp correlation taken at init and again when
    /// the first timing resolves. Sampling the pair seconds apart makes the ratio accurate.
    private let originCPUTimestamp: MTLTimestamp
    private let originGPUTimestamp: MTLTimestamp
    private let timingLock = NSLock()
    private var lastTraceMilliseconds: Double = 0
    private var lastDenoiseMilliseconds: Double = 0

    /// Ping-pong mask arrays: trace writes `mask[0]`, denoise reads `mask[0]` → writes `mask[1]`.
    private var maskTextures: [MTLTexture?] = [nil, nil]
    private var maskWidth = 0
    private var maskHeight = 0
    private var maskLayers = 0
    private var frameSeed: UInt32 = 0

    /// The mask layer count the last `encode` produced (0 when inactive).
    private(set) var activeLayerCount = 0

    /// Whether the device supports the hardware ray tracing this pass requires.
    var isSupported: Bool { device.supportsRaytracing }

    init(device: MTLDevice, library: MTLLibrary) throws {
        self.device = device
        surfaceCache = MetalSurfaceShadowCache(device: device, library: library)
        tracePipeline = try MetalPipelineFactory.makeComputePipelineState(
            device: device, library: library, function: "rt_shadow_trace"
        )
        denoisePipeline = try MetalPipelineFactory.makeComputePipelineState(
            device: device, library: library, function: "rt_shadow_denoise"
        )
        timestampCounterSet = device.counterSets?.first {
            $0.name.lowercased().contains("timestamp") && !$0.counters.isEmpty
        }
        let origin = device.sampleTimestamps()
        originCPUTimestamp = origin.cpu
        originGPUTimestamp = origin.gpu
    }

    /// GPU milliseconds the last completed frame spent in the trace dispatch and, separately, in the
    /// denoise dispatch. Published one frame late (a completion handler writes them), and `0` when the
    /// device exposes no timestamp counter set.
    var lastDispatchMilliseconds: (trace: Double, denoise: Double) {
        timingLock.lock()
        defer { timingLock.unlock() }
        return (lastTraceMilliseconds, lastDenoiseMilliseconds)
    }

    /// Allocates the 4-slot sample buffer for one frame: trace start/end, denoise start/end.
    private func makeTimingSampleBuffer() -> MTLCounterSampleBuffer? {
        guard let timestampCounterSet else { return nil }
        let descriptor = MTLCounterSampleBufferDescriptor()
        descriptor.counterSet = timestampCounterSet
        descriptor.storageMode = .shared
        descriptor.sampleCount = 4
        return try? device.makeCounterSampleBuffer(descriptor: descriptor)
    }

    private func attachTiming(
        to descriptor: MTLComputePassDescriptor,
        sampleBuffer: MTLCounterSampleBuffer?,
        startIndex: Int,
        endIndex: Int
    ) {
        guard let sampleBuffer, let attachment = descriptor.sampleBufferAttachments[0] else { return }
        attachment.sampleBuffer = sampleBuffer
        attachment.startOfEncoderSampleIndex = startIndex
        attachment.endOfEncoderSampleIndex = endIndex
    }

    /// Resolves the frame's four timestamps into trace/denoise milliseconds. Any unwritten sample or
    /// non-monotonic pair voids the frame rather than publishing a garbage bucket.
    private func publishTiming(from sampleBuffer: MTLCounterSampleBuffer, denoised: Bool) {
        guard let data = try? sampleBuffer.resolveCounterRange(0..<4),
              data.count >= MemoryLayout<MTLCounterResultTimestamp>.stride * 4 else { return }
        let stamps: [UInt64] = data.withUnsafeBytes { raw in
            let base = raw.bindMemory(to: MTLCounterResultTimestamp.self)
            return (0..<4).map { base[$0].timestamp }
        }
        let now = device.sampleTimestamps()
        guard now.gpu > originGPUTimestamp, now.cpu > originCPUTimestamp else { return }
        let nanosecondsPerTick =
            Double(now.cpu - originCPUTimestamp) / Double(now.gpu - originGPUTimestamp)

        func span(_ start: Int, _ end: Int) -> Double? {
            guard stamps[start] != MTLCounterErrorValue, stamps[end] != MTLCounterErrorValue,
                  stamps[end] >= stamps[start] else { return nil }
            return Double(stamps[end] - stamps[start]) * nanosecondsPerTick / 1_000_000
        }

        timingLock.lock()
        if let trace = span(0, 1) { lastTraceMilliseconds = trace }
        lastDenoiseMilliseconds = denoised ? (span(2, 3) ?? 0) : 0
        timingLock.unlock()
    }

    /// The denoised mask texture array the forward pass should bind at `texture(23)`, or `nil` when
    /// the last frame produced no mask.
    var maskTexture: MTLTexture? {
        guard activeLayerCount > 0 else { return nil }
        return maskTextures[denoiseWasApplied ? 1 : 0]
    }

    private var denoiseWasApplied = false

    /// Traces the shadow mask for `lights`. `sceneDepth` is a shader-readable depth texture from an
    /// early depth prepass at `(width, height)`; `accelerationStructure` is the shared TLAS for this
    /// frame. Returns `true` when a mask was produced (bind `maskTexture` for forward sampling).
    @discardableResult
    func encode(
        sceneDepth: MTLTexture,
        width: Int,
        height: Int,
        lights: [GPURTShadowLight],
        inverseViewProjection: simd_float4x4,
        cameraPosition: Vector3,
        samplesPerLight: Int,
        denoise: Bool,
        accelerationStructure: any MTLAccelerationStructure,
        bottomLevelAccelerationStructures: [any MTLAccelerationStructure],
        commandBuffer: MTLCommandBuffer
    ) -> Bool {
        guard isSupported, !lights.isEmpty, width > 0, height > 0 else {
            activeLayerCount = 0
            return false
        }
        let layerCount = lights.count
        guard ensureMaskTextures(width: width, height: height, layers: layerCount) else {
            activeLayerCount = 0
            return false
        }
        guard let maskA = maskTextures[0], let maskB = maskTextures[1] else {
            activeLayerCount = 0
            return false
        }

        frameSeed &+= 1
        var uniforms = GPURTShadowUniforms(
            invViewProj: inverseViewProjection,
            cameraAndCounts: SIMD4<Float>(cameraPosition.x, cameraPosition.y, cameraPosition.z, Float(layerCount)),
            traceOptions: SIMD4<Float>(Float(max(1, samplesPerLight)), Float(width), Float(height), Float(frameSeed))
        )
        var lightData = lights

        let timingBuffer = makeTimingSampleBuffer()
        let traceDescriptor = MTLComputePassDescriptor()
        attachTiming(to: traceDescriptor, sampleBuffer: timingBuffer, startIndex: 0, endIndex: 1)
        guard let traceEncoder = commandBuffer.makeComputeCommandEncoder(descriptor: traceDescriptor) else {
            activeLayerCount = 0
            return false
        }
        traceEncoder.label = "RT Shadow Trace"
        traceEncoder.setComputePipelineState(tracePipeline)
        traceEncoder.setTexture(sceneDepth, index: 0)
        traceEncoder.setTexture(maskA, index: 1)
        traceEncoder.setBytes(&lightData, length: MemoryLayout<GPURTShadowLight>.stride * layerCount, index: 0)
        traceEncoder.setBytes(&uniforms, length: MemoryLayout<GPURTShadowUniforms>.stride, index: 1)
        traceEncoder.setAccelerationStructure(accelerationStructure, bufferIndex: 2)
        // The instance (top-level) structure references the primitive (bottom-level) structures, but
        // Metal does not make those resident from the `setAccelerationStructure` binding alone. Without
        // this the driver may evict them under memory pressure, after which every shadow ray misses and
        // the mask reads fully lit — the same failure the path tracer's residency regression documents.
        for blas in bottomLevelAccelerationStructures {
            traceEncoder.useResource(blas, usage: .read)
        }
        dispatch2D(traceEncoder, pipeline: tracePipeline, width: width, height: height)
        traceEncoder.endEncoding()

        // The denoise kernel filters at most `RasterRTShadowPlan.maxMaskLayers`; a larger mask (a plan
        // the bound did not come from) keeps the traced layers rather than reading unwritten ones.
        if denoise && layerCount <= RasterRTShadowPlan.maxMaskLayers {
            let denoiseDescriptor = MTLComputePassDescriptor()
            attachTiming(to: denoiseDescriptor, sampleBuffer: timingBuffer, startIndex: 2, endIndex: 3)
            guard let denoiseEncoder = commandBuffer.makeComputeCommandEncoder(descriptor: denoiseDescriptor) else {
                // Trace succeeded; fall back to the un-denoised mask.
                denoiseWasApplied = false
                activeLayerCount = layerCount
                return true
            }
            denoiseEncoder.label = "RT Shadow Denoise"
            denoiseEncoder.setComputePipelineState(denoisePipeline)
            denoiseEncoder.setTexture(sceneDepth, index: 0)
            denoiseEncoder.setTexture(maskA, index: 1)
            denoiseEncoder.setTexture(maskB, index: 2)
            denoiseEncoder.setBytes(&uniforms, length: MemoryLayout<GPURTShadowUniforms>.stride, index: 0)
            // 2D: the denoise filters every layer inside one thread so the shared depth neighbourhood
            // is read once per pixel instead of once per pixel per layer.
            dispatch2D(denoiseEncoder, pipeline: denoisePipeline, width: width, height: height)
            denoiseEncoder.endEncoding()
            denoiseWasApplied = true
        } else {
            denoiseWasApplied = false
        }

        activeLayerCount = layerCount
        if let timingBuffer {
            // `MTLCounterSampleBuffer` and this pass are not `Sendable`, but the completion handler is
            // the only other toucher and it runs strictly after encoding; the box carries them across
            // that boundary explicitly rather than silencing the checker at the import.
            let context = TimingCompletion(
                pass: self, sampleBuffer: timingBuffer, denoised: denoiseWasApplied)
            commandBuffer.addCompletedHandler { _ in context.publish() }
        }
        return true
    }

    /// Carries the non-`Sendable` sample buffer and pass reference into the command-buffer completion
    /// handler. Safe because the handler fires only after the command buffer completes, which is
    /// strictly after encoding finished writing them; the published fields are lock-protected.
    private final class TimingCompletion: @unchecked Sendable {
        private let pass: MetalRTShadowPass
        private let sampleBuffer: MTLCounterSampleBuffer
        private let denoised: Bool

        init(pass: MetalRTShadowPass, sampleBuffer: MTLCounterSampleBuffer, denoised: Bool) {
            self.pass = pass
            self.sampleBuffer = sampleBuffer
            self.denoised = denoised
        }

        func publish() {
            pass.publishTiming(from: sampleBuffer, denoised: denoised)
        }
    }

    func reset() {
        maskTextures = [nil, nil]
        maskWidth = 0
        maskHeight = 0
        maskLayers = 0
        activeLayerCount = 0
        denoiseWasApplied = false
    }

    private func ensureMaskTextures(width: Int, height: Int, layers: Int) -> Bool {
        if maskWidth == width, maskHeight == height, maskLayers == layers,
           maskTextures[0] != nil, maskTextures[1] != nil {
            return true
        }
        let descriptor = MTLTextureDescriptor()
        descriptor.textureType = .type2DArray
        descriptor.pixelFormat = .r8Unorm
        descriptor.width = width
        descriptor.height = height
        descriptor.arrayLength = layers
        descriptor.usage = [.shaderRead, .shaderWrite]
        descriptor.storageMode = .private
        guard let a = device.makeTexture(descriptor: descriptor),
              let b = device.makeTexture(descriptor: descriptor) else {
            return false
        }
        a.label = "RT Shadow Mask A"
        b.label = "RT Shadow Mask B"
        maskTextures = [a, b]
        maskWidth = width
        maskHeight = height
        maskLayers = layers
        return true
    }

    private func dispatch2D(_ encoder: MTLComputeCommandEncoder, pipeline: MTLComputePipelineState, width: Int, height: Int) {
        let w = pipeline.threadExecutionWidth
        let h = max(1, pipeline.maxTotalThreadsPerThreadgroup / max(w, 1))
        let threadsPerGroup = MTLSize(width: w, height: h, depth: 1)
        let groups = MTLSize(
            width: (width + w - 1) / w,
            height: (height + h - 1) / h,
            depth: 1
        )
        encoder.dispatchThreadgroups(groups, threadsPerThreadgroup: threadsPerGroup)
    }

}
