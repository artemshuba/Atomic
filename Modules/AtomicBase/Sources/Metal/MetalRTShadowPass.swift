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
    private let tracePipeline: MTLComputePipelineState
    private let denoisePipeline: MTLComputePipelineState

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
        tracePipeline = try MetalPipelineFactory.makeComputePipelineState(
            device: device, library: library, function: "rt_shadow_trace"
        )
        denoisePipeline = try MetalPipelineFactory.makeComputePipelineState(
            device: device, library: library, function: "rt_shadow_denoise"
        )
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

        guard let traceEncoder = commandBuffer.makeComputeCommandEncoder() else {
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

        if denoise {
            guard let denoiseEncoder = commandBuffer.makeComputeCommandEncoder() else {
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
            dispatch3D(denoiseEncoder, pipeline: denoisePipeline, width: width, height: height, depth: layerCount)
            denoiseEncoder.endEncoding()
            denoiseWasApplied = true
        } else {
            denoiseWasApplied = false
        }

        activeLayerCount = layerCount
        return true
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

    private func dispatch3D(_ encoder: MTLComputeCommandEncoder, pipeline: MTLComputePipelineState, width: Int, height: Int, depth: Int) {
        let w = pipeline.threadExecutionWidth
        let h = max(1, pipeline.maxTotalThreadsPerThreadgroup / max(w, 1))
        let threadsPerGroup = MTLSize(width: w, height: h, depth: 1)
        let groups = MTLSize(
            width: (width + w - 1) / w,
            height: (height + h - 1) / h,
            depth: depth
        )
        encoder.dispatchThreadgroups(groups, threadsPerThreadgroup: threadsPerGroup)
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
