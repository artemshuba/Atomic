// atomic-feature: lighting.image_based_lighting

import Foundation
import Metal

/// Image-based lighting precompute (split-sum). Builds, once per loaded HDR environment, the
/// cubemaps the forward shader samples for indirect light: an environment cubemap (converted
/// from the equirectangular HDR), a cosine-convolved diffuse irradiance cubemap, and a
/// roughness-prefiltered specular cubemap. The environment-independent BRDF integration LUT is
/// built once on first use. All work is GPU compute, cached by source-texture identity, so a
/// Plan↔Design switch or a new frame never re-runs it.
@MainActor
final class MetalEnvironmentIBLPass {
    /// The pass's pipelines, made on any thread.
    nonisolated struct Pipelines: Sendable {
        let equirectToCube: MTLComputePipelineState
        let cubeToEnv: MTLComputePipelineState
        let irradiance: MTLComputePipelineState
        let prefilter: MTLComputePipelineState
        let brdfLUT: MTLComputePipelineState

        init(device: MTLDevice, library: MTLLibrary) throws {
            equirectToCube = try MetalPipelineFactory.makeComputePipelineState(
                device: device, library: library, function: "ibl_equirect_to_cube")
            cubeToEnv = try MetalPipelineFactory.makeComputePipelineState(
                device: device, library: library, function: "ibl_cube_to_env")
            irradiance = try MetalPipelineFactory.makeComputePipelineState(
                device: device, library: library, function: "ibl_irradiance")
            prefilter = try MetalPipelineFactory.makeComputePipelineState(
                device: device, library: library, function: "ibl_prefilter")
            brdfLUT = try MetalPipelineFactory.makeComputePipelineState(
                device: device, library: library, function: "ibl_brdf_lut")
        }
    }

    private nonisolated static let cacheWriteQueue = DispatchQueue(
        label: "Atomic.MetalEnvironmentIBLDiskCache",
        qos: .utility
    )

    private let device: MTLDevice

    private var equirectToCubePipeline: MTLComputePipelineState?
    private var cubeToEnvPipeline: MTLComputePipelineState?
    private var irradiancePipeline: MTLComputePipelineState?
    private var prefilterPipeline: MTLComputePipelineState?
    private var brdfLUTPipeline: MTLComputePipelineState?

    /// Diffuse irradiance cubemap for the current environment, or nil when none is built.
    private(set) var irradianceTexture: MTLTexture?
    /// Roughness-prefiltered specular cubemap (mip per roughness) for the current environment.
    private(set) var prefilteredTexture: MTLTexture?
    /// Environment-independent split-sum BRDF LUT; built once, then reused.
    private(set) var brdfLUTTexture: MTLTexture?

    /// Identity of the equirect source the current maps were built from.
    private var builtSource: ObjectIdentifier?

    private let environmentCubeSize = 256
    private let irradianceCubeSize = 32
    private let prefilteredCubeSize = 128
    private let prefilteredMipCount = 6
    private let brdfLUTSize = 256

    /// Cumulative count of full split-sum precomputes (the expensive GPU convolution in
    /// ``buildPreparedTextures(from:source:commandQueue:)``). The renderer diffs this across frames
    /// into ``RendererStats/iblPrepareCount`` so a settled scene can be asserted to run it zero times
    /// per frame — the same cache-effectiveness guard the other caches have. Read on the main actor.
    private(set) var preparedTextureBuildCount = 0

    init(device: MTLDevice) {
        self.device = device
    }

    func configure(library: MTLLibrary) throws {
        adopt(try Pipelines(device: device, library: library))
    }

    /// Takes over pipelines made away from the main actor.
    func adopt(_ pipelines: Pipelines) {
        equirectToCubePipeline = pipelines.equirectToCube
        cubeToEnvPipeline = pipelines.cubeToEnv
        irradiancePipeline = pipelines.irradiance
        prefilterPipeline = pipelines.prefilter
        brdfLUTPipeline = pipelines.brdfLUT
    }

    /// Whether a diffuse irradiance map is ready for the forward shader to sample.
    var hasDiffuseIBL: Bool { irradianceTexture != nil }

    /// Whether the prefiltered specular cube + BRDF LUT are ready for the forward shader.
    var hasSpecularIBL: Bool { prefilteredTexture != nil && brdfLUTTexture != nil }

    /// Highest mip level of the prefiltered cube (roughness 1.0 maps here).
    var maxSpecularMip: Float { Float(prefilteredMipCount - 1) }

    /// Rebuilds the IBL maps from `environmentSource` when the source changed; a no-op if the
    /// same source already produced the current maps (so this is cheap to call per frame).
    ///
    /// `environmentSource` may be an equirectangular 2D texture or a 6-face `.typeCube` texture; the
    /// source kind is detected from `textureType`, and both produce the same internal environment cube
    /// for the diffuse/specular convolution.
    @discardableResult
    func build(from environmentSource: MTLTexture?,
               sourceURL: URL? = nil,
               cacheDirectory: URL? = nil,
               commandQueue: MTLCommandQueue) -> RendererEnvironmentIBLPreparationState {
        guard let environmentSource else {
            irradianceTexture = nil
            prefilteredTexture = nil
            builtSource = nil
            return .none
        }

        let source = ObjectIdentifier(environmentSource)
        if builtSource == source, hasDiffuseIBL, hasSpecularIBL { return .ready }

        irradianceTexture = nil
        prefilteredTexture = nil
        builtSource = nil

        let cacheDescriptor = makeCacheDescriptor(sourceURL: sourceURL, sourceTexture: environmentSource)
        if let cacheDirectory, let cacheDescriptor {
            let diskCache = MetalEnvironmentIBLDiskCache(rootDirectory: cacheDirectory)
            if let loaded = try? diskCache.load(device: device, descriptor: cacheDescriptor),
               ensureBRDFLUT(commandQueue: commandQueue) {
                irradianceTexture = loaded.irradiance
                prefilteredTexture = loaded.prefiltered
                builtSource = source
                return .ready
            }
        }

        let result = buildPreparedTextures(from: environmentSource, source: source, commandQueue: commandQueue)
        if result == .ready,
           let cacheDirectory,
           let cacheDescriptor,
           let irradianceTexture,
           let prefilteredTexture {
            scheduleCacheStore(
                cacheDirectory: cacheDirectory,
                descriptor: cacheDescriptor,
                irradiance: irradianceTexture,
                prefiltered: prefilteredTexture
            )
        }
        return result
    }

    func invalidatePreparedEnvironment() {
        irradianceTexture = nil
        prefilteredTexture = nil
        builtSource = nil
    }

    private func buildPreparedTextures(from environmentSource: MTLTexture,
                                       source: ObjectIdentifier,
                                       commandQueue: MTLCommandQueue) -> RendererEnvironmentIBLPreparationState {
        // Count every entry into the expensive convolution path; `build(...)` only reaches here on a
        // real cache miss (source changed and no disk-cached maps), so a static scene must not.
        preparedTextureBuildCount += 1
        let sourceIsCube = environmentSource.textureType == .typeCube
        guard let equirectToCubePipeline,
              let cubeToEnvPipeline,
              let irradiancePipeline,
              let prefilterPipeline else {
            return .failed("IBL compute pipelines are not configured")
        }

        guard let environmentCube = makeCubeTexture(
                size: environmentCubeSize,
                mipCount: mipLevels(for: environmentCubeSize),
                storageMode: .private,
                includeRenderTargetUsage: true
              ),
              let irradiance = makeCubeTexture(
                size: irradianceCubeSize,
                mipCount: 1,
                storageMode: .shared
              ),
              let prefiltered = makeCubeTexture(
                size: prefilteredCubeSize,
                mipCount: prefilteredMipCount,
                storageMode: .shared
              ),
              let commandBuffer = commandQueue.makeCommandBuffer() else {
            return .failed("Unable to allocate IBL textures or command buffer")
        }

        // 1) source -> environment cubemap (mip 0). An equirect source is projected per face; a
        //    host cube source is resampled by direction into the renderer's standard cube size.
        let initPipeline = sourceIsCube ? cubeToEnvPipeline : equirectToCubePipeline
        if let encoder = commandBuffer.makeComputeCommandEncoder() {
            encoder.setComputePipelineState(initPipeline)
            encoder.setTexture(environmentSource, index: 0)
            encoder.setTexture(environmentCube, index: 1)
            dispatchCubeFaces(encoder, pipeline: initPipeline, size: environmentCubeSize)
            encoder.endEncoding()
        }

        // 2) generate environment-cube mips (lower mips speed up convolution/prefiltering and
        //    suppress specular fireflies).
        if let blit = commandBuffer.makeBlitCommandEncoder() {
            blit.generateMipmaps(for: environmentCube)
            blit.endEncoding()
        }

        // 3) environment cube -> diffuse irradiance cube.
        if let encoder = commandBuffer.makeComputeCommandEncoder() {
            encoder.setComputePipelineState(irradiancePipeline)
            encoder.setTexture(environmentCube, index: 0)
            encoder.setTexture(irradiance, index: 1)
            dispatchCubeFaces(encoder, pipeline: irradiancePipeline, size: irradianceCubeSize)
            encoder.endEncoding()
        }

        // 4) environment cube -> prefiltered specular cube, one mip per roughness level.
        if let encoder = commandBuffer.makeComputeCommandEncoder() {
            encoder.setComputePipelineState(prefilterPipeline)
            encoder.setTexture(environmentCube, index: 0)
            encoder.setTexture(prefiltered, index: 1)
            for mip in 0..<prefilteredMipCount {
                let mipSize = max(1, prefilteredCubeSize >> mip)
                var params = GPUIBLPrefilterParams(
                    roughness: prefilteredMipCount > 1 ? Float(mip) / Float(prefilteredMipCount - 1) : 0,
                    mipSize: UInt32(mipSize),
                    mipLevel: UInt32(mip),
                    envBaseSize: UInt32(environmentCubeSize))
                encoder.setBytes(&params, length: MemoryLayout<GPUIBLPrefilterParams>.stride, index: 0)
                dispatchCubeFaces(encoder, pipeline: prefilterPipeline, size: mipSize)
            }
            encoder.endEncoding()
        }

        // 5) BRDF integration LUT — environment-independent, so build it only once.
        var generatedBRDFLUT: MTLTexture?
        if brdfLUTTexture == nil, let brdfLUTPipeline, let lut = makeBRDFLUTTexture() {
            if let encoder = commandBuffer.makeComputeCommandEncoder() {
                encoder.setComputePipelineState(brdfLUTPipeline)
                encoder.setTexture(lut, index: 0)
                dispatch2D(encoder, pipeline: brdfLUTPipeline, width: brdfLUTSize, height: brdfLUTSize)
                encoder.endEncoding()
            }
            generatedBRDFLUT = lut
        }

        // One-time per HDR; the simplest correct path is to wait for the maps to be ready.
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()

        if commandBuffer.status == .error {
            return .failed(commandBuffer.error?.localizedDescription ?? "IBL GPU preparation failed")
        }

        if let generatedBRDFLUT {
            brdfLUTTexture = generatedBRDFLUT
        }
        irradianceTexture = irradiance
        prefilteredTexture = prefiltered
        builtSource = source
        return .ready
    }

    private func makeCacheDescriptor(sourceURL: URL?,
                                     sourceTexture: MTLTexture) -> MetalEnvironmentIBLDiskCache.Descriptor? {
        guard let sourceURL else { return nil }
        // The on-disk cache key is identified by source path + 2D dimensions, which does not encode
        // the source texture type. Host cubemaps are typically generated per session (no stable URL,
        // so already uncached here); for file-backed cubes the IBL convolution is a sub-millisecond
        // one-time cost. Skip caching cube sources rather than risk an equirect/cube key collision.
        // (Adding a cube-aware cache key is tracked for a later release.)
        guard sourceTexture.textureType != .typeCube else { return nil }
        return MetalEnvironmentIBLDiskCache.makeDescriptor(
            sourceURL: sourceURL,
            sourceTextureWidth: sourceTexture.width,
            sourceTextureHeight: sourceTexture.height,
            settings: MetalEnvironmentIBLDiskCache.Settings(
                environmentCubeSize: environmentCubeSize,
                irradianceCubeSize: irradianceCubeSize,
                prefilteredCubeSize: prefilteredCubeSize,
                prefilteredMipCount: prefilteredMipCount
            )
        )
    }

    private func ensureBRDFLUT(commandQueue: MTLCommandQueue) -> Bool {
        if brdfLUTTexture != nil { return true }
        guard let brdfLUTPipeline,
              let lut = makeBRDFLUTTexture(),
              let commandBuffer = commandQueue.makeCommandBuffer(),
              let encoder = commandBuffer.makeComputeCommandEncoder() else {
            return false
        }

        encoder.setComputePipelineState(brdfLUTPipeline)
        encoder.setTexture(lut, index: 0)
        dispatch2D(encoder, pipeline: brdfLUTPipeline, width: brdfLUTSize, height: brdfLUTSize)
        encoder.endEncoding()
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()

        guard commandBuffer.status != .error else { return false }
        brdfLUTTexture = lut
        return true
    }

    private func scheduleCacheStore(cacheDirectory: URL,
                                    descriptor: MetalEnvironmentIBLDiskCache.Descriptor,
                                    irradiance: MTLTexture,
                                    prefiltered: MTLTexture) {
        let diskCache = MetalEnvironmentIBLDiskCache(rootDirectory: cacheDirectory)
        guard let payload = try? diskCache.makePayload(
            irradiance: irradiance,
            prefiltered: prefiltered,
            descriptor: descriptor
        ) else {
            return
        }

        Self.cacheWriteQueue.async {
            try? diskCache.store(payload: payload)
        }
    }

    private func makeCubeTexture(size: Int,
                                 mipCount: Int,
                                 storageMode: MTLStorageMode,
                                 includeRenderTargetUsage: Bool = false) -> MTLTexture? {
        let descriptor = MTLTextureDescriptor.textureCubeDescriptor(
            pixelFormat: .rgba16Float, size: size, mipmapped: mipCount > 1)
        descriptor.mipmapLevelCount = mipCount
        descriptor.storageMode = storageMode
        // `.renderTarget` lets blit mipmap generation run on the environment cube; the compute
        // kernels need `.shaderWrite`, and sampling in both compute and the forward pass needs
        // `.shaderRead`.
        descriptor.usage = includeRenderTargetUsage ? [.shaderRead, .shaderWrite, .renderTarget] : [.shaderRead, .shaderWrite]
        return device.makeTexture(descriptor: descriptor)
    }

    private func makeBRDFLUTTexture() -> MTLTexture? {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rg16Float, width: brdfLUTSize, height: brdfLUTSize, mipmapped: false)
        descriptor.storageMode = .private
        descriptor.usage = [.shaderRead, .shaderWrite]
        return device.makeTexture(descriptor: descriptor)
    }

    private func mipLevels(for size: Int) -> Int {
        Int(floor(log2(Double(size)))) + 1
    }

    /// Dispatches a `size × size × 6` grid (one z-slice per cube face).
    private func dispatchCubeFaces(_ encoder: MTLComputeCommandEncoder,
                                   pipeline: MTLComputePipelineState,
                                   size: Int) {
        let width = pipeline.threadExecutionWidth
        let height = max(1, pipeline.maxTotalThreadsPerThreadgroup / width)
        let threadgroup = MTLSize(width: width, height: height, depth: 1)
        let grid = MTLSize(width: size, height: size, depth: 6)
        encoder.dispatchThreads(grid, threadsPerThreadgroup: threadgroup)
    }

    private func dispatch2D(_ encoder: MTLComputeCommandEncoder,
                            pipeline: MTLComputePipelineState,
                            width: Int,
                            height: Int) {
        let tgWidth = pipeline.threadExecutionWidth
        let tgHeight = max(1, pipeline.maxTotalThreadsPerThreadgroup / tgWidth)
        let threadgroup = MTLSize(width: tgWidth, height: tgHeight, depth: 1)
        encoder.dispatchThreads(MTLSize(width: width, height: height, depth: 1),
                                threadsPerThreadgroup: threadgroup)
    }
}
