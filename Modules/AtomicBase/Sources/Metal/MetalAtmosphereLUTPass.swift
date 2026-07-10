import Metal
import simd

/// Builds the atmospheric **transmittance LUT** — per-(view-zenith cosine, altitude) extinction to the
/// top of the atmosphere — with a GPU compute pass. Revision-gated on optical parameters only: moving
/// the planet or changing exposure does not rebuild it. Consumed by the sky/scattering shader.
@MainActor
final class MetalAtmosphereLUTPass {
    /// Mirror of `AtmosphereLUTParams` in `Environment.metal`. Packed as `float4`s to avoid `float3`
    /// layout pitfalls; the stride must stay 64 bytes (asserted by `RendererAtmosphereTransmittanceLUTTests`).
    struct AtmosphereLUTParams {
        /// x = bottom radius, y = top radius, z = Rayleigh scale height, w = Mie scale height.
        var radiiAndScaleHeights: SIMD4<Float>
        /// rgb = Rayleigh scattering coefficient (per world unit), w = integration step count.
        var rayleighAndSteps: SIMD4<Float>
        /// x = Mie extinction (scattering + absorption), yzw reserved.
        var mie: SIMD4<Float>
        /// rgb = ozone-like absorption coefficient; w = atmosphere thickness.
        var ozone: SIMD4<Float>
    }

    /// LUT width — view-zenith cosine axis.
    static let width = 256
    /// LUT height — altitude axis (bottom → top radius).
    static let height = 64
    /// Ray-march samples per texel.
    static let integrationSteps = 40

    private let device: MTLDevice
    private var pipeline: MTLComputePipelineState?
    private var builtOpticalIdentity: AtmosphereOpticalIdentity?

    /// Cumulative number of compute builds. Exposed internally for cache-regression tests and stats.
    private(set) var buildCount = 0

    /// `rgba16Float` transmittance LUT (x = view-zenith cosine, y = altitude); nil before the first build.
    private(set) var transmittanceLUT: MTLTexture?

    init(device: MTLDevice) {
        self.device = device
    }

    func configure(library: MTLLibrary) throws {
        pipeline = try MetalPipelineFactory.makeComputePipelineState(
            device: device, library: library, function: "atmosphere_transmittance_lut")
    }

    /// Builds (or reuses) the transmittance LUT for `profile`. No-op when the profile is unchanged and
    /// a LUT already exists. Returns the LUT, or nil if the pipeline/texture could not be created.
    @discardableResult
    func build(profile: AtmosphereProfile, commandQueue: MTLCommandQueue) -> MTLTexture? {
        let opticalIdentity = AtmosphereOpticalIdentity(profile: profile)
        if builtOpticalIdentity == opticalIdentity, transmittanceLUT != nil { return transmittanceLUT }
        guard let pipeline else { return nil }

        guard let lut = transmittanceLUT ?? makeLUTTexture(),
              let commandBuffer = commandQueue.makeCommandBuffer(),
              let encoder = commandBuffer.makeComputeCommandEncoder() else { return nil }

        var params = Self.makeParams(profile: profile)
        encoder.setComputePipelineState(pipeline)
        encoder.setTexture(lut, index: 0)
        encoder.setBytes(&params, length: MemoryLayout<AtmosphereLUTParams>.stride, index: 0)
        let tgWidth = pipeline.threadExecutionWidth
        let tgHeight = max(1, pipeline.maxTotalThreadsPerThreadgroup / tgWidth)
        encoder.dispatchThreads(
            MTLSize(width: Self.width, height: Self.height, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tgWidth, height: tgHeight, depth: 1))
        encoder.endEncoding()
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()

        transmittanceLUT = lut
        builtOpticalIdentity = opticalIdentity
        buildCount += 1
        return lut
    }

    /// Drops the cached LUT so the next ``build(profile:commandQueue:)`` recomputes.
    func invalidate() {
        transmittanceLUT = nil
        builtOpticalIdentity = nil
    }

    static func makeParams(profile: AtmosphereProfile) -> AtmosphereLUTParams {
        AtmosphereLUTParams(
            radiiAndScaleHeights: SIMD4<Float>(
                profile.bottomRadius, profile.topRadius,
                profile.rayleighScaleHeight, profile.mieScaleHeight),
            rayleighAndSteps: SIMD4<Float>(
                profile.rayleighScattering.x, profile.rayleighScattering.y,
                profile.rayleighScattering.z, Float(integrationSteps)),
            mie: SIMD4<Float>(profile.mieScattering + profile.mieAbsorption, 0, 0, 0),
            ozone: SIMD4<Float>(
                profile.ozoneAbsorption.x, profile.ozoneAbsorption.y, profile.ozoneAbsorption.z,
                profile.topRadius - profile.bottomRadius))
    }

    private func makeLUTTexture() -> MTLTexture? {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba16Float, width: Self.width, height: Self.height, mipmapped: false)
        descriptor.storageMode = .shared
        descriptor.usage = [.shaderRead, .shaderWrite]
        return device.makeTexture(descriptor: descriptor)
    }
}
