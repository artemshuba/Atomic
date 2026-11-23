import Metal
import simd

/// Per-planet atmosphere precomputation. Optical LUTs are cached by coefficients only; view LUTs are
/// cached by quantized planet-relative camera altitude and Sun zenith, never world translation or light
/// intensity. All radiance LUTs are normalized for a unit white Sun and are tinted at composition time.
@MainActor
final class MetalAtmosphereLUTPass {
    /// The pass's pipelines, made on any thread.
    nonisolated struct Pipelines: Sendable {
        let transmittance: MTLComputePipelineState
        let multipleScattering: MTLComputePipelineState
        let skyView: MTLComputePipelineState
        let aerialPerspective: MTLComputePipelineState

        init(device: MTLDevice, library: MTLLibrary) throws {
            transmittance = try MetalPipelineFactory.makeComputePipelineState(
                device: device, library: library, function: "atmosphere_transmittance_lut")
            multipleScattering = try MetalPipelineFactory.makeComputePipelineState(
                device: device, library: library, function: "atmosphere_multiple_scattering_lut")
            skyView = try MetalPipelineFactory.makeComputePipelineState(
                device: device, library: library, function: "atmosphere_sky_view_lut")
            aerialPerspective = try MetalPipelineFactory.makeComputePipelineState(
                device: device, library: library, function: "atmosphere_aerial_perspective_lut")
        }
    }

    /// Mirror of `AtmosphereLUTParams` in `Environment.metal` (`float4 × 4`).
    struct AtmosphereLUTParams {
        var radiiAndScaleHeights: SIMD4<Float>
        var rayleighAndSteps: SIMD4<Float>
        var mie: SIMD4<Float>
        var ozone: SIMD4<Float>
    }

    /// Mirror of `AtmosphereScatteringParams` in `Environment.metal` (`float4 × 6`).
    struct AtmosphereScatteringParams {
        var radiiAndScaleHeights: SIMD4<Float>
        var rayleighAndSteps: SIMD4<Float>
        /// x=scattering, y=extinction, z=anisotropy, w=integration steps.
        var mie: SIMD4<Float>
        /// rgb=absorption, w=atmosphere thickness.
        var ozone: SIMD4<Float>
        /// rgb=linear ground albedo.
        var groundAlbedo: SIMD4<Float>
        /// x=canonical camera radius, y=Sun zenith cosine.
        var view: SIMD4<Float>
    }

    /// Quantized camera/Sun view key for the sky-view + aerial LUTs. `internal` (not `private`) only so
    /// the altitude-clamp policy in ``makeViewIdentity(profile:cameraPosition:sunDirection:)`` is unit
    /// testable, matching how ``makeParams(profile:)`` exposes its layout helper.
    struct ViewIdentity: Equatable {
        var optical: AtmosphereOpticalIdentity
        var altitudeBin: Int
        var sunZenithBin: Int
    }

    static let width = 256
    static let height = 64
    static let integrationSteps = 40
    static let multipleScatteringWidth = 32
    static let multipleScatteringHeight = 32
    static let skyViewWidth = 192
    static let skyViewHeight = 108
    static let aerialWidth = 32
    static let aerialHeight = 32
    static let aerialDepth = 16
    static let scatteringSteps = 24

    private let device: MTLDevice
    private var transmittancePipeline: MTLComputePipelineState?
    private var multipleScatteringPipeline: MTLComputePipelineState?
    private var skyViewPipeline: MTLComputePipelineState?
    private var aerialPerspectivePipeline: MTLComputePipelineState?
    private var builtOpticalIdentity: AtmosphereOpticalIdentity?
    private var builtViewIdentity: ViewIdentity?

    private(set) var buildCount = 0
    private(set) var viewBuildCount = 0
    private(set) var transmittanceLUT: MTLTexture?
    private(set) var multipleScatteringLUT: MTLTexture?
    private(set) var skyViewLUT: MTLTexture?
    private(set) var aerialRadianceLUT: MTLTexture?
    private(set) var aerialTransmittanceLUT: MTLTexture?

    init(device: MTLDevice) {
        self.device = device
    }

    func configure(library: MTLLibrary) throws {
        adopt(try Pipelines(device: device, library: library))
    }

    /// Takes over pipelines made away from the main actor.
    func adopt(_ pipelines: Pipelines) {
        transmittancePipeline = pipelines.transmittance
        multipleScatteringPipeline = pipelines.multipleScattering
        skyViewPipeline = pipelines.skyView
        aerialPerspectivePipeline = pipelines.aerialPerspective
    }

    /// Builds the view-independent transmittance and multiple-scattering LUTs.
    @discardableResult
    func build(profile: AtmosphereProfile, commandQueue: MTLCommandQueue) -> MTLTexture? {
        let opticalIdentity = AtmosphereOpticalIdentity(profile: profile)
        if builtOpticalIdentity == opticalIdentity,
           transmittanceLUT != nil, multipleScatteringLUT != nil {
            return transmittanceLUT
        }
        guard let transmittancePipeline, let multipleScatteringPipeline,
              let transmittance = transmittanceLUT ?? make2DTexture(
                width: Self.width, height: Self.height, label: "Atmosphere Transmittance LUT"),
              let multipleScattering = multipleScatteringLUT ?? make2DTexture(
                width: Self.multipleScatteringWidth,
                height: Self.multipleScatteringHeight,
                label: "Atmosphere Multiple Scattering LUT"),
              let commandBuffer = commandQueue.makeCommandBuffer() else { return nil }

        var transmittanceParams = Self.makeParams(profile: profile)
        guard encode2D(
            pipeline: transmittancePipeline,
            output: transmittance,
            input: nil,
            params: &transmittanceParams,
            commandBuffer: commandBuffer
        ) else { return nil }

        var scatteringParams = Self.makeScatteringParams(
            profile: profile,
            cameraRadius: profile.bottomRadius,
            sunZenithCosine: 1)
        guard encode2D(
            pipeline: multipleScatteringPipeline,
            output: multipleScattering,
            input: transmittance,
            params: &scatteringParams,
            commandBuffer: commandBuffer
        ) else { return nil }

        transmittanceLUT = transmittance
        multipleScatteringLUT = multipleScattering
        builtOpticalIdentity = opticalIdentity
        builtViewIdentity = nil
        buildCount += 1
        // The render command buffer is submitted to the same queue after this one, so GPU ordering
        // makes the LUT visible without blocking the main actor on `waitUntilCompleted()`.
        commandBuffer.commit()
        return transmittance
    }

    /// Builds camera/Sun-relative sky-view and aerial-perspective LUTs after the optical set is ready.
    @discardableResult
    func buildView(
        profile: AtmosphereProfile,
        cameraPosition: Vector3,
        sunDirection: Vector3,
        commandQueue: MTLCommandQueue
    ) -> Bool {
        guard build(profile: profile, commandQueue: commandQueue) != nil,
              let transmittanceLUT, let multipleScatteringLUT,
              let skyViewPipeline, let aerialPerspectivePipeline else { return false }

        let identity = Self.makeViewIdentity(
            profile: profile, cameraPosition: cameraPosition, sunDirection: sunDirection)
        if builtViewIdentity == identity,
           skyViewLUT != nil, aerialRadianceLUT != nil, aerialTransmittanceLUT != nil {
            return true
        }

        guard let skyView = skyViewLUT ?? make2DTexture(
                width: Self.skyViewWidth, height: Self.skyViewHeight, label: "Atmosphere Sky View LUT"),
              let aerialRadiance = aerialRadianceLUT ?? make3DTexture(label: "Atmosphere Aerial Radiance LUT"),
              let aerialTransmittance = aerialTransmittanceLUT
                ?? make3DTexture(label: "Atmosphere Aerial Transmittance LUT"),
              let commandBuffer = commandQueue.makeCommandBuffer() else { return false }

        let view = Self.quantizedView(profile: profile, identity: identity)
        var params = Self.makeScatteringParams(
            profile: profile,
            cameraRadius: view.cameraRadius,
            sunZenithCosine: view.sunZenithCosine)
        guard encode2D(
            pipeline: skyViewPipeline,
            output: skyView,
            input: transmittanceLUT,
            secondaryInput: multipleScatteringLUT,
            params: &params,
            commandBuffer: commandBuffer
        ), encode3D(
            pipeline: aerialPerspectivePipeline,
            radiance: aerialRadiance,
            transmittance: aerialTransmittance,
            transmittanceInput: transmittanceLUT,
            multipleScatteringInput: multipleScatteringLUT,
            params: &params,
            commandBuffer: commandBuffer
        ) else { return false }

        skyViewLUT = skyView
        aerialRadianceLUT = aerialRadiance
        aerialTransmittanceLUT = aerialTransmittance
        builtViewIdentity = identity
        viewBuildCount += 1
        // Same-queue submission orders this compute before the consuming render; no CPU/GPU rendezvous.
        commandBuffer.commit()
        return true
    }

    func invalidate() {
        transmittanceLUT = nil
        multipleScatteringLUT = nil
        skyViewLUT = nil
        aerialRadianceLUT = nil
        aerialTransmittanceLUT = nil
        builtOpticalIdentity = nil
        builtViewIdentity = nil
    }

    static func makeParams(profile: AtmosphereProfile) -> AtmosphereLUTParams {
        let profile = profile.sanitized()
        return AtmosphereLUTParams(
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

    static func makeScatteringParams(
        profile: AtmosphereProfile,
        cameraRadius: Float,
        sunZenithCosine: Float
    ) -> AtmosphereScatteringParams {
        let profile = profile.sanitized()
        return AtmosphereScatteringParams(
            radiiAndScaleHeights: SIMD4<Float>(
                profile.bottomRadius, profile.topRadius,
                profile.rayleighScaleHeight, profile.mieScaleHeight),
            rayleighAndSteps: SIMD4<Float>(
                profile.rayleighScattering.x, profile.rayleighScattering.y,
                profile.rayleighScattering.z, Float(scatteringSteps)),
            mie: SIMD4<Float>(
                profile.mieScattering, profile.mieScattering + profile.mieAbsorption,
                profile.mieAnisotropy, Float(scatteringSteps)),
            ozone: SIMD4<Float>(
                profile.ozoneAbsorption.x, profile.ozoneAbsorption.y, profile.ozoneAbsorption.z,
                profile.topRadius - profile.bottomRadius),
            groundAlbedo: SIMD4<Float>(
                profile.groundAlbedo.x, profile.groundAlbedo.y, profile.groundAlbedo.z, 0),
            view: SIMD4<Float>(cameraRadius, max(-1, min(1, sunZenithCosine)), 0, 0))
    }

    /// Quantizes the planet-relative camera altitude and Sun-zenith into the sky-view/aerial LUT cache
    /// key. `internal` for `@testable` access to the exo-camera clamp policy below.
    static func makeViewIdentity(
        profile: AtmosphereProfile,
        cameraPosition: Vector3,
        sunDirection: Vector3
    ) -> ViewIdentity {
        let profile = profile.sanitized()
        let relativeCamera = cameraPosition - profile.planetCenter
        let cameraRadius = relativeCamera.length()
        let up = cameraRadius > 1e-6 ? relativeCamera / cameraRadius : Vector3(0, 1, 0)
        let normalizedSun = sunDirection.length() > 1e-6 ? sunDirection.normalized() : Vector3(0, 1, 0)
        let thickness = max(profile.topRadius - profile.bottomRadius, 1e-4)
        // Clamp the altitude fraction to the shell [bottom, top] before binning into 0...256. An
        // exo-atmospheric camera (e.g. planet-from-orbit at several planet radii) otherwise yields bins
        // in the tens of thousands, so every ~thickness/256 of altitude change flips the identity and
        // re-bakes the sky-view + two aerial 3D LUTs while the camera zooms — wasted per-frame work for
        // LUTs a space camera must not sample anyway (the froxel parameterization is endo-atmospheric;
        // the aerial shader delegates exo cameras to the per-sample integrator). Clamping first also
        // keeps the Int conversion in range for arbitrarily distant cameras. Via `quantizedView` this
        // pins the baked camera radius to at most `topRadius`; inside the shell the bin still tracks
        // altitude so endo cameras vary as before.
        let altitudeFraction = min(1, max(0, (cameraRadius - profile.bottomRadius) / thickness))
        let coreOnlyExoCamera = cameraRadius >= profile.topRadius * 1.15
        // Above the LUT->inline blend band both sky and aerial perspective use their per-ray integrators.
        // The view LUTs are therefore invisible there. Pin Sun zenith as well as altitude to one canonical
        // identity so orbiting around the planet cannot re-dispatch the 2D sky LUT plus both 3D aerial LUTs
        // on every quantized camera-up change. Inside the blend band the live Sun zenith remains part of the
        // key because the LUT still contributes to the image.
        let sunZenithCosine = coreOnlyExoCamera
            ? Float.zero
            : max(-1, min(1, Vector3.dot(up, normalizedSun)))
        return ViewIdentity(
            optical: AtmosphereOpticalIdentity(profile: profile),
            altitudeBin: Int((altitudeFraction * 256).rounded()),
            sunZenithBin: Int((sunZenithCosine * 512).rounded()))
    }

    private static func quantizedView(
        profile: AtmosphereProfile,
        identity: ViewIdentity
    ) -> (cameraRadius: Float, sunZenithCosine: Float) {
        let thickness = max(profile.topRadius - profile.bottomRadius, 1e-4)
        return (
            profile.bottomRadius + Float(identity.altitudeBin) * thickness / 256,
            max(-1, min(1, Float(identity.sunZenithBin) / 512))
        )
    }

    private func encode2D<Params>(
        pipeline: MTLComputePipelineState,
        output: MTLTexture,
        input: MTLTexture?,
        secondaryInput: MTLTexture? = nil,
        params: inout Params,
        commandBuffer: MTLCommandBuffer
    ) -> Bool {
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return false }
        encoder.setComputePipelineState(pipeline)
        encoder.setTexture(output, index: 0)
        encoder.setTexture(input, index: 1)
        encoder.setTexture(secondaryInput, index: 2)
        withUnsafeBytes(of: &params) { bytes in
            encoder.setBytes(bytes.baseAddress!, length: bytes.count, index: 0)
        }
        dispatch(pipeline: pipeline, width: output.width, height: output.height, depth: 1, encoder: encoder)
        encoder.endEncoding()
        return true
    }

    private func encode3D<Params>(
        pipeline: MTLComputePipelineState,
        radiance: MTLTexture,
        transmittance: MTLTexture,
        transmittanceInput: MTLTexture,
        multipleScatteringInput: MTLTexture,
        params: inout Params,
        commandBuffer: MTLCommandBuffer
    ) -> Bool {
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return false }
        encoder.setComputePipelineState(pipeline)
        encoder.setTexture(radiance, index: 0)
        encoder.setTexture(transmittance, index: 1)
        encoder.setTexture(transmittanceInput, index: 2)
        encoder.setTexture(multipleScatteringInput, index: 3)
        withUnsafeBytes(of: &params) { bytes in
            encoder.setBytes(bytes.baseAddress!, length: bytes.count, index: 0)
        }
        dispatch(
            pipeline: pipeline,
            width: radiance.width,
            height: radiance.height,
            depth: radiance.depth,
            encoder: encoder)
        encoder.endEncoding()
        return true
    }

    private func dispatch(
        pipeline: MTLComputePipelineState,
        width: Int,
        height: Int,
        depth: Int,
        encoder: MTLComputeCommandEncoder
    ) {
        let threadWidth = pipeline.threadExecutionWidth
        let threadHeight = max(1, min(8, pipeline.maxTotalThreadsPerThreadgroup / threadWidth))
        encoder.dispatchThreads(
            MTLSize(width: width, height: height, depth: depth),
            threadsPerThreadgroup: MTLSize(width: threadWidth, height: threadHeight, depth: 1))
    }

    private func make2DTexture(width: Int, height: Int, label: String) -> MTLTexture? {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba16Float, width: width, height: height, mipmapped: false)
        descriptor.storageMode = .shared
        descriptor.usage = [.shaderRead, .shaderWrite]
        let texture = device.makeTexture(descriptor: descriptor)
        texture?.label = label
        return texture
    }

    private func make3DTexture(label: String) -> MTLTexture? {
        let descriptor = MTLTextureDescriptor()
        descriptor.textureType = .type3D
        descriptor.pixelFormat = .rgba16Float
        descriptor.width = Self.aerialWidth
        descriptor.height = Self.aerialHeight
        descriptor.depth = Self.aerialDepth
        descriptor.mipmapLevelCount = 1
        descriptor.storageMode = .shared
        descriptor.usage = [.shaderRead, .shaderWrite]
        let texture = device.makeTexture(descriptor: descriptor)
        texture?.label = label
        return texture
    }
}
