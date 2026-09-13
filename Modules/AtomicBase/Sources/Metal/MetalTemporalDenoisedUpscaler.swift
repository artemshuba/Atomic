import Metal
import simd

#if canImport(MetalFX)
import MetalFX
#endif

private struct MetalTemporalDenoisedUpscalerKey: Equatable {
    var inputWidth: Int
    var inputHeight: Int
    var outputWidth: Int
    var outputHeight: Int
    var colorFormat: MTLPixelFormat
    var depthFormat: MTLPixelFormat
    var motionFormat: MTLPixelFormat
    var normalFormat: MTLPixelFormat
    var diffuseAlbedoFormat: MTLPixelFormat
    var specularAlbedoFormat: MTLPixelFormat
    var roughnessFormat: MTLPixelFormat
    var outputFormat: MTLPixelFormat
}

/// Experimental wrapper around Apple's neural `MTLFXTemporalDenoisedScaler`.
///
/// The scaler consumes the path tracer's complete demodulation G-buffer and performs temporal
/// reprojection, neural denoising, and upscaling in one pass. Atomic keeps this separate from the
/// stable plain temporal wrapper so callers can explicitly opt in and fall back before encoding when
/// the neural scaler is unsupported or cannot be created. A GPU fault inside MetalFX after encoding
/// cannot be recovered by Atomic.
///
/// The live driver supplies scene-linear HDR and applies the display transform after reconstruction.
/// This remains experimental: optional transparency, specular-distance and denoise-strength inputs
/// are not wired, and primary-surface motion cannot describe all refracted/reflected features.
final class MetalTemporalDenoisedUpscaler {
    private let device: MTLDevice
    private var key: MetalTemporalDenoisedUpscalerKey?
    private var outputTexture: MTLTexture?
    private var historyNeedsReset = true

    #if canImport(MetalFX)
    private var scaler: (any MTLFXTemporalDenoisedScaler)?
    #endif

    init(device: MTLDevice) {
        self.device = device
    }

    func reset() {
        key = nil
        outputTexture = nil
        historyNeedsReset = true
        #if canImport(MetalFX)
        scaler = nil
        #endif
    }

    static func supportsDevice(_ device: MTLDevice) -> Bool {
        #if canImport(MetalFX)
        return MTLFXTemporalDenoisedScalerDescriptor.supportsDevice(device)
        #else
        return false
        #endif
    }

    static func shouldAttempt(
        mode: RendererUpscalerMode,
        sourceWidth: Int,
        sourceHeight: Int,
        outputWidth: Int,
        outputHeight: Int
    ) -> Bool {
        guard mode == .temporalDenoised,
              sourceWidth > 0,
              sourceHeight > 0,
              outputWidth > 0,
              outputHeight > 0 else {
            return false
        }
        return outputWidth >= sourceWidth && outputHeight >= sourceHeight
    }

    func encode(
        colorTexture: MTLTexture,
        depthTexture: MTLTexture,
        motionTexture: MTLTexture,
        normalTexture: MTLTexture,
        diffuseAlbedoTexture: MTLTexture,
        specularAlbedoTexture: MTLTexture,
        roughnessTexture: MTLTexture,
        sourceWidth: Int,
        sourceHeight: Int,
        outputWidth: Int,
        outputHeight: Int,
        jitterOffset: SIMD2<Float>,
        motionVectorScale: SIMD2<Float>,
        resetHistory: Bool,
        depthReversed: Bool,
        worldToViewMatrix: simd_float4x4,
        viewToClipMatrix: simd_float4x4,
        mode: RendererUpscalerMode,
        commandBuffer: MTLCommandBuffer,
        exposureTexture: MTLTexture? = nil
    ) -> MetalTemporalUpscaledFrame? {
        guard Self.shouldAttempt(
            mode: mode,
            sourceWidth: sourceWidth,
            sourceHeight: sourceHeight,
            outputWidth: outputWidth,
            outputHeight: outputHeight
        ) else {
            return nil
        }

        #if canImport(MetalFX)
        guard MTLFXTemporalDenoisedScalerDescriptor.supportsDevice(device),
              sourceWidth == colorTexture.width,
              sourceHeight == colorTexture.height,
              Self.hasRequiredInputContract(
                  colorTexture: colorTexture,
                  depthTexture: depthTexture,
                  motionTexture: motionTexture,
                  normalTexture: normalTexture,
                  diffuseAlbedoTexture: diffuseAlbedoTexture,
                  specularAlbedoTexture: specularAlbedoTexture,
                  roughnessTexture: roughnessTexture
              ) else {
            return nil
        }

        let scaledOutputWidth = min(outputWidth, colorTexture.width * 3)
        let scaledOutputHeight = min(outputHeight, colorTexture.height * 3)
        let nextKey = MetalTemporalDenoisedUpscalerKey(
            inputWidth: colorTexture.width,
            inputHeight: colorTexture.height,
            outputWidth: scaledOutputWidth,
            outputHeight: scaledOutputHeight,
            colorFormat: colorTexture.pixelFormat,
            depthFormat: depthTexture.pixelFormat,
            motionFormat: motionTexture.pixelFormat,
            normalFormat: normalTexture.pixelFormat,
            diffuseAlbedoFormat: diffuseAlbedoTexture.pixelFormat,
            specularAlbedoFormat: specularAlbedoTexture.pixelFormat,
            roughnessFormat: roughnessTexture.pixelFormat,
            outputFormat: colorTexture.pixelFormat
        )
        guard let scaler = scaler(for: nextKey),
              Self.hasRequiredInputUsage(
                  colorTexture: colorTexture,
                  depthTexture: depthTexture,
                  motionTexture: motionTexture,
                  normalTexture: normalTexture,
                  diffuseAlbedoTexture: diffuseAlbedoTexture,
                  specularAlbedoTexture: specularAlbedoTexture,
                  roughnessTexture: roughnessTexture,
                  scaler: scaler
              ),
              let outputTexture = outputTexture(for: nextKey, scaler: scaler) else {
            return nil
        }

        scaler.exposureTexture = exposureTexture
        scaler.preExposure = 1
        scaler.colorTexture = colorTexture
        scaler.depthTexture = depthTexture
        scaler.motionTexture = motionTexture
        scaler.normalTexture = normalTexture
        scaler.diffuseAlbedoTexture = diffuseAlbedoTexture
        scaler.specularAlbedoTexture = specularAlbedoTexture
        scaler.roughnessTexture = roughnessTexture
        scaler.outputTexture = outputTexture
        scaler.jitterOffsetX = jitterOffset.x
        scaler.jitterOffsetY = jitterOffset.y
        scaler.motionVectorScaleX = motionVectorScale.x
        scaler.motionVectorScaleY = motionVectorScale.y
        scaler.isDepthReversed = depthReversed
        scaler.worldToViewMatrix = worldToViewMatrix
        scaler.viewToClipMatrix = viewToClipMatrix
        scaler.shouldResetHistory = resetHistory || historyNeedsReset
        historyNeedsReset = false
        scaler.encode(commandBuffer: commandBuffer)
        return MetalTemporalUpscaledFrame(
            texture: outputTexture,
            width: scaledOutputWidth,
            height: scaledOutputHeight
        )
        #else
        return nil
        #endif
    }

    #if canImport(MetalFX)
    private static func hasRequiredInputContract(
        colorTexture: MTLTexture,
        depthTexture: MTLTexture,
        motionTexture: MTLTexture,
        normalTexture: MTLTexture,
        diffuseAlbedoTexture: MTLTexture,
        specularAlbedoTexture: MTLTexture,
        roughnessTexture: MTLTexture
    ) -> Bool {
        let width = colorTexture.width
        let height = colorTexture.height
        guard depthTexture.width == width,
              depthTexture.height == height,
              motionTexture.width == width,
              motionTexture.height == height,
              normalTexture.width == width,
              normalTexture.height == height,
              diffuseAlbedoTexture.width == width,
              diffuseAlbedoTexture.height == height,
              specularAlbedoTexture.width == width,
              specularAlbedoTexture.height == height,
              roughnessTexture.width == width,
              roughnessTexture.height == height else {
            return false
        }
        return colorTexture.pixelFormat == .rgba16Float
            && depthTexture.pixelFormat == .r32Float
            && motionTexture.pixelFormat == .rg16Float
            && normalTexture.pixelFormat == .rgba32Float
            && diffuseAlbedoTexture.pixelFormat == .rgba16Float
            && specularAlbedoTexture.pixelFormat == .rgba16Float
            && roughnessTexture.pixelFormat == .r16Float
    }

    /// MetalFX publishes the minimum usage flags for every scaler instance. Format/size agreement
    /// alone is insufficient: handing MetalFX a texture that lacks one of these bits is outside the
    /// API contract and may fault after encode, where Atomic can no longer recover to plain temporal.
    private static func hasRequiredInputUsage(
        colorTexture: MTLTexture,
        depthTexture: MTLTexture,
        motionTexture: MTLTexture,
        normalTexture: MTLTexture,
        diffuseAlbedoTexture: MTLTexture,
        specularAlbedoTexture: MTLTexture,
        roughnessTexture: MTLTexture,
        scaler: any MTLFXTemporalDenoisedScaler
    ) -> Bool {
        colorTexture.usage.isSuperset(of: scaler.colorTextureUsage)
            && depthTexture.usage.isSuperset(of: scaler.depthTextureUsage)
            && motionTexture.usage.isSuperset(of: scaler.motionTextureUsage)
            && normalTexture.usage.isSuperset(of: scaler.normalTextureUsage)
            && diffuseAlbedoTexture.usage.isSuperset(of: scaler.diffuseAlbedoTextureUsage)
            && specularAlbedoTexture.usage.isSuperset(of: scaler.specularAlbedoTextureUsage)
            && roughnessTexture.usage.isSuperset(of: scaler.roughnessTextureUsage)
    }

    private func scaler(
        for nextKey: MetalTemporalDenoisedUpscalerKey
    ) -> (any MTLFXTemporalDenoisedScaler)? {
        if key == nextKey, let scaler {
            return scaler
        }

        let descriptor = MTLFXTemporalDenoisedScalerDescriptor()
        descriptor.colorTextureFormat = nextKey.colorFormat
        descriptor.depthTextureFormat = nextKey.depthFormat
        descriptor.motionTextureFormat = nextKey.motionFormat
        descriptor.normalTextureFormat = nextKey.normalFormat
        descriptor.diffuseAlbedoTextureFormat = nextKey.diffuseAlbedoFormat
        descriptor.specularAlbedoTextureFormat = nextKey.specularAlbedoFormat
        descriptor.roughnessTextureFormat = nextKey.roughnessFormat
        descriptor.outputTextureFormat = nextKey.outputFormat
        descriptor.inputWidth = nextKey.inputWidth
        descriptor.inputHeight = nextKey.inputHeight
        descriptor.outputWidth = nextKey.outputWidth
        descriptor.outputHeight = nextKey.outputHeight
        // Keep the historical asynchronous initialization path under test: the macOS 27 beta crash
        // happened inside MetalFX's neural pipeline setup, so making this synchronous would weaken
        // the editor canary rather than merely changing scheduling.
        descriptor.requiresSynchronousInitialization = false
        descriptor.isAutoExposureEnabled = false
        descriptor.isReactiveMaskTextureEnabled = false
        descriptor.isSpecularHitDistanceTextureEnabled = false
        descriptor.isDenoiseStrengthMaskTextureEnabled = false
        descriptor.isTransparencyOverlayTextureEnabled = false

        guard let newScaler = descriptor.makeTemporalDenoisedScaler(device: device) else {
            reset()
            return nil
        }

        key = nextKey
        scaler = newScaler
        outputTexture = nil
        historyNeedsReset = true
        return newScaler
    }

    private func outputTexture(
        for key: MetalTemporalDenoisedUpscalerKey,
        scaler: any MTLFXTemporalDenoisedScaler
    ) -> MTLTexture? {
        if let outputTexture,
           outputTexture.width == key.outputWidth,
           outputTexture.height == key.outputHeight,
           outputTexture.pixelFormat == key.outputFormat {
            return outputTexture
        }

        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: key.outputFormat,
            width: key.outputWidth,
            height: key.outputHeight,
            mipmapped: false
        )
        descriptor.storageMode = .private
        var usage: MTLTextureUsage = [.shaderRead]
        usage.formUnion(scaler.outputTextureUsage)
        descriptor.usage = usage
        outputTexture = device.makeTexture(descriptor: descriptor)
        return outputTexture
    }
    #endif
}
