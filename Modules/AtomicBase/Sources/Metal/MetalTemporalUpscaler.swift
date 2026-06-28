import Metal

#if canImport(MetalFX)
import MetalFX
#endif

@MainActor
struct MetalTemporalUpscaledFrame {
    var texture: MTLTexture
    var width: Int
    var height: Int
}

private struct MetalTemporalUpscalerKey: Equatable {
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

/// Wraps Apple's neural-denoised temporal scaler (`MTLFXTemporalDenoisedScaler`): one pass reprojects the
/// previous frame via the motion-vector AOV, **denoises** the noisy path-traced color in demodulated space
/// (using the normal + diffuse/specular-albedo G-buffer), and upscales low-res→native. This is the
/// ray-traced denoiser games use (DLSS Ray Reconstruction class); it supersedes hand-rolled temporal
/// accumulation / SVGF (per the GI design doc). Mirrors ``MetalSpatialUpscaler``: scaler + output texture
/// are cached by an input/output size+format key.
@MainActor
final class MetalTemporalUpscaler {
    private let device: MTLDevice
    private var key: MetalTemporalUpscalerKey?
    private var outputTexture: MTLTexture?
    /// History must be invalidated on the first encode and whenever the scaler is rebuilt (resolution /
    /// format change). The caller adds explicit camera-cut resets on top.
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

    /// Whether the device can run the denoised temporal scaler at all (gates `.temporal` selection).
    static func supportsDevice(_ device: MTLDevice) -> Bool {
        #if canImport(MetalFX)
        return MTLFXTemporalDenoisedScalerDescriptor.supportsDevice(device)
        #else
        return false
        #endif
    }

    /// Pure policy: temporal is valid in `.temporal` mode for any non-degenerate size where the output is
    /// at least the source (it denoises even at 1:1, and upscales when output is larger).
    static func shouldAttempt(
        mode: RendererUpscalerMode,
        sourceWidth: Int,
        sourceHeight: Int,
        outputWidth: Int,
        outputHeight: Int
    ) -> Bool {
        guard mode == .temporal,
              sourceWidth > 0,
              sourceHeight > 0,
              outputWidth > 0,
              outputHeight > 0 else {
            return false
        }
        return outputWidth >= sourceWidth && outputHeight >= sourceHeight
    }

    /// Encodes one denoised temporal upscale. `colorTexture` is the resolved HDR (`rgba16Float`) preview;
    /// the rest are the per-frame G-buffer AOVs (device depth, screen-space motion prev−cur, world normal,
    /// diffuse + specular albedo). `jitterOffset` is the frame's sub-pixel jitter; `resetHistory` true on a cut.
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
        mode: RendererUpscalerMode,
        commandBuffer: MTLCommandBuffer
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
              colorTexture.pixelFormat == .rgba16Float else {
            return nil
        }

        // MetalFX temporal supports at most 3x upscale per dimension (the runtime asserts beyond that).
        // Clamp the scaler's output to 3x the input; the presentation pass already scales an arbitrary
        // source to the drawable, so it covers any remaining ratio (the realistic preview commonly renders
        // well below 1/3 of a Retina drawable).
        let scaledOutputWidth = min(outputWidth, colorTexture.width * 3)
        let scaledOutputHeight = min(outputHeight, colorTexture.height * 3)

        let nextKey = MetalTemporalUpscalerKey(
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
              let outputTexture = outputTexture(for: nextKey, scaler: scaler) else {
            return nil
        }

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
        scaler.shouldResetHistory = resetHistory || historyNeedsReset
        historyNeedsReset = false
        scaler.encode(commandBuffer: commandBuffer)
        return MetalTemporalUpscaledFrame(texture: outputTexture, width: scaledOutputWidth, height: scaledOutputHeight)
        #else
        return nil
        #endif
    }

    #if canImport(MetalFX)
    private func scaler(for nextKey: MetalTemporalUpscalerKey) -> (any MTLFXTemporalDenoisedScaler)? {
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
        for key: MetalTemporalUpscalerKey,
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
