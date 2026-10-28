// atomic-feature: path_tracing.temporal_reconstruction

import Metal

#if canImport(MetalFX)
import MetalFX
#endif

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
    var outputFormat: MTLPixelFormat
}

/// Wraps Apple's temporal scaler (`MTLFXTemporalScaler`): one pass reprojects the previous frame via the
/// motion-vector AOV, temporally integrates, and upscales low-res→native, using only color+depth+motion.
///
/// This stable path stays separate from ``MetalTemporalDenoisedUpscaler``. The neural variant previously
/// crashed inside MetalFX's private `brnetv3_*` / `BFNet` kernels on macOS 27 betas and is now available
/// only through an explicit experimental mode. Feeding this scaler a cleaner signal (more samples per
/// frame) is the main lever that keeps the plain reconstruction from smearing.
final class MetalTemporalUpscaler {
    private let device: MTLDevice
    private var key: MetalTemporalUpscalerKey?
    private var outputTexture: MTLTexture?
    /// History must be invalidated on the first encode and whenever the scaler is rebuilt (resolution /
    /// format change). The caller adds explicit camera-cut resets on top.
    private var historyNeedsReset = true

    #if canImport(MetalFX)
    private var scaler: (any MTLFXTemporalScaler)?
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

    /// Whether the device can run the temporal scaler at all (gates `.temporal` selection).
    static func supportsDevice(_ device: MTLDevice) -> Bool {
        #if canImport(MetalFX)
        return MTLFXTemporalScalerDescriptor.supportsDevice(device)
        #else
        return false
        #endif
    }

    /// Pure policy: temporal is valid in `.temporal` mode for any non-degenerate size where the output is
    /// at least the source (it temporally integrates even at 1:1, and upscales when output is larger).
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

    /// Encodes one temporal upscale. `colorTexture` is scene-linear HDR (`rgba16Float`) before the display transform,
    /// `depthTexture` the device-depth AOV, `motionTexture` the screen-space motion AOV (prev−cur pixels).
    /// `jitterOffset` is the current frame's sub-pixel jitter; `resetHistory` is true on a content cut.
    ///
    /// MetalFX input contract (checked against the macOS 27
    /// `MTLFXTemporalScaler.h`):
    /// - **Motion** (`motionVectorScale = (1,1)`): MetalFX expects each source-pixel motion vector to point
    ///   to that pixel's location in the *previous* frame, in Metal device coordinates (`(0,0)` = top-left).
    ///   Its spec example: an object moving down-right by 10px → motion `(-10,-10)`. The AOV writes exactly
    ///   `prevPixel − curPixel` in top-left-origin pixels → matches with scale `(1,1)`.
    /// - **Jitter** (`jitteredMotionVectorsEnabled = NO`, the default): MetalFX un-jitters the color itself
    ///   using `jitterOffset`, and assumes the motion vectors are jitter-free. The megakernel jitters the
    ///   *ray* (`tid + 0.5 + preview_pixel_jitter`) but computes motion from the *un-jittered* camera
    ///   matrices, so the MVs are jitter-free as required; `jitterOffset` is that same sub-pixel offset.
    /// - **Depth** (`depthReversed = false`): the depth AOV is `clip.z/clip.w` in `[0,1]` from the standard
    ///   right-handed projection (near = 0, far = 1) — not reverse-Z.
    /// - **Exposure**: scene-referred input (`preExposure = 1`); a 1×1 immutable exposure texture hints
    ///   at the final authored EV. The presentation draw applies the actual display transform.
    /// - **Reactive mask**: not wired (nil). Acceptable for the current scenes; a reactive mask would only
    ///   help fast-moving transparents/particles favour the current frame — a documented follow-up.
    func encode(
        colorTexture: MTLTexture,
        depthTexture: MTLTexture,
        motionTexture: MTLTexture,
        sourceWidth: Int,
        sourceHeight: Int,
        outputWidth: Int,
        outputHeight: Int,
        jitterOffset: SIMD2<Float>,
        motionVectorScale: SIMD2<Float>,
        resetHistory: Bool,
        depthReversed: Bool,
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
        guard MTLFXTemporalScalerDescriptor.supportsDevice(device),
              colorTexture.pixelFormat == .rgba16Float else {
            return nil
        }

        // MetalFX temporal supports at most 3x upscale per dimension (the runtime asserts beyond that).
        // Clamp the scaler's output to 3x the input; the presentation pass already scales an arbitrary
        // source to the drawable, so it covers any remaining ratio (the path-tracer preview commonly renders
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
            outputFormat: colorTexture.pixelFormat
        )
        guard let scaler = scaler(for: nextKey),
              Self.hasRequiredInputUsage(
                  colorTexture: colorTexture,
                  depthTexture: depthTexture,
                  motionTexture: motionTexture,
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
        scaler.outputTexture = outputTexture
        scaler.inputContentWidth = sourceWidth
        scaler.inputContentHeight = sourceHeight
        scaler.jitterOffsetX = jitterOffset.x
        scaler.jitterOffsetY = jitterOffset.y
        scaler.motionVectorScaleX = motionVectorScale.x
        scaler.motionVectorScaleY = motionVectorScale.y
        scaler.isDepthReversed = depthReversed
        scaler.reset = resetHistory || historyNeedsReset
        historyNeedsReset = false
        scaler.encode(commandBuffer: commandBuffer)
        return MetalTemporalUpscaledFrame(texture: outputTexture, width: scaledOutputWidth, height: scaledOutputHeight)
        #else
        return nil
        #endif
    }

    #if canImport(MetalFX)
    private static func hasRequiredInputUsage(
        colorTexture: MTLTexture,
        depthTexture: MTLTexture,
        motionTexture: MTLTexture,
        scaler: any MTLFXTemporalScaler
    ) -> Bool {
        colorTexture.usage.isSuperset(of: scaler.colorTextureUsage)
            && depthTexture.usage.isSuperset(of: scaler.depthTextureUsage)
            && motionTexture.usage.isSuperset(of: scaler.motionTextureUsage)
    }

    private func scaler(for nextKey: MetalTemporalUpscalerKey) -> (any MTLFXTemporalScaler)? {
        if key == nextKey, let scaler {
            return scaler
        }

        let descriptor = MTLFXTemporalScalerDescriptor()
        descriptor.colorTextureFormat = nextKey.colorFormat
        descriptor.depthTextureFormat = nextKey.depthFormat
        descriptor.motionTextureFormat = nextKey.motionFormat
        descriptor.outputTextureFormat = nextKey.outputFormat
        descriptor.inputWidth = nextKey.inputWidth
        descriptor.inputHeight = nextKey.inputHeight
        descriptor.outputWidth = nextKey.outputWidth
        descriptor.outputHeight = nextKey.outputHeight

        guard let newScaler = descriptor.makeTemporalScaler(device: device) else {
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
        scaler: any MTLFXTemporalScaler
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
