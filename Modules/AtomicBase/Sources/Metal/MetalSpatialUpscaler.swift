import Metal

#if canImport(MetalFX)
import MetalFX
#endif

@MainActor
struct MetalSpatialUpscaledFrame {
    var texture: MTLTexture
    var width: Int
    var height: Int
}

private struct MetalSpatialUpscalerKey: Equatable {
    var inputWidth: Int
    var inputHeight: Int
    var outputWidth: Int
    var outputHeight: Int
    var inputFormat: MTLPixelFormat
    var outputFormat: MTLPixelFormat
}

@MainActor
final class MetalSpatialUpscaler {
    private let device: MTLDevice
    private var key: MetalSpatialUpscalerKey?
    private var outputTexture: MTLTexture?

    #if canImport(MetalFX)
    private var scaler: (any MTLFXSpatialScaler)?
    #endif

    init(device: MTLDevice) {
        self.device = device
    }

    func reset() {
        key = nil
        outputTexture = nil
        #if canImport(MetalFX)
        scaler = nil
        #endif
    }

    func encodeSpatialUpscale(
        sourceTexture: MTLTexture,
        sourceWidth: Int,
        sourceHeight: Int,
        outputWidth: Int,
        outputHeight: Int,
        mode: RendererUpscalerMode,
        commandBuffer: MTLCommandBuffer
    ) -> MetalSpatialUpscaledFrame? {
        guard Self.shouldAttempt(
            mode: mode,
            sourceWidth: sourceWidth,
            sourceHeight: sourceHeight,
            outputWidth: outputWidth,
            outputHeight: outputHeight
        ) else {
            return nil
        }
        guard Self.canEncodeCurrentPreviewSpatialUpscale else {
            return nil
        }

        #if canImport(MetalFX)
        guard MTLFXSpatialScalerDescriptor.supportsDevice(device),
              sourceTexture.pixelFormat == .rgba16Float else {
            return nil
        }

        let outputFormat = sourceTexture.pixelFormat
        let nextKey = MetalSpatialUpscalerKey(
            inputWidth: sourceTexture.width,
            inputHeight: sourceTexture.height,
            outputWidth: outputWidth,
            outputHeight: outputHeight,
            inputFormat: sourceTexture.pixelFormat,
            outputFormat: outputFormat
        )
        guard let scaler = scaler(for: nextKey),
              let outputTexture = outputTexture(for: nextKey, scaler: scaler) else {
            return nil
        }

        scaler.colorTexture = sourceTexture
        scaler.inputContentWidth = sourceWidth
        scaler.inputContentHeight = sourceHeight
        scaler.outputTexture = outputTexture
        scaler.encode(commandBuffer: commandBuffer)
        return MetalSpatialUpscaledFrame(texture: outputTexture, width: outputWidth, height: outputHeight)
        #else
        return nil
        #endif
    }

    static func shouldAttempt(
        mode: RendererUpscalerMode,
        sourceWidth: Int,
        sourceHeight: Int,
        outputWidth: Int,
        outputHeight: Int
    ) -> Bool {
        guard mode == .spatial,
              sourceWidth > 0,
              sourceHeight > 0,
              outputWidth > 0,
              outputHeight > 0 else {
            return false
        }

        return outputWidth > sourceWidth || outputHeight > sourceHeight
    }

    static var canEncodeCurrentPreviewSpatialUpscale: Bool {
        // Kill switch for the MetalFX spatial encode, kept so we can disable it again if a runtime
        // surfaces a problem on a given OS/GPU. A *spatial* scaler (`MTLFXSpatialScaler`) takes only
        // color in / color out and has no motion-vector input — the earlier "needs a motion texture"
        // assertion was a misdiagnosis — so the encode is safe once `supportsDevice` and the
        // `rgba16Float` color-format guards below pass. Motion vectors are the temporal scaler's input.
        true
    }

    #if canImport(MetalFX)
    private func scaler(for nextKey: MetalSpatialUpscalerKey) -> (any MTLFXSpatialScaler)? {
        if key == nextKey, let scaler {
            return scaler
        }

        let descriptor = MTLFXSpatialScalerDescriptor()
        descriptor.colorTextureFormat = nextKey.inputFormat
        descriptor.outputTextureFormat = nextKey.outputFormat
        descriptor.inputWidth = nextKey.inputWidth
        descriptor.inputHeight = nextKey.inputHeight
        descriptor.outputWidth = nextKey.outputWidth
        descriptor.outputHeight = nextKey.outputHeight
        descriptor.colorProcessingMode = .hdr

        guard let newScaler = descriptor.makeSpatialScaler(device: device) else {
            reset()
            return nil
        }

        key = nextKey
        scaler = newScaler
        outputTexture = nil
        return newScaler
    }

    private func outputTexture(
        for key: MetalSpatialUpscalerKey,
        scaler: any MTLFXSpatialScaler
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
