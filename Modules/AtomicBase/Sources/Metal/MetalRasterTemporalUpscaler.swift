// atomic-feature: environment.raster_resolution_scale

import Metal

#if canImport(MetalFX)
import MetalFX
#endif

/// Rebuilds a raster frame at the view's full size with MetalFX, out of what the last frames showed between its pixels
/// (``RendererRasterUpscaling/temporal``). A frame drawn at that size already comes out anti-aliased.
///
/// The input is the frame before the temporal resolve, which smooths away the very detail this gathers, but after the
/// view transform, so a highlight weighs no more than it shows.
///
/// A busy view lowers its resolution further in steps (``MetalRenderer/adaptsRasterResolution``). MetalFX is made for
/// one size and starts over with another, so such a frame is laid into the corner of textures of the size at rest.
///
/// - Important: Used by the render worker alone, one frame after another.
final class MetalRasterTemporalUpscaler {
    /// One frame to rebuild.
    struct Frame {
        /// Display-referred linear color, `rgba16Float`, drawn with a jittered projection.
        let color: MTLTexture
        let depth: MTLTexture
        /// Pixels from where a surface is to where it was, without the jitter.
        let motion: MTLTexture
        /// How far the projection moved the picture, pixels.
        let jitter: SIMD2<Float>
    }

    /// What the scaler is made for.
    struct Key: Equatable {
        /// The size the view is drawn at while it rests, pixels: a frame's or larger.
        var inputWidth: Int
        var inputHeight: Int
        var outputWidth: Int
        var outputHeight: Int
        var depthFormat: MTLPixelFormat
        var motionFormat: MTLPixelFormat
    }

    /// The least share of the output a frame can be rebuilt from, along each side.
    static let minimumScale: Float = 1 / 3
    static let colorFormat: MTLPixelFormat = .rgba16Float
    /// Jitter offsets a pixel of the output needs, as many as native anti-aliasing takes.
    private static let jitterPhasesPerPixel: Float = 8

    private let device: MTLDevice
    private var key: Key?
    private var output: MTLTexture?
    /// Where a frame below the resting size is laid: color, depth and motion.
    private var padded: [MTLTexture] = []
    private var needsReset = true

    #if canImport(MetalFX)
    private var scaler: (any MTLFXTemporalScaler)?
    #endif

    init(device: MTLDevice) {
        self.device = device
    }

    static func supports(_ device: MTLDevice) -> Bool {
        #if canImport(MetalFX)
        MTLFXTemporalScalerDescriptor.supportsDevice(device)
        #else
        false
        #endif
    }

    /// Frames per cycle of the jitter for a view drawn at `scale` of its size: the smaller, the more positions it takes
    /// to see every pixel of the output.
    static func jitterSequenceLength(scale: Float) -> UInt32 {
        UInt32((jitterPhasesPerPixel / (scale * scale)).rounded(.up))
    }

    /// Lets the textures and the scaler go.
    func reset() {
        key = nil
        output = nil
        padded = []
        needsReset = true
        #if canImport(MetalFX)
        scaler = nil
        #endif
    }

    /// The next frame starts over instead of going on from the last.
    func invalidateHistory() {
        needsReset = true
    }

    /// Makes ready for frames of `key`; false where MetalFX cannot rebuild them, and the frame needs the temporal
    /// resolve after all.
    func prepare(for key: Key) -> Bool {
        #if canImport(MetalFX)
        if self.key != key {
            reset()
            self.key = key
            scaler = makeScaler(for: key)
            output = scaler.flatMap(makeOutput)
        }
        return output != nil
        #else
        return false
        #endif
    }

    /// The frame at full size, after ``prepare(for:)`` for it.
    func encode(_ frame: Frame, commandBuffer: MTLCommandBuffer) -> MTLTexture? {
        #if canImport(MetalFX)
        guard let key, let scaler, let output,
              let (color, depth, motion) = inputs(of: frame, key: key, commandBuffer: commandBuffer) else { return nil }

        scaler.colorTexture = color
        scaler.depthTexture = depth
        scaler.motionTexture = motion
        scaler.outputTexture = output
        scaler.inputContentWidth = frame.color.width
        scaler.inputContentHeight = frame.color.height
        // How far the picture has moved, not where in the pixel it was sampled: with the other sign the result is worse
        // than the frame magnified (`RasterTemporalUpscalingTests`).
        scaler.jitterOffsetX = frame.jitter.x
        scaler.jitterOffsetY = frame.jitter.y
        scaler.motionVectorScaleX = 1
        scaler.motionVectorScaleY = 1
        scaler.isDepthReversed = false
        scaler.reset = needsReset
        needsReset = false
        scaler.encode(commandBuffer: commandBuffer)
        return output
        #else
        return nil
        #endif
    }

    #if canImport(MetalFX)
    private func makeScaler(for key: Key) -> (any MTLFXTemporalScaler)? {
        let descriptor = MTLFXTemporalScalerDescriptor()
        descriptor.colorTextureFormat = Self.colorFormat
        descriptor.depthTextureFormat = key.depthFormat
        descriptor.motionTextureFormat = key.motionFormat
        descriptor.outputTextureFormat = Self.colorFormat
        descriptor.inputWidth = key.inputWidth
        descriptor.inputHeight = key.inputHeight
        descriptor.outputWidth = key.outputWidth
        descriptor.outputHeight = key.outputHeight
        descriptor.isInputContentPropertiesEnabled = true
        descriptor.inputContentMinScale = 1
        descriptor.inputContentMaxScale = 1 / Self.minimumScale
        return descriptor.makeTemporalScaler(device: device)
    }

    private func makeOutput(for scaler: any MTLFXTemporalScaler) -> MTLTexture? {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: Self.colorFormat, width: scaler.outputWidth, height: scaler.outputHeight, mipmapped: false)
        descriptor.storageMode = .private
        descriptor.usage = scaler.outputTextureUsage.union(.shaderRead)
        let texture = device.makeTexture(descriptor: descriptor)
        texture?.label = "Raster Temporal Upscale"
        return texture
    }
    #endif

    /// The frame's textures, or copies in the corner of larger ones where it is below its resting size.
    private func inputs(of frame: Frame, key: Key, commandBuffer: MTLCommandBuffer)
        -> (color: MTLTexture, depth: MTLTexture, motion: MTLTexture)? {
        let sources = [frame.color, frame.depth, frame.motion]
        let isResting = frame.color.width == key.inputWidth && frame.color.height == key.inputHeight
        guard !isResting else { return (frame.color, frame.depth, frame.motion) }

        if padded.isEmpty {
            padded = sources.compactMap { makePadded(like: $0, width: key.inputWidth, height: key.inputHeight) }
        }
        guard padded.count == sources.count, let blit = commandBuffer.makeBlitCommandEncoder() else {
            padded = []
            return nil
        }

        blit.label = "Raster Temporal Upscale Inputs"
        for (source, target) in zip(sources, padded) {
            blit.copy(from: source, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                      sourceSize: MTLSize(width: frame.color.width, height: frame.color.height, depth: 1),
                      to: target, destinationSlice: 0, destinationLevel: 0,
                      destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0))
        }
        blit.endEncoding()
        return (padded[0], padded[1], padded[2])
    }

    private func makePadded(like texture: MTLTexture, width: Int, height: Int) -> MTLTexture? {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: texture.pixelFormat, width: width, height: height, mipmapped: false)
        descriptor.storageMode = .private
        descriptor.usage = texture.usage
        return device.makeTexture(descriptor: descriptor)
    }
}
