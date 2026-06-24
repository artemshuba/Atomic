import Foundation
import Metal

/// Builds a GPU Hi-Z (hierarchical-Z) max-depth pyramid from the opaque scene depth.
/// The pyramid feeds conservative GPU visibility
/// classification; building it alone does not change draw calls or pixels.
///
/// The pyramid is `r32Float`, mip 0 matching the source depth dimensions, each parent reduced to its
/// half-size child by taking the **maximum** (farthest) depth. Metal mip dimensions are `floor(size/2)`,
/// so the reduction kernel makes the last child texel absorb any dangling odd row/column — no far
/// texel is dropped, keeping the pyramid conservative for the occlusion predicate
/// (`maxDepthInRect < candidateNearestDepth - bias`). No CPU readback occurs in the frame path.
final class MetalHiZPyramidPass: @unchecked Sendable {
    private let device: MTLDevice
    private let storageMode: MTLStorageMode

    private var initDepthPipeline: MTLComputePipelineState?
    private var initDepthMSPipeline: MTLComputePipelineState?
    private var initColorPipeline: MTLComputePipelineState?
    private var reducePipeline: MTLComputePipelineState?

    /// The current Hi-Z pyramid (mipmapped `r32Float`), or `nil` before the first build.
    private(set) var pyramidTexture: MTLTexture?
    /// One single-mip texture view per level, so each level can be bound as a compute write target.
    private var mipViews: [MTLTexture] = []

    var width: Int { pyramidTexture?.width ?? 0 }
    var height: Int { pyramidTexture?.height ?? 0 }
    var mipCount: Int { pyramidTexture?.mipmapLevelCount ?? 0 }

    /// `storageMode` is `.private` in the renderer; tests pass `.shared` to read mips back.
    init(device: MTLDevice, storageMode: MTLStorageMode = .private) {
        self.device = device
        self.storageMode = storageMode
    }

    @MainActor
    func configure(library: MTLLibrary) throws {
        initDepthPipeline = try MetalPipelineFactory.makeComputePipelineState(
            device: device, library: library, function: "hiz_init_depth")
        initDepthMSPipeline = try MetalPipelineFactory.makeComputePipelineState(
            device: device, library: library, function: "hiz_init_depth_ms")
        initColorPipeline = try MetalPipelineFactory.makeComputePipelineState(
            device: device, library: library, function: "hiz_init_color")
        reducePipeline = try MetalPipelineFactory.makeComputePipelineState(
            device: device, library: library, function: "hiz_reduce")
    }

    /// Mip count for a full pyramid down to 1×1: `floor(log2(max(w,h))) + 1`.
    static func mipCount(width: Int, height: Int) -> Int {
        let maxDimension = Swift.max(1, Swift.max(width, height))
        return Int(floor(log2(Double(maxDimension)))) + 1
    }

    /// Builds the pyramid from `source` (a depth texture — single-sample or MSAA — or a single-channel
    /// color texture) into `commandBuffer`. Reallocates the pyramid if the source size changed.
    func build(source: MTLTexture, commandBuffer: MTLCommandBuffer) {
        let isMultisample = source.textureType == .type2DMultisample
        let isDepth = Self.isDepthFormat(source.pixelFormat)
        // A multisample source must be a depth texture: the MS init kernel binds `depth2d_ms`, so a
        // multisample color texture would trip Metal validation. (The renderer only ever feeds depth.)
        guard !(isMultisample && !isDepth) else {
            assertionFailure("Hi-Z multisample source must be a depth texture; got \(source.pixelFormat)")
            return
        }
        ensurePyramid(width: source.width, height: source.height)
        guard let pyramid = pyramidTexture, let reducePipeline,
              mipViews.count == pyramid.mipmapLevelCount,
              let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        encoder.label = "HiZ Pyramid Build"

        // mip 0: copy source depth into r32Float (MSAA → max over samples).
        let initPipeline = isMultisample
            ? initDepthMSPipeline
            : (isDepth ? initDepthPipeline : initColorPipeline)
        if let initPipeline {
            encoder.setComputePipelineState(initPipeline)
            encoder.setTexture(source, index: 0)
            encoder.setTexture(mipViews[0], index: 1)
            dispatch(encoder, pipeline: initPipeline, width: pyramid.width, height: pyramid.height)
        }

        // mips 1…n: max-reduce each parent into its child.
        encoder.setComputePipelineState(reducePipeline)
        for level in 1 ..< pyramid.mipmapLevelCount {
            encoder.setTexture(mipViews[level - 1], index: 0)
            encoder.setTexture(mipViews[level], index: 1)
            let levelWidth = Swift.max(1, pyramid.width >> level)
            let levelHeight = Swift.max(1, pyramid.height >> level)
            dispatch(encoder, pipeline: reducePipeline, width: levelWidth, height: levelHeight)
        }
        encoder.endEncoding()
    }

    /// Pixel data of one pyramid mip, for debug visualization / capture.
    public struct MipCapture {
        /// Mip width in pixels.
        public let width: Int
        /// Mip height in pixels.
        public let height: Int
        /// Row-major occluder depths (`.infinity`-free `r32Float`; `1.0` where nothing was rasterized).
        public let depths: [Float]
    }

    /// Reads one mip of the pyramid back to the CPU for inspection (debug overlay / capture tooling).
    /// **Synchronous and off the frame path** — it commits its own blit and waits, so never call it
    /// per frame on the render thread. Works regardless of the pyramid's storage mode (it blits into a
    /// shared staging buffer). Returns `nil` if the pyramid is not built or `level` is out of range.
    public func captureMip(level: Int, commandQueue: MTLCommandQueue) -> MipCapture? {
        guard let pyramid = pyramidTexture, level >= 0, level < pyramid.mipmapLevelCount else { return nil }
        let width = Swift.max(1, pyramid.width >> level)
        let height = Swift.max(1, pyramid.height >> level)
        let bytesPerRow = width * MemoryLayout<Float>.stride
        guard let staging = device.makeBuffer(length: bytesPerRow * height, options: .storageModeShared),
              let commandBuffer = commandQueue.makeCommandBuffer(),
              let blit = commandBuffer.makeBlitCommandEncoder() else { return nil }
        blit.copy(from: pyramid, sourceSlice: 0, sourceLevel: level,
                  sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                  sourceSize: MTLSize(width: width, height: height, depth: 1),
                  to: staging, destinationOffset: 0,
                  destinationBytesPerRow: bytesPerRow, destinationBytesPerImage: bytesPerRow * height)
        blit.endEncoding()
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        let pointer = staging.contents().bindMemory(to: Float.self, capacity: width * height)
        return MipCapture(width: width, height: height,
                          depths: Array(UnsafeBufferPointer(start: pointer, count: width * height)))
    }

    private func ensurePyramid(width: Int, height: Int) {
        let width = Swift.max(1, width)
        let height = Swift.max(1, height)
        if let pyramid = pyramidTexture, pyramid.width == width, pyramid.height == height { return }

        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r32Float, width: width, height: height, mipmapped: true)
        descriptor.mipmapLevelCount = Self.mipCount(width: width, height: height)
        descriptor.storageMode = storageMode
        descriptor.usage = [.shaderRead, .shaderWrite]
        guard let pyramid = device.makeTexture(descriptor: descriptor) else {
            pyramidTexture = nil
            mipViews = []
            return
        }
        pyramid.label = "HiZ Pyramid"
        let views = (0 ..< pyramid.mipmapLevelCount).compactMap { level in
            pyramid.makeTextureView(
                pixelFormat: .r32Float, textureType: .type2D,
                levels: level ..< (level + 1), slices: 0 ..< 1)
        }
        // Every level must have a view — `build` indexes `mipViews[level]`. If any view failed, drop
        // the pyramid so `build` no-ops rather than indexing out of range.
        guard views.count == pyramid.mipmapLevelCount else {
            pyramidTexture = nil
            mipViews = []
            return
        }
        pyramidTexture = pyramid
        mipViews = views
    }

    private func dispatch(_ encoder: MTLComputeCommandEncoder,
                          pipeline: MTLComputePipelineState,
                          width: Int, height: Int) {
        let threadgroupWidth = pipeline.threadExecutionWidth
        let threadgroupHeight = Swift.max(1, pipeline.maxTotalThreadsPerThreadgroup / threadgroupWidth)
        encoder.dispatchThreads(
            MTLSize(width: width, height: height, depth: 1),
            threadsPerThreadgroup: MTLSize(width: threadgroupWidth, height: threadgroupHeight, depth: 1))
    }

    private static func isDepthFormat(_ format: MTLPixelFormat) -> Bool {
        switch format {
        case .depth32Float, .depth16Unorm, .depth32Float_stencil8, .depth24Unorm_stencil8:
            return true
        default:
            return false
        }
    }
}
