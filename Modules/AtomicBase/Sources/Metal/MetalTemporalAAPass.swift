// atomic-feature: environment.temporal_anti_aliasing sweep

import Metal
import simd

/// Temporal anti-aliasing resolve pass.
///
/// Owns the ping-pong history targets and the resolve pipeline. Each frame it blends the current
/// scene color with the previous frame's history — reprojected through the raster velocity target
/// (``MetalVelocityPass``) and rectified with a YCoCg min-max neighborhood clamp — into the other
/// history target, which then *becomes* the frame's scene color for the downstream post chain
/// (bloom/AO/grade composite). See `TemporalAA.metal` for the resolve algorithm and space notes.
///
/// History targets are renderer-owned **render targets**, not uploads — the static-scene
/// zero-upload assertions are unaffected. A size change (resize, render-scale change)
/// automatically invalidates the history; content discontinuities (scene swap, camera teleport,
/// AA-mode toggle) invalidate it via ``invalidateHistory()`` from the renderer.
///
/// Jitter: the companion sequence is ``jitterOffset(index:)`` — the same centered Halton(2,3)
/// low-discrepancy points the PT preview jitters with, cycling over ``jitterSequenceLength``
/// frames. The renderer applies it to the raster projection while TAA is on; motion vectors stay
/// jitter-free (PT/MetalFX convention).
///
/// - Important: Rendering is nonisolated so the render worker can own the encode; callers must
///   serialize access (single in-flight frame, like the other raster passes).
final class MetalTemporalAAPass: @unchecked Sendable {
    /// History/resolve target format: HDR-capable and precise enough that repeated blending does
    /// not band, independent of the (possibly 8-bit) scene-color format.
    static let historyPixelFormat: MTLPixelFormat = .rgba16Float

    /// Frames per jitter cycle. 8 Halton(2,3) points cover the pixel well without the long tail
    /// of near-duplicate offsets a 16-point cycle adds at this feedback strength.
    static let jitterSequenceLength: UInt32 = 8

    private let device: MTLDevice
    private var pipeline: MTLRenderPipelineState?
    private var historyTextures: [MTLTexture?] = [nil, nil]
    private var historyIndex = 0
    private var historyValid = false

    init(device: MTLDevice) {
        self.device = device
    }

    /// Whether the resolve pipeline is ready (set once the shader library is configured).
    var isReady: Bool { pipeline != nil }

    func configure(library: MTLLibrary) throws {
        pipeline = try MetalPipelineFactory.makeTemporalAAPipelineState(device: device, library: library)
    }

    /// Releases the history targets and invalidates accumulation.
    func reset() {
        historyTextures = [nil, nil]
        invalidateHistory()
    }

    /// Restarts temporal accumulation: the next resolve outputs the current frame unblended.
    /// Call on content discontinuities (scene swap, camera teleport, AA-mode toggle, renderer
    /// reset). Size changes invalidate automatically inside ``encode``.
    func invalidateHistory() {
        historyValid = false
    }

    /// The centered Halton(2,3) sub-pixel jitter for frame `index`, in pixels (each component in
    /// `-0.5...0.5`), cycling every ``jitterSequenceLength`` frames. Matches the PT preview's
    /// jitter sequence so both temporal lanes sample the pixel identically.
    static func jitterOffset(index: UInt32) -> SIMD2<Float> {
        let cycled = index % jitterSequenceLength
        return SIMD2<Float>(halton(index: cycled &+ 1, base: 2) - 0.5,
                            halton(index: cycled &+ 1, base: 3) - 0.5)
    }

    private static func halton(index: UInt32, base: UInt32) -> Float {
        var result: Float = 0
        var fraction: Float = 1
        var i = index
        while i > 0 {
            fraction /= Float(base)
            result += fraction * Float(i % base)
            i /= base
        }
        return result
    }

    /// Resolves one TAA frame: blends `sceneColor` with the reprojected, clamped history and
    /// returns the new history texture — the caller substitutes it as the frame's scene color for
    /// the downstream post chain.
    ///
    /// - Parameters:
    ///   - sceneColor: The frame's scene color after all world-content writers (forward,
    ///     transparent, SSR, volumetrics), rendered with the jittered projection.
    ///   - motion: The velocity target (``MetalVelocityPass/motionTexture``), jitter-free pixels.
    ///   - motionDepth: The velocity pass depth (for closest-depth velocity dilation).
    ///   - width:/height: Render size in pixels; a change invalidates history automatically.
    ///   - feedback: History blend factor (``RendererAntiAliasingSettings/temporalFeedback``).
    ///   - hdrResolve: `true` when `sceneColor` carries scene-referred linear HDR (HDR
    ///     ordering): the resolve then uses the Karis luminance-weighted blend for firefly
    ///     control. `false` keeps the display-referred blend byte-identical.
    ///   - passesAlpha: `true` to carry the current frame's alpha (the forward pass's indirect share,
    ///     read by the post composite's AO) into the resolved texture; `false` writes alpha 1.
    ///   - commandBuffer: The live frame's command buffer.
    /// - Returns: The resolved texture (the new history), or `nil` if the pass could not encode.
    func encode(
        sceneColor: MTLTexture,
        motion: MTLTexture,
        motionDepth: MTLTexture,
        width: Int,
        height: Int,
        feedback: Float,
        hdrResolve: Bool = false,
        passesAlpha: Bool = false,
        commandBuffer: MTLCommandBuffer
    ) -> MTLTexture? {
        guard let pipeline, width > 0, height > 0 else { return nil }
        guard let targets = historyTargets(width: width, height: height) else { return nil }

        let readIndex = historyIndex
        let writeIndex = 1 - historyIndex
        guard let readHistory = targets[readIndex], let writeHistory = targets[writeIndex] else { return nil }

        let descriptor = MTLRenderPassDescriptor()
        descriptor.colorAttachments[0].texture = writeHistory
        descriptor.colorAttachments[0].loadAction = .dontCare
        descriptor.colorAttachments[0].storeAction = .store
        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: descriptor) else { return nil }
        encoder.label = "TAA Resolve"
        encoder.setRenderPipelineState(pipeline)
        encoder.setFragmentTexture(sceneColor, index: 0)
        encoder.setFragmentTexture(readHistory, index: 1)
        encoder.setFragmentTexture(motion, index: 2)
        encoder.setFragmentTexture(motionDepth, index: 3)
        var uniforms = GPUTemporalAAUniforms(
            params: SIMD4<Float>(feedback, historyValid ? 1 : 0, hdrResolve ? 1 : 0, passesAlpha ? 1 : 0)
        )
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<GPUTemporalAAUniforms>.stride, index: 0)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        encoder.endEncoding()

        historyIndex = writeIndex
        historyValid = true
        return writeHistory
    }

    /// Ensures both history targets exist at `width`×`height`; a size change reallocates and
    /// invalidates accumulation.
    private func historyTargets(width: Int, height: Int) -> [MTLTexture?]? {
        if let existing = historyTextures[0], existing.width == width, existing.height == height {
            return historyTextures
        }
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: Self.historyPixelFormat, width: width, height: height, mipmapped: false)
        descriptor.storageMode = .private
        descriptor.usage = [.renderTarget, .shaderRead]
        guard let a = device.makeTexture(descriptor: descriptor),
              let b = device.makeTexture(descriptor: descriptor) else {
            historyTextures = [nil, nil]
            return nil
        }
        a.label = "TAA History A"
        b.label = "TAA History B"
        historyTextures = [a, b]
        historyIndex = 0
        historyValid = false
        return historyTextures
    }
}
