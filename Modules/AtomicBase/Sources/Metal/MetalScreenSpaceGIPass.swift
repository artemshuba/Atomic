// atomic-feature: lighting.raster_gi
// atomic-feature: environment.screen_space_gi sweep

import Metal
import simd

/// Screen-space diffuse GI pass (see `SSGI.metal` for the
/// algorithm).
///
/// Owns the half-resolution gather target and the half-resolution temporal-history ping-pong (each the
/// bounce and the direction it comes from), the
/// full-resolution injection ping-pong (the texture the *next* frame's forward pass samples at
/// texture 24 — double-buffered so the frame in flight never reads the texture being written), and
/// the three render pipelines. All targets are renderer-owned **render targets**, never uploads —
/// the static-scene zero-upload assertions are unaffected.
///
/// History follows the TAA invalidation contract exactly: a size change invalidates automatically;
/// content discontinuities (scene swap, camera teleport, AA/GI mode toggle) invalidate via
/// ``invalidateHistory()`` from the renderer, which also drops the injection output so a stale
/// bounce never leaks across a cut (the next frame's forward pass gets the transparent placeholder,
/// and fresh SSGI arrives one frame later — the same "restart from current frame" semantics as TAA).
///
/// - Important: Encoding is nonisolated so the render worker can own it; callers must serialize
///   access (single in-flight frame, like the other raster passes).
final class MetalScreenSpaceGIPass: @unchecked Sendable {
    /// Gather/history/injection format: HDR irradiance (rgb) + hit confidence (a).
    static let pixelFormat: MTLPixelFormat = .rgba16Float
    /// The bounce's direction, `direction * 0.5 + 0.5`: ten bits a component is finer than the gather's noise.
    static let directionPixelFormat: MTLPixelFormat = .rgb10a2Unorm

    private let device: MTLDevice
    private var gatherPipeline: MTLRenderPipelineState?
    private var temporalPipeline: MTLRenderPipelineState?
    private var upsamplePipeline: MTLRenderPipelineState?

    private var gatherTexture: MTLTexture?
    private var gatherDirectionTexture: MTLTexture?
    private var historyTextures: [MTLTexture?] = [nil, nil]
    private var directionHistoryTextures: [MTLTexture?] = [nil, nil]
    private var historyIndex = 0
    private var historyValid = false
    private var outputTextures: [MTLTexture?] = [nil, nil]
    private var outputIndex = 0
    private var outputValid = false
    /// Frame counter driving the gather's golden-ratio temporal jitter walk.
    private var frameIndex: UInt32 = 0

    init(device: MTLDevice) {
        self.device = device
    }

    /// Whether all three pipelines are ready (set once the shader library is configured).
    var isReady: Bool { gatherPipeline != nil && temporalPipeline != nil && upsamplePipeline != nil }

    func configure(library: MTLLibrary) throws {
        gatherPipeline = try MetalPipelineFactory.makeSSGIPipelineState(
            device: device, library: library, fragmentFunctionName: "f_ssgi_gather", writesDirection: true)
        temporalPipeline = try MetalPipelineFactory.makeSSGIPipelineState(
            device: device, library: library, fragmentFunctionName: "f_ssgi_temporal", writesDirection: true)
        upsamplePipeline = try MetalPipelineFactory.makeSSGIPipelineState(
            device: device, library: library, fragmentFunctionName: "f_ssgi_upsample")
    }

    /// The full-resolution injection texture the next frame's forward pass should sample, or `nil`
    /// while SSGI has produced no output since the last invalidation (the caller binds the
    /// transparent placeholder instead).
    var injectionTexture: MTLTexture? {
        outputValid ? outputTextures[outputIndex] : nil
    }

    /// The half-resolution direction ``injectionTexture`` comes from, accumulated with it.
    var directionTexture: MTLTexture? {
        outputValid ? directionHistoryTextures[historyIndex] : nil
    }

    /// Releases every target and invalidates accumulation.
    func reset() {
        gatherTexture = nil
        gatherDirectionTexture = nil
        historyTextures = [nil, nil]
        directionHistoryTextures = [nil, nil]
        outputTextures = [nil, nil]
        invalidateHistory()
    }

    /// Restarts temporal accumulation *and* drops the injection output: the next frame's forward
    /// pass falls back to ambient/IBL (placeholder), and fresh bounce light converges from the
    /// following frame. Call on the same content discontinuities that invalidate the TAA history.
    func invalidateHistory() {
        historyValid = false
        outputValid = false
    }

    /// Encodes the SSGI chain for one frame: half-res gather from `resolvedSceneColor` (the frame's
    /// TAA-resolved scene-referred HDR color) against `sceneDepth` (the velocity pass's jitter-free
    /// opaque depth), temporal accumulation reprojected through `motion`, and the depth-aware
    /// full-resolution upsample. On success the new injection texture becomes ``injectionTexture``
    /// for the next frame.
    ///
    /// - Parameters:
    ///   - resolvedSceneColor: This frame's lit HDR scene color (post TAA resolve, pre tone map).
    ///   - sceneDepth: Opaque scene depth matching `unjitteredViewProjection` (velocity pass depth).
    ///   - sceneNormals: The velocity pass's world normals for the same depth, or `nil` to rebuild
    ///     normals from depth differences (the gather's fallback).
    ///   - motion: The velocity target (full-resolution pixel deltas current→previous).
    ///   - unjitteredViewProjection: The frame's jitter-free view-projection (matches `sceneDepth`).
    ///   - width:/height: Full-resolution render size in pixels; a change invalidates history.
    ///   - settings: Sanitized SSGI settings (radius/quality; intensity applies at injection).
    ///   - feedback: Temporal history blend factor (shared with TAA's `temporalFeedback`).
    ///   - commandBuffer: The live frame's command buffer.
    /// - Returns: `true` if the chain encoded and the injection output is valid.
    @discardableResult
    func encode(
        resolvedSceneColor: MTLTexture,
        sceneDepth: MTLTexture,
        sceneNormals: MTLTexture? = nil,
        motion: MTLTexture,
        unjitteredViewProjection: Matrix4x4,
        cameraPosition: Vector3,
        projectionMatrix: Matrix4x4,
        width: Int,
        height: Int,
        settings: RendererScreenSpaceGISettings,
        feedback: Float,
        commandBuffer: MTLCommandBuffer
    ) -> Bool {
        guard let gatherPipeline, let temporalPipeline, let upsamplePipeline,
              width > 1, height > 1 else { return false }
        let halfWidth = max(1, width / 2)
        let halfHeight = max(1, height / 2)
        guard let (gather, gatherDirection) = gatherTargets(width: halfWidth, height: halfHeight),
              let history = historyTargets(width: halfWidth, height: halfHeight),
              let outputs = outputTargets(width: width, height: height) else { return false }

        let readIndex = historyIndex
        let writeIndex = 1 - historyIndex
        guard let readHistory = history[readIndex], let writeHistory = history[writeIndex],
              let readDirection = directionHistoryTextures[readIndex],
              let writeDirection = directionHistoryTextures[writeIndex] else { return false }
        let outputWriteIndex = 1 - outputIndex
        guard let outputWrite = outputs[outputWriteIndex] else { return false }

        // Depth linearization terms — exactly the AO pattern (`gpuDepthParams`): the perspective
        // projection's `A = P[2][2]` / `B = P[2][3]` reconstruct positive view distance from device
        // depth as `viewDistance = B / (depth + A)`. `B == 0` (non-perspective) makes the bilateral
        // upsample fall back to raw depth deltas. `P[1][1]` (= 1/tan(fovY/2)) additionally gives the
        // gather the world size of a depth texel at a given distance, which is the march's step unit.
        let depthA = projectionMatrix[2, 2]
        let depthB = projectionMatrix[2, 3]

        var uniforms = GPUSSGIUniforms(
            viewProj: unjitteredViewProjection.metalSIMD,
            invViewProj: unjitteredViewProjection.inverse.metalSIMD,
            cameraPos: SIMD4<Float>(cameraPosition.x, cameraPosition.y, cameraPosition.z, 1),
            params0: SIMD4<Float>(
                settings.radius,
                Float(settings.quality.rayCount),
                Float(settings.quality.stepCount),
                max(0.05, settings.radius * 0.1)
            ),
            params1: SIMD4<Float>(Float(frameIndex % 1024), feedback, historyValid ? 1 : 0, sceneNormals != nil ? 1 : 0),
            depthParams: SIMD4<Float>(depthA, depthB, 0.1, projectionMatrix[1, 1])
        )
        frameIndex &+= 1

        func encodeFullscreen(
            label: String,
            pipeline: MTLRenderPipelineState,
            target: MTLTexture,
            directionTarget: MTLTexture? = nil,
            textures: [MTLTexture]
        ) -> Bool {
            let descriptor = MTLRenderPassDescriptor()
            descriptor.colorAttachments[0].texture = target
            descriptor.colorAttachments[0].loadAction = .dontCare
            descriptor.colorAttachments[0].storeAction = .store
            if let directionTarget {
                descriptor.colorAttachments[1].texture = directionTarget
                descriptor.colorAttachments[1].loadAction = .dontCare
                descriptor.colorAttachments[1].storeAction = .store
            }
            guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: descriptor) else {
                return false
            }
            encoder.label = label
            encoder.setRenderPipelineState(pipeline)
            for (index, texture) in textures.enumerated() {
                encoder.setFragmentTexture(texture, index: index)
            }
            encoder.setFragmentBytes(&uniforms, length: MemoryLayout<GPUSSGIUniforms>.stride, index: 0)
            encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
            encoder.endEncoding()
            return true
        }

        guard encodeFullscreen(
            label: "SSGI Gather",
            pipeline: gatherPipeline,
            target: gather,
            directionTarget: gatherDirection,
            // Without normals the scene color fills slot 2 as well; the gather does not read it then.
            textures: [resolvedSceneColor, sceneDepth, sceneNormals ?? resolvedSceneColor]
        ), encodeFullscreen(
            label: "SSGI Temporal",
            pipeline: temporalPipeline,
            target: writeHistory,
            directionTarget: writeDirection,
            textures: [gather, readHistory, motion, gatherDirection, readDirection]
        ), encodeFullscreen(
            label: "SSGI Upsample",
            pipeline: upsamplePipeline,
            target: outputWrite,
            textures: [writeHistory, sceneDepth]
        ) else {
            return false
        }

        historyIndex = writeIndex
        historyValid = true
        outputIndex = outputWriteIndex
        outputValid = true
        return true
    }

    // MARK: - Targets

    private func gatherTargets(width: Int, height: Int) -> (radiance: MTLTexture, direction: MTLTexture)? {
        if let radiance = gatherTexture, let direction = gatherDirectionTexture,
           radiance.width == width, radiance.height == height {
            return (radiance, direction)
        }
        gatherTexture = makeTarget(width: width, height: height, label: "SSGI Gather")
        gatherDirectionTexture = makeTarget(width: width, height: height, label: "SSGI Gather Direction",
                                            format: Self.directionPixelFormat)
        guard let gatherTexture, let gatherDirectionTexture else { return nil }
        return (gatherTexture, gatherDirectionTexture)
    }

    private func historyTargets(width: Int, height: Int) -> [MTLTexture?]? {
        if let existing = historyTextures[0], existing.width == width, existing.height == height {
            return historyTextures
        }
        guard let a = makeTarget(width: width, height: height, label: "SSGI History A"),
              let b = makeTarget(width: width, height: height, label: "SSGI History B"),
              let directionA = makeTarget(width: width, height: height, label: "SSGI Direction History A",
                                          format: Self.directionPixelFormat),
              let directionB = makeTarget(width: width, height: height, label: "SSGI Direction History B",
                                          format: Self.directionPixelFormat) else {
            historyTextures = [nil, nil]
            directionHistoryTextures = [nil, nil]
            return nil
        }
        historyTextures = [a, b]
        directionHistoryTextures = [directionA, directionB]
        historyIndex = 0
        historyValid = false
        return historyTextures
    }

    private func outputTargets(width: Int, height: Int) -> [MTLTexture?]? {
        if let existing = outputTextures[0], existing.width == width, existing.height == height {
            return outputTextures
        }
        guard let a = makeTarget(width: width, height: height, label: "SSGI Injection A"),
              let b = makeTarget(width: width, height: height, label: "SSGI Injection B") else {
            outputTextures = [nil, nil]
            return nil
        }
        outputTextures = [a, b]
        outputIndex = 0
        outputValid = false
        return outputTextures
    }

    private func makeTarget(width: Int, height: Int, label: String,
                            format: MTLPixelFormat = MetalScreenSpaceGIPass.pixelFormat) -> MTLTexture? {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: format, width: width, height: height, mipmapped: false)
        descriptor.storageMode = .private
        descriptor.usage = [.renderTarget, .shaderRead]
        let texture = device.makeTexture(descriptor: descriptor)
        texture?.label = label
        return texture
    }
}
