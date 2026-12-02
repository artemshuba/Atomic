// atomic-feature: environment.screen_space_reflections sweep
// atomic-feature: environment.ssr_temporal sweep
// atomic-feature: environment.ssr_ray_tracing sweep

import Foundation
import Metal
import simd

/// Screen-space reflections.
///
/// Owns the SSR G-buffer prepass resources: a single-sample target packing the world normal
/// (octahedral) + roughness + metallic, written by `f_gbuffer`, plus its own depth buffer so the
/// prepass is independent of the multisampled main forward pass. A later increment adds the ray-march
/// pass that consumes this G-buffer, the resolved scene depth, and the captured scene color.
///
/// Building the G-buffer alone changes no visible pixels; it is encoded only while SSR is enabled.
final class MetalScreenSpaceReflectionPass: @unchecked Sendable {
    /// Packed-surface G-buffer format: `rg` = octahedral world normal, `b` = roughness, `a` = metallic.
    static let gBufferPixelFormat: MTLPixelFormat = .rgba16Float
    static let gBufferDepthFormat: MTLPixelFormat = .depth32Float
    /// Dedicated reflection-contribution target for the temporally stabilized path:
    /// premultiplied HDR reflection rgb + strength alpha, the same value the direct path blends.
    static let reflectionPixelFormat: MTLPixelFormat = .rgba16Float
    /// Threads per threadgroup for the kept colour and its mips.
    private static let colorThreadgroupSize = MTLSize(width: 8, height: 8, depth: 1)

    private let device: MTLDevice
    private var gBufferPipeline: MTLRenderPipelineState?
    private var ssrPipeline: MTLRenderPipelineState?
    private var ssrPipelineColorFormat: MTLPixelFormat = .invalid
    /// HDR ordering: format-matched ray-march variant for when the scene color is the HDR
    /// transient (`rgba16Float`) instead of the configured format. Lazily built, cached per format.
    private var formatMatchedSSRPipeline: MTLRenderPipelineState?
    private var formatMatchedSSRPipelineColorFormat: MTLPixelFormat = .invalid
    /// Temporal-stabilization pipelines: the trace variant writes the reflection
    /// target with no blending; the temporal accumulator reuses the SSGI history shader
    /// (`f_ssgi_temporal` — velocity reprojection + 3×3 clamp + Karis feedback); the composite
    /// additively blends the stabilized result, format-matched like the direct pipeline.
    private var tracePipeline: MTLRenderPipelineState?
    private var temporalPipeline: MTLRenderPipelineState?
    private var compositePipeline: MTLRenderPipelineState?
    private var compositePipelineColorFormat: MTLPixelFormat = .invalid
    /// Ray-traced-fallback pipeline variants (stage 2, function-constant specialization), built
    /// lazily on the first fallback frame so unsupported devices and fallback-off sessions never
    /// compile them. Keyed like their non-RT counterparts (color format for the direct variant).
    private var rtSSRPipeline: MTLRenderPipelineState?
    private var rtSSRPipelineColorFormat: MTLPixelFormat = .invalid
    private var rtTracePipeline: MTLRenderPipelineState?
    /// 1×1 black cube bound at the fallback's irradiance slot when the scene has no diffuse IBL
    /// (the shader also gates sampling on `rtOptions.z`, but the binding must exist).
    private var blackCubeTexture: MTLTexture?
    private var library: MTLLibrary?
    private(set) var gBufferTexture: MTLTexture?
    private(set) var gBufferDepthTexture: MTLTexture?
    private var colorSourceTexture: MTLTexture?
    private var colorSourceFormat: MTLPixelFormat = .invalid
    /// The dedicated reflection target from the temporally stabilized path, or `nil` when the frame
    /// composited SSR directly. Exposed for the `.screenSpaceReflections` debug buffer view.
    private(set) var reflectionTexture: MTLTexture?
    private var historyTextures: [MTLTexture?] = [nil, nil]
    private var historyIndex = 0
    private var historyValid = false
    /// Injected reflections: the prepass and trace pipelines, the traced radiance + confidence the
    /// forward pass reads, the last frame's resolved color (with mips, for rough lobes) and the
    /// transform that frame was seen through.
    private var injectionGBufferPipeline: MTLRenderPipelineState?
    private var injectionTracePipeline: MTLRenderPipelineState?
    private var injectionColorPipeline: MTLComputePipelineState?
    private var injectionTexture: MTLTexture?
    private var previousColorTexture: MTLTexture?
    /// One view per mip of `previousColorTexture`: each level is written from the one above.
    private var previousColorLevels: [MTLTexture] = []
    private var previousViewProjection: Matrix4x4?

    init(device: MTLDevice) {
        self.device = device
    }

    /// Whether the prepass + ray-march pipelines are ready (set once the shader library is configured).
    var isReady: Bool { gBufferPipeline != nil && ssrPipeline != nil }

    func configure(library: MTLLibrary, sceneColorPixelFormat: MTLPixelFormat) throws {
        self.library = library
        gBufferPipeline = try MetalPipelineFactory.makeGBufferPipelineState(
            device: device,
            library: library,
            colorPixelFormat: Self.gBufferPixelFormat,
            depthPixelFormat: Self.gBufferDepthFormat)
        ssrPipeline = try MetalPipelineFactory.makeScreenSpaceReflectionPipelineState(
            device: device,
            library: library,
            colorPixelFormat: sceneColorPixelFormat)
        ssrPipelineColorFormat = sceneColorPixelFormat
        tracePipeline = try MetalPipelineFactory.makeScreenSpaceReflectionTracePipelineState(
            device: device, library: library)
        temporalPipeline = try MetalPipelineFactory.makeSSGIPipelineState(
            device: device, library: library, fragmentFunctionName: "f_ssgi_temporal")
        injectionGBufferPipeline = try MetalPipelineFactory.makeGBufferPipelineState(
            device: device,
            library: library,
            colorPixelFormat: Self.gBufferPixelFormat,
            depthPixelFormat: Self.gBufferDepthFormat,
            fragmentFunctionName: "f_gbuffer_smoothest")
        injectionTracePipeline = try MetalPipelineFactory.makeReflectionTracePipelineState(
            device: device, library: library)
        injectionColorPipeline = try MetalPipelineFactory.makeComputePipelineState(
            device: device, library: library, function: "k_reflection_color")
    }

    /// The ray-march pipeline whose color format matches `colorFormat`: the configured pipeline when
    /// the formats agree (every display-referred frame), else a lazily built cached variant (the HDR
    /// scene-color path). Returns `nil` if the variant cannot be built.
    private func reflectionPipeline(for colorFormat: MTLPixelFormat) -> MTLRenderPipelineState? {
        if colorFormat == ssrPipelineColorFormat { return ssrPipeline }
        if let cached = formatMatchedSSRPipeline, formatMatchedSSRPipelineColorFormat == colorFormat {
            return cached
        }
        guard let library,
              let variant = try? MetalPipelineFactory.makeScreenSpaceReflectionPipelineState(
                  device: device,
                  library: library,
                  colorPixelFormat: colorFormat) else {
            return nil
        }
        formatMatchedSSRPipeline = variant
        formatMatchedSSRPipelineColorFormat = colorFormat
        return variant
    }

    // MARK: - Ray-traced miss fallback (stage 2)

    /// Everything the ray-traced fallback binds for one frame: the shared acceleration frame (TLAS +
    /// BLAS residency list + per-instance primitive offsets), the world-space material triangles,
    /// and the environment's diffuse-IBL cube for hit shading (nil = no IBL, ambient only).
    struct RayTracedFallbackResources {
        var accelerationFrame: MetalRTAccelerationStructureFrame
        var triangleBuffer: MTLBuffer
        var irradianceTexture: MTLTexture?
    }

    /// The RT-fallback direct pipeline for `colorFormat`, built lazily and cached (single-format
    /// cache — the scene-color format is stable within a session).
    private func rtReflectionPipeline(for colorFormat: MTLPixelFormat) -> MTLRenderPipelineState? {
        if let rtSSRPipeline, rtSSRPipelineColorFormat == colorFormat { return rtSSRPipeline }
        guard let library,
              let variant = try? MetalPipelineFactory.makeScreenSpaceReflectionPipelineState(
                  device: device,
                  library: library,
                  colorPixelFormat: colorFormat,
                  rayTracedFallback: true) else {
            return nil
        }
        rtSSRPipeline = variant
        rtSSRPipelineColorFormat = colorFormat
        return variant
    }

    /// The RT-fallback trace-to-target pipeline (temporal path), built lazily.
    private func rtTracePipelineLazily() -> MTLRenderPipelineState? {
        if let rtTracePipeline { return rtTracePipeline }
        guard let library,
              let variant = try? MetalPipelineFactory.makeScreenSpaceReflectionTracePipelineState(
                  device: device, library: library, rayTracedFallback: true) else {
            return nil
        }
        rtTracePipeline = variant
        return variant
    }

    /// Frame counter for the RT fallback's roughness-cone jitter. Owned by the pass (advanced from
    /// the encode body on the render worker, like the SSGI gather walk) so the renderer's
    /// main-actor state stays untouched off-main.
    private var rtJitterFrameIndex: UInt32 = 0

    /// Advances and returns the jitter frame index for a temporally stabilized fallback frame.
    func nextRayTracedJitterFrame() -> Float {
        rtJitterFrameIndex &+= 1
        return Float(rtJitterFrameIndex % 1024)
    }

    private func blackCube() -> MTLTexture? {
        if let blackCubeTexture { return blackCubeTexture }
        let descriptor = MTLTextureDescriptor.textureCubeDescriptor(
            pixelFormat: .rgba8Unorm, size: 1, mipmapped: false)
        descriptor.usage = [.shaderRead]
        guard let texture = device.makeTexture(descriptor: descriptor) else { return nil }
        var zero: UInt32 = 0
        for slice in 0..<6 {
            texture.replace(
                region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0, slice: slice,
                withBytes: &zero, bytesPerRow: 4, bytesPerImage: 4)
        }
        texture.label = "SSR RT Fallback Black Cube"
        blackCubeTexture = texture
        return texture
    }

    /// Binds the fallback's fragment resources on `encoder` and marks the BLASes resident (binding
    /// the TLAS alone does not make the instanced bottom levels resident). Returns `false` when the
    /// placeholder cube cannot be created.
    private func bindRayTracedFallback(
        _ rt: RayTracedFallbackResources,
        encoder: MTLRenderCommandEncoder
    ) -> Bool {
        guard let irradiance = rt.irradianceTexture ?? blackCube() else { return false }
        encoder.setFragmentBuffer(rt.triangleBuffer, offset: 0, index: 1)
        encoder.setFragmentBuffer(rt.accelerationFrame.instancePrimitiveOffsetBuffer, offset: 0, index: 2)
        encoder.setFragmentAccelerationStructure(rt.accelerationFrame.topLevelAccelerationStructure, bufferIndex: 3)
        for blas in rt.accelerationFrame.bottomLevelAccelerationStructures {
            encoder.useResource(blas, usage: .read, stages: .fragment)
        }
        encoder.setFragmentTexture(irradiance, index: 3)
        return true
    }

    func reset() {
        gBufferTexture = nil
        gBufferDepthTexture = nil
        colorSourceTexture = nil
        reflectionTexture = nil
        historyTextures = [nil, nil]
        injectionTexture = nil
        previousColorTexture = nil
        previousColorLevels = []
        invalidateHistory()
    }

    /// Restarts the temporal reflection accumulation: the next stabilized frame starts from its own
    /// trace instead of reprojecting stale history. Call on the same content discontinuities that
    /// invalidate the TAA/SSGI histories (scene swap, camera teleport, mode toggle, TAA bypass) and
    /// on SSR settings changes (so parameter edits do not blend two looks).
    func invalidateHistory() {
        historyValid = false
        previousViewProjection = nil
    }

    // MARK: - Injected reflections

    /// The injected trace's prepass pipeline, or `nil` before `configure`.
    var injectionPrepassPipeline: MTLRenderPipelineState? { injectionGBufferPipeline }

    /// The size injected reflections are drawn, traced and kept at for a frame of this size: half of it.
    static func injectionSize(width: Int, height: Int) -> (width: Int, height: Int) {
        (max(1, (width + 1) / 2), max(1, (height + 1) / 2))
    }

    /// Whether the last frame left a color of this (halved) size to reflect.
    func hasPreviousColor(width: Int, height: Int) -> Bool {
        guard previousViewProjection != nil, let color = previousColorTexture else { return false }
        return color.width == width && color.height == height
    }

    /// Traces this frame's reflections against a G-buffer and the last frame's color, and returns them
    /// for the forward pass. The G-buffer is `surface` and `depth` when given (the velocity pass's, at
    /// full size), otherwise this pass's own prepass targets. `nil` when there is nothing to trace
    /// against yet.
    func encodeInjection(
        uniforms: GPUReflectionTraceUniforms,
        width: Int,
        height: Int,
        surface: (texture: MTLTexture, depth: MTLTexture)? = nil,
        commandBuffer: MTLCommandBuffer
    ) -> MTLTexture? {
        guard let injectionTracePipeline, let previousColorTexture, let previousViewProjection,
              let gBufferTexture = surface?.texture ?? gBufferTexture,
              let gBufferDepthTexture = surface?.depth ?? gBufferDepthTexture,
              let target = injectionTarget(width: width, height: height) else {
            return nil
        }

        let descriptor = MTLRenderPassDescriptor()
        descriptor.colorAttachments[0].texture = target
        descriptor.colorAttachments[0].loadAction = .dontCare
        descriptor.colorAttachments[0].storeAction = .store
        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: descriptor) else { return nil }

        var traceUniforms = uniforms
        traceUniforms.previousViewProj = previousViewProjection.metalSIMD
        encoder.label = "Reflection Trace"
        encoder.setRenderPipelineState(injectionTracePipeline)
        encoder.setFragmentTexture(previousColorTexture, index: 0)
        encoder.setFragmentTexture(gBufferTexture, index: 1)
        encoder.setFragmentTexture(gBufferDepthTexture, index: 2)
        encoder.setFragmentBytes(&traceUniforms, length: MemoryLayout<GPUReflectionTraceUniforms>.stride, index: 0)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        encoder.endEncoding()
        return target
    }

    /// Keeps `color`, this frame's resolved picture, for the next frame to reflect: scaled to the
    /// trace's size, with the mips rough lobes read, in one compute encoder.
    func keepColor(_ color: MTLTexture, viewProjection: Matrix4x4, commandBuffer: MTLCommandBuffer) {
        previousViewProjection = nil
        let size = Self.injectionSize(width: color.width, height: color.height)
        guard let injectionColorPipeline,
              previousColorTarget(width: size.width, height: size.height) != nil,
              let encoder = commandBuffer.makeComputeCommandEncoder() else {
            return
        }

        // Dispatches in a serial encoder run in order, so each level reads the one just written.
        encoder.label = "Reflection Color"
        encoder.setComputePipelineState(injectionColorPipeline)
        var source = color
        for level in previousColorLevels {
            encoder.setTexture(source, index: 0)
            encoder.setTexture(level, index: 1)
            encoder.dispatchThreads(MTLSize(width: level.width, height: level.height, depth: 1),
                                    threadsPerThreadgroup: Self.colorThreadgroupSize)
            source = level
        }
        encoder.endEncoding()
        previousViewProjection = viewProjection
    }

    private func injectionTarget(width: Int, height: Int) -> MTLTexture? {
        if let texture = injectionTexture, texture.width == width, texture.height == height { return texture }

        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: Self.reflectionPixelFormat, width: width, height: height, mipmapped: false)
        descriptor.storageMode = .private
        descriptor.usage = [.renderTarget, .shaderRead]
        injectionTexture = device.makeTexture(descriptor: descriptor)
        injectionTexture?.label = "Reflection Injection"
        return injectionTexture
    }

    private func previousColorTarget(width: Int, height: Int) -> MTLTexture? {
        if let texture = previousColorTexture, texture.width == width, texture.height == height { return texture }

        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: Self.reflectionPixelFormat, width: width, height: height, mipmapped: true)
        descriptor.storageMode = .private
        descriptor.usage = [.shaderRead, .shaderWrite]
        let texture = device.makeTexture(descriptor: descriptor)
        texture?.label = "Reflection Previous Color"
        previousColorTexture = texture
        previousColorLevels = (0..<(texture?.mipmapLevelCount ?? 0)).compactMap { level in
            texture?.makeTextureView(pixelFormat: Self.reflectionPixelFormat, textureType: .type2D,
                                     levels: level..<(level + 1), slices: 0..<1)
        }
        return texture
    }

    /// The temporally accumulated reflection contribution (premultiplied HDR rgb + strength), or
    /// `nil` before the stabilized path has produced a frame since the last invalidation. Test seam
    /// for the stability probe; not used on the render path.
    var accumulatedReflectionTextureForTesting: MTLTexture? {
        historyValid ? historyTextures[historyIndex] : nil
    }

    /// Ensures the G-buffer color + depth targets exist at `width`×`height`, returning both. Returns
    /// `nil` if allocation fails or the size is degenerate.
    func gBufferTargets(width: Int, height: Int) -> (color: MTLTexture, depth: MTLTexture)? {
        guard width > 0, height > 0 else { return nil }
        if let color = gBufferTexture, let depth = gBufferDepthTexture,
           color.width == width, color.height == height {
            return (color, depth)
        }

        let colorDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: Self.gBufferPixelFormat, width: width, height: height, mipmapped: false)
        colorDescriptor.storageMode = .private
        colorDescriptor.usage = [.shaderRead, .renderTarget]

        let depthDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: Self.gBufferDepthFormat, width: width, height: height, mipmapped: false)
        depthDescriptor.storageMode = .private
        // `.shaderRead` so the ray-march can sample the prepass depth.
        depthDescriptor.usage = [.renderTarget, .shaderRead]

        guard let color = device.makeTexture(descriptor: colorDescriptor),
              let depth = device.makeTexture(descriptor: depthDescriptor) else {
            gBufferTexture = nil
            gBufferDepthTexture = nil
            return nil
        }
        color.label = "SSR GBuffer"
        depth.label = "SSR GBuffer Depth"
        gBufferTexture = color
        gBufferDepthTexture = depth
        return (color, depth)
    }

    /// Builds the prepass render-pass descriptor that draws opaque geometry with the G-buffer pipeline.
    /// `background` clears the normal channels to a flat up-facing normal at maximum roughness, so any
    /// pixel the prepass does not cover is treated as non-reflective.
    func makeGBufferRenderPassDescriptor(color: MTLTexture, depth: MTLTexture) -> MTLRenderPassDescriptor {
        let descriptor = MTLRenderPassDescriptor()
        descriptor.colorAttachments[0].texture = color
        descriptor.colorAttachments[0].loadAction = .clear
        descriptor.colorAttachments[0].storeAction = .store
        descriptor.colorAttachments[0].clearColor = MTLClearColor(red: 0.5, green: 0.5, blue: 1, alpha: 0)
        descriptor.depthAttachment.texture = depth
        descriptor.depthAttachment.loadAction = .clear
        descriptor.depthAttachment.clearDepth = 1
        // `.store` so the ray-march can sample this depth as the scene depth.
        descriptor.depthAttachment.storeAction = .store
        return descriptor
    }

    /// The configured G-buffer prepass pipeline, or `nil` before `configure`.
    var pipeline: MTLRenderPipelineState? { gBufferPipeline }

    /// A scene-color copy target for the ray-march to sample (it cannot read the color attachment it
    /// blends into). The caller blits the live scene color into this before encoding reflections.
    /// Allocated with a full mip chain: the cone-blur path regenerates the mips after
    /// each blit and samples a roughness-scaled level; with cone blur off only level 0 is written
    /// and sampled, so the sharp path is unaffected by the extra levels.
    func colorSource(width: Int, height: Int, pixelFormat: MTLPixelFormat) -> MTLTexture? {
        guard width > 0, height > 0 else { return nil }
        if let texture = colorSourceTexture,
           texture.width == width, texture.height == height, colorSourceFormat == pixelFormat {
            return texture
        }
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: pixelFormat, width: width, height: height, mipmapped: true)
        descriptor.storageMode = .private
        // `.renderTarget` so `generateMipmaps` (which renders into the levels) passes validation.
        descriptor.usage = [.shaderRead, .renderTarget]
        guard let texture = device.makeTexture(descriptor: descriptor) else {
            colorSourceTexture = nil
            return nil
        }
        texture.label = "SSR Scene Color Source"
        colorSourceTexture = texture
        colorSourceFormat = pixelFormat
        return texture
    }

    /// Ensures the reflection-contribution target and its history ping-pong exist at
    /// `width`×`height`. A size change reallocates and invalidates the history (the SSGI pattern).
    private func temporalTargets(width: Int, height: Int) -> (reflection: MTLTexture, history: [MTLTexture])? {
        guard width > 0, height > 0 else { return nil }
        if let reflection = reflectionTexture,
           let a = historyTextures[0], let b = historyTextures[1],
           reflection.width == width, reflection.height == height {
            return (reflection, [a, b])
        }
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: Self.reflectionPixelFormat, width: width, height: height, mipmapped: false)
        descriptor.storageMode = .private
        descriptor.usage = [.renderTarget, .shaderRead]
        guard let reflection = device.makeTexture(descriptor: descriptor),
              let a = device.makeTexture(descriptor: descriptor),
              let b = device.makeTexture(descriptor: descriptor) else {
            reflectionTexture = nil
            historyTextures = [nil, nil]
            return nil
        }
        reflection.label = "SSR Reflection"
        a.label = "SSR History A"
        b.label = "SSR History B"
        reflectionTexture = reflection
        historyTextures = [a, b]
        historyIndex = 0
        historyValid = false
        return (reflection, [a, b])
    }

    /// The composite pipeline whose color format matches `colorFormat` (the direct pipeline's
    /// format-matching pattern): built lazily on first use, cached per format.
    private func compositePipeline(for colorFormat: MTLPixelFormat) -> MTLRenderPipelineState? {
        if let compositePipeline, compositePipelineColorFormat == colorFormat {
            return compositePipeline
        }
        guard let library,
              let pipeline = try? MetalPipelineFactory.makeScreenSpaceReflectionCompositePipelineState(
                  device: device, library: library, colorPixelFormat: colorFormat) else {
            return nil
        }
        compositePipeline = pipeline
        compositePipelineColorFormat = colorFormat
        return pipeline
    }

    /// Encodes the temporally stabilized reflection chain: the ray-march writes its
    /// premultiplied contribution into the dedicated reflection target, the shared temporal
    /// accumulator (`f_ssgi_temporal`) filters it against the velocity-reprojected history, and the
    /// composite additively blends the stabilized result into `sceneColor`. Returns `false` when a
    /// pipeline or target is unavailable — the caller falls back to the direct path, so a failure
    /// costs stabilization, never the reflections.
    func encodeTemporalReflections(
        colorSource: MTLTexture,
        sceneColor: MTLTexture,
        motion: MTLTexture,
        uniforms: GPUSSRUniforms,
        feedback: Float,
        rayTracedFallback: RayTracedFallbackResources? = nil,
        commandBuffer: MTLCommandBuffer
    ) -> Bool {
        // The fallback variant replaces the trace pipeline; a variant-build failure downgrades to
        // the march-only trace rather than losing reflections.
        var activeFallback = rayTracedFallback
        var activeTracePipeline = tracePipeline
        if activeFallback != nil {
            if let rtPipeline = rtTracePipelineLazily() {
                activeTracePipeline = rtPipeline
            } else {
                activeFallback = nil
            }
        }
        guard let activeTracePipeline, let temporalPipeline,
              let compositePipeline = compositePipeline(for: sceneColor.pixelFormat),
              let gBufferTexture, let gBufferDepthTexture,
              let targets = temporalTargets(width: sceneColor.width, height: sceneColor.height) else {
            return false
        }
        let readIndex = historyIndex
        let writeIndex = 1 - historyIndex
        let readHistory = targets.history[readIndex]
        let writeHistory = targets.history[writeIndex]

        // 1) Trace: the direct path's fragment, retargeted at the reflection texture (no blending;
        //    misses write the clear zero, matching the direct path's no-op contribution).
        let traceDescriptor = MTLRenderPassDescriptor()
        traceDescriptor.colorAttachments[0].texture = targets.reflection
        traceDescriptor.colorAttachments[0].loadAction = .clear
        traceDescriptor.colorAttachments[0].storeAction = .store
        traceDescriptor.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
        guard let traceEncoder = commandBuffer.makeRenderCommandEncoder(descriptor: traceDescriptor) else {
            return false
        }
        traceEncoder.label = "SSR Trace"
        var traceUniforms = uniforms
        if let activeFallback {
            guard bindRayTracedFallback(activeFallback, encoder: traceEncoder) else {
                traceEncoder.endEncoding()
                return false
            }
        } else {
            traceUniforms.rtOptions.x = 0
        }
        traceEncoder.setRenderPipelineState(activeTracePipeline)
        traceEncoder.setFragmentTexture(colorSource, index: 0)
        traceEncoder.setFragmentTexture(gBufferTexture, index: 1)
        traceEncoder.setFragmentTexture(gBufferDepthTexture, index: 2)
        traceEncoder.setFragmentBytes(&traceUniforms, length: MemoryLayout<GPUSSRUniforms>.stride, index: 0)
        traceEncoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        traceEncoder.endEncoding()

        // 2) Temporal accumulation: the SSGI history shader — reproject the previous accumulated
        //    reflections through the velocity target, clamp to the current trace's 3×3 min-max box,
        //    blend with the Karis luminance-weighted feedback. Only `params1.y/z` (feedback /
        //    history-valid) are read from the uniforms; the matrices are unused by this stage.
        var temporalUniforms = GPUSSGIUniforms(
            viewProj: matrix_identity_float4x4,
            invViewProj: matrix_identity_float4x4,
            cameraPos: .zero,
            params0: .zero,
            params1: SIMD4<Float>(0, feedback, historyValid ? 1 : 0, 0),
            depthParams: .zero)
        let temporalDescriptor = MTLRenderPassDescriptor()
        temporalDescriptor.colorAttachments[0].texture = writeHistory
        temporalDescriptor.colorAttachments[0].loadAction = .dontCare
        temporalDescriptor.colorAttachments[0].storeAction = .store
        guard let temporalEncoder = commandBuffer.makeRenderCommandEncoder(descriptor: temporalDescriptor) else {
            return false
        }
        temporalEncoder.label = "SSR Temporal"
        temporalEncoder.setRenderPipelineState(temporalPipeline)
        temporalEncoder.setFragmentTexture(targets.reflection, index: 0)
        temporalEncoder.setFragmentTexture(readHistory, index: 1)
        temporalEncoder.setFragmentTexture(motion, index: 2)
        temporalEncoder.setFragmentBytes(&temporalUniforms, length: MemoryLayout<GPUSSGIUniforms>.stride, index: 0)
        temporalEncoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        temporalEncoder.endEncoding()

        // 3) Composite: additively blend the stabilized contribution into the scene color — the
        //    direct path's one/one blend, applied after the history filtering.
        let compositeDescriptor = MTLRenderPassDescriptor()
        compositeDescriptor.colorAttachments[0].texture = sceneColor
        compositeDescriptor.colorAttachments[0].loadAction = .load
        compositeDescriptor.colorAttachments[0].storeAction = .store
        guard let compositeEncoder = commandBuffer.makeRenderCommandEncoder(descriptor: compositeDescriptor) else {
            return false
        }
        compositeEncoder.label = "SSR Composite"
        compositeEncoder.setRenderPipelineState(compositePipeline)
        compositeEncoder.setFragmentTexture(writeHistory, index: 0)
        compositeEncoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        compositeEncoder.endEncoding()

        historyIndex = writeIndex
        historyValid = true
        return true
    }

    /// Encodes the fullscreen reflection ray-march, additively blending the result into the bound color
    /// attachment. `colorSource` must be a copy of that attachment (see ``colorSource(width:height:pixelFormat:)``).
    /// With `rayTracedFallback` supplied, marches that miss trace the hardware fallback instead of
    /// fading to nothing; a variant-build failure downgrades to the march-only pipeline.
    func encodeReflections(
        colorSource: MTLTexture,
        uniforms: GPUSSRUniforms,
        rayTracedFallback: RayTracedFallbackResources? = nil,
        encoder: MTLRenderCommandEncoder
    ) {
        // The bound color attachment is always the texture `colorSource` was copied from, so the
        // source's format is the target's format — resolve the format-matched pipeline from it.
        var activeFallback = rayTracedFallback
        var pipeline: MTLRenderPipelineState?
        if activeFallback != nil {
            pipeline = rtReflectionPipeline(for: colorSource.pixelFormat)
            if pipeline == nil { activeFallback = nil }
        }
        if pipeline == nil {
            pipeline = reflectionPipeline(for: colorSource.pixelFormat)
        }
        guard let pipeline, let gBufferTexture, let gBufferDepthTexture else { return }
        var uniforms = uniforms
        if let activeFallback {
            guard bindRayTracedFallback(activeFallback, encoder: encoder) else { return }
        } else {
            uniforms.rtOptions.x = 0
        }
        encoder.setRenderPipelineState(pipeline)
        encoder.setFragmentTexture(colorSource, index: 0)
        encoder.setFragmentTexture(gBufferTexture, index: 1)
        encoder.setFragmentTexture(gBufferDepthTexture, index: 2)
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<GPUSSRUniforms>.stride, index: 0)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
    }
}
