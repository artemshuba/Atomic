import Foundation
import Metal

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

    private let device: MTLDevice
    private var gBufferPipeline: MTLRenderPipelineState?
    private var ssrPipeline: MTLRenderPipelineState?
    private var ssrPipelineColorFormat: MTLPixelFormat = .invalid
    /// HDR ordering: format-matched ray-march variant for when the scene color is the HDR
    /// transient (`rgba16Float`) instead of the configured format. Lazily built, cached per format.
    private var formatMatchedSSRPipeline: MTLRenderPipelineState?
    private var formatMatchedSSRPipelineColorFormat: MTLPixelFormat = .invalid
    private var library: MTLLibrary?
    private(set) var gBufferTexture: MTLTexture?
    private(set) var gBufferDepthTexture: MTLTexture?
    private var colorSourceTexture: MTLTexture?
    private var colorSourceFormat: MTLPixelFormat = .invalid

    init(device: MTLDevice) {
        self.device = device
    }

    /// Whether the prepass + ray-march pipelines are ready (set once the shader library is configured).
    var isReady: Bool { gBufferPipeline != nil && ssrPipeline != nil }

    @MainActor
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

    func reset() {
        gBufferTexture = nil
        gBufferDepthTexture = nil
        colorSourceTexture = nil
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
    func colorSource(width: Int, height: Int, pixelFormat: MTLPixelFormat) -> MTLTexture? {
        guard width > 0, height > 0 else { return nil }
        if let texture = colorSourceTexture,
           texture.width == width, texture.height == height, colorSourceFormat == pixelFormat {
            return texture
        }
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: pixelFormat, width: width, height: height, mipmapped: false)
        descriptor.storageMode = .private
        descriptor.usage = [.shaderRead]
        guard let texture = device.makeTexture(descriptor: descriptor) else {
            colorSourceTexture = nil
            return nil
        }
        texture.label = "SSR Scene Color Source"
        colorSourceTexture = texture
        colorSourceFormat = pixelFormat
        return texture
    }

    /// Encodes the fullscreen reflection ray-march, additively blending the result into the bound color
    /// attachment. `colorSource` must be a copy of that attachment (see ``colorSource(width:height:pixelFormat:)``).
    func encodeReflections(
        colorSource: MTLTexture,
        uniforms: GPUSSRUniforms,
        encoder: MTLRenderCommandEncoder
    ) {
        // The bound color attachment is always the texture `colorSource` was copied from, so the
        // source's format is the target's format — resolve the format-matched pipeline from it.
        guard let pipeline = reflectionPipeline(for: colorSource.pixelFormat),
              let gBufferTexture, let gBufferDepthTexture else { return }
        var uniforms = uniforms
        encoder.setRenderPipelineState(pipeline)
        encoder.setFragmentTexture(colorSource, index: 0)
        encoder.setFragmentTexture(gBufferTexture, index: 1)
        encoder.setFragmentTexture(gBufferDepthTexture, index: 2)
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<GPUSSRUniforms>.stride, index: 0)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
    }
}
