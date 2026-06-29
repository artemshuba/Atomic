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
    private(set) var gBufferTexture: MTLTexture?
    private var gBufferDepthTexture: MTLTexture?

    init(device: MTLDevice) {
        self.device = device
    }

    /// Whether the prepass pipeline is ready (set once the shader library is configured).
    var isReady: Bool { gBufferPipeline != nil }

    @MainActor
    func configure(library: MTLLibrary) throws {
        gBufferPipeline = try MetalPipelineFactory.makeGBufferPipelineState(
            device: device,
            library: library,
            colorPixelFormat: Self.gBufferPixelFormat,
            depthPixelFormat: Self.gBufferDepthFormat)
    }

    func reset() {
        gBufferTexture = nil
        gBufferDepthTexture = nil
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
        depthDescriptor.usage = [.renderTarget]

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
        descriptor.depthAttachment.storeAction = .dontCare
        return descriptor
    }

    /// The configured G-buffer prepass pipeline, or `nil` before `configure`.
    var pipeline: MTLRenderPipelineState? { gBufferPipeline }
}
