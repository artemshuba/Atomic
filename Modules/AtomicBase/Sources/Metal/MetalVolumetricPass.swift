// atomic-feature: environment.volumetrics sweep

import Metal
import simd

/// GPU uniforms for ``MetalVolumetricPass`` — mirrors the MSL `VolumetricPassUniforms`.
struct GPUVolumetricPassUniforms {
    /// Clip→world transform used to reconstruct each pixel's march endpoint from device depth.
    var invViewProj: simd_float4x4
}

/// Deferred reduced-resolution volumetric raymarch.
///
/// Evaluates the single-scattering volumetric integral in a fullscreen pass at
/// `RendererVolumetricSettings.resolutionScale × native` instead of per forward fragment: the
/// fragment reconstructs the march endpoint from the resolved opaque scene depth, jitters the march
/// start with per-pixel interleaved gradient noise, and writes premultiplied in-scatter + coverage
/// (`1 − transmittance`) plus the marched device depth. ``MetalReducedResolutionCompositePass``
/// then composites the result source-over into the full-resolution HDR scene color before the
/// transparent pass, SSR, and tone mapping.
///
/// The integral is `integrate_volumetric_medium` — the same shader function the inline forward path
/// applies — so deferred and inline output agree. Shadow textures that are absent this frame are
/// replaced by tiny placeholder textures (the shader's runtime guards never sample them, but Metal
/// requires every referenced argument bound).
final class MetalVolumetricPass {
    private let device: MTLDevice
    private var pipeline: MTLRenderPipelineState
    private let textureSampler: MTLSamplerState?
    private let shadowSampler: MTLSamplerState?
    private var placeholderShadowArray: MTLTexture?
    private var placeholderPointCubeArray: MTLTexture?

    init(device: MTLDevice, library: MTLLibrary) throws {
        self.device = device
        pipeline = try MetalPipelineFactory.makeVolumetricPipelineState(device: device, library: library)
        textureSampler = MetalPipelineFactory.makeDefaultSamplerState(device: device)
        shadowSampler = MetalPipelineFactory.makeShadowSamplerState(device: device)
    }

    /// Encodes the volumetric march into `colorTarget` (rgba16Float, premultiplied in-scatter +
    /// coverage) and `depthTarget` (r32Float marched depth), both at the reduced size. `sceneDepth`
    /// is the full-resolution resolved opaque depth (must be shader-readable); shadow bindings may
    /// be `nil` when the frame has no caster of that type.
    func encode(
        sceneDepth: MTLTexture,
        directionalShadowTexture: MTLTexture?,
        pointShadowCubeArray: MTLTexture?,
        spotShadowDepthArray: MTLTexture?,
        lightBuffer: MTLBuffer,
        frameUniforms: GPUFrameUniforms,
        inverseViewProjection: simd_float4x4,
        colorTarget: MTLTexture,
        depthTarget: MTLTexture,
        commandBuffer: MTLCommandBuffer
    ) {
        let descriptor = MTLRenderPassDescriptor()
        descriptor.colorAttachments[0].texture = colorTarget
        descriptor.colorAttachments[0].loadAction = .dontCare
        descriptor.colorAttachments[0].storeAction = .store
        descriptor.colorAttachments[1].texture = depthTarget
        descriptor.colorAttachments[1].loadAction = .dontCare
        descriptor.colorAttachments[1].storeAction = .store
        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: descriptor) else { return }
        encoder.label = "Deferred Volumetrics"
        encoder.setRenderPipelineState(pipeline)
        encoder.setFragmentTexture(sceneDepth, index: 0)
        encoder.setFragmentTexture(directionalShadowTexture ?? placeholderDepthArray(), index: 1)
        encoder.setFragmentTexture(pointShadowCubeArray ?? placeholderCubeArray(), index: 2)
        encoder.setFragmentTexture(spotShadowDepthArray ?? placeholderDepthArray(), index: 3)
        var uniforms = GPUVolumetricPassUniforms(invViewProj: inverseViewProjection)
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<GPUVolumetricPassUniforms>.stride, index: 0)
        var frame = frameUniforms
        encoder.setFragmentBytes(&frame, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)
        encoder.setFragmentBuffer(lightBuffer, offset: 0, index: 2)
        if let textureSampler {
            encoder.setFragmentSamplerState(textureSampler, index: 0)
        }
        if let shadowSampler {
            encoder.setFragmentSamplerState(shadowSampler, index: 1)
        }
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        encoder.endEncoding()
    }

    private func placeholderDepthArray() -> MTLTexture? {
        if let placeholderShadowArray { return placeholderShadowArray }
        let descriptor = MTLTextureDescriptor()
        descriptor.textureType = .type2DArray
        descriptor.pixelFormat = .depth32Float
        descriptor.width = 1
        descriptor.height = 1
        descriptor.arrayLength = 1
        descriptor.usage = [.shaderRead]
        descriptor.storageMode = .private
        placeholderShadowArray = device.makeTexture(descriptor: descriptor)
        return placeholderShadowArray
    }

    private func placeholderCubeArray() -> MTLTexture? {
        if let placeholderPointCubeArray { return placeholderPointCubeArray }
        let descriptor = MTLTextureDescriptor()
        descriptor.textureType = .typeCubeArray
        descriptor.pixelFormat = .r32Float
        descriptor.width = 1
        descriptor.height = 1
        descriptor.arrayLength = 1
        descriptor.usage = [.shaderRead]
        descriptor.storageMode = .private
        placeholderPointCubeArray = device.makeTexture(descriptor: descriptor)
        return placeholderPointCubeArray
    }
}
