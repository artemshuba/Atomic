// atomic-feature: lighting.raster_gi

import Foundation
import Metal
import simd

/// The top-down height map behind ``RendererSkyOcclusionSettings``: the shadow casters' depth seen
/// straight from above through an orthographic projection, bound at fragment texture 33 for
/// `sky_occlusion_visibility`. Reuses the shadow passes' depth-only pipeline (`v_shadow`), honours the
/// section cut like they do, and redraws only when the casters, the covered region or the size change.
///
/// Encoding is nonisolated for the render worker; the renderer serializes access.
final class MetalSkyOcclusionPass: @unchecked Sendable {
    /// What the forward pass needs to sample the map.
    struct Output {
        var texture: MTLTexture
        /// World → clip of the map.
        var viewProjection: Matrix4x4
        /// World height of the map's top plane (depth 0).
        var top: Float
        /// Metres the depth range spans below ``top`` (depth 1).
        var depthRange: Float
        /// World size of one texel, metres.
        var texelWorldSize: Float
    }

    /// Margin around the casters' bounds, metres, so a ray leaving the region still finds open sky.
    private static let regionMargin: Float = 1
    /// Clearance above the highest caster and below the lowest, metres.
    private static let verticalMargin: Float = 0.5

    private let device: MTLDevice
    private var pipeline: MTLRenderPipelineState?
    private var depthState: MTLDepthStencilState?
    private var texture: MTLTexture?
    /// What the current map was drawn from; a match skips the redraw.
    private var drawnKey: DrawKey?
    private(set) var output: Output?
    /// Height maps drawn since creation, for tests of the reuse.
    private(set) var drawCount = 0

    private struct DrawKey: Equatable {
        var casterGeneration: UInt64
        var region: AxisAlignedBoundingBox
        var mapSize: Int
    }

    init(device: MTLDevice) {
        self.device = device
    }

    /// A failed command cannot leave a map the next frame would reuse.
    func invalidateCachedContents() {
        drawnKey = nil
    }

    @MainActor
    func configure(library: MTLLibrary) throws {
        pipeline = try MetalPipelineFactory.makeShadowPipelineState(device: device, library: library)
        depthState = MetalPipelineFactory.makeDepthState(device: device)
    }

    /// Draws the map when `settings` enable it and its inputs changed; clears ``output`` when off.
    func render(
        snapshot: RenderFrameSnapshot,
        settings: RendererSkyOcclusionSettings,
        casterGeneration: UInt64,
        commandBuffer: MTLCommandBuffer,
        resourceCache: MetalResourceCache,
        stats: inout RendererStats
    ) {
        guard settings.isEnabled, let pipeline, let depthState,
              let region = settings.bounds ?? casterBounds(snapshot) else {
            output = nil
            return
        }

        let key = DrawKey(casterGeneration: casterGeneration, region: region, mapSize: settings.mapSize)
        let layout = Self.layout(region: region, mapSize: settings.mapSize)
        guard let texture = ensureTexture(size: settings.mapSize) else {
            output = nil
            return
        }
        if key != drawnKey {
            encode(snapshot: snapshot, viewProjection: layout.viewProjection, texture: texture,
                   pipeline: pipeline, depthState: depthState, commandBuffer: commandBuffer,
                   resourceCache: resourceCache, stats: &stats)
            drawnKey = key
        }
        output = Output(texture: texture, viewProjection: layout.viewProjection, top: layout.top,
                        depthRange: layout.depthRange, texelWorldSize: layout.texelWorldSize)
    }

    // MARK: - Layout

    /// The orthographic view from above the region: x across, z down the map, depth falling from the
    /// region's top.
    static func layout(region: AxisAlignedBoundingBox, mapSize: Int)
        -> (viewProjection: Matrix4x4, top: Float, depthRange: Float, texelWorldSize: Float) {
        let top = region.max.y + verticalMargin
        let depthRange = max(top - (region.min.y - verticalMargin), 0.1)
        let center = (region.min + region.max) * 0.5
        // A square map, so a texel is the same size across and down.
        let halfExtent = max(region.max.x - region.min.x, region.max.z - region.min.z) * 0.5 + regionMargin
        let view = Matrix4x4([
            1, 0, 0, -center.x,
            0, 0, -1, center.z,
            0, 1, 0, -top,
            0, 0, 0, 1
        ])
        let projection = Matrix4x4([
            1 / halfExtent, 0, 0, 0,
            0, 1 / halfExtent, 0, 0,
            0, 0, -1 / depthRange, 0,
            0, 0, 0, 1
        ])
        return (projection * view, top, depthRange, 2 * halfExtent / Float(mapSize))
    }

    private func casterBounds(_ snapshot: RenderFrameSnapshot) -> AxisAlignedBoundingBox? {
        var bounds: AxisAlignedBoundingBox?
        for item in snapshot.shadowItems.hot where item.castsShadow {
            guard let itemBounds = item.worldBounds else { continue }
            bounds = bounds?.union(itemBounds) ?? itemBounds
        }
        return bounds
    }

    // MARK: - Encoding

    private func ensureTexture(size: Int) -> MTLTexture? {
        if let texture, texture.width == size {
            return texture
        }
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float, width: size, height: size, mipmapped: false)
        descriptor.storageMode = .private
        descriptor.usage = [.renderTarget, .shaderRead]
        texture = device.makeTexture(descriptor: descriptor)
        texture?.label = "Sky Occlusion Height Map"
        drawnKey = nil
        return texture
    }

    private func encode(
        snapshot: RenderFrameSnapshot,
        viewProjection: Matrix4x4,
        texture: MTLTexture,
        pipeline: MTLRenderPipelineState,
        depthState: MTLDepthStencilState,
        commandBuffer: MTLCommandBuffer,
        resourceCache: MetalResourceCache,
        stats: inout RendererStats
    ) {
        let descriptor = MTLRenderPassDescriptor()
        descriptor.depthAttachment.texture = texture
        descriptor.depthAttachment.loadAction = .clear
        descriptor.depthAttachment.storeAction = .store
        descriptor.depthAttachment.clearDepth = 1.0
        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: descriptor) else { return }

        encoder.label = "Sky Occlusion"
        encoder.setRenderPipelineState(pipeline)
        encoder.setDepthStencilState(depthState)
        encoder.setFrontFacing(.counterClockwise)
        // Two-sided: a ceiling seen from above is its back face.
        encoder.setCullMode(.none)
        encoder.setViewport(MTLViewport(originX: 0, originY: 0, width: Double(texture.width),
                                        height: Double(texture.height), znear: 0, zfar: 1))
        var matrix = viewProjection.metalSIMD
        encoder.setVertexBytes(&matrix, length: MemoryLayout<simd_float4x4>.stride, index: 1)
        var clipEquation = GPUSectionCutEquations(snapshot.clipPlane)
        encoder.setVertexBytes(&clipEquation, length: MemoryLayout<GPUSectionCutEquations>.stride, index: 3)
        let hasClipPlane = snapshot.clipPlane != nil

        let items = snapshot.shadowItems
        for item in items.hot where item.castsShadow && item.vertexCount > 0 {
            guard let buffers = resourceCache.cachedBuffers(for: item.mesh, stats: &stats) else { continue }

            let participatesInClip = hasClipPlane && !item.ignoresClipPlane && item.renderLayer != .background
            let transforms = items.cold.indices.contains(item.coldIndex)
                ? items.cold[item.coldIndex].copyTransforms(hot: item) : [(item.worldMatrix, item.normalMatrix)]
            encoder.setVertexBuffer(buffers.vertexBuffer, offset: 0, index: 0)
            for transform in transforms {
                var drawUniforms = GPUDrawUniforms(
                    model: transform.world.metalSIMD,
                    normalMatrix: transform.normal,
                    clipControl: SIMD4<Float>(participatesInClip ? 1 : 0, 0, 0, 0))
                encoder.setVertexBytes(&drawUniforms, length: MemoryLayout<GPUDrawUniforms>.stride, index: 2)
                if let indexBuffer = buffers.indexBuffer {
                    encoder.drawIndexedPrimitives(type: .triangle, indexCount: buffers.indexCount,
                                                  indexType: .uint32, indexBuffer: indexBuffer, indexBufferOffset: 0)
                } else {
                    encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: buffers.vertexCount)
                }
            }
        }
        encoder.endEncoding()
        stats.skyOcclusionRedrawCount += 1
        drawCount += 1
    }
}
