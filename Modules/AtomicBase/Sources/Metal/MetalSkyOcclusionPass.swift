import Foundation
import Metal
import simd

/// The top-down height map behind ``RendererSkyOcclusionSettings``: the shadow casters' depth seen
/// straight from above through an orthographic projection, bound at fragment texture 33 for
/// `sky_occlusion_visibility`. Reuses the shadow passes' depth-only pipeline (`v_shadow`), honours the
/// section cut like they do, and redraws only when the casters, the covered region or the size change.
///
/// With each map it works out its ranges (`SkyOcclusion.metal`), bound at fragment texture 40: per tile of
/// ``tileTexels`` texels, the lowest caster top within ``nearReach``, the highest within the rays' reach and the
/// highest along each slanted ray. The forward shader reads them once per surface and skips every tap where they
/// settle the answer: deep in a room, where everything round is under the roof, and out in the open, where nothing
/// within the rays' reach stands above it. Near an opening, a roof's edge or on a wall outside it still taps the
/// map, but only along the rays that may meet something. The rays reach as far as their farthest probe that counts
/// (``rayFarthestProbe``).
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
        /// The map's ranges, five blocks of tiles side by side (RGBA32Float): x = the lowest caster top within
        /// ``nearReach``, y = the highest within the rays' reach; then the highest along rays 0-3 and 4-7; then the
        /// same past each ray's first probe.
        var ranges: MTLTexture
    }

    /// Mirrors `SkyOcclusionRangeUniforms` in `SkyOcclusion.metal`.
    private struct RangeUniforms {
        var map: SIMD4<Float>
        var spread: SIMD4<UInt32>
    }

    /// Height-map texels across a tile of the ranges; mirrors `skyOcclusionTileTexels` (AtomicLightingABI.h).
    static let tileTexels = 8
    /// How far from a surface its nearest taps reach, metres: the forward shader's `skyOcclusionFacingReach`, a
    /// step out the way a wall faces, past every other near tap (`skyOcclusionEdge`).
    static let nearReach: Float = 0.4
    /// How far out the farthest probe that counts sits on a slanted ray, a share of the reach: `sky_occlusion_visibility`
    /// probes at (k/4)³ of it and fades what blocks to nothing at the reach, so the fourth probe never counts.
    static let rayFarthestProbe: Float = 27.0 / 64.0
    /// How far out a slanted ray's second probe sits, a share of the reach: (2/4)³.
    static let raySecondProbe: Float = 8.0 / 64.0
    /// Blocks of tiles side by side in the ranges texture: the near and rays' ranges, then two of the rays' tops,
    /// then two of their tops past the first probe.
    static let rangeBlocks = 5

    /// Margin around the casters' bounds, metres, so a ray leaving the region still finds open sky.
    private static let regionMargin: Float = 1
    /// Clearance above the highest caster and below the lowest, metres.
    private static let verticalMargin: Float = 0.5

    private let device: MTLDevice
    private var pipeline: MTLRenderPipelineState?
    private var depthState: MTLDepthStencilState?
    private var tileRangesPipeline: MTLComputePipelineState?
    private var spreadRangesPipeline: MTLComputePipelineState?
    private var rayRangesPipeline: MTLComputePipelineState?
    private var texture: MTLTexture?
    /// The ranges, each tile's own range, and the texture the own ranges spread across into before they spread
    /// down.
    private var rangeTexture: MTLTexture?
    private var ownRangeTexture: MTLTexture?
    private var rangeScratchTexture: MTLTexture?
    /// What the current map was drawn from; a match skips the redraw.
    private var drawnKey: DrawKey?
    /// What the current ranges were worked out from; a match skips them.
    private var rangesKey: RangesKey?
    /// One tile of ranges that settle nothing: the lowest top far below, the highest and every ray's far above.
    private var unsettledRangeTexture: MTLTexture?
    private(set) var output: Output?
    /// Height maps drawn since creation, for tests of the reuse.
    private(set) var drawCount = 0
    /// Ranges worked out since creation, for tests of the reuse.
    private(set) var rangeCount = 0
    /// Whether the forward shader gets the ranges; tests turn it off to compare with the taps alone.
    var usesRanges = true

    private struct DrawKey: Equatable {
        var casterGeneration: UInt64
        var region: AxisAlignedBoundingBox
        var mapSize: Int
    }

    private struct RangesKey: Equatable {
        var map: DrawKey
        var reach: Float
    }

    init(device: MTLDevice) {
        self.device = device
    }

    /// A failed command cannot leave a map the next frame would reuse.
    func invalidateCachedContents() {
        drawnKey = nil
        rangesKey = nil
    }

    func configure(library: MTLLibrary) throws {
        pipeline = try MetalPipelineFactory.makeShadowPipelineState(device: device, library: library)
        depthState = MetalPipelineFactory.makeDepthState(device: device)
        tileRangesPipeline = try MetalPipelineFactory.makeComputePipelineState(
            device: device, library: library, function: "sky_occlusion_tile_ranges")
        spreadRangesPipeline = try MetalPipelineFactory.makeComputePipelineState(
            device: device, library: library, function: "sky_occlusion_spread_ranges")
        rayRangesPipeline = try MetalPipelineFactory.makeComputePipelineState(
            device: device, library: library, function: "sky_occlusion_ray_ranges")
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
        guard settings.isEnabled, settings.shelteredChannels == nil, let pipeline, let depthState,
              let region = settings.bounds ?? casterBounds(snapshot) else {
            output = nil
            return
        }

        let key = DrawKey(casterGeneration: casterGeneration, region: region, mapSize: settings.mapSize)
        let layout = Self.layout(region: region, mapSize: settings.mapSize)
        guard let texture = ensureTexture(size: settings.mapSize),
              let rangeTexture = ensureRangeTextures(mapSize: settings.mapSize) else {
            output = nil
            return
        }
        if key != drawnKey {
            encode(snapshot: snapshot, viewProjection: layout.viewProjection, texture: texture,
                   pipeline: pipeline, depthState: depthState, commandBuffer: commandBuffer,
                   resourceCache: resourceCache, stats: &stats)
            drawnKey = key
        }
        let rangesKey = RangesKey(map: key, reach: settings.reach)
        if rangesKey != self.rangesKey {
            encodeRanges(heights: texture, layout: layout, reach: settings.reach, commandBuffer: commandBuffer)
            self.rangesKey = rangesKey
        }
        guard let ranges = usesRanges ? rangeTexture : ensureUnsettledRangeTexture() else {
            output = nil
            return
        }
        output = Output(texture: texture, viewProjection: layout.viewProjection, top: layout.top,
                        depthRange: layout.depthRange, texelWorldSize: layout.texelWorldSize, ranges: ranges)
    }

    /// Tiles across the ranges of a map of `mapSize` texels.
    static func tileCount(mapSize: Int) -> Int {
        (mapSize + tileTexels - 1) / tileTexels
    }

    /// Tiles round a surface's own that hold every texel its taps `distance` metres away may filter.
    static func tileReach(distance: Float, texelWorldSize: Float) -> UInt32 {
        UInt32(((distance / max(texelWorldSize, 1e-6) + 1) / Float(tileTexels)).rounded(.up))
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

    private func ensureRangeTextures(mapSize: Int) -> MTLTexture? {
        let tiles = Self.tileCount(mapSize: mapSize)
        if let rangeTexture, ownRangeTexture != nil, rangeScratchTexture != nil, rangeTexture.height == tiles {
            return rangeTexture
        }
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba32Float, width: tiles * Self.rangeBlocks, height: tiles, mipmapped: false)
        descriptor.storageMode = .private
        descriptor.usage = [.shaderRead, .shaderWrite]
        rangeTexture = device.makeTexture(descriptor: descriptor)
        rangeTexture?.label = "Sky Occlusion Ranges"
        descriptor.pixelFormat = .rg32Float
        descriptor.width = tiles
        ownRangeTexture = device.makeTexture(descriptor: descriptor)
        ownRangeTexture?.label = "Sky Occlusion Tile Ranges"
        rangeScratchTexture = device.makeTexture(descriptor: descriptor)
        rangeScratchTexture?.label = "Sky Occlusion Ranges Across"
        rangesKey = nil
        return ownRangeTexture == nil || rangeScratchTexture == nil ? nil : rangeTexture
    }

    private func ensureUnsettledRangeTexture() -> MTLTexture? {
        if let unsettledRangeTexture { return unsettledRangeTexture }
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba32Float, width: Self.rangeBlocks, height: 1, mipmapped: false)
        descriptor.usage = [.shaderRead]
        let texture = device.makeTexture(descriptor: descriptor)
        let low = -Float.greatestFiniteMagnitude
        let high = Float.greatestFiniteMagnitude
        var ranges: [Float] = [low, high, 0, 0] + [Float](repeating: high, count: 16)
        texture?.replace(region: MTLRegionMake2D(0, 0, Self.rangeBlocks, 1), mipmapLevel: 0, withBytes: &ranges,
                         bytesPerRow: MemoryLayout<Float>.stride * 4 * Self.rangeBlocks)
        texture?.label = "Sky Occlusion Ranges (unsettled)"
        unsettledRangeTexture = texture
        return texture
    }

    /// Works the ranges out from `heights`: each tile's own, then from those the rays' tops into the ranges' later
    /// blocks, and the near and rays' ranges spread across into the scratch texture and down into the first block.
    private func encodeRanges(heights: MTLTexture, layout: (viewProjection: Matrix4x4, top: Float, depthRange: Float,
                                                           texelWorldSize: Float),
                              reach: Float, commandBuffer: MTLCommandBuffer) {
        guard let tileRangesPipeline, let spreadRangesPipeline, let rayRangesPipeline, let rangeTexture,
              let ownRangeTexture, let rangeScratchTexture, let encoder = commandBuffer.makeComputeCommandEncoder() else { return }

        encoder.label = "Sky Occlusion Ranges"
        let tileWorldSize = layout.texelWorldSize * Float(Self.tileTexels)
        var uniforms = RangeUniforms(
            map: SIMD4<Float>(layout.top, layout.depthRange, reach * Self.rayFarthestProbe / tileWorldSize,
                              reach * Self.raySecondProbe / tileWorldSize),
            spread: SIMD4<UInt32>(Self.tileReach(distance: Self.nearReach, texelWorldSize: layout.texelWorldSize),
                                  Self.tileReach(distance: reach * Self.rayFarthestProbe,
                                                 texelWorldSize: layout.texelWorldSize), 0, 0))
        let grid = MTLSize(width: ownRangeTexture.width, height: ownRangeTexture.height, depth: 1)
        var boundPipeline: MTLComputePipelineState?
        var boundTextures: [MTLTexture?] = [nil, nil]
        func dispatch(_ pipeline: MTLComputePipelineState, from source: MTLTexture, to destination: MTLTexture) {
            // The debug layer counts setting the same pipeline or texture again as redundant.
            if boundPipeline !== pipeline {
                encoder.setComputePipelineState(pipeline)
                boundPipeline = pipeline
            }
            encoder.setBytes(&uniforms, length: MemoryLayout<RangeUniforms>.stride, index: 0)
            for (index, texture) in [source, destination].enumerated() where boundTextures[index] !== texture {
                encoder.setTexture(texture, index: index)
                boundTextures[index] = texture
            }
            let width = pipeline.threadExecutionWidth
            let height = max(pipeline.maxTotalThreadsPerThreadgroup / width, 1)
            encoder.dispatchThreads(grid, threadsPerThreadgroup: MTLSize(width: width, height: height, depth: 1))
        }

        dispatch(tileRangesPipeline, from: heights, to: ownRangeTexture)
        dispatch(rayRangesPipeline, from: ownRangeTexture, to: rangeTexture)
        dispatch(spreadRangesPipeline, from: ownRangeTexture, to: rangeScratchTexture)
        uniforms.spread.z = 1
        dispatch(spreadRangesPipeline, from: rangeScratchTexture, to: rangeTexture)
        encoder.endEncoding()
        rangeCount += 1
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
            guard let buffers = resourceCache.cachedBuffers(for: item.mesh, slot: item.meshSlot, stats: &stats) else { continue }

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
