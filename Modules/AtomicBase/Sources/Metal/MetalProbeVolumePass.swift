import Foundation
import Metal
import simd

/// The probe grid behind ``RendererProbeVolumeSettings``: owns the irradiance and distance atlases the
/// forward shader samples at fragment textures 34 and 35, and runs the update cycles that fill them
/// (`ProbeVolume.metal`). A cycle traces every probe's rays and folds them into the atlases; cycles run
/// after any change to the scene, the sun, the sky or the settings, then stop.
///
/// Encoding is nonisolated for the render worker; the renderer serializes access.
final class MetalProbeVolumePass: @unchecked Sendable {
    /// What the forward pass binds and writes into its frame uniforms.
    struct Output {
        var irradiance: MTLTexture
        var depth: MTLTexture
        var origin: SIMD4<Float>
        var spacing: SIMD4<Float>
        var counts: SIMD4<Float>
        var params: SIMD4<Float>
    }

    /// Where the probes sit and how big the atlases are.
    struct Layout: Equatable {
        var origin: SIMD3<Float>
        var spacing: Float
        var counts: SIMD3<Int32>
        var columns: Int
        var rays: Int

        var probeCount: Int { Int(counts.x) * Int(counts.y) * Int(counts.z) }
        var rows: Int { (probeCount + columns - 1) / columns }
    }

    /// Mirrors `ProbeVolumeUpdateUniforms` in `ProbeVolume.metal`.
    private struct UpdateUniforms {
        var origin: SIMD4<Float>
        var spacing: SIMD4<Float>
        var counts: SIMD4<Float>
        var params: SIMD4<Float>
        var rotation: simd_float4x4
        var skyRadiance: SIMD4<Float>
        var sunDirection: SIMD4<Float>
        var sunRadiance: SIMD4<Float>
        var options: SIMD4<Float>
    }

    /// Everything that, when it changes, sends the probes back to updating.
    private struct ContentKey: Equatable {
        var layout: Layout
        var casterGeneration: UInt64
        var sunDirection: SIMD4<Float>
        var sunRadiance: SIMD4<Float>
        var skyRadiance: SIMD4<Float>
        var hasEnvironmentCube: Bool
        var updateCycles: Int
    }

    private static let irradianceTile = 8
    private static let depthTile = 16
    /// Distance cap of the depth maps, in probe spacings: beyond it every surface is simply "far".
    private static let depthCapInSpacings: Float = 1.5
    /// Push along the normal and toward the viewer before the lookup, in probe spacings, so a surface
    /// does not test visibility against itself.
    private static let normalBiasInSpacings: Float = 0.2
    private static let viewBiasInSpacings: Float = 0.3
    /// Blend weight floor once the running mean has ~8 cycles. Each cycle adds one bounce through the
    /// previous atlases, so a low floor lags the bounces of a bright room by many cycles (1/16 left a white
    /// room 23% dark after the default 32); 1/8 keeps refining while still averaging the ray noise.
    private static let minimumBlend: Float = 1.0 / 8.0
    /// Cycles of a fresh solve that replace the atlases outright (weight 1) before the running mean starts:
    /// each adds a full bounce instead of a fraction of one. Capped at half of
    /// ``RendererProbeVolumeSettings/updateCycles`` so the rest still averages.
    private static let bounceWarmupCycles = 16
    /// The cycle a change restarts from: the old light is a good start, so the first cycles after a
    /// change move a third of the way, not all of it.
    private static let restartCycle = 2

    private let device: MTLDevice
    private var tracePipeline: MTLComputePipelineState?
    private var irradiancePipeline: MTLComputePipelineState?
    private var depthPipeline: MTLComputePipelineState?
    private var irradianceAtlas: MTLTexture?
    private var depthAtlas: MTLTexture?
    private var rayBuffer: MTLBuffer?
    private var blackCube: MTLTexture?
    private var contentKey: ContentKey?
    /// Cycles run since the last change.
    private var cycle = 0
    /// The cycle at which the running mean starts: cycles before it are bounce warm-up (weight 1).
    private var averagingStart = 0
    /// Cycles run since creation; also seeds each cycle's ray rotation.
    private(set) var totalCycles = 0
    /// Whether the atlases hold at least one cycle.
    private var atlasesHoldLight = false
    private var targetCycles = 0
    private(set) var output: Output?

    init(device: MTLDevice) {
        self.device = device
    }

    /// Whether the device can run the update (it traces through the hardware acceleration structure).
    var isSupported: Bool { device.supportsRaytracing && tracePipeline != nil }

    /// Whether cycles remain before the probes settle.
    var isUpdatePending: Bool { output != nil && cycle < targetCycles }

    func configure(library: MTLLibrary) throws {
        guard device.supportsRaytracing else { return }
        tracePipeline = try MetalPipelineFactory.makeComputePipelineState(
            device: device, library: library, function: "probe_volume_trace")
        irradiancePipeline = try MetalPipelineFactory.makeComputePipelineState(
            device: device, library: library, function: "probe_volume_blend_irradiance")
        depthPipeline = try MetalPipelineFactory.makeComputePipelineState(
            device: device, library: library, function: "probe_volume_blend_depth")
    }

    /// A failed command buffer may have left half-written atlases: start over.
    func invalidateCachedContents() {
        contentKey = nil
        atlasesHoldLight = false
        cycle = 0
        averagingStart = 0
    }

    /// The probe layout for `settings`, widening the spacing until the probes fit the budget.
    static func layout(for settings: RendererProbeVolumeSettings) -> Layout? {
        guard settings.isActive, let bounds = settings.bounds else { return nil }

        let lower = SIMD3<Float>(bounds.min.x, bounds.min.y, bounds.min.z)
        let upper = SIMD3<Float>(bounds.max.x, bounds.max.y, bounds.max.z)
        let extent = simd_max(upper - lower, SIMD3<Float>(repeating: 0))
        var spacing = settings.spacing
        var counts = SIMD3<Int32>(repeating: 1)
        for _ in 0..<32 {
            counts = SIMD3<Int32>(Int32((extent.x / spacing).rounded(.down)) + 1,
                                  Int32((extent.y / spacing).rounded(.down)) + 1,
                                  Int32((extent.z / spacing).rounded(.down)) + 1)
            let total = Int(counts.x) * Int(counts.y) * Int(counts.z)
            if total <= settings.maxProbeCount { break }
            spacing *= Float(pow(Double(total) / Double(settings.maxProbeCount), 1.0 / 3.0)) * 1.01
        }

        // Centre the grid in the region so the leftover is split between both faces.
        let covered = SIMD3<Float>(Float(counts.x - 1), Float(counts.y - 1), Float(counts.z - 1)) * spacing
        let origin = lower + (extent - covered) * 0.5
        let probeCount = Int(counts.x) * Int(counts.y) * Int(counts.z)
        let columns = max(1, Int(Double(probeCount).squareRoot().rounded(.up)))
        return Layout(origin: origin, spacing: spacing, counts: counts, columns: columns,
                      rays: settings.raysPerProbe)
    }

    /// Runs up to `maxCycles` update cycles when the settings ask for probes and anything changed since
    /// they settled, and publishes the atlases in ``output``. Clears ``output`` when off or unsupported.
    func update(
        settings: RendererProbeVolumeSettings,
        snapshot: RenderFrameSnapshot,
        environment: MetalForwardRenderPass.EnvironmentBindings,
        sky: SIMD4<Float>,
        casterGeneration: UInt64,
        maxCycles: Int,
        traceResources: () -> MetalPathTracerCoordinator.RasterRTReflectionResources?,
        commandBuffer: MTLCommandBuffer,
        stats: inout RendererStats
    ) {
        guard isSupported, let layout = Self.layout(for: settings),
              let irradiance = ensureTexture(&irradianceAtlas, layout: layout, tile: Self.irradianceTile,
                                             format: .rgba16Float, label: "Probe Volume Irradiance"),
              let depth = ensureTexture(&depthAtlas, layout: layout, tile: Self.depthTile,
                                        format: .rg16Float, label: "Probe Volume Depth") else {
            output = nil
            return
        }

        let spacing = layout.spacing
        let gridOrigin = SIMD4<Float>(layout.origin.x, layout.origin.y, layout.origin.z, 1)
        let gridSpacing = SIMD4<Float>(spacing, spacing, spacing, spacing * Self.depthCapInSpacings)
        let gridCounts = SIMD4<Float>(Float(layout.counts.x), Float(layout.counts.y), Float(layout.counts.z),
                                      Float(layout.columns))
        let gridParams = SIMD4<Float>(settings.intensity, settings.shelteredIntensity,
                                      spacing * Self.normalBiasInSpacings, spacing * Self.viewBiasInSpacings)

        // The sun: the brightest directional light, as the SSR hit shading picks it.
        var sun: RenderLight?
        for light in snapshot.lights where light.type == .directional {
            if let current = sun, current.intensity >= light.intensity { continue }
            sun = light
        }
        var sunDirection = SIMD4<Float>.zero
        var sunRadiance = SIMD4<Float>.zero
        if let sun {
            let direction = sun.direction.normalized()
            sunDirection = SIMD4<Float>(direction.x, direction.y, direction.z, 1)
            sunRadiance = SIMD4<Float>(sun.color.x * sun.intensity, sun.color.y * sun.intensity,
                                       sun.color.z * sun.intensity, 0)
        }
        let cube = environment.hasDiffuseIBL ? environment.irradianceTexture : nil
        let skyRadiance = SIMD4<Float>(sky.x, sky.y, sky.z, cube != nil ? environment.intensity : 0)

        let key = ContentKey(layout: layout, casterGeneration: casterGeneration, sunDirection: sunDirection,
                             sunRadiance: sunRadiance, skyRadiance: skyRadiance, hasEnvironmentCube: cube != nil,
                             updateCycles: settings.updateCycles)
        if key != contentKey {
            if contentKey?.layout != layout {
                atlasesHoldLight = false
            }
            if atlasesHoldLight {
                // The old light is a good start: no warm-up, the running mean resumes a few cycles in.
                cycle = min(Self.restartCycle, settings.updateCycles)
                averagingStart = 0
            } else {
                cycle = 0
                averagingStart = min(Self.bounceWarmupCycles, settings.updateCycles / 2)
            }
            contentKey = key
        }
        targetCycles = settings.updateCycles
        output = Output(irradiance: irradiance, depth: depth, origin: gridOrigin, spacing: gridSpacing,
                        counts: gridCounts, params: gridParams)
        stats.probeVolumeProbeCount = layout.probeCount

        let cycles = min(maxCycles, targetCycles - cycle)
        guard cycles > 0, let tracePipeline, let irradiancePipeline, let depthPipeline,
              let resources = traceResources(),
              let rays = ensureRayBuffer(layout: layout),
              let environmentCube = cube ?? makeBlackCube(),
              let encoder = commandBuffer.makeComputeCommandEncoder() else {
            stats.probeVolumeUpdatePending = isUpdatePending
            return
        }
        encoder.label = "Probe Volume Update"

        encoder.setBuffer(resources.triangleBuffer, offset: 0, index: 1)
        encoder.setBuffer(resources.accelerationFrame.instancePrimitiveOffsetBuffer, offset: 0, index: 2)
        encoder.setAccelerationStructure(resources.accelerationFrame.topLevelAccelerationStructure, bufferIndex: 3)
        for blas in resources.accelerationFrame.bottomLevelAccelerationStructures {
            encoder.useResource(blas, usage: .read)
        }
        encoder.setBuffer(rays, offset: 0, index: 4)

        for _ in 0..<cycles {
            var uniforms = UpdateUniforms(
                origin: gridOrigin, spacing: gridSpacing, counts: gridCounts, params: gridParams,
                rotation: Self.rotation(seed: totalCycles),
                skyRadiance: skyRadiance, sunDirection: sunDirection, sunRadiance: sunRadiance,
                options: SIMD4<Float>(Float(layout.rays), blendWeight(), Float(layout.probeCount),
                                      atlasesHoldLight ? 1 : 0))
            encoder.setBytes(&uniforms, length: MemoryLayout<UpdateUniforms>.stride, index: 0)

            encoder.setComputePipelineState(tracePipeline)
            encoder.setTexture(irradiance, index: 0)
            encoder.setTexture(depth, index: 1)
            encoder.setTexture(environmentCube, index: 2)
            let traceGroup = MTLSize(width: 32, height: max(1, tracePipeline.maxTotalThreadsPerThreadgroup / 32 / 2),
                                     depth: 1)
            encoder.dispatchThreads(MTLSize(width: layout.rays, height: layout.probeCount, depth: 1),
                                    threadsPerThreadgroup: traceGroup)

            encoder.setComputePipelineState(irradiancePipeline)
            encoder.setTexture(irradiance, index: 0)
            encoder.dispatchThreadgroups(MTLSize(width: layout.probeCount, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: Self.irradianceTile,
                                                                        height: Self.irradianceTile, depth: 1))

            encoder.setComputePipelineState(depthPipeline)
            encoder.setTexture(depth, index: 0)
            encoder.dispatchThreadgroups(MTLSize(width: layout.probeCount, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: Self.depthTile,
                                                                        height: Self.depthTile, depth: 1))

            cycle += 1
            totalCycles += 1
            atlasesHoldLight = true
        }
        encoder.endEncoding()

        stats.probeVolumeUpdateCycleCount = cycles
        stats.probeVolumeUpdatePending = isUpdatePending
    }

    /// This cycle's weight against what the atlases hold: 1 through a fresh solve's bounce warm-up, then a
    /// running mean, then a fixed floor so later bounces keep refining.
    private func blendWeight() -> Float {
        Self.blendWeight(cycle: cycle, averagingStart: averagingStart, atlasesHoldLight: atlasesHoldLight)
    }

    static func blendWeight(cycle: Int, averagingStart: Int, atlasesHoldLight: Bool) -> Float {
        guard atlasesHoldLight, cycle >= averagingStart else { return 1 }
        return max(1 / Float(cycle - averagingStart + 1), minimumBlend)
    }

    /// A deterministic pseudo-random rotation per cycle, so successive cycles cover new directions.
    private static func rotation(seed: Int) -> simd_float4x4 {
        func hash(_ value: UInt32) -> Float {
            var x = value &* 747_796_405 &+ 2_891_336_453
            x = ((x >> ((x >> 28) &+ 4)) ^ x) &* 277_803_737
            x = (x >> 22) ^ x
            return Float(x) / Float(UInt32.max)
        }
        let base = UInt32(truncatingIfNeeded: seed) &* 3
        // Uniform random quaternion (Shoemake).
        let u1 = hash(base), u2 = hash(base &+ 1), u3 = hash(base &+ 2)
        let a = (1 - u1).squareRoot(), b = u1.squareRoot()
        let quaternion = simd_quatf(ix: a * sin(2 * .pi * u2), iy: a * cos(2 * .pi * u2),
                                    iz: b * sin(2 * .pi * u3), r: b * cos(2 * .pi * u3))
        return simd_float4x4(simd_normalize(quaternion))
    }

    private func ensureTexture(_ texture: inout MTLTexture?, layout: Layout, tile: Int,
                               format: MTLPixelFormat, label: String) -> MTLTexture? {
        let width = layout.columns * tile
        let height = layout.rows * tile
        if let existing = texture, existing.width == width, existing.height == height {
            return existing
        }
        guard width <= 16384, height <= 16384 else { return nil }
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: width, height: height,
                                                                  mipmapped: false)
        descriptor.usage = [.shaderRead, .shaderWrite]
        descriptor.storageMode = .private
        texture = device.makeTexture(descriptor: descriptor)
        texture?.label = label
        atlasesHoldLight = false
        return texture
    }

    private func ensureRayBuffer(layout: Layout) -> MTLBuffer? {
        let length = layout.probeCount * layout.rays * MemoryLayout<SIMD4<Float>>.stride
        if let rayBuffer, rayBuffer.length >= length {
            return rayBuffer
        }
        rayBuffer = device.makeBuffer(length: length, options: .storageModePrivate)
        rayBuffer?.label = "Probe Volume Rays"
        return rayBuffer
    }

    private func makeBlackCube() -> MTLTexture? {
        if let blackCube { return blackCube }
        let descriptor = MTLTextureDescriptor.textureCubeDescriptor(pixelFormat: .rgba16Float, size: 1,
                                                                    mipmapped: false)
        descriptor.usage = .shaderRead
        descriptor.storageMode = .shared
        guard let texture = device.makeTexture(descriptor: descriptor) else { return nil }
        let black = [UInt16](repeating: 0, count: 4)
        for face in 0..<6 {
            texture.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0, slice: face,
                            withBytes: black, bytesPerRow: 8, bytesPerImage: 8)
        }
        texture.label = "Probe Volume Black Cube"
        blackCube = texture
        return texture
    }
}
