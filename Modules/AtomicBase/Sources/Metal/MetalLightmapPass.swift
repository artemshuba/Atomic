import Foundation
import Metal
import simd

/// The scene lightmap behind ``RendererLightmapSettings``: lays the lightmapped geometry out in an atlas
/// (``LightmapAtlasLayout``), bakes indirect light into it a slice per frame by ray tracing
/// (`Lightmap.metal`), and owns the texture the forward shader samples at fragment texture 38.
///
/// The bake sweeps the list of texels, one sample per texel per sweep. The first sweeps warm up: each is
/// shown at once, and lightmapped surfaces a ray meets return the last result, so bounces build up sweep
/// by sweep. Then the sums restart and gather ``RendererLightmapSettings/samplesPerTexel`` samples from
/// settled light; the result is shown again once it holds as many samples as the warm-up. A change of
/// light restarts from the warm-up with the old result as the bounce; a change of lightmapped geometry
/// lays the atlas out again.
///
/// Encoding is nonisolated for the render worker; the renderer serializes access.
final class MetalLightmapPass: @unchecked Sendable {
    /// What the forward pass binds and writes into its frame and material uniforms.
    struct Output {
        var texture: MTLTexture
        var params: SIMD4<Float>
        var charts: Charts
    }

    /// Where each placed mesh lies in the atlas; looked up per draw, by mesh first.
    struct Charts {
        var byMesh: [RenderMeshResourceKey: [(world: SIMD16<Float>, scaleOffset: SIMD4<Float>)]]

        /// The draw's `uv1` scale and offset into the atlas, or zero when it is not in the lightmap.
        func scaleOffset(mesh: RenderMeshResourceKey, world: Matrix4x4) -> SIMD4<Float> {
            guard let placements = byMesh[mesh] else { return .zero }
            let key = LightmapAtlasLayout.worldKey(world)
            return placements.first { $0.world == key }?.scaleOffset ?? .zero
        }
    }

    /// How much bake work one call may encode.
    enum Budget {
        /// GPU time, estimated from the timed cost of earlier frames.
        case milliseconds(Double)
        /// A fixed number of sweeps over every texel (offscreen stills).
        case sweeps(Int)
    }

    /// Mirrors `LightmapBakeUniforms` in `Lightmap.metal`.
    private struct BakeUniforms {
        var skyRadiance: SIMD4<Float>
        var range: SIMD4<Float>
        var counts: SIMD4<Float>
        var atlasSize: SIMD4<Float>
    }

    /// Everything that, when it changes, lays the atlas out again. Charts are a set: a hidden surface whose
    /// shadow-only stand-in stays (a cutaway that keeps the rooms closed) leaves the layout as it was.
    private struct GeometryKey: Equatable {
        var charts: Set<LightmapAtlasLayout.ChartKey>
        var texelSize: Float
        var maxAtlasSize: Int
    }

    /// Everything that, when it changes, restarts the samples.
    private struct LightingKey: Equatable {
        var lights: [RenderLight]
        var skyRadiance: SIMD4<Float>
        var hasEnvironmentCube: Bool
        var casterGeneration: UInt64
        /// The lightmapped surfaces' own materials: their albedo is the bounce. Other materials change the
        /// bounce too, but a host swaps them for hover highlights, so they only take effect from the next
        /// samples on.
        var shellMaterials: [LightmapAtlasLayout.ChartKey: RenderMaterialSnapshot]
        var textureRevision: UInt64
        var bounces: Int
    }

    /// Sweeps shown one by one before the sums restart from settled light, after a new layout…
    private static let initialWarmupSweeps = 8
    /// …and after a change of light, which starts from the old result.
    private static let restartWarmupSweeps = 4
    /// Samples per texel the restarted sums need before they are shown instead of the warm-up.
    private static let minimumShownSamples = 8
    /// Samples per texel below which the denoise takes three passes rather than two.
    private static let heavyDenoiseSamples = 64
    /// First guess of the bake's speed, before any frame is timed: texel samples per GPU millisecond.
    private static let initialSamplesPerMillisecond: Double = 20_000
    /// Least work a live frame encodes, so a slow estimate still moves the bake along.
    private static let minimumFrameSamples = 2048
    /// Weight of the latest timed frame in the speed estimate.
    private static let rateSmoothing = 0.3

    private let device: MTLDevice
    private let textureAtlas: MetalPathTracerTextureAtlas
    private var bakePipeline: MTLComputePipelineState?
    private var resolvePipeline: MTLComputePipelineState?
    private var scatterPipeline: MTLComputePipelineState?
    private var clearPipeline: MTLComputePipelineState?
    private var denoisePipeline: MTLComputePipelineState?
    private var dilatePipeline: MTLComputePipelineState?
    private var resetPipeline: MTLComputePipelineState?
    private var materialSampler: MTLSamplerState?
    private let timestampCounterSet: MTLCounterSet?
    private let originTimestamps: (cpu: MTLTimestamp, gpu: MTLTimestamp)

    // Layout and its resources.
    private var geometryKey: GeometryKey?
    private var layout: LightmapAtlasLayout?
    private var charts = Charts(byMesh: [:])
    private var texelBuffer: MTLBuffer?
    private var sumBuffer: MTLBuffer?
    private var backfaceBuffer: MTLBuffer?
    private var positionTexture: MTLTexture?
    private var normalTexture: MTLTexture?
    /// Resolve and denoise ping-pong, the dilate's scratch, and what the forward pass reads.
    private var resolvedTexture: MTLTexture?
    private var filterTexture: MTLTexture?
    private var dilateTexture: MTLTexture?
    private var displayTexture: MTLTexture?
    private var needsScatter = false

    // The traced scene.
    private var triangleKey: PathTracerAccelerationKey?
    private var packedInstanceOrder: [Int] = []
    private var triangleBuffer: MTLBuffer?
    private var primitiveMapBuffer: MTLBuffer?
    private var triangleCount = 0
    private var lightsKey: [RenderLight]?
    private var lightsBuffer: MTLBuffer?
    private var lightUniformsBuffer: MTLBuffer?
    private var blackCube: MTLTexture?

    // Bake progress.
    private var lightingKey: LightingKey?
    private var cursor = 0
    /// Samples per texel in the current sums.
    private var sweep = 0
    /// Sweeps since creation; seeds each sweep's directions.
    private(set) var totalSweeps = 0
    private var warmupRemaining = 0
    private var displayHoldsLight = false
    private var targetSamples = 0
    /// Whether the sums must be emptied before the next sample.
    private var needsReset = false

    // Speed estimate, written by command-buffer completion handlers.
    private let timingLock = NSLock()
    private var samplesPerMillisecond = MetalLightmapPass.initialSamplesPerMillisecond
    private var lastBakeMilliseconds: Double = 0

    private(set) var output: Output?

    init(device: MTLDevice) {
        self.device = device
        textureAtlas = MetalPathTracerTextureAtlas(device: device)
        timestampCounterSet = device.counterSets?.first {
            $0.name.lowercased().contains("timestamp") && !$0.counters.isEmpty
        }
        let origin = device.sampleTimestamps()
        originTimestamps = (origin.cpu, origin.gpu)
    }

    /// Whether the device can bake (it traces through the hardware acceleration structure).
    var isSupported: Bool { device.supportsRaytracing && bakePipeline != nil }

    /// Whether bake work remains for the current layout and light.
    var isBakePending: Bool {
        layout != nil && (warmupRemaining > 0 || sweep < targetSamples)
    }

    /// Texels in the current layout.
    var texelCount: Int { layout?.texels.count ?? 0 }

    func configure(library: MTLLibrary) throws {
        guard device.supportsRaytracing else { return }
        func pipeline(_ name: String) throws -> MTLComputePipelineState {
            try MetalPipelineFactory.makeComputePipelineState(device: device, library: library, function: name)
        }
        bakePipeline = try pipeline("lightmap_bake")
        resolvePipeline = try pipeline("lightmap_resolve")
        scatterPipeline = try pipeline("lightmap_scatter")
        clearPipeline = try pipeline("lightmap_clear")
        denoisePipeline = try pipeline("lightmap_denoise")
        dilatePipeline = try pipeline("lightmap_dilate")
        resetPipeline = try pipeline("lightmap_reset")

        let sampler = MTLSamplerDescriptor()
        sampler.minFilter = .linear
        sampler.magFilter = .linear
        sampler.mipFilter = .linear
        sampler.sAddressMode = .clampToEdge
        sampler.tAddressMode = .clampToEdge
        materialSampler = device.makeSamplerState(descriptor: sampler)
    }

    /// A failed command buffer may have left half-written sums: lay out and bake again.
    func invalidateCachedContents() {
        geometryKey = nil
        lightingKey = nil
        triangleKey = nil
        displayHoldsLight = false
    }

    // MARK: - Update

    /// Bakes within `budget` when the settings ask for a lightmap and work remains, and publishes the
    /// atlas in ``output``. Clears ``output`` when off, unsupported, or before the first light lands.
    func update(
        settings: RendererLightmapSettings,
        snapshot: RenderFrameSnapshot,
        environment: MetalForwardRenderPass.EnvironmentBindings,
        sky: SIMD4<Float>,
        casterGeneration: UInt64,
        budget: Budget,
        accelerationFrame: () -> MetalRTAccelerationStructureFrame?,
        commandBuffer: MTLCommandBuffer,
        stats: inout RendererStats
    ) {
        guard isSupported, settings.isEnabled, let scene = snapshot.rayTracedSceneSnapshot else {
            output = nil
            return
        }
        guard prepareLayout(scene: scene, settings: settings), let layout else {
            output = nil
            return
        }

        let cube = environment.hasDiffuseIBL ? environment.irradianceTexture : nil
        let skyRadiance = SIMD4<Float>(sky.x, sky.y, sky.z, cube != nil ? environment.intensity : 0)
        let sceneKey = PathTracerAccelerationKey(snapshot: scene)
        if sceneKey != triangleKey {
            triangleKey = sceneKey
            triangleBuffer = nil
        }
        let references = MetalPathTracerPass.materialTextureReferences(from: scene)
        let textures = textureAtlas.frame(for: references, allowsSynchronousBuild: isStill(budget))
        let key = LightingKey(lights: snapshot.lights, skyRadiance: skyRadiance, hasEnvironmentCube: cube != nil,
                              casterGeneration: casterGeneration,
                              shellMaterials: Self.shellMaterials(of: scene),
                              textureRevision: textures?.contentRevision ?? 0, bounces: settings.bounces)
        if key != lightingKey {
            restart(fresh: !displayHoldsLight)
            lightingKey = key
        }
        targetSamples = settings.samplesPerTexel
        publish(layout: layout, settings: settings, stats: &stats)
        guard isBakePending else { return }

        guard let textures, let frame = accelerationFrame(),
              prepareTriangles(scene: scene, frame: frame, references: references),
              prepareLights(snapshot.lights),
              let environmentCube = cube ?? makeBlackCube() else {
            return
        }
        let samples: Int
        switch budget {
        case .milliseconds(let milliseconds):
            timingLock.lock()
            samples = max(Int(samplesPerMillisecond * milliseconds), Self.minimumFrameSamples)
            timingLock.unlock()
        case .sweeps(let count):
            samples = count * layout.texels.count
        }
        encodeBake(samples: samples, layout: layout, settings: settings, skyRadiance: skyRadiance,
                   frame: frame, textures: textures, environmentCube: environmentCube,
                   timed: !isStill(budget), commandBuffer: commandBuffer)
        publish(layout: layout, settings: settings, stats: &stats)
    }

    private func isStill(_ budget: Budget) -> Bool {
        if case .sweeps = budget { return true }
        return false
    }

    private func publish(layout: LightmapAtlasLayout, settings: RendererLightmapSettings, stats: inout RendererStats) {
        if displayHoldsLight, let displayTexture {
            output = Output(texture: displayTexture,
                            params: SIMD4<Float>(1, settings.intensity, settings.shelteredIntensity, 0),
                            charts: charts)
        } else {
            output = nil
        }
        stats.lightmapTexelCount = layout.texels.count
        stats.lightmapSamplesPerTexel = warmupRemaining > 0 ? 0 : sweep
        stats.lightmapBakePending = isBakePending
        timingLock.lock()
        stats.lightmapBakeMilliseconds = lastBakeMilliseconds
        timingLock.unlock()
        stats.lightmapMemoryBytes = memoryByteCount
    }

    /// Bytes held by the atlas textures, the texel list, the sums and the traced scene's attributes.
    var memoryByteCount: Int {
        let textures: [MTLTexture?] = [positionTexture, normalTexture, resolvedTexture, filterTexture,
                                       dilateTexture, displayTexture]
        let buffers: [MTLBuffer?] = [texelBuffer, sumBuffer, backfaceBuffer, triangleBuffer, primitiveMapBuffer]
        return textures.reduce(0) { $0 + ($1?.allocatedSize ?? 0) }
            + buffers.reduce(0) { $0 + ($1?.length ?? 0) }
            + textureAtlas.memoryByteCount
    }

    /// Starts the samples over: from the warm-up with no light after a new layout (`fresh`), from a short
    /// warm-up that bounces the old result otherwise.
    private func restart(fresh: Bool) {
        cursor = 0
        sweep = 0
        warmupRemaining = fresh ? Self.initialWarmupSweeps : Self.restartWarmupSweeps
        needsReset = true
        if fresh {
            displayHoldsLight = false
        }
    }

    /// The lightmapped surfaces' materials by chart: one entry for a surface drawn and its stand-in alike.
    private static func shellMaterials(of scene: SceneRenderSnapshot)
        -> [LightmapAtlasLayout.ChartKey: RenderMaterialSnapshot] {
        var materials: [LightmapAtlasLayout.ChartKey: RenderMaterialSnapshot] = [:]
        for item in scene.items where item.isLightmapped {
            materials[LightmapAtlasLayout.chartKey(of: item)] = item.material
        }
        return materials
    }

    // MARK: - Layout

    /// Lays the atlas out again when the lightmapped geometry or the texel size changed. Returns whether a
    /// layout with texels exists.
    private func prepareLayout(scene: SceneRenderSnapshot, settings: RendererLightmapSettings) -> Bool {
        let items = scene.items.filter(\.isLightmapped)
        let key = GeometryKey(charts: Set(items.map(LightmapAtlasLayout.chartKey(of:))),
                              texelSize: settings.texelSize,
                              maxAtlasSize: settings.maxAtlasSize)
        if key == geometryKey {
            return layout != nil
        }

        geometryKey = key
        layout = nil
        displayHoldsLight = false
        lightingKey = nil
        guard let next = LightmapAtlasLayout.make(items: items, texelSize: settings.texelSize,
                                                  maxSize: settings.maxAtlasSize),
              !next.texels.isEmpty,
              allocate(for: next) else {
            return false
        }

        layout = next
        var byMesh: [RenderMeshResourceKey: [(world: SIMD16<Float>, scaleOffset: SIMD4<Float>)]] = [:]
        for (chart, scaleOffset) in next.scaleOffsets {
            byMesh[chart.mesh, default: []].append((chart.world, scaleOffset))
        }
        charts = Charts(byMesh: byMesh)
        // The traced triangles carry the charts: pack them again.
        triangleBuffer = nil
        needsScatter = true
        restart(fresh: true)
        return true
    }

    private func allocate(for layout: LightmapAtlasLayout) -> Bool {
        let count = layout.texels.count
        texelBuffer = layout.texels.withUnsafeBytes { bytes in
            bytes.baseAddress.flatMap {
                device.makeBuffer(bytes: $0, length: bytes.count, options: .storageModeShared)
            }
        }
        texelBuffer?.label = "Lightmap Texels"
        sumBuffer = device.makeBuffer(length: count * MemoryLayout<SIMD4<Float>>.stride, options: .storageModePrivate)
        sumBuffer?.label = "Lightmap Sums"
        backfaceBuffer = device.makeBuffer(length: count * MemoryLayout<Float>.stride, options: .storageModePrivate)
        backfaceBuffer?.label = "Lightmap Back Faces"

        func texture(_ format: MTLPixelFormat, _ label: String) -> MTLTexture? {
            let descriptor = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: format, width: layout.width, height: layout.height, mipmapped: false)
            descriptor.usage = [.shaderRead, .shaderWrite]
            descriptor.storageMode = .private
            let texture = device.makeTexture(descriptor: descriptor)
            texture?.label = label
            return texture
        }
        positionTexture = texture(.rgba32Float, "Lightmap Positions")
        normalTexture = texture(.rgba16Float, "Lightmap Normals")
        resolvedTexture = texture(.rgba16Float, "Lightmap Resolved")
        filterTexture = texture(.rgba16Float, "Lightmap Filter")
        dilateTexture = texture(.rgba16Float, "Lightmap Dilate")
        displayTexture = texture(.rgba16Float, "Lightmap")
        return texelBuffer != nil && sumBuffer != nil && backfaceBuffer != nil && positionTexture != nil
            && normalTexture != nil && resolvedTexture != nil && filterTexture != nil && dilateTexture != nil
            && displayTexture != nil
    }

    // MARK: - Traced scene

    /// Packs the traced scene's triangles with their material textures, in the acceleration frame's
    /// primitive order, and marks the lightmapped ones with their place in the atlas.
    private func prepareTriangles(scene: SceneRenderSnapshot, frame: MetalRTAccelerationStructureFrame,
                                  references: [TextureReference]) -> Bool {
        if triangleBuffer != nil, packedInstanceOrder == frame.instanceGeometryIndices {
            return true
        }

        let slots = MetalPathTracerPass.textureSlotsByReference(references)
        let identityRows = (SIMD4<Float>(1, 0, 0, 0), SIMD4<Float>(0, 1, 0, 0), SIMD4<Float>(0, 0, 1, 0))
        var triangles = [GPUPathTracerTriangle](repeating: .empty, count: max(frame.primitiveCount, 1))
        var start = 0
        for geometryIndex in frame.instanceGeometryIndices {
            guard scene.items.indices.contains(geometryIndex) else { continue }
            let item = scene.items[geometryIndex]
            let range = start..<(start + item.triangleCount)
            start += item.triangleCount
            MetalPathTracerPass.packPrimitiveOrderedTriangles(from: item, into: &triangles, range: range,
                                                             textureSlotsByReference: slots,
                                                             motionRows: identityRows)
            guard item.isLightmapped else { continue }
            let scaleOffset = charts.scaleOffset(
                mesh: RenderMeshResourceKey(meshID: item.meshID, contentVersion: item.meshContentVersion),
                world: item.worldMatrix)
            for slot in range where triangles.indices.contains(slot) && triangles[slot].lightmapUV2AndCount.z <= 0 {
                triangles[slot].lightLayerWeights = scaleOffset
            }
        }

        let map = (0..<UInt32(max(frame.primitiveCount, 1))).map { $0 }
        triangleBuffer = makeBuffer(from: triangles, label: "Lightmap Scene Triangles")
        primitiveMapBuffer = makeBuffer(from: map, label: "Lightmap Primitive Map")
        triangleCount = frame.primitiveCount
        packedInstanceOrder = frame.instanceGeometryIndices
        return triangleBuffer != nil && primitiveMapBuffer != nil
    }

    private func prepareLights(_ lights: [RenderLight]) -> Bool {
        if lightsKey == lights, lightsBuffer != nil, lightUniformsBuffer != nil {
            return true
        }
        let packed = MetalPathTracerPass.packLights(lights)
        lightsBuffer = makeBuffer(from: packed, label: "Lightmap Lights")
        // The direct-lighting code reads only the light count from the path tracer's uniforms.
        var uniforms = [UInt8](repeating: 0, count: MemoryLayout<GPUPathTracerUniforms>.stride)
        let countOffset = MemoryLayout<GPUPathTracerUniforms>.offset(of: \.principalPointAndCounts)! + 12
        let lightCount = Float(min(lights.count, MetalRenderer.maxPathTracerAnalyticLights))
        withUnsafeBytes(of: lightCount) { bytes in
            for (index, byte) in bytes.enumerated() { uniforms[countOffset + index] = byte }
        }
        lightUniformsBuffer = makeBuffer(from: uniforms, label: "Lightmap Light Uniforms")
        lightsKey = lights
        return lightsBuffer != nil && lightUniformsBuffer != nil
    }

    // MARK: - Encoding

    private func encodeBake(samples: Int, layout: LightmapAtlasLayout, settings: RendererLightmapSettings,
                            skyRadiance: SIMD4<Float>, frame: MetalRTAccelerationStructureFrame,
                            textures: MetalPathTracerTextureAtlasFrame, environmentCube: MTLTexture,
                            timed: Bool, commandBuffer: MTLCommandBuffer) {
        guard let bakePipeline, let texelBuffer, let sumBuffer, let backfaceBuffer, let triangleBuffer,
              let primitiveMapBuffer, let lightsBuffer, let lightUniformsBuffer, let displayTexture else { return }

        let descriptor = MTLComputePassDescriptor()
        let timing = timed ? makeTimingSampleBuffer() : nil
        if let timing, let attachment = descriptor.sampleBufferAttachments[0] {
            attachment.sampleBuffer = timing
            attachment.startOfEncoderSampleIndex = 0
            attachment.endOfEncoderSampleIndex = 1
        }
        guard let encoder = commandBuffer.makeComputeCommandEncoder(descriptor: descriptor) else { return }
        encoder.label = "Lightmap Bake"

        let texelCount = layout.texels.count
        var uniforms = BakeUniforms(
            skyRadiance: skyRadiance,
            range: SIMD4<Float>(Float(texelCount), 0, 0, 0),
            counts: SIMD4<Float>(Float(triangleCount), Float(textures.regionCount), Float(settings.bounces), 0),
            atlasSize: SIMD4<Float>(Float(layout.width), Float(layout.height), 1, layout.texelSize))
        if needsScatter {
            encodeScatter(encoder: encoder, uniforms: &uniforms, texelCount: texelCount)
            needsScatter = false
        }
        if needsReset {
            encodeReset(encoder: encoder, uniforms: &uniforms, texelCount: texelCount)
            needsReset = false
        }

        encoder.setBuffer(triangleBuffer, offset: 0, index: 1)
        encoder.setBuffer(frame.instancePrimitiveOffsetBuffer, offset: 0, index: 2)
        encoder.setBuffer(primitiveMapBuffer, offset: 0, index: 3)
        encoder.setAccelerationStructure(frame.topLevelAccelerationStructure, bufferIndex: 4)
        for structure in frame.bottomLevelAccelerationStructures {
            encoder.useResource(structure, usage: .read)
        }
        encoder.setBuffer(lightsBuffer, offset: 0, index: 5)
        encoder.setBuffer(lightUniformsBuffer, offset: 0, index: 6)
        encoder.setBuffer(textures.regionsBuffer, offset: 0, index: 7)
        encoder.setBuffer(texelBuffer, offset: 0, index: 8)
        encoder.setBuffer(sumBuffer, offset: 0, index: 9)
        encoder.setBuffer(backfaceBuffer, offset: 0, index: 10)
        encoder.setTexture(displayTexture, index: 0)
        encoder.setTexture(environmentCube, index: 1)
        encoder.setTexture(textures.srgb8, index: 3)
        encoder.setTexture(textures.linear8, index: 9)
        encoder.setTexture(textures.half, index: 10)
        encoder.setSamplerState(materialSampler, index: 0)

        var remaining = samples
        var encodedSamples = 0
        while remaining > 0 && isBakePending {
            let chunk = min(remaining, texelCount - cursor)
            uniforms.range = SIMD4<Float>(Float(texelCount), Float(cursor), Float(totalSweeps), Float(chunk))
            uniforms.counts.w = displayHoldsLight ? 1 : 0
            encoder.setComputePipelineState(bakePipeline)
            encoder.setBytes(&uniforms, length: MemoryLayout<BakeUniforms>.stride, index: 0)
            dispatch1D(encoder, pipeline: bakePipeline, count: chunk)
            remaining -= chunk
            encodedSamples += chunk
            cursor += chunk
            if cursor == texelCount {
                cursor = 0
                sweep += 1
                totalSweeps += 1
                finishSweep(encoder: encoder, uniforms: &uniforms, layout: layout)
            }
        }
        encoder.endEncoding()

        if let timing {
            let completion = TimingCompletion(pass: self, sampleBuffer: timing, samples: encodedSamples)
            commandBuffer.addCompletedHandler { _ in completion.publish() }
        }
    }

    /// After a sweep: shows the sums when they are worth showing, and ends the warm-up.
    private func finishSweep(encoder: MTLComputeCommandEncoder, uniforms: inout BakeUniforms,
                             layout: LightmapAtlasLayout) {
        if warmupRemaining > 0 {
            warmupRemaining -= 1
            encodeResolve(encoder: encoder, uniforms: &uniforms, layout: layout)
            if warmupRemaining == 0 {
                sweep = 0
                encodeReset(encoder: encoder, uniforms: &uniforms, texelCount: layout.texels.count)
            }
        } else if sweep >= min(Self.minimumShownSamples, targetSamples) {
            encodeResolve(encoder: encoder, uniforms: &uniforms, layout: layout)
        }
    }

    /// Sums → irradiance → denoised along the surfaces → spread into the gaps → the shown lightmap.
    private func encodeResolve(encoder: MTLComputeCommandEncoder, uniforms: inout BakeUniforms,
                               layout: LightmapAtlasLayout) {
        guard let resolvePipeline, let denoisePipeline, let dilatePipeline, let resolvedTexture, let filterTexture,
              let dilateTexture, let displayTexture, let positionTexture, let normalTexture else { return }

        let texelCount = layout.texels.count
        uniforms.range.x = Float(texelCount)
        encoder.setComputePipelineState(resolvePipeline)
        encoder.setBytes(&uniforms, length: MemoryLayout<BakeUniforms>.stride, index: 0)
        encoder.setTexture(resolvedTexture, index: 0)
        dispatch1D(encoder, pipeline: resolvePipeline, count: texelCount)

        let steps = sweep < Self.heavyDenoiseSamples ? [1, 2, 4] : [1, 2]
        var source = resolvedTexture
        var destination = filterTexture
        encoder.setComputePipelineState(denoisePipeline)
        for step in steps {
            uniforms.atlasSize.z = Float(step)
            encoder.setBytes(&uniforms, length: MemoryLayout<BakeUniforms>.stride, index: 0)
            encoder.setTexture(source, index: 0)
            encoder.setTexture(positionTexture, index: 1)
            encoder.setTexture(normalTexture, index: 2)
            encoder.setTexture(destination, index: 3)
            dispatch2D(encoder, pipeline: denoisePipeline, width: layout.width, height: layout.height)
            swap(&source, &destination)
        }

        encoder.setComputePipelineState(dilatePipeline)
        encoder.setTexture(source, index: 0)
        encoder.setTexture(dilateTexture, index: 1)
        dispatch2D(encoder, pipeline: dilatePipeline, width: layout.width, height: layout.height)
        encoder.setTexture(dilateTexture, index: 0)
        encoder.setTexture(displayTexture, index: 1)
        dispatch2D(encoder, pipeline: dilatePipeline, width: layout.width, height: layout.height)

        // The bake's texture slot 0 is the feedback: give it back.
        encoder.setTexture(displayTexture, index: 0)
        displayHoldsLight = true
    }

    private func encodeScatter(encoder: MTLComputeCommandEncoder, uniforms: inout BakeUniforms, texelCount: Int) {
        guard let clearPipeline, let scatterPipeline, let positionTexture, let normalTexture,
              let resolvedTexture, let layout else { return }
        encoder.setComputePipelineState(clearPipeline)
        encoder.setTexture(positionTexture, index: 0)
        encoder.setTexture(normalTexture, index: 1)
        encoder.setTexture(resolvedTexture, index: 2)
        dispatch2D(encoder, pipeline: clearPipeline, width: layout.width, height: layout.height)
        encoder.setTexture(filterTexture, index: 2)
        dispatch2D(encoder, pipeline: clearPipeline, width: layout.width, height: layout.height)

        encoder.setComputePipelineState(scatterPipeline)
        encoder.setBytes(&uniforms, length: MemoryLayout<BakeUniforms>.stride, index: 0)
        encoder.setBuffer(texelBuffer, offset: 0, index: 8)
        encoder.setTexture(positionTexture, index: 0)
        encoder.setTexture(normalTexture, index: 1)
        dispatch1D(encoder, pipeline: scatterPipeline, count: texelCount)
    }

    private func encodeReset(encoder: MTLComputeCommandEncoder, uniforms: inout BakeUniforms, texelCount: Int) {
        guard let resetPipeline else { return }
        uniforms.range.x = Float(texelCount)
        encoder.setComputePipelineState(resetPipeline)
        encoder.setBytes(&uniforms, length: MemoryLayout<BakeUniforms>.stride, index: 0)
        encoder.setBuffer(sumBuffer, offset: 0, index: 9)
        encoder.setBuffer(backfaceBuffer, offset: 0, index: 10)
        dispatch1D(encoder, pipeline: resetPipeline, count: texelCount)
    }

    private func dispatch1D(_ encoder: MTLComputeCommandEncoder, pipeline: MTLComputePipelineState, count: Int) {
        guard count > 0 else { return }
        let width = min(pipeline.maxTotalThreadsPerThreadgroup, 64)
        encoder.dispatchThreads(MTLSize(width: count, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
    }

    private func dispatch2D(_ encoder: MTLComputeCommandEncoder, pipeline: MTLComputePipelineState,
                            width: Int, height: Int) {
        let groupWidth = pipeline.threadExecutionWidth
        let groupHeight = max(1, min(pipeline.maxTotalThreadsPerThreadgroup / groupWidth, 8))
        encoder.dispatchThreads(MTLSize(width: width, height: height, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: groupWidth, height: groupHeight, depth: 1))
    }

    // MARK: - Timing

    private func makeTimingSampleBuffer() -> MTLCounterSampleBuffer? {
        guard let timestampCounterSet else { return nil }
        let descriptor = MTLCounterSampleBufferDescriptor()
        descriptor.counterSet = timestampCounterSet
        descriptor.storageMode = .shared
        descriptor.sampleCount = 2
        return try? device.makeCounterSampleBuffer(descriptor: descriptor)
    }

    /// Folds one timed frame into the speed estimate.
    fileprivate func publishTiming(from sampleBuffer: MTLCounterSampleBuffer, samples: Int) {
        guard let data = try? sampleBuffer.resolveCounterRange(0..<2),
              data.count >= MemoryLayout<MTLCounterResultTimestamp>.stride * 2 else { return }
        let stamps: [UInt64] = data.withUnsafeBytes { raw in
            let base = raw.bindMemory(to: MTLCounterResultTimestamp.self)
            return [base[0].timestamp, base[1].timestamp]
        }
        let now = device.sampleTimestamps()
        guard stamps[0] != MTLCounterErrorValue, stamps[1] != MTLCounterErrorValue, stamps[1] > stamps[0],
              now.gpu > originTimestamps.gpu, now.cpu > originTimestamps.cpu else { return }
        let nanosecondsPerTick = Double(now.cpu - originTimestamps.cpu) / Double(now.gpu - originTimestamps.gpu)
        let milliseconds = Double(stamps[1] - stamps[0]) * nanosecondsPerTick / 1_000_000

        timingLock.lock()
        lastBakeMilliseconds = milliseconds
        if samples > 0, milliseconds > 0 {
            let rate = Double(samples) / milliseconds
            samplesPerMillisecond += (rate - samplesPerMillisecond) * Self.rateSmoothing
        }
        timingLock.unlock()
    }

    /// Carries the sample buffer into the completion handler, which runs after encoding finished.
    private final class TimingCompletion: @unchecked Sendable {
        private let pass: MetalLightmapPass
        private let sampleBuffer: MTLCounterSampleBuffer
        private let samples: Int

        init(pass: MetalLightmapPass, sampleBuffer: MTLCounterSampleBuffer, samples: Int) {
            self.pass = pass
            self.sampleBuffer = sampleBuffer
            self.samples = samples
        }

        func publish() {
            pass.publishTiming(from: sampleBuffer, samples: samples)
        }
    }

    // MARK: - Helpers

    private func makeBuffer<T>(from values: [T], label: String) -> MTLBuffer? {
        let buffer = values.withUnsafeBytes { bytes in
            bytes.baseAddress.flatMap { device.makeBuffer(bytes: $0, length: bytes.count, options: .storageModeShared) }
        }
        buffer?.label = label
        return buffer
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
        texture.label = "Lightmap Black Cube"
        blackCube = texture
        return texture
    }
}
