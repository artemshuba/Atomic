import Foundation
import Metal
import simd

/// The scene lightmap behind ``RendererLightmapSettings``: lays the lightmapped geometry out in an atlas
/// (``LightmapAtlasLayout``), bakes indirect light into it a slice per frame by ray tracing
/// (`Lightmap.metal`), and owns the texture the forward shader samples at fragment texture 38.
///
/// The light is kept in layers, one per source (``LightmapLayers``), each a slice of an array texture; what
/// the forward pass samples is their sum by weight, so a light dimmed, recoloured or switched off costs one
/// composite and no bake. The bake sweeps the list of texels, one path per texel per sweep, and the path
/// carries one radiance per layer that is still baking. A layer's first sweeps warm up: each is shown at
/// once, and lightmapped surfaces a ray meets return that layer's last result, so bounces build up sweep by
/// sweep. Then its sums restart and gather ``RendererLightmapSettings/samplesPerTexel`` samples from
/// settled light. A change of light restarts only the layers it touches, from their last result; a change
/// of lightmapped geometry lays the atlas out again.
///
/// Encoding is nonisolated for the render worker; the renderer serializes access.
final class MetalLightmapPass: @unchecked Sendable {
    /// What the forward pass binds and writes into its frame and material uniforms.
    struct Output {
        /// The daylight's light: the sky, the sun and glowing surfaces.
        var texture: MTLTexture
        /// The lamps' light.
        var lampTexture: MTLTexture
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

        /// The `uv1` scale and offset of a draw that reads the place of the mesh `source` names, wherever it is
        /// drawn itself: a wall on its way down keeps the light it stood in.
        func scaleOffset(source: RenderMeshResourceKey) -> SIMD4<Float> {
            byMesh[source]?.first?.scaleOffset ?? .zero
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
        var layers: SIMD4<UInt32>
    }

    /// Everything that, when it changes, lays the atlas out again. Charts are a set: a hidden surface whose
    /// shadow-only stand-in stays (a cutaway that keeps the rooms closed) leaves the layout as it was.
    private struct GeometryKey: Equatable {
        var charts: Set<LightmapAtlasLayout.ChartKey>
        var texelSize: Float
        var maxAtlasSize: Int
        var maxLayers: Int
    }

    /// The sky every layer's rays could meet: when it changes, the environment layer bakes again.
    private struct EnvironmentKey: Equatable {
        var skyRadiance: SIMD4<Float>
        var hasEnvironmentCube: Bool
    }

    /// What all light passes through: when it changes, every layer bakes again from its last result. The
    /// lights themselves are the layers' own business (``LightmapLayers/assign(lights:)``).
    private struct SceneKey: Equatable {
        var casterGeneration: UInt64
        /// The lightmapped surfaces' own materials: their albedo is the bounce. Other materials change the
        /// bounce too, but a host swaps them for hover highlights, so they only take effect from the next
        /// samples on.
        var shellMaterials: [LightmapAtlasLayout.ChartKey: RenderMaterialSnapshot]
        var textureRevision: UInt64
        var bounces: Int
    }

    /// Samples per texel below which the denoise takes three passes rather than two.
    private static let heavyDenoiseSamples = 64
    /// First guess of the bake's speed, before any frame is timed: texel samples per GPU millisecond.
    private static let initialSamplesPerMillisecond: Double = 20_000
    /// Least work a live frame encodes, so a slow estimate still moves the bake along.
    private static let minimumFrameSamples = 2048
    /// Weight of the latest timed frame in the speed estimate.
    private static let rateSmoothing = 0.3
    /// Bytes the bake's own copy of the material textures may take. A bounce needs only the colour of a
    /// surface, not its detail, so far less than the path tracer's 512 MB will do; textures shrink to fit.
    private static let materialTextureByteBudget = 48 * 1024 * 1024

    private let device: MTLDevice
    private let textureAtlas: MetalPathTracerTextureAtlas
    private var bakePipeline: MTLComputePipelineState?
    private var resolvePipeline: MTLComputePipelineState?
    private var scatterPipeline: MTLComputePipelineState?
    private var clearPipeline: MTLComputePipelineState?
    private var denoisePipeline: MTLComputePipelineState?
    private var dilatePipeline: MTLComputePipelineState?
    private var resetPipeline: MTLComputePipelineState?
    private var compositePipeline: MTLComputePipelineState?
    private var materialSampler: MTLSamplerState?
    private let timestampCounterSet: MTLCounterSet?
    private let originTimestamps: (cpu: MTLTimestamp, gpu: MTLTimestamp)

    // Layout and its resources.
    private var geometryKey: GeometryKey?
    private var layout: LightmapAtlasLayout?
    private var charts = Charts(byMesh: [:])
    /// The meshes ``charts`` was made for: a scene built again keeps the layout, with new meshes to find it.
    private var chartMeshes: Set<RenderMeshResourceKey> = []
    /// Each mesh generation's ``LightmapAtlasLayout/contentKey(of:)``, so it is hashed once.
    private var contentKeys: [RenderMeshResourceKey: Int] = [:]
    private var texelBuffer: MTLBuffer?
    private var sumBuffer: MTLBuffer?
    private var backfaceBuffer: MTLBuffer?
    private var positionTexture: MTLTexture?
    private var normalTexture: MTLTexture?
    /// Resolve and denoise ping-pong, and the dilate's scratch.
    private var resolvedTexture: MTLTexture?
    private var filterTexture: MTLTexture?
    private var dilateTexture: MTLTexture?
    /// Every layer's light, a slice each, and a 2D view of each slice for the dilate to write.
    private var layerTexture: MTLTexture?
    private var layerSlices: [MTLTexture] = []
    /// The layers summed by weight, the daylight's and the lamps' apart: what the forward pass reads.
    private var compositeTexture: MTLTexture?
    private var lampCompositeTexture: MTLTexture?
    private var needsScatter = false
    private var needsBackfaceReset = false
    private var compositeWritten = false

    // The traced scene.
    /// What the packed triangles were made from: each item's key by geometry index, the instances' order and the
    /// material textures their slots number. A change of material alone packs only its item again.
    private var packedItems: [PathTracerAccelerationKey.Item] = []
    private var packedInstanceOrder: [Int] = []
    private var packedReferences: [TextureReference] = []
    private var triangleBuffer: MTLBuffer?
    private var primitiveMapBuffer: MTLBuffer?
    private var triangleCount = 0
    /// Every layer's lights in turn, each layer's first light and count, and its light uniforms.
    private var lightsKey: [[RenderLight]]?
    private var lightsBuffer: MTLBuffer?
    private var layerLightsBuffer: MTLBuffer?
    private var layerLightUniformsBuffer: MTLBuffer?
    private var blackCube: MTLTexture?

    // Bake progress.
    private var layers = LightmapLayers(count: 2)
    private var environmentKey: EnvironmentKey?
    private var sceneKey: SceneKey?
    private var cursor = 0
    /// Sweeps since creation; seeds each sweep's directions.
    private(set) var totalSweeps = 0
    /// Atlas layouts made since creation.
    private(set) var totalLayouts = 0
    /// Triangles packed for the traced scene since creation, for tests of what a change packs again.
    private(set) var totalPackedTriangles = 0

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
        layout != nil && layers.isPending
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
        compositePipeline = try pipeline("lightmap_composite")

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
        environmentKey = nil
        sceneKey = nil
        triangleBuffer = nil
        lightsKey = nil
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
        let references = MetalPathTracerPass.materialTextureReferences(from: scene)
        let textures = textureAtlas.frame(for: references, byteBudget: Self.materialTextureByteBudget,
                                          allowsSynchronousBuild: isStill(budget))
        updateLayers(settings: settings, lights: snapshot.lights,
                     environment: EnvironmentKey(skyRadiance: skyRadiance, hasEnvironmentCube: cube != nil),
                     scene: SceneKey(casterGeneration: casterGeneration,
                                     shellMaterials: shellMaterials(of: scene),
                                     textureRevision: textures?.contentRevision ?? 0, bounces: settings.bounces))
        publish(layout: layout, settings: settings, stats: &stats)
        guard isBakePending || layers.compositeDirty else { return }

        guard isBakePending else {
            encodeCompositeOnly(layout: layout, commandBuffer: commandBuffer)
            publish(layout: layout, settings: settings, stats: &stats)
            return
        }
        guard let textures, let frame = accelerationFrame(),
              prepareTriangles(scene: scene, frame: frame, references: references, commandBuffer: commandBuffer),
              prepareLights(),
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

    /// Restarts the layers the change touches and gives every light its layer.
    private func updateLayers(settings: RendererLightmapSettings, lights: [RenderLight],
                              environment: EnvironmentKey, scene: SceneKey) {
        layers.targetSamples = settings.samplesPerTexel
        if scene != sceneKey {
            // The first key after a layout finds the layers fresh already.
            if sceneKey != nil {
                layers.restartAll()
            }
            sceneKey = scene
        }
        if environment != environmentKey {
            layers.updateEnvironment(changed: environmentKey != nil)
            environmentKey = environment
        }
        _ = layers.assign(lights: lights)
        if layers.restartedSinceEncode {
            // Every layer's sweep begins again, so one that restarted gathers over all texels alike.
            cursor = 0
            layers.restartedSinceEncode = false
        }
    }

    private func isStill(_ budget: Budget) -> Bool {
        if case .sweeps = budget { return true }
        return false
    }

    private func publish(layout: LightmapAtlasLayout, settings: RendererLightmapSettings, stats: inout RendererStats) {
        if compositeWritten, layers.holdsLight, let compositeTexture, let lampCompositeTexture {
            output = Output(texture: compositeTexture, lampTexture: lampCompositeTexture,
                            params: SIMD4<Float>(1, settings.intensity, settings.shelteredIntensity,
                                                 settings.resolvedShelteredLampIntensity),
                            charts: charts)
        } else {
            output = nil
        }
        stats.lightmapTexelCount = layout.texels.count
        stats.lightmapSamplesPerTexel = layers.shownSamples
        stats.lightmapLayerCount = layers.usedCount
        stats.lightmapBakePending = isBakePending
        timingLock.lock()
        stats.lightmapBakeMilliseconds = lastBakeMilliseconds
        timingLock.unlock()
        stats.lightmapMemoryBytes = memoryByteCount
    }

    /// Bytes held by the atlas textures and layers, the texel list, the sums and the traced scene's attributes.
    var memoryByteCount: Int {
        let textures: [MTLTexture?] = [positionTexture, normalTexture, resolvedTexture, filterTexture,
                                       dilateTexture, layerTexture, compositeTexture, lampCompositeTexture]
        let buffers: [MTLBuffer?] = [texelBuffer, sumBuffer, backfaceBuffer, triangleBuffer, primitiveMapBuffer,
                                     lightsBuffer, layerLightsBuffer, layerLightUniformsBuffer]
        return textures.reduce(0) { $0 + ($1?.allocatedSize ?? 0) }
            + buffers.reduce(0) { $0 + ($1?.length ?? 0) }
            + textureAtlas.memoryByteCount
    }

    /// The lightmapped surfaces' materials by chart: one entry for a surface drawn and its stand-in alike.
    private func shellMaterials(of scene: SceneRenderSnapshot)
        -> [LightmapAtlasLayout.ChartKey: RenderMaterialSnapshot] {
        var materials: [LightmapAtlasLayout.ChartKey: RenderMaterialSnapshot] = [:]
        for item in scene.items where item.isLightmapped {
            materials[chartKey(of: item)] = item.material
        }
        return materials
    }

    /// Where `item` lies, by its geometry's content rather than its identity.
    private func chartKey(of item: RenderGeometrySnapshot) -> LightmapAtlasLayout.ChartKey {
        let mesh = Self.meshKey(of: item)
        let content: Int
        if let known = contentKeys[mesh] {
            content = known
        } else {
            content = LightmapAtlasLayout.contentKey(of: item)
            contentKeys[mesh] = content
        }
        return LightmapAtlasLayout.ChartKey(content: content, world: LightmapAtlasLayout.worldKey(item.worldMatrix))
    }

    private static func meshKey(of item: RenderGeometrySnapshot) -> RenderMeshResourceKey {
        RenderMeshResourceKey(meshID: item.meshID, contentVersion: item.meshContentVersion)
    }

    // MARK: - Layout

    /// A denser direct visibility grid sharing the indirect atlas's normalized coordinates.
    /// No indirect textures or accumulation buffers are required for shadow-only use.
    static func shadowLayout(items: [RenderGeometrySnapshot], settings: RendererLightmapSettings,
                             preferredOrder: [LightmapAtlasLayout.ChartKey]?)
        -> (LightmapAtlasLayout, Charts)? {
        // This runs on the layout queue. Never reach into the indirect pass's mutable caches.
        let keys = items.map {
            LightmapAtlasLayout.ChartKey(content: LightmapAtlasLayout.contentKey(of: $0),
                                          world: LightmapAtlasLayout.worldKey($0.worldMatrix))
        }
        guard let grid = LightmapAtlasLayout.make(items: items, keys: keys, texelSize: settings.texelSize,
                                                  maxSize: settings.maxAtlasSize, refineForShadows: true,
                                                  preferredOrder: preferredOrder),
              !grid.texels.isEmpty,
              preferredOrder == nil || grid.orderedKeys == preferredOrder else { return nil }
        return (grid, Self.charts(items: items, keys: keys, layout: grid))
    }

    var activeChartOrder: [LightmapAtlasLayout.ChartKey]? { output == nil ? nil : layout?.orderedKeys }

    /// Lays the atlas out again when the lightmapped geometry or the texel size changed. Returns whether a
    /// layout with texels exists.
    private func prepareLayout(scene: SceneRenderSnapshot, settings: RendererLightmapSettings) -> Bool {
        let items = scene.items.filter(\.isLightmapped)
        let meshes = Set(items.map(Self.meshKey(of:)))
        if contentKeys.count > meshes.count * 2 {
            contentKeys = contentKeys.filter { meshes.contains($0.key) }
        }
        let keys = items.map(chartKey(of:))
        let key = GeometryKey(charts: Set(keys),
                              texelSize: settings.texelSize,
                              maxAtlasSize: settings.maxAtlasSize,
                              maxLayers: settings.maxLayers)
        if key == geometryKey {
            if let layout, meshes != chartMeshes {
                // The same surfaces as new meshes (the host built its scene again): same atlas, new lookup.
                charts = Self.charts(items: items, keys: keys, layout: layout)
                chartMeshes = meshes
                triangleBuffer = nil
            }
            return layout != nil
        }

        geometryKey = key
        layout = nil
        layers = LightmapLayers(count: settings.maxLayers)
        environmentKey = nil
        sceneKey = nil
        lightsKey = nil
        compositeWritten = false
        guard let next = LightmapAtlasLayout.make(items: items, keys: keys, texelSize: settings.texelSize,
                                                  maxSize: settings.maxAtlasSize),
              !next.texels.isEmpty,
              allocate(for: next, layerCount: settings.maxLayers) else {
            return false
        }

        layout = next
        totalLayouts += 1
        charts = Self.charts(items: items, keys: keys, layout: next)
        chartMeshes = meshes
        // The traced triangles carry the charts: pack them again.
        triangleBuffer = nil
        needsScatter = true
        needsBackfaceReset = true
        cursor = 0
        return true
    }

    /// Each placed mesh's place in `layout`, looked up by mesh for the draws.
    private static func charts(items: [RenderGeometrySnapshot], keys: [LightmapAtlasLayout.ChartKey],
                               layout: LightmapAtlasLayout) -> Charts {
        var byMesh: [RenderMeshResourceKey: [(world: SIMD16<Float>, scaleOffset: SIMD4<Float>)]] = [:]
        for (item, key) in zip(items, keys) {
            guard let scaleOffset = layout.scaleOffsets[key] else { continue }
            byMesh[meshKey(of: item), default: []].append((key.world, scaleOffset))
        }
        return Charts(byMesh: byMesh)
    }

    private func allocate(for layout: LightmapAtlasLayout, layerCount: Int) -> Bool {
        let count = layout.texels.count
        texelBuffer = layout.texels.withUnsafeBytes { bytes in
            bytes.baseAddress.flatMap {
                device.makeBuffer(bytes: $0, length: bytes.count, options: .storageModeShared)
            }
        }
        texelBuffer?.label = "Lightmap Texels"
        sumBuffer = device.makeBuffer(length: count * layerCount * MemoryLayout<SIMD4<Float>>.stride,
                                      options: .storageModePrivate)
        sumBuffer?.label = "Lightmap Sums"
        backfaceBuffer = device.makeBuffer(length: count * MemoryLayout<SIMD2<Float>>.stride,
                                           options: .storageModePrivate)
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
        compositeTexture = texture(.rgba16Float, "Lightmap")
        lampCompositeTexture = texture(.rgba16Float, "Lightmap Lamps")
        allocateLayers(for: layout, count: layerCount)
        return texelBuffer != nil && sumBuffer != nil && backfaceBuffer != nil && positionTexture != nil
            && normalTexture != nil && resolvedTexture != nil && filterTexture != nil && dilateTexture != nil
            && compositeTexture != nil && lampCompositeTexture != nil && layerTexture != nil
            && layerSlices.count == layerCount
    }

    /// The layers' array texture, emptied, and a 2D view of each slice.
    private func allocateLayers(for layout: LightmapAtlasLayout, count: Int) {
        let descriptor = MTLTextureDescriptor()
        descriptor.textureType = .type2DArray
        descriptor.pixelFormat = .rgba16Float
        descriptor.width = layout.width
        descriptor.height = layout.height
        descriptor.arrayLength = count
        descriptor.usage = [.shaderRead, .shaderWrite]
        descriptor.storageMode = .private
        layerTexture = device.makeTexture(descriptor: descriptor)
        layerTexture?.label = "Lightmap Layers"
        layerSlices = (0..<count).compactMap { slice in
            layerTexture?.makeTextureView(pixelFormat: .rgba16Float, textureType: .type2D, levels: 0..<1,
                                          slices: slice..<(slice + 1))
        }
    }

    // MARK: - Traced scene

    /// Packs the traced scene's triangles with their material textures, in the acceleration frame's
    /// primitive order, and marks the lightmapped ones with their place in the atlas. When only materials changed
    /// since the last packing (a lamp's shade following its brightness), packs those items alone and copies them
    /// into place on `commandBuffer`, ahead of the bake.
    private func prepareTriangles(scene: SceneRenderSnapshot, frame: MetalRTAccelerationStructureFrame,
                                  references: [TextureReference], commandBuffer: MTLCommandBuffer) -> Bool {
        let items = PathTracerAccelerationKey(snapshot: scene).items
        if let triangleBuffer, packedInstanceOrder == frame.instanceGeometryIndices, packedReferences == references,
           items.count == packedItems.count, zip(items, packedItems).allSatisfy(Self.sameGeometry) {
            if items != packedItems {
                repackMaterials(of: items, scene: scene, frame: frame, references: references, into: triangleBuffer,
                                commandBuffer: commandBuffer)
            }
            return true
        }

        let slots = MetalPathTracerPass.textureSlotsByReference(references)
        var triangles = [GPUPathTracerTriangle](repeating: .empty, count: max(frame.primitiveCount, 1))
        for (item, range) in Self.instanceRanges(scene: scene, frame: frame) {
            pack(item.snapshot, into: &triangles, range: range, slots: slots)
        }

        let map = (0..<UInt32(max(frame.primitiveCount, 1))).map { $0 }
        triangleBuffer = makeBuffer(from: triangles, label: "Lightmap Scene Triangles")
        primitiveMapBuffer = makeBuffer(from: map, label: "Lightmap Primitive Map")
        triangleCount = frame.primitiveCount
        packedItems = items
        packedInstanceOrder = frame.instanceGeometryIndices
        packedReferences = references
        return triangleBuffer != nil && primitiveMapBuffer != nil
    }

    /// Packs again the triangles of every item whose material changed since it was packed, each into a buffer of
    /// its own, and copies them over their place in `buffer`. The queue orders the copy after the bakes already
    /// reading `buffer`.
    private func repackMaterials(of items: [PathTracerAccelerationKey.Item], scene: SceneRenderSnapshot,
                                 frame: MetalRTAccelerationStructureFrame, references: [TextureReference],
                                 into buffer: MTLBuffer, commandBuffer: MTLCommandBuffer) {
        guard let blit = commandBuffer.makeBlitCommandEncoder() else {
            triangleBuffer = nil
            return
        }

        blit.label = "Lightmap Triangle Repack"
        let slots = MetalPathTracerPass.textureSlotsByReference(references)
        let stride = MemoryLayout<GPUPathTracerTriangle>.stride
        for (item, range) in Self.instanceRanges(scene: scene, frame: frame)
        where items[item.index] != packedItems[item.index] {
            var triangles = [GPUPathTracerTriangle](repeating: .empty, count: range.count)
            pack(item.snapshot, into: &triangles, range: 0..<range.count, slots: slots)
            guard let staging = makeBuffer(from: triangles, label: "Lightmap Repacked Triangles") else { continue }
            blit.copy(from: staging, sourceOffset: 0, to: buffer, destinationOffset: range.lowerBound * stride,
                      size: range.count * stride)
        }
        blit.endEncoding()
        packedItems = items
    }

    /// Each instance of the acceleration frame with the triangles it takes, in primitive order: only those that
    /// fit in the frame's primitives.
    private static func instanceRanges(scene: SceneRenderSnapshot, frame: MetalRTAccelerationStructureFrame)
        -> [(item: (index: Int, snapshot: RenderGeometrySnapshot), range: Range<Int>)] {
        var ranges: [(item: (index: Int, snapshot: RenderGeometrySnapshot), range: Range<Int>)] = []
        let primitives = max(frame.primitiveCount, 1)
        var start = 0
        for geometryIndex in frame.instanceGeometryIndices {
            guard scene.items.indices.contains(geometryIndex) else { continue }
            let item = scene.items[geometryIndex]
            let range = start..<(start + item.triangleCount)
            start += item.triangleCount
            if range.upperBound <= primitives {
                ranges.append(((geometryIndex, item), range))
            }
        }
        return ranges
    }

    /// Packs `snapshot`'s triangles into `range` of `triangles` and, when it is lightmapped, marks the ones without
    /// a chart of their own with its place in the atlas.
    private func pack(_ snapshot: RenderGeometrySnapshot, into triangles: inout [GPUPathTracerTriangle],
                      range: Range<Int>, slots: [TextureReference: Float]) {
        let identityRows = (SIMD4<Float>(1, 0, 0, 0), SIMD4<Float>(0, 1, 0, 0), SIMD4<Float>(0, 0, 1, 0))
        MetalPathTracerPass.packPrimitiveOrderedTriangles(from: snapshot, into: &triangles, range: range,
                                                         textureSlotsByReference: slots, motionRows: identityRows)
        totalPackedTriangles += range.count
        guard snapshot.isLightmapped else { return }

        let scaleOffset = charts.scaleOffset(
            mesh: RenderMeshResourceKey(meshID: snapshot.meshID, contentVersion: snapshot.meshContentVersion),
            world: snapshot.worldMatrix)
        for slot in range where triangles.indices.contains(slot) && triangles[slot].lightmapUV2AndCount.z <= 0 {
            triangles[slot].lightLayerWeights = scaleOffset
        }
    }

    /// Whether two keys of one item describe the same triangles, whatever their materials.
    private static func sameGeometry(_ first: PathTracerAccelerationKey.Item,
                                     _ second: PathTracerAccelerationKey.Item) -> Bool {
        first.meshID == second.meshID && first.meshContentVersion == second.meshContentVersion
            && first.meshTopologyVersion == second.meshTopologyVersion && first.vertexCount == second.vertexCount
            && first.worldMatrix == second.worldMatrix
    }

    /// Packs every layer's lights in turn, with each layer's first light and count, and a light-uniforms
    /// block per layer carrying that count (the only field the direct-lighting code reads).
    private func prepareLights() -> Bool {
        let layerLights = layers.bakedLights
        if lightsKey == layerLights, lightsBuffer != nil, layerLightsBuffer != nil, layerLightUniformsBuffer != nil {
            return true
        }

        var packed: [GPULight] = []
        var ranges: [SIMD2<UInt32>] = []
        let stride = MemoryLayout<GPUPathTracerUniforms>.stride
        var uniforms = [UInt8](repeating: 0, count: stride * layerLights.count)
        let countOffset = MemoryLayout<GPUPathTracerUniforms>.offset(of: \.principalPointAndCounts)! + 12
        for (layer, lights) in layerLights.enumerated() {
            let admitted = Array(lights.prefix(MetalRenderer.maxPathTracerAnalyticLights))
            ranges.append(SIMD2<UInt32>(UInt32(packed.count), UInt32(admitted.count)))
            packed += MetalPathTracerPass.packLights(admitted).prefix(admitted.count)
            withUnsafeBytes(of: Float(admitted.count)) { bytes in
                for (index, byte) in bytes.enumerated() { uniforms[layer * stride + countOffset + index] = byte }
            }
        }
        lightsBuffer = makeBuffer(from: packed.isEmpty ? [GPULight.empty] : packed, label: "Lightmap Lights")
        layerLightsBuffer = makeBuffer(from: ranges, label: "Lightmap Layer Lights")
        layerLightUniformsBuffer = makeBuffer(from: uniforms, label: "Lightmap Layer Light Uniforms")
        lightsKey = layerLights
        return lightsBuffer != nil && layerLightsBuffer != nil && layerLightUniformsBuffer != nil
    }

    // MARK: - Encoding

    private func encodeBake(samples: Int, layout: LightmapAtlasLayout, settings: RendererLightmapSettings,
                            skyRadiance: SIMD4<Float>, frame: MetalRTAccelerationStructureFrame,
                            textures: MetalPathTracerTextureAtlasFrame, environmentCube: MTLTexture,
                            timed: Bool, commandBuffer: MTLCommandBuffer) {
        guard let bakePipeline, let texelBuffer, let sumBuffer, let backfaceBuffer, let triangleBuffer,
              let primitiveMapBuffer, let lightsBuffer, let layerLightsBuffer, let layerLightUniformsBuffer,
              let layerTexture, let materialSampler else { return }

        let descriptor = MTLComputePassDescriptor()
        let timing = timed ? makeTimingSampleBuffer() : nil
        if let timing, let attachment = descriptor.sampleBufferAttachments[0] {
            attachment.sampleBuffer = timing
            attachment.startOfEncoderSampleIndex = 0
            attachment.endOfEncoderSampleIndex = 1
        }
        guard let commandEncoder = commandBuffer.makeComputeCommandEncoder(descriptor: descriptor) else { return }
        commandEncoder.label = "Lightmap Bake"
        let encoder = LightmapComputeEncoder(commandEncoder)

        let texelCount = layout.texels.count
        var uniforms = BakeUniforms(
            skyRadiance: skyRadiance,
            range: SIMD4<Float>(Float(texelCount), 0, 0, 0),
            counts: SIMD4<Float>(Float(triangleCount), Float(textures.regionCount), Float(settings.bounces),
                                 Float(layers.count)),
            atlasSize: SIMD4<Float>(Float(layout.width), Float(layout.height), 1, layout.texelSize),
            layers: .zero)
        if needsScatter {
            encodeScatter(encoder: encoder, uniforms: &uniforms, texelCount: texelCount)
            needsScatter = false
        }
        encodePendingResets(encoder: encoder, uniforms: &uniforms, texelCount: texelCount)

        for structure in frame.bottomLevelAccelerationStructures {
            encoder.useResource(structure, usage: .read)
        }
        // The resolve, reset and composite kernels share this encoder and its slots, so every sweep binds
        // the bake's own resources again: a sky cube left as a layer slice is a 2D texture where the
        // kernel reads a cube, and the material atlas left as a denoise target is the wrong albedo.
        func bindBake() {
            encoder.setBuffer(triangleBuffer, offset: 0, index: 1)
            encoder.setBuffer(frame.instancePrimitiveOffsetBuffer, offset: 0, index: 2)
            encoder.setBuffer(primitiveMapBuffer, offset: 0, index: 3)
            encoder.setAccelerationStructure(frame.topLevelAccelerationStructure, bufferIndex: 4)
            encoder.setBuffer(lightsBuffer, offset: 0, index: 5)
            encoder.setBuffer(layerLightUniformsBuffer, offset: 0, index: 6)
            encoder.setBuffer(textures.regionsBuffer, offset: 0, index: 7)
            encoder.setBuffer(texelBuffer, offset: 0, index: 8)
            encoder.setBuffer(sumBuffer, offset: 0, index: 9)
            encoder.setBuffer(backfaceBuffer, offset: 0, index: 10)
            encoder.setBuffer(layerLightsBuffer, offset: 0, index: 11)
            encoder.setTexture(layerTexture, index: 0)
            encoder.setTexture(environmentCube, index: 1)
            encoder.setTexture(textures.srgb8, index: 3)
            encoder.setTexture(textures.linear8, index: 9)
            encoder.setTexture(textures.half, index: 10)
            encoder.setSamplerState(materialSampler, index: 0)
            encoder.setComputePipelineState(bakePipeline)
        }

        var remaining = samples
        var encodedSamples = 0
        var isBound = false
        while remaining > 0 && isBakePending {
            let chunk = min(remaining, texelCount - cursor)
            let gathering = layers.gatheringMask
            uniforms.range = SIMD4<Float>(Float(texelCount), Float(cursor), Float(totalSweeps), Float(chunk))
            uniforms.layers = SIMD4<UInt32>(gathering, layers.feedbackMask, 0, 0)
            if !isBound {
                bindBake()
                isBound = true
            }
            encoder.setBytes(&uniforms, length: MemoryLayout<BakeUniforms>.stride, index: 0)
            dispatch1D(encoder, pipeline: bakePipeline, count: chunk)
            remaining -= chunk
            encodedSamples += chunk
            cursor += chunk
            if cursor == texelCount {
                cursor = 0
                totalSweeps += 1
                finishSweep(gathering: gathering, encoder: encoder, uniforms: &uniforms, layout: layout)
                isBound = false
            }
        }
        if layers.compositeDirty {
            encodeComposite(encoder: encoder, uniforms: &uniforms, layout: layout)
        }
        encoder.endEncoding()

        if let timing {
            let completion = TimingCompletion(pass: self, sampleBuffer: timing, samples: encodedSamples)
            commandBuffer.addCompletedHandler { _ in completion.publish() }
        }
    }

    /// After a sweep: shows each layer that gathered when it is worth showing, and ends warm-ups.
    private func finishSweep(gathering: UInt32, encoder: LightmapComputeEncoder, uniforms: inout BakeUniforms,
                             layout: LightmapAtlasLayout) {
        for layer in 0..<layers.count where gathering & (1 << UInt32(layer)) != 0 {
            switch layers.finishSweep(layer) {
            case .none:
                break
            case .resolve:
                encodeResolve(layer: layer, encoder: encoder, uniforms: &uniforms, layout: layout)
            case .resolveAndReset:
                encodeResolve(layer: layer, encoder: encoder, uniforms: &uniforms, layout: layout)
                encodeReset(layer: layer, backfaces: false, encoder: encoder, uniforms: &uniforms,
                            texelCount: layout.texels.count)
            }
        }
    }

    /// One layer's sums → irradiance → denoised along the surfaces → spread into the gaps → its slice.
    private func encodeResolve(layer: Int, encoder: LightmapComputeEncoder, uniforms: inout BakeUniforms,
                               layout: LightmapAtlasLayout) {
        guard let resolvePipeline, let denoisePipeline, let dilatePipeline, let resolvedTexture, let filterTexture,
              let dilateTexture, let positionTexture, let normalTexture,
              layerSlices.indices.contains(layer) else { return }

        let texelCount = layout.texels.count
        uniforms.range.x = Float(texelCount)
        uniforms.layers.z = UInt32(layer)
        encoder.setComputePipelineState(resolvePipeline)
        encoder.setBytes(&uniforms, length: MemoryLayout<BakeUniforms>.stride, index: 0)
        encoder.setTexture(resolvedTexture, index: 0)
        dispatch1D(encoder, pipeline: resolvePipeline, count: texelCount)

        let steps = layers.layer(layer).samples < Self.heavyDenoiseSamples ? [1, 2, 4] : [1, 2]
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
        encoder.setTexture(layerSlices[layer], index: 1)
        dispatch2D(encoder, pipeline: dilatePipeline, width: layout.width, height: layout.height)
        layers.compositeDirty = true
    }

    /// Sums the layers by weight into the textures the forward pass reads, the lamps' apart.
    private func encodeComposite(encoder: LightmapComputeEncoder, uniforms: inout BakeUniforms,
                                 layout: LightmapAtlasLayout) {
        guard let compositePipeline, let layerTexture, let compositeTexture, let lampCompositeTexture else { return }

        var weights = layers.weights
        var lampMask = layers.lampMask
        encoder.setComputePipelineState(compositePipeline)
        encoder.setBytes(&uniforms, length: MemoryLayout<BakeUniforms>.stride, index: 0)
        encoder.setBytes(&weights, length: weights.count * MemoryLayout<SIMD4<Float>>.stride, index: 12)
        encoder.setBytes(&lampMask, length: MemoryLayout<UInt32>.stride, index: 13)
        encoder.setTexture(layerTexture, index: 0)
        encoder.setTexture(compositeTexture, index: 1)
        encoder.setTexture(lampCompositeTexture, index: 2)
        dispatch2D(encoder, pipeline: compositePipeline, width: layout.width, height: layout.height)
        layers.compositeDirty = false
        compositeWritten = true
    }

    /// A composite on its own: a light's weight changed while nothing bakes.
    private func encodeCompositeOnly(layout: LightmapAtlasLayout, commandBuffer: MTLCommandBuffer) {
        guard let commandEncoder = commandBuffer.makeComputeCommandEncoder() else { return }

        commandEncoder.label = "Lightmap Composite"
        let encoder = LightmapComputeEncoder(commandEncoder)
        var uniforms = BakeUniforms(skyRadiance: .zero, range: .zero,
                                    counts: SIMD4<Float>(0, 0, 0, Float(layers.count)),
                                    atlasSize: SIMD4<Float>(Float(layout.width), Float(layout.height), 1,
                                                            layout.texelSize),
                                    layers: .zero)
        encodeComposite(encoder: encoder, uniforms: &uniforms, layout: layout)
        encoder.endEncoding()
    }

    private func encodeScatter(encoder: LightmapComputeEncoder, uniforms: inout BakeUniforms, texelCount: Int) {
        guard let clearPipeline, let scatterPipeline, let positionTexture, let normalTexture,
              let resolvedTexture, let filterTexture, let texelBuffer, let layout else { return }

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

    /// Empties the sums of every layer that restarted, and after a new layout the back-face counts.
    private func encodePendingResets(encoder: LightmapComputeEncoder, uniforms: inout BakeUniforms,
                                     texelCount: Int) {
        for layer in 0..<layers.count where layers.layer(layer).needsReset || needsBackfaceReset {
            encodeReset(layer: layer, backfaces: needsBackfaceReset, encoder: encoder, uniforms: &uniforms,
                        texelCount: texelCount)
            needsBackfaceReset = false
            layers.didReset(layer)
        }
    }

    private func encodeReset(layer: Int, backfaces: Bool, encoder: LightmapComputeEncoder,
                             uniforms: inout BakeUniforms, texelCount: Int) {
        guard let resetPipeline, let sumBuffer, let backfaceBuffer else { return }

        uniforms.range.x = Float(texelCount)
        uniforms.layers.z = UInt32(layer)
        uniforms.layers.w = backfaces ? 1 : 0
        encoder.setComputePipelineState(resetPipeline)
        encoder.setBytes(&uniforms, length: MemoryLayout<BakeUniforms>.stride, index: 0)
        encoder.setBuffer(sumBuffer, offset: 0, index: 9)
        encoder.setBuffer(backfaceBuffer, offset: 0, index: 10)
        dispatch1D(encoder, pipeline: resetPipeline, count: texelCount)
        uniforms.layers.w = 0
    }

    private func dispatch1D(_ encoder: LightmapComputeEncoder, pipeline: MTLComputePipelineState, count: Int) {
        guard count > 0 else { return }
        let width = min(pipeline.maxTotalThreadsPerThreadgroup, 64)
        encoder.dispatchThreads(MTLSize(width: count, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
    }

    private func dispatch2D(_ encoder: LightmapComputeEncoder, pipeline: MTLComputePipelineState,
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
