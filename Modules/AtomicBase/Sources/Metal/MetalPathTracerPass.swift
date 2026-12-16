// atomic-feature: path_tracing.acceleration_structures

import Foundation
import Metal
import simd

struct MetalPathTracerFrame {
    /// Display-resolved by default; scene-linear HDR when the caller explicitly defers display.
    var texture: MTLTexture
    var attributesTexture: MTLTexture
    var uniforms: GPUPathTracerUniforms
    var width: Int
    var height: Int
    /// Motion-vector AOV (screen-space pixel delta current->previous), produced by the GPU path tracer
    /// as the keystone input for temporal reprojection / MetalFX. `nil` on the CPU display path.
    var motionTexture: MTLTexture? = nil
    /// Device-depth AOV (clip.z/clip.w in [0,1]), an input to the MetalFX temporal denoised upscaler.
    var depthTexture: MTLTexture? = nil
    /// Diffuse/specular albedo AOVs (demodulation G-buffer for the MetalFX denoised temporal upscaler).
    var diffuseAlbedoTexture: MTLTexture? = nil
    var specularAlbedoTexture: MTLTexture? = nil
    /// Surface roughness AOV (single channel), the last required input of the MetalFX denoised upscaler.
    var roughnessTexture: MTLTexture? = nil
    /// Halton index used for this frame's sub-pixel jitter — the renderer feeds the matching offset to the
    /// temporal scaler so MetalFX un-jitters correctly. Free-running in temporal mode.
    var jitterIndex: UInt32 = 0
    /// True when content, lens, sampling or presentation inputs invalidate display history, so the
    /// caller should reset the temporal upscaler history. Continuous camera motion does NOT set this —
    /// reprojection handles it — so temporal reuse is preserved while navigating.
    var resetHistory: Bool = false
}

struct GPUPathTracerAcceleration {
    var triangles: [GPUPathTracerTriangle]
    var nodes: [GPUPathTracerBVHNode]
    var rootNodeIndex: UInt32?
    var textureReferences: [TextureReference]

    var triangleCount: Int { triangles.count }
    var nodeCount: Int { nodes.count }
}

/// Preserve every sampling/transport setting by default; only known presentation and scheduling
/// controls are normalized out. A future quality field therefore participates unless classified here.
private struct MetalPathTracerSamplingKey: Equatable {
    var settings: RendererPathTracerSettings

    init(_ settings: RendererPathTracerSettings) {
        var sampling = settings // already sanitized when published to the pass
        sampling.denoiseStrength = 0
        sampling.denoiser = .resolveFilter
        sampling.upscalerMode = .native
        sampling.samplingBudget = .convergeTo(samples: 256)
        sampling.temporalSamplesPerFrame = 1
        sampling.pathTracerDisplayTransform = nil
        // Pacing, not sampling: a budget slices the same samples over frames and keeps them.
        sampling.frameBudgetMilliseconds = nil
        sampling.reducesResolutionWhileMoving = false
        self.settings = sampling
    }
}

/// Reconstruction/display histories reset when exposure or filtering changes. These settings do
/// not invalidate the accumulated HDR radiance or radiance-domain ReSTIR reservoirs.
private struct MetalPathTracerPresentationKey: Equatable {
    var exposure: Float
    var toneMapping: RendererToneMappingMode
    var denoiser: RendererPathTracerDenoiser
    var denoiseStrength: Float
    var upscaler: RendererUpscalerMode
}

private struct MetalPathTracerAccumulationKey: Equatable {
    var frameKey: PathTracerFrameKey
    var width: Int
    var height: Int
    var backend: RayTracingBackend
    var sampling: MetalPathTracerSamplingKey
    /// The environment cube shown and gathered, by identity and intensity (`nil` = none).
    var environmentCube: MetalPathTracerPass.EnvironmentCubeKey?

    init(snapshot: SceneRenderSnapshot, width: Int, height: Int, backend: RayTracingBackend,
         settings: RendererPathTracerSettings, environmentCube: MetalPathTracerPass.EnvironmentCubeKey? = nil) {
        self.environmentCube = environmentCube
        self.frameKey = PathTracerFrameKey(snapshot: snapshot)
        self.width = width
        self.height = height
        self.backend = backend
        self.sampling = MetalPathTracerSamplingKey(settings)
    }
}

/// How the pass currently produces its triangle attribute array, and therefore what it must invalidate
/// when the resolved ray-tracing backend changes mid-session.
///
/// - `softwareBVH`: the compute backend traverses an uploaded world-space BVH, so the pass builds
///   ``RenderAccelerationStructure`` and packs triangles in that structure's leaf order.
/// - `hardwarePrimitiveOrdered`: Metal RT owns the acceleration structure
///   (``MetalRTAccelerationStructureBuilder``: cached bottom-level per mesh, transforms on top-level
///   instances). The pass builds **no** CPU BVH; it packs triangle attributes in primitive order so the
///   hardware hit's `instancePrimitiveOffsets[instance_id] + primitive_id` indexes them directly.
private enum GeometryBuildMode: Equatable {
    case softwareBVH
    case hardwarePrimitiveOrdered
}

/// What the primitive-ordered attribute array currently holds for one snapshot item, so the next frame
/// can tell which items must be repacked. Motion rows participate because an object that *stopped*
/// moving needs its identity delta written back even though its acceleration key is unchanged.
private struct PackedItemState: Equatable {
    var key: PathTracerAccelerationKey.Item?
    var motionRow0: SIMD4<Float>
    var motionRow1: SIMD4<Float>
    var motionRow2: SIMD4<Float>
    var range: Range<Int>

    /// State for an instance the snapshot could not supply this frame; it never compares equal to a real
    /// item, so the slot repacks as soon as the item comes back.
    static func placeholder(range: Range<Int>) -> PackedItemState {
        PackedItemState(key: nil, motionRow0: .zero, motionRow1: .zero, motionRow2: .zero, range: range)
    }
}

/// Per-frame acceleration-lifecycle accounting for the software (compute-backend) BVH: the counterpart
/// of ``MetalRTAccelerationStructureBuildStats`` for the CPU structure.
struct MetalPathTracerGeometryUpdateStats: Equatable {
    /// The world-space BVH was built from scratch this frame (new/edited geometry, or a refit that
    /// degraded past the quality threshold).
    var geometryRebuilt = false
    /// The cached BVH was refit in place from this frame's placements — bounds recomputed, tree kept.
    var instancesRefit = false
}

final class MetalPathTracerPass {
    private let device: MTLDevice
    private var maximumDimension: Int
    private var pipeline: MTLComputePipelineState?
    private var metalRTPipeline: MTLComputePipelineState?
    private var panelPipeline: MTLComputePipelineState?
    private var panelRTPipeline: MTLComputePipelineState?
    private var usesPanels = false
    private var resolvePipeline: MTLComputePipelineState?
    /// The library ``configure(library:)`` was given. The pipelines build from it on the first render:
    /// on a cold Metal cache they take most of a second, which a renderer that never path-traces would
    /// otherwise pay when it starts.
    private var library: MTLLibrary?
    /// SVGF-class fallback denoiser: temporal accumulation + à-trous pipelines, and the
    /// ping-pong HDR + moments history textures. Lazily created on first `.svgfFallback` frame.
    private var denoiseTemporalPipeline: MTLComputePipelineState?
    private var denoiseAtrousPipeline: MTLComputePipelineState?
    /// Denoised-colour history (reprojected each frame) and its luminance-moments history, ping-pong.
    private var denoiseHistoryColor: [MTLTexture?] = [nil, nil]
    private var denoiseHistoryMoments: [MTLTexture?] = [nil, nil]
    /// À-trous ping-pong scratch (HDR).
    private var denoiseAtrousScratch: [MTLTexture?] = [nil, nil]
    private var denoiseWriteIndex = 0
    private var denoiseAllocatedSize = (width: 0, height: 0)
    private var denoiseHistoryValid = false
    /// Number of edge-aware à-trous iterations (3 is enough for an SVGF-class filter). Step sizes 1/2/4.
    static let denoiseAtrousIterations = 3
    private var outputTextures: [MTLTexture?]
    private var attributeTexture: MTLTexture?
    private var motionTexture: MTLTexture?
    private var depthTexture: MTLTexture?
    private var diffuseAlbedoTexture: MTLTexture?
    private var specularAlbedoTexture: MTLTexture?
    private var roughnessTexture: MTLTexture?
    /// Internal preparation work counters; separate from render/GPU duration and residency.
    private(set) var preparedTriangleCount = 0
    private(set) var publishedTriangleBytes = 0
    var triangleBufferForTesting: MTLBuffer? { triangleBuffer }
    private var triangleBuffer: MTLBuffer?
    private var nodeBuffer: MTLBuffer?
    private var accumulationTextures: [MTLTexture?] = Array(repeating: nil, count: 2)
    private var accumulationKey: MetalPathTracerAccumulationKey?
    private var presentationKey: MetalPathTracerPresentationKey?
    private var accumulationSampleCount: UInt32 = 0
    /// Frame budget (``RendererPathTracerSettings/frameBudgetMilliseconds``): the measured cost per traced
    /// pixel, the slicing and moving-resolution state, and the accumulation the last frame showed, which seeds
    /// a resized accumulation so a sliced first sample starts from the moving frame's picture.
    private let frameCost: MetalPathTracerFrameCost
    private var frameSlicing = MetalPathTracerFrameSlicing()
    /// Fixes the slice count of a budgeted resting view (tests); nil uses the measured cost.
    var sliceCountForTesting: Int?
    private var lastResolvedAccumulation: MTLTexture?
    private var seedPipeline: MTLComputePipelineState?
    /// Monotonic per-render counter (never reset). In temporal mode it drives the jitter + RNG seed so they
    /// vary on every frame even while the accumulation blend resets to 1 spp on camera motion — which is
    /// exactly what the MetalFX temporal denoiser needs to reconstruct from.
    private var frameJitterCounter: UInt32 = 0
    /// ReSTIR DI temporal reservoir buffers (ping-pong: 0/1 swap each frame), `GPUReservoir` × width*height.
    /// History persists across camera motion (reprojected via the motion AOV in the kernel); it is reset
    /// only on resize / first frame / `reset()`. A 1-element dummy is bound when `.restir` is inactive.
    private var reservoirBuffers: [MTLBuffer?] = [nil, nil]
    /// ReSTIR spatial-reuse tap count: neighbouring pixels whose previous-frame reservoirs are merged into a
    /// pixel's own before shading (Increment 3). 5 taps balance the variance win against the cost + residual
    /// bias of the M-normalised (biased-but-clamped) combination; see the GI doc's Increment-3 note.
    static let restirSpatialTapCount = 5
    /// ReSTIR spatial-reuse sampling radius in pixels. Neighbour offsets are drawn deterministically inside a
    /// disk of this radius from the deterministic per-pixel RNG stream (fixed seed → identical image).
    static let restirSpatialRadius = 8
    private var reservoirDummyBuffer: MTLBuffer?
    private var reservoirWriteIndex = 0
    private var reservoirAllocatedSize = (width: 0, height: 0)
    private var reservoirHistoryValid = false
    private var geometryContentKey: PathTracerGeometryContentKey?
    private var instancePlacementKey: PathTracerInstancePlacementKey?
    private var geometryBuildMode: GeometryBuildMode?
    private var builtRootSurfaceArea: Float = 0
    private var triangleBufferKey: PathTracerAccelerationKey?
    private var cachedAccelerationStructure: RenderAccelerationStructure?
    /// CPU-side mirror of the uploaded triangle attribute array, kept only in
    /// ``GeometryBuildMode/hardwarePrimitiveOrdered`` so a frame that moved a few objects can repack their
    /// contiguous primitive ranges instead of re-deriving every triangle in the scene.
    private var packedTriangles: [GPUPathTracerTriangle] = []
    private var packedItemStates: [PackedItemState] = []
    private var packedInstanceGeometryIndices: [Int] = []
    private var metalRTPrimitiveMapBuffer: MTLBuffer?
    private var metalRTPrimitiveMapCount = 0
    private var triangleCount = 0
    private var nodeCount = 0
    private var rootNodeIndex = UInt32.max
    private var lightsBuffer: MTLBuffer?
    private var lightsBufferKey: [RenderLight]?
    private var portalsBufferKey: [RendererSkyPortal] = []
    private var daylightScaleBufferKey: Float = 1
    private var directionalScaleBufferKey: Float?
    private var emissiveLightsBuffer: MTLBuffer?
    /// The host's environment cube (``setEnvironmentCube(_:)``).
    private var environmentCube: EnvironmentCube?
    /// A 1×1 black cube bound in its place when there is none, so the kernels' binding stays satisfied.
    private var placeholderEnvironmentCube: MTLTexture?
    /// Each emitter's packed triangle, at its index in `emissiveLightsBuffer`: next-event estimation reads
    /// the radiance at a sampled point through it (UVs, map layout, emission texture) as a hit would.
    private var emissiveTrianglesBuffer: MTLBuffer?
    /// The texture references `emissiveTrianglesBuffer`'s slots were packed against.
    private var emissiveTrianglesTextureReferences: [TextureReference] = []
    private var emissiveLightsCount = 0
    /// Sum of `luminance(radiance) * area` over all emitters (the emitter-selection CDF's normalizer).
    /// Broadcast into every emitter's `v2.w`, but also needed as a uniform so a BSDF continuation that hits
    /// an emitter can reconstruct its NEE selection pdf for the balance-MIS weight without the buffer index.
    private var totalEmissivePower: Float = 0
    /// Content hash of the emissive-relevant scene state (which items emit, their transforms, mesh
    /// versions, and emission). The emissive light list + alias table are rebuilt only when this changes,
    /// so a static many-emitter scene (`lights512` shape) does not pay the O(n) build every frame.
    private var emissiveLightsRevision: UInt64?
    /// Exact current triangle/atlas build payload. Unlike renderer cache keys, this intentionally keeps
    /// pinned pixels until the atlas accepts the request; atlas backpressure bounds retained generations.
    private var textureReferences: [TextureReference] = []
    private let materialTextureAtlas: MetalPathTracerTextureAtlas
    private var materialTextureAtlasContentRevision: UInt64 = 0
    /// Last frame's view-projection, fed to the next frame's uniforms as `previousViewProjection` so the
    /// megakernel can reproject hits for the screen-space motion-vector AOV. `nil` until the first frame.
    private var previousViewProjectionMatrix: matrix_float4x4?
    /// Previous-frame per-object world transforms keyed by the stable ``RendererObjectID`` (never
    /// reused), via the shared ``ObjectMotionTracker`` policy (also used by the raster velocity
    /// target). Feeds the per-object motion delta
    /// (`prevWorld * inverse(curWorld)`) baked into each triangle so movers reproject instead of
    /// smearing. An object the tracker has not seen (first appearance, or after a
    /// `reset()`) reprojects onto itself → identity delta → camera-only motion, matching the
    /// static path bit-for-bit. Advanced every frame the triangles are (re)packed.
    private var objectMotionTracker = ObjectMotionTracker()
    private let buildsMaterialTextureAtlasSynchronously: Bool
    private var materialSamplerState: MTLSamplerState?
    private var qualitySettings: RendererPathTracerSettings
    private let keepsResolveDenoiseAfterEarlySamples: Bool
    /// Internal measurement override. Nil selects the device policy; zero preserves Metal's default.
    private let traceThreadgroupLimit: Int?

    init(
        device: MTLDevice,
        maximumDimension: Int = 720,
        frameSlotCount: Int = 3,
        qualitySettings: RendererPathTracerSettings = RendererPathTracerSettings(),
        buildsMaterialTextureAtlasSynchronously: Bool = false,
        keepsResolveDenoiseAfterEarlySamples: Bool = false,
        traceThreadgroupLimit: Int? = nil
    ) {
        self.device = device
        frameCost = MetalPathTracerFrameCost(device: device)
        self.maximumDimension = max(32, maximumDimension)
        self.outputTextures = Array(repeating: nil, count: max(1, frameSlotCount))
        self.qualitySettings = qualitySettings.sanitized()
        self.materialTextureAtlas = MetalPathTracerTextureAtlas(device: device)
        self.buildsMaterialTextureAtlasSynchronously = buildsMaterialTextureAtlasSynchronously
        self.keepsResolveDenoiseAfterEarlySamples = keepsResolveDenoiseAfterEarlySamples
        self.traceThreadgroupLimit = traceThreadgroupLimit
    }

    var configuredMaximumDimension: Int { maximumDimension }
    var materialTextureAtlasRebuildCount: Int { materialTextureAtlas.rebuildCount }
    var hasPendingRenderResources: Bool { materialTextureAtlas.hasPendingBuild }

    /// Whether the atlas holds every material texture `snapshot` draws, starting its build when it does not. The
    /// live preview asks before it traces, so tracing starts with every material in and not on flat stand-ins.
    /// `settings` are the ones the frame will trace with: the pass's own are applied on the render worker.
    func prepareMaterialTextures(
        for snapshot: SceneRenderSnapshot,
        settings: RendererPathTracerSettings,
        resourceCache: MetalResourceCache
    ) -> Bool {
        let references = Self.materialTextureReferences(
            from: snapshot,
            materialTextureBindingLimit: settings.materialTextureBindingLimit)
        guard !references.isEmpty else { return true }

        _ = materialTextureAtlas.frame(
            for: references,
            byteBudget: settings.materialTextureAtlasByteBudget,
            allowsSynchronousBuild: buildsMaterialTextureAtlasSynchronously,
            residentTexture: { [resourceCache] in resourceCache.cachedTexture($0) })
        return materialTextureAtlas.isReady(for: references, byteBudget: settings.materialTextureAtlasByteBudget)
    }
    var isMaterialTextureAtlasReady: Bool {
        materialTextureAtlas.isReady(
            for: textureReferences,
            byteBudget: qualitySettings.materialTextureAtlasByteBudget)
    }

    /// Every kernel the pass compiles, checked when the pass is configured.
    private static let functionNames = [
        "path_tracer_first_hit", "path_tracer_metal_rt_first_hit", "path_tracer_resolve",
        "path_tracer_denoise_temporal", "path_tracer_denoise_atrous",
    ]

    /// Keeps `library` for the pipelines, which build on the first render. Throws now, as building them
    /// would, when a kernel is missing.
    func configure(library: MTLLibrary) throws {
        for name in Self.functionNames where library.makeFunction(name: name) == nil {
            throw MetalRendererError.functionNotFound(name)
        }
        self.library = library
    }

    /// Builds the pipelines on first use. False when the pass is not configured or a build failed.
    private func preparePipelinesIfNeeded() -> Bool {
        if resolvePipeline != nil { return true }
        guard let library else { return false }

        do {
            try makePipelines(library: library)
            return true
        } catch {
            return false
        }
    }

    private func makePipelines(library: MTLLibrary) throws {
        pipeline = try makeTracePipeline(library: library, function: "path_tracer_first_hit")
        metalRTPipeline = try makeTracePipeline(library: library, function: "path_tracer_metal_rt_first_hit")
        resolvePipeline = try MetalPipelineFactory.makeComputePipelineState(
            device: device,
            library: library,
            function: "path_tracer_resolve"
        )
        seedPipeline = try MetalPipelineFactory.makeComputePipelineState(
            device: device,
            library: library,
            function: "path_tracer_seed_accumulation"
        )
        denoiseTemporalPipeline = try MetalPipelineFactory.makeComputePipelineState(
            device: device,
            library: library,
            function: "path_tracer_denoise_temporal"
        )
        denoiseAtrousPipeline = try MetalPipelineFactory.makeComputePipelineState(
            device: device,
            library: library,
            function: "path_tracer_denoise_atrous"
        )
    }

    private func makeTracePipeline(library: MTLLibrary, function name: String, panels: Bool = false) throws -> MTLComputePipelineState {
        // Bound the heavy RT kernel to four SIMD groups so the compiler can plan for smaller groups.
        // Qualified against the legacy 1024-thread pipeline on M4 Pro, with identical output bytes.
        // Leave the compute fallback and older GPU families unchanged until separately measured.
        let limit = traceThreadgroupLimit ?? (
            name == "path_tracer_metal_rt_first_hit" && device.supportsFamily(.apple9) ? 128 : 0)
        let constants = MTLFunctionConstantValues()
        var enabled = panels
        constants.setConstantValue(&enabled, type: .bool, index: 12)
        let function = try library.makeFunction(name: name, constantValues: constants)
        let descriptor = MTLComputePipelineDescriptor()
        descriptor.computeFunction = function
        descriptor.maxTotalThreadsPerThreadgroup = limit
        return try device.makeComputePipelineState(descriptor: descriptor, options: [], reflection: nil)
    }

    /// Keep the ordinary integrator free of panel texture reads and procedural math.
    private func panelTracePipeline(hardware: Bool) throws -> MTLComputePipelineState {
        if let cached = hardware ? panelRTPipeline : panelPipeline { return cached }
        let name = hardware ? "path_tracer_metal_rt_first_hit" : "path_tracer_first_hit"
        guard let library else { throw MetalRendererError.functionNotFound(name) }
        let state = try makeTracePipeline(library: library, function: name, panels: true)
        if hardware { panelRTPipeline = state } else { panelPipeline = state }
        return state
    }

    var configuredTraceThreadgroupLimits: [Int] {
        _ = preparePipelinesIfNeeded()
        return [pipeline, metalRTPipeline].compactMap { $0?.maxTotalThreadsPerThreadgroup }
    }

    func setMaximumDimension(_ dimension: Int) {
        let sanitizedDimension = max(32, dimension)
        guard sanitizedDimension != maximumDimension else { return }

        maximumDimension = sanitizedDimension
        resetSizeDependentTextures()
    }

    /// Sets the environment cube the tracer shows and gathers behind a procedural-sky or cubemap background,
    /// as the raster sky and IBL do. A change of cube or intensity restarts accumulation (through its key).
    func setEnvironmentCube(_ cube: EnvironmentCube?) {
        environmentCube = cube
    }

    func setQualitySettings(_ settings: RendererPathTracerSettings) {
        let sanitizedSettings = settings.sanitized()
        guard sanitizedSettings != qualitySettings else { return }

        let didChangeTextureAtlasSettings =
            sanitizedSettings.materialTextureBindingLimit != qualitySettings.materialTextureBindingLimit
            || sanitizedSettings.materialTextureAtlasByteBudget != qualitySettings.materialTextureAtlasByteBudget
        // Retain the prior accumulation key until render compares the new sampling identity.
        // Erasing it here would hide the cut from reservoir/denoiser/upscaler history invalidation.
        qualitySettings = sanitizedSettings
        if didChangeTextureAtlasSettings {
            // A new byte budget re-plans every tile's resolution; dropping the resident pages here
            // releases the old allocation now instead of holding both until the repack lands.
            triangleBufferKey = nil
            materialTextureAtlas.reset()
            materialTextureAtlasContentRevision = 0
        }
    }

    /// Releases everything the pass holds for good, including the compute pipeline states. Called on
    /// renderer teardown (document/window close): `reset()` drops the transient buffers/textures, but the
    /// pipeline states — which back the GPU compute context reported by `leaks` after close — persist for
    /// the pass's lifetime, so drop them here too. After this the pass must be `configure`d again before use.
    func teardown() {
        reset()
        library = nil
        pipeline = nil
        metalRTPipeline = nil
        panelPipeline = nil
        panelRTPipeline = nil
        resolvePipeline = nil
        seedPipeline = nil
        denoiseTemporalPipeline = nil
        denoiseAtrousPipeline = nil
        materialSamplerState = nil
    }

    func reset() {
        outputTextures = Array(repeating: nil, count: outputTextures.count)
        attributeTexture = nil
        motionTexture = nil
        depthTexture = nil
        diffuseAlbedoTexture = nil
        specularAlbedoTexture = nil
        roughnessTexture = nil
        accumulationTextures = Array(repeating: nil, count: 2)
        accumulationKey = nil
        presentationKey = nil
        accumulationSampleCount = 0
        frameSlicing.reset()
        frameCost.reset()
        lastResolvedAccumulation = nil
        invalidateGeometryCaches()
        geometryBuildMode = nil
        lightsBuffer = nil
        lightsBufferKey = nil
        emissiveLightsBuffer = nil
        emissiveTrianglesBuffer = nil
        emissiveTrianglesTextureReferences = []
        emissiveLightsCount = 0
        totalEmissivePower = 0
        emissiveLightsRevision = nil
        textureReferences = []
        materialTextureAtlas.reset()
        materialTextureAtlasContentRevision = 0
        previousViewProjectionMatrix = nil
        objectMotionTracker.reset()
        reservoirBuffers = [nil, nil]
        reservoirAllocatedSize = (0, 0)
        reservoirHistoryValid = false
        denoiseHistoryColor = [nil, nil]
        denoiseHistoryMoments = [nil, nil]
        denoiseAtrousScratch = [nil, nil]
        denoiseAllocatedSize = (0, 0)
        denoiseHistoryValid = false
    }

    private func resetSizeDependentTextures() {
        outputTextures = Array(repeating: nil, count: outputTextures.count)
        attributeTexture = nil
        motionTexture = nil
        depthTexture = nil
        diffuseAlbedoTexture = nil
        specularAlbedoTexture = nil
        roughnessTexture = nil
        accumulationTextures = Array(repeating: nil, count: 2)
        accumulationKey = nil
        presentationKey = nil
        accumulationSampleCount = 0
        reservoirBuffers = [nil, nil]
        reservoirAllocatedSize = (0, 0)
        reservoirHistoryValid = false
        denoiseHistoryColor = [nil, nil]
        denoiseHistoryMoments = [nil, nil]
        denoiseAtrousScratch = [nil, nil]
        denoiseAllocatedSize = (0, 0)
        denoiseHistoryValid = false
    }

    /// Ensures the reservoir ping-pong buffers exist at `width*height`; reallocates (and invalidates the
    /// temporal history) on a size change. Returns nil if allocation fails.
    private func reservoirBufferPair(width: Int, height: Int) -> [MTLBuffer]? {
        if reservoirAllocatedSize != (width, height) || reservoirBuffers.contains(where: { $0 == nil }) {
            let byteCount = max(1, width * height) * MemoryLayout<GPUReservoir>.stride
            // Shared storage: zero-copy on Apple Silicon UMA, and lets tests read back the reservoir for
            // value-level validation of the temporal combine.
            guard let a = device.makeBuffer(length: byteCount, options: .storageModeShared),
                  let b = device.makeBuffer(length: byteCount, options: .storageModeShared) else {
                return nil
            }
            reservoirBuffers = [a, b]
            reservoirAllocatedSize = (width, height)
            reservoirHistoryValid = false // freshly (re)allocated buffers hold garbage until first written
        }
        return reservoirBuffers.compactMap { $0 }
    }

    /// A 1-element private reservoir buffer bound when ReSTIR temporal reuse is inactive (the kernel still
    /// declares the bindings, but guards all access behind the temporal-reuse uniform flag).
    private func reservoirDummy() -> MTLBuffer? {
        if let reservoirDummyBuffer { return reservoirDummyBuffer }
        reservoirDummyBuffer = device.makeBuffer(
            length: MemoryLayout<GPUReservoir>.stride, options: .storageModeShared)
        return reservoirDummyBuffer
    }

    /// The reservoir buffer the most recent frame wrote (post-swap index), for test value-readback. Nil
    /// until a `.restir` + temporal-reuse frame has run.
    var lastWrittenReservoirBufferForTesting: MTLBuffer? {
        reservoirBuffers[1 - reservoirWriteIndex]
    }

    var transientMemory: RendererTransientMemoryStats {
        RendererTransientMemoryStats(
            pathTracerOutputTextureByteCount: outputTextures.reduce(0) { $0 + ($1?.allocatedSize ?? 0) },
            pathTracerAttributeTextureByteCount: (attributeTexture?.allocatedSize ?? 0)
                + (motionTexture?.allocatedSize ?? 0)
                + (depthTexture?.allocatedSize ?? 0)
                + (diffuseAlbedoTexture?.allocatedSize ?? 0)
                + (specularAlbedoTexture?.allocatedSize ?? 0)
                + (roughnessTexture?.allocatedSize ?? 0),
            pathTracerAccumulationTextureByteCount: accumulationTextures.reduce(0) { $0 + ($1?.allocatedSize ?? 0) },
            pathTracerAccelerationBufferByteCount: (triangleBuffer?.allocatedSize ?? 0) + (nodeBuffer?.allocatedSize ?? 0),
            pathTracerLightBufferByteCount: lightsBuffer?.allocatedSize ?? 0,
            pathTracerFallbackTextureByteCount: materialTextureAtlas.memoryByteCount
        )
    }

    var memoryByteCount: Int { transientMemory.pathTracerByteCount }

    func render(
        snapshot: SceneRenderSnapshot,
        requestedWidth: Int,
        requestedHeight: Int,
        exposure: Float,
        toneMappingMode: RendererToneMappingMode,
        frameSlot: Int,
        commandBuffer: MTLCommandBuffer,
        resourceCache: MetalResourceCache,
        stats: inout RendererStats,
        defersDisplayTransform: Bool = false
    ) -> MetalPathTracerFrame? {
        guard preparePipelinesIfNeeded(), let pipeline else { return nil }
        return renderUsingPipeline(
            pipeline,
            backend: .compute,
            metalRTAccelerationFrame: nil,
            snapshot: snapshot,
            requestedWidth: requestedWidth,
            requestedHeight: requestedHeight,
            exposure: exposure,
            toneMappingMode: toneMappingMode,
            frameSlot: frameSlot,
            commandBuffer: commandBuffer,
            resourceCache: resourceCache,
            stats: &stats,
            defersDisplayTransform: defersDisplayTransform
        )
    }

    func renderMetalRT(
        snapshot: SceneRenderSnapshot,
        requestedWidth: Int,
        requestedHeight: Int,
        exposure: Float,
        toneMappingMode: RendererToneMappingMode,
        frameSlot: Int,
        commandBuffer: MTLCommandBuffer,
        resourceCache: MetalResourceCache,
        accelerationFrame: MetalRTAccelerationStructureFrame,
        stats: inout RendererStats,
        defersDisplayTransform: Bool = false
    ) -> MetalPathTracerFrame? {
        guard preparePipelinesIfNeeded(), let metalRTPipeline else { return nil }
        return renderUsingPipeline(
            metalRTPipeline,
            backend: .hardware,
            metalRTAccelerationFrame: accelerationFrame,
            snapshot: snapshot,
            requestedWidth: requestedWidth,
            requestedHeight: requestedHeight,
            exposure: exposure,
            toneMappingMode: toneMappingMode,
            frameSlot: frameSlot,
            commandBuffer: commandBuffer,
            resourceCache: resourceCache,
            stats: &stats,
            defersDisplayTransform: defersDisplayTransform
        )
    }

    private func renderUsingPipeline(
        _ ordinaryPipeline: MTLComputePipelineState,
        backend: RayTracingBackend,
        metalRTAccelerationFrame: MetalRTAccelerationStructureFrame?,
        snapshot: SceneRenderSnapshot,
        requestedWidth: Int,
        requestedHeight: Int,
        exposure: Float,
        toneMappingMode: RendererToneMappingMode,
        frameSlot: Int,
        commandBuffer: MTLCommandBuffer,
        resourceCache: MetalResourceCache,
        stats: inout RendererStats,
        defersDisplayTransform: Bool = false
    ) -> MetalPathTracerFrame? {
        guard let resolvePipeline else { return nil }

        frameSlicing.noteCamera(viewProjection: snapshot.camera.viewProjectionMatrix.metalSIMD)
        let size = renderSize(requestedWidth: requestedWidth, requestedHeight: requestedHeight,
                              maximumDimension: frameMaximumDimension(requestedWidth: requestedWidth,
                                                                      requestedHeight: requestedHeight))
        guard let output = outputTexture(width: size.width, height: size.height, frameSlot: frameSlot),
              let attributes = attributeTexture(width: size.width, height: size.height),
              let motion = motionTexture(width: size.width, height: size.height),
              let depthAOV = depthTexture(width: size.width, height: size.height),
              let diffuseAOV = diffuseAlbedoTexture(width: size.width, height: size.height),
              let specularAOV = specularAlbedoTexture(width: size.width, height: size.height),
              let roughnessAOV = roughnessTexture(width: size.width, height: size.height) else {
            return nil
        }

        let nextAccumulationKey = MetalPathTracerAccumulationKey(
            snapshot: snapshot,
            width: size.width,
            height: size.height,
            backend: backend,
            settings: qualitySettings,
            environmentCube: activeEnvironmentCube(for: snapshot).map(EnvironmentCubeKey.init)
        )
        let nextPresentationKey = MetalPathTracerPresentationKey(
            exposure: exposure, toneMapping: toneMappingMode, denoiser: qualitySettings.denoiser,
            denoiseStrength: qualitySettings.denoiseStrength, upscaler: qualitySettings.upscalerMode)
        let presentationChanged = presentationKey.map { $0 != nextPresentationKey } ?? false
        // Temporal history (ReSTIR reservoirs + MetalFX upscaler) must survive continuous camera motion
        // (reprojection handles it) but reset on a real discontinuity — a scene/geometry/material/light
        // or lens change. The continuity comparison preserves camera pose/projection reprojection.
        let historyContentChanged = isContentDiscontinuity(previous: accumulationKey, next: nextAccumulationKey)
        let accumulationRestarts = accumulationKey != nextAccumulationKey
        if accumulationRestarts {
            usesPanels = snapshot.items.contains { item in
                if case .basic(let basic) = item.material { return basic.panel != nil }
                return false
            }
        }
        let firstHitPipeline: MTLComputePipelineState
        if usesPanels {
            guard let specialized = try? panelTracePipeline(hardware: metalRTAccelerationFrame != nil) else { return nil }
            firstHitPipeline = specialized
        } else {
            firstHitPipeline = ordinaryPipeline
        }
        resetAccumulationIfNeeded(nextAccumulationKey)
        var transportHistoryDidReset = historyContentChanged
        var historyDidReset = historyContentChanged || presentationChanged
        guard let accumulation = accumulationTexturePair(width: size.width, height: size.height) else {
            return nil
        }

        let geometryUpdate = updateGeometryIfNeeded(
            snapshot: snapshot,
            hardwareAccelerationFrame: metalRTAccelerationFrame
        )
        stats.pathTracerGeometryRebuildCount = geometryUpdate.geometryRebuilt ? 1 : 0
        stats.pathTracerGeometryRefitCount = geometryUpdate.instancesRefit ? 1 : 0
        if materialSamplerState == nil {
            materialSamplerState = makeMaterialSamplerState()
        }
        guard let textureAtlasFrame = materialTextureAtlas.frame(
            for: textureReferences,
            byteBudget: qualitySettings.materialTextureAtlasByteBudget,
            allowsSynchronousBuild: buildsMaterialTextureAtlasSynchronously,
            residentTexture: { [resourceCache] in resourceCache.cachedTexture($0) }
        ) else { return nil }
        stats.pathTracerTextureAtlasBuildCount = materialTextureAtlas.rebuildCount
        stats.pathTracerTextureAtlasIncrementalUpdateCount = materialTextureAtlas.incrementalUpdateCount
        stats.pathTracerTextureAtlasByteCount = materialTextureAtlas.memoryByteCount
        stats.pathTracerTextureAtlasDownscaledTextureCount = materialTextureAtlas.downscaledTileCount
        if materialTextureAtlasContentRevision != textureAtlasFrame.contentRevision {
            accumulationSampleCount = 0
            transportHistoryDidReset = true
            historyDidReset = true // material-texture content changed -> a temporal discontinuity
        }
        if transportHistoryDidReset { reservoirHistoryValid = false }
        if historyDidReset { denoiseHistoryValid = false }
        updateLights(snapshot.lights, portals: qualitySettings.skyPortals, daylightScale: qualitySettings.daylightScale,
                     directionalScale: qualitySettings.directionalScale)
        let emissiveListRebuilt = updateEmissiveLights(snapshot)
        stats.pathTracerEmissiveRebuildCount = emissiveListRebuilt ? 1 : 0
        stats.pathTracerEmissiveTriangleCount = emissiveLightsCount
        let primitiveMapBuffer: MTLBuffer?
        if metalRTAccelerationFrame != nil {
            guard let mapBuffer = metalRTPrimitiveMapBuffer else { return nil }
            primitiveMapBuffer = mapBuffer
        } else {
            primitiveMapBuffer = nil
        }

        let sampleIndex = accumulationSampleCount
        // Temporal reconstruction modes: jitter + RNG seed run off an unbounded free-running counter (independent of the
        // accumulation blend index, which resets to 0 on camera motion). The counter must stay unbounded —
        // it seeds the RNG, so cycling it would cap convergence at a few repeated noise realizations (a
        // still image would never clean up). Halton stays well-distributed at any index. Other modes keep
        // jitter+seed tied to the accumulation index (unchanged behavior).
        frameJitterCounter &+= 1
        let jitterSeedIndex: UInt32 = qualitySettings.upscalerMode.usesTemporalReconstruction
            ? frameJitterCounter
            : sampleIndex
        // Samples accumulated per displayed frame. In temporal reconstruction modes we trace several and
        // average them so MetalFX receives a far less noisy frame (a denoiser is only as good as its input);
        // each inner sample uses a fresh jitter+seed, making the frame a multi-jittered supersample. Other
        // modes keep the historical one-sample-per-frame behavior.
        let samplesPerFrame = qualitySettings.upscalerMode.usesTemporalReconstruction
            ? max(1, qualitySettings.temporalSamplesPerFrame)
            : 1
        stats.pathTracerWidth = size.width
        stats.pathTracerHeight = size.height
        stats.pathTracerSampleCount = Int(sampleIndex) + samplesPerFrame
        guard let triangleBuffer, let nodeBuffer, let lightsBuffer else { return nil }

        // ReSTIR DI temporal reuse: ping-pong reservoir buffers. The kernel reads the previous frame's
        // reservoir (reprojected via motion) and writes the merged one to current. Reuse only kicks in once
        // history is valid (not the first frame after (re)allocation/reset). Dummy buffers keep the bindings
        // satisfied when reuse is inactive.
        let restirTemporalActive = qualitySettings.lightSampling == .restir && qualitySettings.restirTemporalReuse
        let reservoirPair = restirTemporalActive ? reservoirBufferPair(width: size.width, height: size.height) : nil
        // Reservoir state in uniforms.ambient.w: 0 = inactive (dummy buffers, don't touch), 1 = active but
        // history not yet valid (write only, first frame after alloc/reset), 2 = active + valid (read+write).
        let reservoirState: Float = reservoirPair == nil ? 0 : (reservoirHistoryValid ? 2 : 1)
        guard let prevReservoir = reservoirPair?[1 - reservoirWriteIndex] ?? reservoirDummy(),
              let currentReservoir = reservoirPair?[reservoirWriteIndex] ?? reservoirDummy() else { return nil }

        // A resting camera's sample in slices, within the frame budget. Before its first slice, the
        // accumulation it writes takes the whole picture, so the tiles still to come show what was there.
        let wantedSliceCount = sliceCount(pixels: size.width * size.height, samplesPerFrame: samplesPerFrame)
        if frameSlicing.beginSample(sampleIndex, restarts: accumulationRestarts, sliceCount: wantedSliceCount),
           frameSlicing.isSlicing,
           !prepareSlicedSample(sampleIndex: sampleIndex, accumulation: accumulation, commandBuffer: commandBuffer) {
            frameSlicing.traceWholeSample()
        }
        let frameSlice = SIMD4<UInt32>(
            UInt32(frameSlicing.nextSlice),
            UInt32(frameSlicing.sliceCount),
            UInt32(MetalPathTracerFrameSlicing.tileSide),
            qualitySettings.analyticLightSampling == .oneLight ? 1 : 0)
        let tracedPixels = size.width * size.height / frameSlicing.sliceCount
        stats.pathTracerSliceCount = frameSlicing.sliceCount
        stats.pathTracerSampleMilliseconds = frameCost.millisecondsPerPixel.map { $0 * Double(size.width * size.height) }

        var savedUniforms: GPUPathTracerUniforms?
        var resolveAccumulationIndex = Int(sampleIndex % 2)
        // ONE compute encoder carries every inner sample. Per-sample encoders
        // re-bound the whole scene — including the O(instances) bottom-level residency sweep below — N
        // times per frame, so raising `temporalSamplesPerFrame` scaled CPU encode instead of only GPU
        // trace. Scene bindings are set once; each sample contributes its own uniforms (`setBytes`), the
        // swapped accumulation ping-pong textures, and one dispatch. Metal's default hazard tracking
        // orders the dispatches on the shared accumulation/reservoir resources, which preserves the exact
        // sequential blend semantics the per-encoder path had.
        let traceEncoder = qualitySettings.frameBudgetMilliseconds == nil
            ? commandBuffer.makeComputeCommandEncoder()
            : frameCost.makeTimedEncoder(commandBuffer: commandBuffer, pixels: tracedPixels)
        guard let encoder = traceEncoder else { return nil }
        stats.pathTracerTraceEncoderCount = 1
        encoder.setComputePipelineState(firstHitPipeline)
        encoder.setTexture(attributes, index: 2)
        encoder.setTexture(motion, index: 4)
        encoder.setTexture(depthAOV, index: 5)
        encoder.setTexture(diffuseAOV, index: 6)
        encoder.setTexture(specularAOV, index: 7)
        encoder.setTexture(roughnessAOV, index: 8)
        encoder.setBuffer(triangleBuffer, offset: 0, index: 0)
        encoder.setBuffer(lightsBuffer, offset: 0, index: 1)
        if metalRTAccelerationFrame == nil {
            // Only the compute kernel traverses the CPU-built BVH; the Metal RT kernel goes through the
            // acceleration structure and does not declare buffer index 3 at all.
            encoder.setBuffer(nodeBuffer, offset: 0, index: 3)
        }
        if let metalRTAccelerationFrame, let primitiveMapBuffer {
            encoder.setBuffer(metalRTAccelerationFrame.instancePrimitiveOffsetBuffer, offset: 0, index: 4)
            encoder.setBuffer(primitiveMapBuffer, offset: 0, index: 5)
            encoder.setAccelerationStructure(metalRTAccelerationFrame.topLevelAccelerationStructure, bufferIndex: 6)
            // The instance (top-level) structure references the primitive (bottom-level) structures,
            // but Metal does NOT make those resident from the `setAccelerationStructure` binding alone.
            // They must be marked used explicitly, or the driver may evict them under memory pressure
            // (large accumulation/AOV textures at high resolution) — after which the intersector reads
            // freed memory, primary rays miss all geometry, and the accumulated image collapses to the
            // background over successive samples. Mark every BLAS resident once for this encoder — the
            // residency spans all inner-sample dispatches.
            for blas in metalRTAccelerationFrame.bottomLevelAccelerationStructures {
                encoder.useResource(blas, usage: .read)
            }
        }
        // Atlas pages in `MetalPathTracerTextureAtlasPage` order; the region flag selects one per fetch.
        encoder.setTexture(textureAtlasFrame.srgb8, index: 3)
        encoder.setTexture(textureAtlasFrame.linear8, index: 9)
        encoder.setTexture(textureAtlasFrame.half, index: 10)
        let environmentCubeTexture = activeEnvironmentCube(for: snapshot)?.texture
            ?? placeholderEnvironmentCubeTexture()
        encoder.setTexture(environmentCubeTexture, index: 11)
        encoder.setBuffer(textureAtlasFrame.regionsBuffer, offset: 0, index: 7)
        encoder.setBuffer(emissiveLightsBuffer, offset: 0, index: 8)
        encoder.setBuffer(emissiveTrianglesBuffer, offset: 0, index: 11)
        encoder.setBuffer(prevReservoir, offset: 0, index: 9)    // ReSTIR DI: previous-frame reservoir (read)
        encoder.setBuffer(currentReservoir, offset: 0, index: 10) // ReSTIR DI: current reservoir (write)
        if let materialSamplerState {
            encoder.setSamplerState(materialSamplerState, index: 0)
        }
        let threadsWide = firstHitPipeline.threadExecutionWidth
        let threadsHigh = max(1, firstHitPipeline.maxTotalThreadsPerThreadgroup / max(threadsWide, 1))

        for innerSample in 0..<samplesPerFrame {
            let blendIndex = sampleIndex &+ UInt32(innerSample)
            let readIndex = blendIndex == 0 ? 1 : Int((blendIndex - 1) % 2)
            let writeIndex = Int(blendIndex % 2)
            resolveAccumulationIndex = writeIndex
            let seedIndex = qualitySettings.upscalerMode.usesTemporalReconstruction
                ? (jitterSeedIndex &+ UInt32(innerSample))
                : blendIndex
            guard let previousAccumulation = accumulation[readIndex],
                  let nextAccumulation = accumulation[writeIndex] else {
                encoder.endEncoding()
                return nil
            }
            var uniforms = makeUniforms(
                snapshot: snapshot,
                width: size.width,
                height: size.height,
                exposure: exposure,
                toneMappingMode: toneMappingMode,
                sampleIndex: blendIndex,
                jitterSeedIndex: seedIndex,
                materialTextureRegionCount: textureAtlasFrame.regionCount,
                reservoirState: reservoirState
            )
            uniforms.frameSlice = frameSlice
            encoder.setTexture(previousAccumulation, index: 0)
            encoder.setTexture(nextAccumulation, index: 1)
            encoder.setBytes(&uniforms, length: MemoryLayout<GPUPathTracerUniforms>.stride, index: 2)
            encoder.dispatchThreads(
                MTLSize(width: size.width, height: size.height, depth: 1),
                threadsPerThreadgroup: MTLSize(width: threadsWide, height: threadsHigh, depth: 1)
            )
            savedUniforms = uniforms
        }
        encoder.endEncoding()
        guard let resolveAccumulation = accumulation[resolveAccumulationIndex],
              var uniforms = savedUniforms else { return nil }

        // SVGF-class fallback denoise: active only when explicitly selected and the MetalFX
        // temporal scaler is NOT carrying reconstruction, and denoiseStrength > 0.
        // Runs on the HDR accumulation, producing a denoised HDR buffer the resolve reads instead of the raw
        // accumulation (the resolve then skips its own spatial filter and does tone-map + bloom only).
        var resolveInput = resolveAccumulation
        var resolveFlags: UInt32 = defersDisplayTransform ? 2 : 0
        let fallbackActive = qualitySettings.denoiser == .svgfFallback
            && !qualitySettings.upscalerMode.usesTemporalReconstruction
            && qualitySettings.denoiseStrength > 0
        if fallbackActive,
           let denoised = encodeFallbackDenoise(
               accumulation: resolveAccumulation,
               attributes: attributes,
               motion: motion,
               width: size.width,
               height: size.height,
               historyDidReset: historyDidReset,
               uniforms: uniforms,
               commandBuffer: commandBuffer
        ) {
            resolveInput = denoised
            resolveFlags |= 1
        }

        guard let resolveEncoder = commandBuffer.makeComputeCommandEncoder() else { return nil }
        resolveEncoder.setComputePipelineState(resolvePipeline)
        resolveEncoder.setTexture(output, index: 0)
        resolveEncoder.setTexture(resolveInput, index: 1)
        resolveEncoder.setTexture(attributes, index: 2)
        resolveEncoder.setBytes(&uniforms, length: MemoryLayout<GPUPathTracerUniforms>.stride, index: 0)
        resolveEncoder.setBytes(&resolveFlags, length: MemoryLayout<UInt32>.stride, index: 1)
        let resolveThreadsWide = resolvePipeline.threadExecutionWidth
        let resolveThreadsHigh = max(1, resolvePipeline.maxTotalThreadsPerThreadgroup / max(resolveThreadsWide, 1))
        resolveEncoder.dispatchThreads(
            MTLSize(width: size.width, height: size.height, depth: 1),
            threadsPerThreadgroup: MTLSize(width: resolveThreadsWide, height: resolveThreadsHigh, depth: 1)
        )
        resolveEncoder.endEncoding()

        // A sliced sample counts once its last slice is in. Until then the stats report the samples done (at
        // least one, which keeps the renderer driving frames toward its target).
        if frameSlicing.finishSlice() {
            accumulationSampleCount = accumulationSampleCount &+ UInt32(samplesPerFrame)
            stats.pathTracerSampleCount = Int(accumulationSampleCount)
        } else {
            stats.pathTracerSampleCount = max(1, Int(accumulationSampleCount))
        }
        lastResolvedAccumulation = resolveAccumulation
        // Advance the free-running counter past the seeds this frame consumed (one per inner sample) so the
        // next frame uses fresh seeds. The +1 already applied above covers the first inner sample.
        frameJitterCounter &+= UInt32(samplesPerFrame - 1)

        // The kernel just wrote a fresh reservoir to `currentReservoir`; make it next frame's history and
        // swap the ping-pong. (When ReSTIR temporal reuse is inactive the buffers aren't touched.)
        if reservoirPair != nil {
            reservoirHistoryValid = true
            reservoirWriteIndex = 1 - reservoirWriteIndex
        }

        // A multi-sample frame is a multi-jittered supersample (≈ centered), so report no net jitter to the
        // scaler; a single-sample frame reports its one Halton offset for MetalFX to un-jitter.
        let reportedJitterIndex: UInt32 = samplesPerFrame > 1 ? 0 : jitterSeedIndex
        // Commit input identities only after all required encoders succeeded. A retry after an
        // allocation/encoder failure must still observe the input cut. GPU completion is a separate
        // renderer ownership/outcome concern.
        accumulationKey = nextAccumulationKey
        presentationKey = nextPresentationKey
        materialTextureAtlasContentRevision = textureAtlasFrame.contentRevision
        // Publish camera history once per completed frame, after every inner sample has read the same
        // previous displayed view. Advancing it in makeUniforms erased motion in the final sample's AOV.
        previousViewProjectionMatrix = uniforms.viewProjection
        return MetalPathTracerFrame(
            texture: output,
            attributesTexture: attributes,
            uniforms: uniforms,
            width: size.width,
            height: size.height,
            motionTexture: motion,
            depthTexture: depthAOV,
            diffuseAlbedoTexture: diffuseAOV,
            specularAlbedoTexture: specularAOV,
            roughnessTexture: roughnessAOV,
            jitterIndex: reportedJitterIndex,
            resetHistory: historyDidReset
        )
    }

    private func renderSize(requestedWidth: Int, requestedHeight: Int,
                            maximumDimension: Int) -> (width: Int, height: Int) {
        let width = max(1, requestedWidth)
        let height = max(1, requestedHeight)
        let maxSide = max(width, height)
        guard maxSide > maximumDimension else {
            return (width, height)
        }

        let scale = Float(maximumDimension) / Float(maxSide)
        return (
            max(1, Int((Float(width) * scale).rounded())),
            max(1, Int((Float(height) * scale).rounded()))
        )
    }

    /// The long side this frame is traced at: the configured one, or, while the camera moves and the budget
    /// asks for it (``RendererPathTracerSettings/reducesResolutionWhileMoving``), the one whose whole frame
    /// fits the budget. The temporal scalers reconstruct moving frames themselves and keep the full size.
    private func frameMaximumDimension(requestedWidth: Int, requestedHeight: Int) -> Int {
        guard qualitySettings.reducesResolutionWhileMoving,
              let budget = qualitySettings.frameBudgetMilliseconds,
              !qualitySettings.upscalerMode.usesTemporalReconstruction,
              frameSlicing.isCameraMoving else {
            return maximumDimension
        }

        let full = renderSize(requestedWidth: requestedWidth, requestedHeight: requestedHeight,
                              maximumDimension: maximumDimension)
        return MetalPathTracerFrameSlicing.movingDimension(
            fullDimension: max(full.width, full.height), fullPixels: full.width * full.height, budget: budget,
            millisecondsPerPixel: frameCost.millisecondsPerPixel)
    }

    /// How many slices the sample about to start is cut into: one, unless a budget is set, the camera rests
    /// and nothing that keeps a per-frame history of the whole image (the temporal scalers, ReSTIR
    /// reservoirs, the SVGF-class denoiser, several samples per frame) is in use.
    private func sliceCount(pixels: Int, samplesPerFrame: Int) -> Int {
        guard let budget = qualitySettings.frameBudgetMilliseconds,
              !frameSlicing.isCameraMoving,
              samplesPerFrame == 1,
              !qualitySettings.upscalerMode.usesTemporalReconstruction,
              qualitySettings.lightSampling != .restir,
              qualitySettings.denoiser != .svgfFallback,
              qualitySettings.samplingBudget.sampleTarget > 1 else {
            return 1
        }

        if let sliceCountForTesting {
            return min(max(sliceCountForTesting, 1), MetalPathTracerFrameSlicing.maximumSliceCount)
        }

        return MetalPathTracerFrameSlicing.sliceCount(pixels: pixels, budget: budget,
                                                      millisecondsPerPixel: frameCost.millisecondsPerPixel)
    }

    /// Fills the accumulation the sliced sample `sampleIndex` writes with the picture so far: the previous
    /// sample's accumulation, or for a first sample the one the last frame showed, scaled when its size
    /// differs (a moving frame's). Returns false when there is nothing to start from, and the sample is then
    /// traced whole.
    private func prepareSlicedSample(sampleIndex: UInt32, accumulation: [MTLTexture?],
                                     commandBuffer: MTLCommandBuffer) -> Bool {
        let writeIndex = Int(sampleIndex % 2)
        let readIndex = sampleIndex == 0 ? 1 : Int((sampleIndex - 1) % 2)
        guard let target = accumulation[writeIndex],
              let source = sampleIndex > 0 ? accumulation[readIndex] : lastResolvedAccumulation else {
            return false
        }
        guard source !== target else { return true }

        if source.width == target.width, source.height == target.height, source.pixelFormat == target.pixelFormat {
            guard let blit = commandBuffer.makeBlitCommandEncoder() else { return false }

            blit.label = "Path Tracer Slice Copy"
            blit.copy(from: source, to: target)
            blit.endEncoding()
            return true
        }

        guard let seedPipeline, let encoder = commandBuffer.makeComputeCommandEncoder() else { return false }

        encoder.label = "Path Tracer Slice Seed"
        encoder.setComputePipelineState(seedPipeline)
        encoder.setTexture(source, index: 0)
        encoder.setTexture(target, index: 1)
        let threadsWide = seedPipeline.threadExecutionWidth
        let threadsHigh = max(1, seedPipeline.maxTotalThreadsPerThreadgroup / max(threadsWide, 1))
        encoder.dispatchThreads(MTLSize(width: target.width, height: target.height, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: threadsWide, height: threadsHigh, depth: 1))
        encoder.endEncoding()
        return true
    }

    private func resetAccumulationIfNeeded(_ nextKey: MetalPathTracerAccumulationKey) {
        guard accumulationKey != nextKey else { return }
        accumulationSampleCount = 0
    }

    /// Whether `next` differs from `previous` in anything other than the camera — a scene / geometry /
    /// material / light / environment / volume / lens / sampling / size / backend change that invalidates temporal history.
    /// Camera pose/projection changes (continuous navigation) return `false`, so reprojection-based temporal reuse
    /// (ReSTIR reservoirs + the MetalFX upscaler) is preserved while the camera moves.
    private func isContentDiscontinuity(
        previous: MetalPathTracerAccumulationKey?,
        next: MetalPathTracerAccumulationKey
    ) -> Bool {
        guard let previous else { return false }
        if previous.width != next.width || previous.height != next.height || previous.backend != next.backend
            || previous.sampling != next.sampling || previous.environmentCube != next.environmentCube {
            return true
        }
        // Lens changes alter blur and cannot be recovered by rigid camera reprojection.
        if previous.frameKey.camera.aperture != next.frameKey.camera.aperture
            || previous.frameKey.camera.focusDistance != next.frameKey.camera.focusDistance {
            return true
        }
        // Compare the *continuity* view: camera motion, rigid object motion, keyframed/deforming mesh
        // advances, and dynamic-texture content advances are all reprojectable, so the histories that
        // reproject (ReSTIR reservoirs, the SVGF-class denoiser, MetalFX) survive them. Only a real cut —
        // a different mesh set or identity, a topology change, a material identity change, a light or
        // environment change — has no correspondence and must reset. Progressive accumulation is
        // unaffected: it restarts on any change to the full key, which is what keeps the image correct.
        var previousContent = previous.frameKey.temporalContinuityKey
        previousContent.camera = next.frameKey.camera
        return previousContent != next.frameKey.temporalContinuityKey
    }

    private func accumulationTexturePair(width: Int, height: Int) -> [MTLTexture?]? {
        let needsNewTextures = accumulationTextures.contains { texture in
            texture?.width != width || texture?.height != height || texture?.pixelFormat != .rgba32Float
        }
        guard needsNewTextures else { return accumulationTextures }

        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba32Float,
            width: width,
            height: height,
            mipmapped: false
        )
        descriptor.storageMode = .private
        descriptor.usage = [.shaderRead, .shaderWrite]
        let first = device.makeTexture(descriptor: descriptor)
        let second = device.makeTexture(descriptor: descriptor)
        guard first != nil, second != nil else {
            accumulationTextures = Array(repeating: nil, count: 2)
            return nil
        }

        accumulationTextures = [first, second]
        accumulationSampleCount = 0
        return accumulationTextures
    }

    /// Allocates (or reuses) the SVGF-class fallback denoiser's HDR history + moments + à-trous scratch
    /// textures at `width`x`height`. Reallocation invalidates the denoise history (freshly-allocated
    /// textures hold garbage). Returns `nil` on allocation failure.
    private func ensureDenoiseTextures(width: Int, height: Int) -> Bool {
        if denoiseAllocatedSize == (width, height)
            && !denoiseHistoryColor.contains(where: { $0 == nil })
            && !denoiseHistoryMoments.contains(where: { $0 == nil })
            && !denoiseAtrousScratch.contains(where: { $0 == nil }) {
            return true
        }
        func makeHDR() -> MTLTexture? {
            let d = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .rgba32Float, width: width, height: height, mipmapped: false)
            d.storageMode = .private
            d.usage = [.shaderRead, .shaderWrite]
            return device.makeTexture(descriptor: d)
        }
        let hc = [makeHDR(), makeHDR()]
        let hm = [makeHDR(), makeHDR()]
        let sc = [makeHDR(), makeHDR()]
        guard !hc.contains(where: { $0 == nil }),
              !hm.contains(where: { $0 == nil }),
              !sc.contains(where: { $0 == nil }) else {
            denoiseHistoryColor = [nil, nil]; denoiseHistoryMoments = [nil, nil]; denoiseAtrousScratch = [nil, nil]
            denoiseAllocatedSize = (0, 0)
            return false
        }
        denoiseHistoryColor = hc
        denoiseHistoryMoments = hm
        denoiseAtrousScratch = sc
        denoiseAllocatedSize = (width, height)
        denoiseHistoryValid = false
        return true
    }

    private func outputTexture(width: Int, height: Int, frameSlot: Int) -> MTLTexture? {
        let index = max(0, min(frameSlot, outputTextures.count - 1))
        let existing = outputTextures[index]
        let needsNewTexture = existing?.width != width
            || existing?.height != height
            || existing?.pixelFormat != .rgba16Float
        if !needsNewTexture {
            return existing
        }

        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba16Float,
            width: width,
            height: height,
            mipmapped: false
        )
        descriptor.storageMode = .private
        descriptor.usage = [.shaderWrite, .shaderRead]
        outputTextures[index] = device.makeTexture(descriptor: descriptor)
        return outputTextures[index]
    }

    private func attributeTexture(width: Int, height: Int) -> MTLTexture? {
        let needsNewTexture = attributeTexture?.width != width
            || attributeTexture?.height != height
            || attributeTexture?.pixelFormat != .rgba32Float
        guard needsNewTexture else { return attributeTexture }

        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba32Float,
            width: width,
            height: height,
            mipmapped: false
        )
        descriptor.storageMode = .private
        descriptor.usage = [.shaderWrite, .shaderRead]
        attributeTexture = device.makeTexture(descriptor: descriptor)
        return attributeTexture
    }

    // Motion-vector AOV target: screen-space pixel deltas in `rg16Float`, the format the MetalFX
    // temporal scaler and temporal reprojection consume. Kept a regular `.private` texture for now;
    // the memoryless tile-memory target (Apple-Silicon-First #2) waits on the B0 compute->tile pass.
    private func motionTexture(width: Int, height: Int) -> MTLTexture? {
        let needsNewTexture = motionTexture?.width != width
            || motionTexture?.height != height
            || motionTexture?.pixelFormat != .rg16Float
        guard needsNewTexture else { return motionTexture }

        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rg16Float,
            width: width,
            height: height,
            mipmapped: false
        )
        descriptor.storageMode = .private
        descriptor.usage = [.shaderWrite, .shaderRead]
        motionTexture = device.makeTexture(descriptor: descriptor)
        return motionTexture
    }

    // Device-depth AOV target (`r32Float`, clip.z/clip.w in [0,1]) consumed by the MetalFX temporal
    // denoised upscaler. Like the motion AOV, a regular `.private` texture until the B0 memoryless pass.
    private func depthTexture(width: Int, height: Int) -> MTLTexture? {
        let needsNewTexture = depthTexture?.width != width
            || depthTexture?.height != height
            || depthTexture?.pixelFormat != .r32Float
        guard needsNewTexture else { return depthTexture }

        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r32Float,
            width: width,
            height: height,
            mipmapped: false
        )
        descriptor.storageMode = .private
        descriptor.usage = [.shaderWrite, .shaderRead]
        depthTexture = device.makeTexture(descriptor: descriptor)
        return depthTexture
    }

    // Diffuse/specular albedo AOV targets (`rgba16Float`) — the demodulation G-buffer the MetalFX denoised
    // temporal upscaler uses to denoise lighting independent of surface colour.
    private func diffuseAlbedoTexture(width: Int, height: Int) -> MTLTexture? {
        if diffuseAlbedoTexture?.width == width, diffuseAlbedoTexture?.height == height,
           diffuseAlbedoTexture?.pixelFormat == .rgba16Float {
            return diffuseAlbedoTexture
        }
        diffuseAlbedoTexture = makeAlbedoTexture(width: width, height: height)
        return diffuseAlbedoTexture
    }

    private func specularAlbedoTexture(width: Int, height: Int) -> MTLTexture? {
        if specularAlbedoTexture?.width == width, specularAlbedoTexture?.height == height,
           specularAlbedoTexture?.pixelFormat == .rgba16Float {
            return specularAlbedoTexture
        }
        specularAlbedoTexture = makeAlbedoTexture(width: width, height: height)
        return specularAlbedoTexture
    }

    // Surface-roughness AOV target (`r16Float`), the last required input of the MetalFX denoised upscaler.
    private func roughnessTexture(width: Int, height: Int) -> MTLTexture? {
        if roughnessTexture?.width == width, roughnessTexture?.height == height,
           roughnessTexture?.pixelFormat == .r16Float {
            return roughnessTexture
        }
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r16Float,
            width: width,
            height: height,
            mipmapped: false
        )
        descriptor.storageMode = .private
        descriptor.usage = [.shaderWrite, .shaderRead]
        roughnessTexture = device.makeTexture(descriptor: descriptor)
        return roughnessTexture
    }

    private func makeAlbedoTexture(width: Int, height: Int) -> MTLTexture? {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba16Float,
            width: width,
            height: height,
            mipmapped: false
        )
        descriptor.storageMode = .private
        descriptor.usage = [.shaderWrite, .shaderRead]
        return device.makeTexture(descriptor: descriptor)
    }

    /// Refit-vs-rebuild threshold for the software BVH: a refit that grew the root's surface area past
    /// this multiple of the built area means objects drifted far out of their build-time clusters and
    /// traversal quality may no longer justify keeping the tree. A refit is *correct* at any degradation, so
    /// the threshold is deliberately loose and only trades a rare rebuild for traversal speed.
    static let refitAreaGrowthRebuildThreshold: Float = 4.0

    /// Brings the traced geometry up to date for this frame and reports what it cost.
    ///
    /// The lifecycle is split the way production RT renderers split it, and the way the hardware backend
    /// already did: *geometry identity* (which meshes exist and their content versions) decides whether an
    /// acceleration structure must be built, while *instance placement* (world and UV transforms) decides
    /// whether the existing one can be refit. Movement is therefore never mistaken for a topology change.
    ///
    /// - Parameter usesHardwareAcceleration: `true` when Metal RT resolved and supplied an acceleration
    ///   frame this frame. The CPU BVH is then **not built at all** — the hardware structure is the only
    ///   one traversed — and the pass packs triangle attributes in primitive order instead of BVH order.
    @discardableResult
    private func updateGeometryIfNeeded(
        snapshot: SceneRenderSnapshot,
        hardwareAccelerationFrame: MetalRTAccelerationStructureFrame?
    ) -> MetalPathTracerGeometryUpdateStats {
        let mode: GeometryBuildMode = hardwareAccelerationFrame == nil ? .softwareBVH : .hardwarePrimitiveOrdered
        if geometryBuildMode != mode {
            invalidateGeometryCaches()
            geometryBuildMode = mode
        }
        guard let hardwareAccelerationFrame else {
            return updateSoftwareAccelerationStructureIfNeeded(snapshot: snapshot)
        }
        updatePrimitiveOrderedTrianglesIfNeeded(
            snapshot: snapshot,
            instanceGeometryIndices: hardwareAccelerationFrame.instanceGeometryIndices
        )
        updateMetalRTPrimitiveMapIfNeeded(primitiveCount: triangleCount)
        ensurePlaceholderNodeBuffer()
        return MetalPathTracerGeometryUpdateStats()
    }

    /// The hardware kernel declares the software BVH node buffer but never reads it (its scene query is
    /// the instance acceleration structure). One empty node keeps the binding — and the shared
    /// buffer-presence guard in `renderUsingPipeline` — satisfied without building a tree.
    private func ensurePlaceholderNodeBuffer() {
        guard nodeBuffer == nil else { return }
        nodeBuffer = makeBuffer(from: [GPUPathTracerBVHNode.empty])
        nodeCount = 0
        rootNodeIndex = UInt32.max
    }

    /// Drops every cached product of one build mode so the other can start clean (a backend switch, or a
    /// `reset()`), without disturbing lights, atlas, or temporal state.
    private func invalidateGeometryCaches() {
        cachedAccelerationStructure = nil
        geometryContentKey = nil
        instancePlacementKey = nil
        builtRootSurfaceArea = 0
        triangleBufferKey = nil
        triangleBuffer = nil
        nodeBuffer = nil
        nodeCount = 0
        rootNodeIndex = UInt32.max
        triangleCount = 0
        packedTriangles = []
        packedItemStates = []
        packedInstanceGeometryIndices = []
        metalRTPrimitiveMapBuffer = nil
        metalRTPrimitiveMapCount = 0
    }

    /// Compute-backend lifecycle: build the world-space BVH on a topology change, refit it on a
    /// placement-only change, reuse it otherwise — then repack the triangle attribute array in the
    /// structure's leaf order when the material/placement key moved.
    func updateSoftwareAccelerationStructureIfNeeded(
        snapshot: SceneRenderSnapshot
    ) -> MetalPathTracerGeometryUpdateStats {
        preparedTriangleCount = 0
        publishedTriangleBytes = 0
        var updateStats = MetalPathTracerGeometryUpdateStats()
        let contentKey = PathTracerGeometryContentKey(snapshot: snapshot)
        let placementKey = PathTracerInstancePlacementKey(snapshot: snapshot)
        let triangleKey = PathTracerAccelerationKey(snapshot: snapshot)

        let acceleration: RenderAccelerationStructure
        if contentKey != geometryContentKey || cachedAccelerationStructure == nil || nodeBuffer == nil {
            acceleration = buildSoftwareAccelerationStructure(snapshot: snapshot)
            updateStats.geometryRebuilt = true
        } else if placementKey != instancePlacementKey {
            if let refitted = cachedAccelerationStructure?.refit(snapshot: snapshot),
               Self.refitPreservesQuality(refitted, builtRootSurfaceArea: builtRootSurfaceArea) {
                acceleration = refitted
                cachedAccelerationStructure = refitted
                uploadSoftwareAccelerationNodes(refitted)
                updateStats.instancesRefit = true
            } else {
                acceleration = buildSoftwareAccelerationStructure(snapshot: snapshot)
                updateStats.geometryRebuilt = true
            }
        } else if let cachedAccelerationStructure {
            acceleration = cachedAccelerationStructure
        } else {
            return updateStats
        }
        geometryContentKey = contentKey
        instancePlacementKey = placementKey

        guard triangleKey != triangleBufferKey || triangleBuffer == nil else { return updateStats }

        let motionDeltas = perObjectMotionDeltas(snapshot: snapshot)
        let gpuAcceleration = Self.packAccelerationStructure(
            from: snapshot,
            accelerationStructure: acceleration,
            materialTextureBindingLimit: qualitySettings.materialTextureBindingLimit,
            motionDeltas: motionDeltas
        )
        preparedTriangleCount = gpuAcceleration.triangles.count
        triangleCount = gpuAcceleration.triangleCount
        textureReferences = gpuAcceleration.textureReferences
        triangleBufferKey = triangleKey
        triangleBuffer = makeBuffer(from: gpuAcceleration.triangles.isEmpty ? [GPUPathTracerTriangle.empty] : gpuAcceleration.triangles)
        publishedTriangleBytes = triangleBuffer?.length ?? 0
        return updateStats
    }

    private func buildSoftwareAccelerationStructure(snapshot: SceneRenderSnapshot) -> RenderAccelerationStructure {
        let acceleration = RenderAccelerationStructure(snapshot: snapshot)
        cachedAccelerationStructure = acceleration
        builtRootSurfaceArea = acceleration.rootBounds?.surfaceArea ?? 0
        uploadSoftwareAccelerationNodes(acceleration)
        return acceleration
    }

    private func uploadSoftwareAccelerationNodes(_ acceleration: RenderAccelerationStructure) {
        nodeBuffer = makeBuffer(
            from: acceleration.nodes.isEmpty ? [GPUPathTracerBVHNode.empty] : acceleration.nodes.map(Self.packNode)
        )
        nodeCount = acceleration.nodes.count
        rootNodeIndex = acceleration.rootNodeIndex.map { UInt32(clamping: $0) } ?? UInt32.max
    }

    /// A refit tree is always *correct*; this only asks whether it is still worth traversing. Degenerate
    /// built areas (a single flat quad) can never grow "past" zero, so they always pass.
    static func refitPreservesQuality(
        _ refitted: RenderAccelerationStructure,
        builtRootSurfaceArea: Float
    ) -> Bool {
        guard builtRootSurfaceArea > 0 else { return true }
        let refitArea = refitted.rootBounds?.surfaceArea ?? 0
        return refitArea <= builtRootSurfaceArea * Self.refitAreaGrowthRebuildThreshold
    }

    /// Hardware-backend lifecycle: no CPU acceleration structure exists, so the only per-frame product is
    /// the triangle attribute array. It is laid out in primitive order — item by item, `triangleCount`
    /// entries each, matching the builder's `instancePrimitiveOffsets` — which makes every item's
    /// attributes a **contiguous range**. A frame that moved a few objects therefore repacks only those
    /// ranges; the rest of the scene is copied forward untouched.
    /// - Parameter instanceGeometryIndices: The builder's instance order — authoritative, because its
    ///   `instancePrimitiveOffsets` are accumulated over exactly these items. Packing in the same order
    ///   is what makes the primitive map an identity.
    func updatePrimitiveOrderedTrianglesIfNeeded(
        snapshot: SceneRenderSnapshot,
        instanceGeometryIndices: [Int]
    ) {
        preparedTriangleCount = 0
        publishedTriangleBytes = 0
        let triangleKey = PathTracerAccelerationKey(snapshot: snapshot)
        guard triangleKey != triangleBufferKey
            || triangleBuffer == nil
            || instanceGeometryIndices != packedInstanceGeometryIndices else { return }

        let references = Self.materialTextureReferences(
            from: snapshot,
            materialTextureBindingLimit: qualitySettings.materialTextureBindingLimit
        )
        let slotsByReference = Self.textureSlotsByReference(references)
        let motionDeltas = perObjectMotionDeltas(snapshot: snapshot)

        var ranges: [Range<Int>] = []
        ranges.reserveCapacity(instanceGeometryIndices.count)
        var primitiveStart = 0
        for geometryIndex in instanceGeometryIndices {
            let triangleCount = snapshot.items.indices.contains(geometryIndex)
                ? snapshot.items[geometryIndex].triangleCount
                : 0
            ranges.append(primitiveStart..<(primitiveStart + triangleCount))
            primitiveStart += triangleCount
        }
        let totalTriangleCount = primitiveStart

        // Slot numbers are global to the frame, so any change to the reference list invalidates every
        // packed triangle. So does any layout change (an instance added, removed, reordered, or resized).
        let referencesChanged = references != textureReferences
        let layoutChanged = instanceGeometryIndices != packedInstanceGeometryIndices
            || packedItemStates.count != ranges.count
            || packedTriangles.count != max(totalTriangleCount, 1)
        let fullRepack = referencesChanged || layoutChanged
        if fullRepack {
            packedTriangles = Array(repeating: GPUPathTracerTriangle.empty, count: max(totalTriangleCount, 1))
            packedItemStates = []
            packedItemStates.reserveCapacity(ranges.count)
        }

        let keyItems = triangleKey.items
        for (instanceIndex, geometryIndex) in instanceGeometryIndices.enumerated() {
            guard snapshot.items.indices.contains(geometryIndex), keyItems.indices.contains(geometryIndex) else {
                if fullRepack { packedItemStates.append(PackedItemState.placeholder(range: ranges[instanceIndex])) }
                continue
            }
            let motionRows = Self.motionDeltaRows(motionDeltas[geometryIndex])
            let state = PackedItemState(
                key: keyItems[geometryIndex],
                motionRow0: motionRows.0,
                motionRow1: motionRows.1,
                motionRow2: motionRows.2,
                range: ranges[instanceIndex]
            )
            if fullRepack {
                packedItemStates.append(state)
            } else if packedItemStates[instanceIndex] == state {
                continue
            } else {
                packedItemStates[instanceIndex] = state
            }
            preparedTriangleCount += ranges[instanceIndex].count
            Self.packPrimitiveOrderedTriangles(
                from: snapshot.items[geometryIndex],
                into: &packedTriangles,
                range: ranges[instanceIndex],
                textureSlotsByReference: slotsByReference,
                motionRows: motionRows
            )
        }

        triangleCount = totalTriangleCount
        textureReferences = references
        triangleBufferKey = triangleKey
        packedInstanceGeometryIndices = instanceGeometryIndices
        triangleBuffer = makeBuffer(from: packedTriangles)
        publishedTriangleBytes = triangleBuffer?.length ?? 0
    }

    /// Computes each item's per-object motion delta (`prevWorld * inverse(curWorld)`) from the tracked
    /// previous-frame transforms, then advances the tracking to this frame's transforms. Called only when
    /// the triangle buffer is (re)packed — i.e. when geometry or a transform changed — so a static scene
    /// pays nothing and its deltas stay identity.
    ///
    /// The rigid-mover / new-object / deformer policy is the shared ``ObjectMotionTracker`` (one
    /// policy for the PT motion AOV and the raster velocity target). The deformer
    /// fallback (camera-only motion) pairs with the accumulation/history-reset path, which already
    /// treats a mesh content-version change as a discontinuity (see `isContentDiscontinuity`) — that
    /// is the history rejection the fallback relies on.
    private func perObjectMotionDeltas(snapshot: SceneRenderSnapshot) -> [Int: Matrix4x4] {
        objectMotionTracker.advanceAndComputeDeltas(itemCount: snapshot.items.count) { index in
            let item = snapshot.items[index]
            return ObjectMotionTracker.Item(
                objectID: item.objectID,
                worldMatrix: item.worldMatrix,
                meshContentVersion: item.meshContentVersion
            )
        }
    }

    /// Maps a hardware hit's `instancePrimitiveOffsets[instance_id] + primitive_id` to a slot in the
    /// triangle attribute array.
    ///
    /// Since the attribute array is packed in primitive order — the same item-by-item,
    /// `triangleCount`-entries-each layout the builder uses for its instance offsets — the map is the
    /// identity, and depends on nothing but the primitive count. It is kept as a real buffer so the
    /// intersect shader stays backend-agnostic, and is rebuilt only when the scene's primitive count
    /// changes (never on movement).
    private func updateMetalRTPrimitiveMapIfNeeded(primitiveCount: Int) {
        let count = max(primitiveCount, 1)
        guard count != metalRTPrimitiveMapCount || metalRTPrimitiveMapBuffer == nil else { return }
        metalRTPrimitiveMapBuffer = makeBuffer(from: (0..<count).map { UInt32($0) })
        metalRTPrimitiveMapCount = count
    }

    private func updateLights(_ lights: [RenderLight], portals: [RendererSkyPortal], daylightScale: Float,
                              directionalScale: Float?) {
        guard lights != lightsBufferKey || portals != portalsBufferKey || daylightScale != daylightScaleBufferKey
            || directionalScale != directionalScaleBufferKey || lightsBuffer == nil else { return }
        let gpuLights = Self.packLights(lights, portals: portals, daylightScale: daylightScale,
                                        directionalScale: directionalScale)
        lightsBufferKey = lights
        portalsBufferKey = portals
        daylightScaleBufferKey = daylightScale
        directionalScaleBufferKey = directionalScale
        lightsBuffer = makeBuffer(from: gpuLights)
    }

    /// How many of `portals` fit after `lights` in the analytic-light buffer.
    static func packedPortalCount(lights: [RenderLight], portals: [RendererSkyPortal]) -> Int {
        let lightCount = min(lights.count, MetalRenderer.maxPathTracerAnalyticLights)
        return min(portals.count, MetalRenderer.maxPathTracerAnalyticLights - lightCount)
    }

    /// Rebuilds the emissive triangle light list + Walker alias table for next-event estimation, but only
    /// when the emissive-relevant scene state changed (a content hash over which items emit, their
    /// transforms, mesh versions, and emission). A static many-emitter scene therefore does NOT rebuild
    /// the O(n) list + table every frame; live emission/geometry edits still take effect immediately (the
    /// hash changes). Keeps a 1-element dummy buffer bound when there are no emitters so buffer(8) is never
    /// unbound; the shader skips NEE when the count is zero.
    @discardableResult
    private func updateEmissiveLights(_ snapshot: SceneRenderSnapshot) -> Bool {
        let revision = Self.emissiveContentHash(from: snapshot)
        if emissiveLightsRevision == revision, emissiveTrianglesTextureReferences == textureReferences,
           emissiveLightsBuffer != nil, emissiveTrianglesBuffer != nil {
            return false
        }
        let (lights, sources) = Self.packEmissiveLightsAndSources(from: snapshot)
        let triangles = Self.packEmissiveTriangles(
            from: snapshot,
            sources: sources,
            textureSlotsByReference: Self.textureSlotsByReference(textureReferences)
        )
        emissiveLightsCount = lights.count
        // `v2.w` is the total emissive power broadcast to every emitter (see assignEmissiveImportanceSampling).
        totalEmissivePower = lights.first?.v2.w ?? 0
        let payload = lights.isEmpty
            ? [GPUPathTracerEmissiveLight(v0: .zero, v1: .zero, v2: .zero, emissionAndArea: .zero)]
            : lights
        emissiveLightsBuffer = makeBuffer(from: payload)
        emissiveTrianglesBuffer = makeBuffer(from: triangles.isEmpty ? [GPUPathTracerTriangle.empty] : triangles)
        emissiveTrianglesTextureReferences = textureReferences
        emissiveLightsRevision = revision
        return true
    }

    /// Hashes the emissive-relevant fields of the snapshot: for each item that carries emission, its object
    /// identity, mesh content version, world transform, and emission colour*strength. Two frames with the
    /// same hash produce the same emissive light list + alias table, so the rebuild can be skipped.
    static func emissiveContentHash(from snapshot: SceneRenderSnapshot) -> UInt64 {
        var hasher = Hasher()
        for item in snapshot.items {
            let emission = emissionColorAndStrength(for: item.material)
            let radiance = SIMD3<Float>(emission.x, emission.y, emission.z) * emission.w
            guard max(radiance.x, max(radiance.y, radiance.z)) > 1e-4 else { continue }
            hasher.combine(item.objectID)
            hasher.combine(item.meshID)
            hasher.combine(item.meshContentVersion)
            for value in item.worldMatrix.m { hasher.combine(value) }
            hasher.combine(emission)
        }
        return UInt64(bitPattern: Int64(hasher.finalize()))
    }

    private func makeMaterialSamplerState() -> MTLSamplerState? {
        let descriptor = MTLSamplerDescriptor()
        descriptor.minFilter = .linear
        descriptor.magFilter = .linear
        descriptor.mipFilter = .linear
        descriptor.sAddressMode = .clampToEdge
        descriptor.tAddressMode = .clampToEdge
        descriptor.maxAnisotropy = 8
        return device.makeSamplerState(descriptor: descriptor)
    }

    private func makeBuffer<T>(from values: [T]) -> MTLBuffer? {
        values.withUnsafeBytes { bytes in
            guard let baseAddress = bytes.baseAddress else { return nil }
            return device.makeBuffer(bytes: baseAddress, length: bytes.count, options: .storageModeShared)
        }
    }

    /// Encodes the SVGF-class fallback denoiser: temporal accumulation (motion-reprojected + history-clamped)
    /// then `denoiseAtrousIterations` edge-aware à-trous iterations. Returns the final denoised HDR texture,
    /// or `nil` if pipelines/textures are unavailable (caller falls back to the raw accumulation). Swaps the
    /// history ping-pong and marks history valid on success. Deterministic: every stage is a pure function of
    /// the AOVs + history (no RNG), so a fixed seed still yields a byte-identical image.
    private func encodeFallbackDenoise(
        accumulation: MTLTexture,
        attributes: MTLTexture,
        motion: MTLTexture,
        width: Int,
        height: Int,
        historyDidReset: Bool,
        uniforms: GPUPathTracerUniforms,
        commandBuffer: MTLCommandBuffer
    ) -> MTLTexture? {
        guard let temporalPipeline = denoiseTemporalPipeline,
              let atrousPipeline = denoiseAtrousPipeline,
              ensureDenoiseTextures(width: width, height: height),
              let historyColorRead = denoiseHistoryColor[1 - denoiseWriteIndex],
              let momentsRead = denoiseHistoryMoments[1 - denoiseWriteIndex],
              let temporalColor = denoiseHistoryColor[denoiseWriteIndex],
              let temporalMoments = denoiseHistoryMoments[denoiseWriteIndex],
              let scratchA = denoiseAtrousScratch[0],
              let scratchB = denoiseAtrousScratch[1] else {
            return nil
        }

        // Reset temporal accumulation on a content cut OR the first frame after (re)allocation.
        var resetUniforms = uniforms
        let reset = historyDidReset || !denoiseHistoryValid
        resetUniforms.restirReuse.w = reset ? 1 : 0

        let tgWide = temporalPipeline.threadExecutionWidth
        let tgHigh = max(1, temporalPipeline.maxTotalThreadsPerThreadgroup / max(tgWide, 1))
        let grid = MTLSize(width: width, height: height, depth: 1)
        let threadgroup = MTLSize(width: tgWide, height: tgHigh, depth: 1)

        // Stage 1 — temporal accumulation into `temporalColor` (+ moments).
        guard let tEnc = commandBuffer.makeComputeCommandEncoder() else { return nil }
        tEnc.setComputePipelineState(temporalPipeline)
        tEnc.setTexture(accumulation, index: 0)
        tEnc.setTexture(attributes, index: 1)
        tEnc.setTexture(motion, index: 2)
        tEnc.setTexture(historyColorRead, index: 3)
        tEnc.setTexture(momentsRead, index: 4)
        tEnc.setTexture(temporalColor, index: 5)
        tEnc.setTexture(temporalMoments, index: 6)
        tEnc.setBytes(&resetUniforms, length: MemoryLayout<GPUPathTracerUniforms>.stride, index: 0)
        tEnc.dispatchThreads(grid, threadsPerThreadgroup: threadgroup)
        tEnc.endEncoding()

        // Stage 2 — N edge-aware à-trous iterations. Ping-pong over the two scratch buffers, reading the
        // temporal-accumulated colour first. SVGF feeds the 1-step à-trous result back as next frame's colour
        // history (not the raw accumulation — keeps the history spatially stable), so we snapshot iteration
        // 0's output into `temporalColor` (free after the temporal stage read it) before it is overwritten.
        var readTex = temporalColor
        var writeTex = scratchA
        var muniforms = uniforms
        let aWide = atrousPipeline.threadExecutionWidth
        let aHigh = max(1, atrousPipeline.maxTotalThreadsPerThreadgroup / max(aWide, 1))
        let aThreadgroup = MTLSize(width: aWide, height: aHigh, depth: 1)
        for iteration in 0..<Self.denoiseAtrousIterations {
            guard let aEnc = commandBuffer.makeComputeCommandEncoder() else { return nil }
            aEnc.setComputePipelineState(atrousPipeline)
            aEnc.setTexture(readTex, index: 0)
            aEnc.setTexture(attributes, index: 1)
            aEnc.setTexture(temporalMoments, index: 2)
            aEnc.setTexture(writeTex, index: 3)
            aEnc.setBytes(&muniforms, length: MemoryLayout<GPUPathTracerUniforms>.stride, index: 0)
            var stepSize = UInt32(1 << iteration)
            aEnc.setBytes(&stepSize, length: MemoryLayout<UInt32>.stride, index: 1)
            aEnc.dispatchThreads(grid, threadsPerThreadgroup: aThreadgroup)
            aEnc.endEncoding()

            if iteration == 0, let blit = commandBuffer.makeBlitCommandEncoder() {
                // Feed the 1-step à-trous result back as next frame's colour history. `temporalColor` is this
                // frame's write-slot history texture, already read by iteration 0, so it is free to reuse.
                blit.copy(from: writeTex, sourceSlice: 0, sourceLevel: 0,
                          sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                          sourceSize: MTLSize(width: width, height: height, depth: 1),
                          to: temporalColor, destinationSlice: 0, destinationLevel: 0,
                          destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0))
                blit.endEncoding()
            }
            // After iteration 0, temporalColor holds the history feedback; ping-pong strictly between the two
            // scratch buffers so it is not clobbered.
            let nextRead = writeTex
            let nextWrite: MTLTexture = (writeTex === scratchA) ? scratchB : scratchA
            readTex = nextRead
            writeTex = nextWrite
        }

        denoiseHistoryValid = true
        denoiseWriteIndex = 1 - denoiseWriteIndex
        return readTex
    }

    private func makeUniforms(
        snapshot: SceneRenderSnapshot,
        width: Int,
        height: Int,
        exposure: Float,
        toneMappingMode: RendererToneMappingMode,
        sampleIndex: UInt32,
        jitterSeedIndex: UInt32,
        materialTextureRegionCount: Int,
        reservoirState: Float = 0
    ) -> GPUPathTracerUniforms {
        let camera = snapshot.camera
        let daylightScale = qualitySettings.daylightScale
        var background = Self.backgroundUniforms(for: snapshot.environment.background)
        if let cube = activeEnvironmentCube(for: snapshot) {
            // Kind 2: the cube replaces the gradient; its intensity rides in the ground colour's spare lane and
            // takes the daylight scale as the background colours do (`scaledColor` keeps `w`).
            background.zenith.w = 2
            background.ground.w = cube.intensity * daylightScale
        }
        // ReSTIR DI (RIS): number of emissive light candidates resampled per shading vertex; 0 selects the
        // single-sample NEE path; the sentinel 0xFFFFFFFF selects the BSDF-only diagnostic (no NEE). Packed
        // into the spare `acceleration.w` uniform slot.
        let emissiveRisCandidates: UInt32
        switch qualitySettings.lightSampling {
        case .nee: emissiveRisCandidates = 0
        case .restir: emissiveRisCandidates = UInt32(qualitySettings.restirCandidateCount)
        case .bsdfOnly: emissiveRisCandidates = 0xFFFFFFFF
        }
        let currentViewProjection = camera.viewProjectionMatrix.metalSIMD
        // First frame (or after a reset) reprojects onto itself → zero motion; afterwards we carry the
        // prior frame's matrix forward so a moving camera produces real screen-space motion vectors.
        let previousViewProjection = previousViewProjectionMatrix ?? currentViewProjection
        let ambientAndEnvironment = Self.ambientAndEnvironmentLighting(
            ambient: snapshot.ambientLight, environment: snapshot.environment,
            mode: qualitySettings.ambientLighting)
        let fill = ambientAndEnvironment.fill * daylightScale
        var environmentLighting = ambientAndEnvironment.environment
        environmentLighting.x *= daylightScale
        environmentLighting.y *= daylightScale
        environmentLighting.z *= daylightScale
        return GPUPathTracerUniforms(
            cameraPosition: SIMD4<Float>(camera.position.x, camera.position.y, camera.position.z, 0),
            cameraForward: SIMD4<Float>(camera.forward.x, camera.forward.y, camera.forward.z, 0),
            cameraRight: SIMD4<Float>(camera.right.x, camera.right.y, camera.right.z, 0),
            cameraUp: SIMD4<Float>(camera.up.x, camera.up.y, camera.up.z, 0),
            viewport: SIMD4<Float>(
                Float(width),
                Float(height),
                tan(camera.fieldOfViewYRadians * 0.5),
                camera.aspectRatio
            ),
            principalPointAndCounts: SIMD4<Float>(
                camera.principalPointOffset.x,
                camera.principalPointOffset.y,
                Float(triangleCount),
                Float(min(snapshot.lights.count, MetalRenderer.maxPathTracerAnalyticLights))
            ),
            ambient: SIMD4<Float>(fill.x, fill.y, fill.z,
                                  reservoirState), // w: ReSTIR reservoir state (0 off / 1 write-only / 2 read+write)
            backgroundZenith: Self.scaledColor(background.zenith, by: daylightScale),
            backgroundHorizon: Self.scaledColor(background.horizon, by: daylightScale),
            backgroundGround: Self.scaledColor(background.ground, by: daylightScale),
            viewOptions: SIMD4<Float>(
                exposure,
                Float(toneMappingMode.rawValue),
                qualitySettings.denoiseStrength,
                Float(qualitySettings.russianRouletteStartBounce)
            ),
            acceleration: SIMD4<UInt32>(UInt32(nodeCount), rootNodeIndex, jitterSeedIndex, emissiveRisCandidates),
            accumulation: SIMD4<UInt32>(
                sampleIndex,
                UInt32(clamping: materialTextureRegionCount),
                UInt32(clamping: qualitySettings.maxBounces),
                UInt32(clamping: emissiveLightsCount)
            ),
            viewProjection: currentViewProjection,
            volumetricParams: snapshot.volumetric.gpuParams,
            volumetricAmbient: snapshot.volumetric.gpuAmbient,
            volumetricOptions: snapshot.volumetric.gpuOptions,
            previousViewProjection: previousViewProjection,
            samplingParams: SIMD4<Float>(
                qualitySettings.misMode == .balance ? 1 : 0,
                totalEmissivePower,
                qualitySettings.environmentImportanceSampling ? 1 : 0,
                qualitySettings.debugUniformEmitterSelection ? 1 : 0
            ),
            // Spatial reuse only makes sense once temporal reuse is active (reservoir state 1/2) — it taps the
            // previous frame's reservoir buffer, which is only allocated + written under `.restir` + temporal.
            restirReuse: SIMD4<Float>(
                (qualitySettings.lightSampling == .restir
                    && qualitySettings.restirTemporalReuse
                    && qualitySettings.restirSpatialReuse) ? 1 : 0,
                Float(Self.restirSpatialTapCount),
                Float(Self.restirSpatialRadius),
                // w: sky portals packed after the analytic lights (the denoise pass reuses it as a reset flag).
                Float(Self.packedPortalCount(lights: snapshot.lights, portals: qualitySettings.skyPortals))
            ),
            // Thin-lens depth of field. `aperture == 0` (default) leaves the primary-ray generator on its
            // pinhole path (byte-identical). The snapshot camera already sanitizes both values.
            cameraLens: SIMD4<Float>(
                camera.aperture,
                camera.focusDistance,
                keepsResolveDenoiseAfterEarlySamples ? 1 : 0,
                // w: baked-lighting treatment (PathTracerBakedLightingMode) — a renderer-level policy, so
                // it rides the uniforms instead of costing 4 bytes on every packed triangle.
                Float(qualitySettings.bakedLightingMode.rawValue)
            ),
            environmentLighting: environmentLighting,
            volumetricBoundsMin: snapshot.volumetric.gpuBoundsMin,
            volumetricBoundsMax: snapshot.volumetric.gpuBoundsMax,
            volumetricFootprint: snapshot.volumetric.footprintMask ?? .zero,
            volumetricRender: snapshot.volumetric.gpuRender
        )
    }

    /// `color`'s rgb times `scale`, its w kept.
    /// The environment cube this frame uses: the host's, behind the backgrounds the raster sky pass replaces
    /// with it (`MetalSkyRenderer`: a procedural sky or a cubemap; a colour background stays a colour).
    private func activeEnvironmentCube(for snapshot: SceneRenderSnapshot) -> EnvironmentCube? {
        guard let environmentCube, environmentCube.texture.textureType == .typeCube else {
            return nil
        }
        switch snapshot.environment.background {
        case .proceduralSky, .cubemap:
            return environmentCube
        case .rendererDefault, .color:
            return nil
        }
    }

    private func placeholderEnvironmentCubeTexture() -> MTLTexture? {
        if let placeholderEnvironmentCube {
            return placeholderEnvironmentCube
        }
        let descriptor = MTLTextureDescriptor.textureCubeDescriptor(
            pixelFormat: .rgba16Float, size: 1, mipmapped: false)
        descriptor.usage = .shaderRead
        descriptor.storageMode = .shared
        guard let texture = device.makeTexture(descriptor: descriptor) else { return nil }
        let black = [Float16](repeating: 0, count: 4)
        for face in 0..<6 {
            black.withUnsafeBytes { bytes in
                texture.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0, slice: face,
                                withBytes: bytes.baseAddress!, bytesPerRow: 8, bytesPerImage: 8)
            }
        }
        texture.label = "Path Tracer Placeholder Environment Cube"
        placeholderEnvironmentCube = texture
        return texture
    }

    private static func scaledColor(_ color: SIMD4<Float>, by scale: Float) -> SIMD4<Float> {
        SIMD4<Float>(color.x * scale, color.y * scale, color.z * scale, color.w)
    }

    /// The per-vertex ambient fill and the escaping-ray environment light for `mode`. As a fill the
    /// ambient keeps its historical place; as sky it joins the environment light, so only rays that
    /// leave the scene gather it. With no environment light authored, the ambient becomes it.
    static func ambientAndEnvironmentLighting(
        ambient: Vector3,
        environment: SceneEnvironment,
        mode: RendererPathTracerAmbientLighting
    ) -> (fill: Vector3, environment: SIMD4<Float>) {
        let environmentLight = environmentLightingRadiance(environment)
        switch mode {
        case .fill:
            return (ambient, environmentLight)
        case .sky:
            let sky = SIMD4<Float>(max(ambient.x, 0), max(ambient.y, 0), max(ambient.z, 0), 0)
            guard environmentLight.w > 0.5 || sky.x + sky.y + sky.z > 0 else {
                return (Vector3(0, 0, 0), environmentLight)
            }
            let light = environmentLight.w > 0.5 ? environmentLight : .zero
            return (Vector3(0, 0, 0), SIMD4<Float>(light.x + sky.x, light.y + sky.y, light.z + sky.z, 1))
        }
    }

    /// The environment's contribution as *light*, mirroring the raster forward pass's
    /// `environmentLightingUniforms(from:)`: the image-based diffuse constant when present, else the
    /// authored `lighting` colour × intensity; `w = 0` (background doubles as environment light) when
    /// neither is authored.
    static func environmentLightingRadiance(_ environment: SceneEnvironment) -> SIMD4<Float> {
        if let imageBasedLighting = environment.imageBasedLighting {
            let diffuse = imageBasedLighting.colorEncoding.decodeToLinear(imageBasedLighting.diffuseColor)
            let intensity = max(0, imageBasedLighting.diffuseIntensity)
            return SIMD4<Float>(diffuse.x * intensity, diffuse.y * intensity, diffuse.z * intensity, 1)
        }
        guard let lighting = environment.lighting, lighting.intensity > 0 else {
            return SIMD4<Float>(0, 0, 0, 0)
        }
        let color = lighting.colorEncoding.decodeToLinear(lighting.color)
        let intensity = max(0, lighting.intensity)
        return SIMD4<Float>(color.x * intensity, color.y * intensity, color.z * intensity, 1)
    }

    static func packAccelerationStructure(
        from snapshot: SceneRenderSnapshot,
        leafTriangleLimit: Int = 4,
        materialTextureBindingLimit: Int = RendererPathTracerSettings.maximumMaterialTextureBindings
    ) -> GPUPathTracerAcceleration {
        let accelerationStructure = RenderAccelerationStructure(
            snapshot: snapshot,
            leafTriangleLimit: leafTriangleLimit
        )
        return packAccelerationStructure(
            from: snapshot,
            accelerationStructure: accelerationStructure,
            materialTextureBindingLimit: materialTextureBindingLimit
        )
    }

    static func packAccelerationStructure(
        from snapshot: SceneRenderSnapshot,
        accelerationStructure: RenderAccelerationStructure,
        materialTextureBindingLimit: Int = RendererPathTracerSettings.maximumMaterialTextureBindings,
        motionDeltas: [Int: Matrix4x4] = [:]
    ) -> GPUPathTracerAcceleration {
        let sanitizedTextureLimit = min(
            max(materialTextureBindingLimit, 1),
            RendererPathTracerSettings.maximumMaterialTextureBindings
        )
        let textureReferences = Self.materialTextureReferences(
            from: snapshot,
            materialTextureBindingLimit: sanitizedTextureLimit
        )
        let textureSlotsByReference = Self.textureSlotsByReference(textureReferences)
        // BVH leaf order interleaves items, so the lanes are resolved once per *item* into a
        // geometry-indexed table and looked up per triangle rather than recomputed from the material.
        let lanesByGeometryIndex = snapshot.items.map { item in
            var lanes = materialTriangleLanes(for: item.material, textureSlotsByReference: textureSlotsByReference)
            lanes.cameraVisibility |= PathTracerCameraVisibility.itemBits(item)
            return lanes
        }
        let motionRowsByGeometryIndex = snapshot.items.indices.map {
            motionDeltaRows(motionDeltas[$0])
        }
        return GPUPathTracerAcceleration(
            triangles: accelerationStructure.triangles.map { triangle in
                let index = triangle.geometryIndex
                guard lanesByGeometryIndex.indices.contains(index) else {
                    // Triangle from an item the snapshot no longer carries: fall back to the material
                    // the triangle itself captured, exactly as `material(for:in:)` did.
                    return packTriangle(
                        triangle,
                        lanes: materialTriangleLanes(
                            for: triangle.material,
                            textureSlotsByReference: textureSlotsByReference
                        ),
                        motionRows: motionDeltaRows(motionDeltas[index])
                    )
                }
                let lanes = lanesByGeometryIndex[index]
                var packed = packTriangle(triangle, lanes: lanes, motionRows: motionRowsByGeometryIndex[index])
                if lanes.textureMapping < 0 {
                    let item = snapshot.items[index]
                    let base = triangle.triangleIndex * 3
                    func panel(_ i: Int) -> Vector3 {
                        let j = item.indices.isEmpty ? i : Int(item.indices[i])
                        return item.vertices[j].color
                    }
                    packed.setPanelCoordinates(panel(base), panel(base + 1), panel(base + 2))
                }
                return packed
            },
            nodes: accelerationStructure.nodes.map(packNode),
            rootNodeIndex: accelerationStructure.rootNodeIndex.map { UInt32(clamping: $0) },
            textureReferences: textureReferences
        )
    }

    /// Writes one snapshot item's triangle attributes into `range` of a primitive-ordered array.
    ///
    /// Exactly `range.count == item.triangleCount` entries are written, in the item's own primitive order,
    /// so a hardware hit's `instancePrimitiveOffsets[instance_id] + primitive_id` addresses the matching
    /// attributes directly. Triangles the snapshot cannot supply (out-of-range indices) keep an empty
    /// entry rather than collapsing the range — dropping one would shift every later instance's offsets.
    static func packPrimitiveOrderedTriangles(
        from item: RenderGeometrySnapshot,
        into triangles: inout [GPUPathTracerTriangle],
        range: Range<Int>,
        textureSlotsByReference: [TextureReference: Float],
        motionRows: (SIMD4<Float>, SIMD4<Float>, SIMD4<Float>)
    ) {
        guard range.lowerBound >= 0, range.upperBound <= triangles.count else { return }
        let vertices = item.vertices
        let indices = item.indices
        // Resolved once per item, not once per triangle.
        var lanes = materialTriangleLanes(
            for: item.material,
            textureSlotsByReference: textureSlotsByReference
        )
        lanes.cameraVisibility |= PathTracerCameraVisibility.itemBits(item)
        let uvTransform = PathTracerInstancePlacementKey.uvTransform(of: item.material)
        let worldTangent = WorldTangentTransform(worldMatrix: item.worldMatrix, material: item.material)
        for (offset, slot) in range.enumerated() {
            let base = offset * 3
            let i0: Int
            let i1: Int
            let i2: Int
            if indices.isEmpty {
                (i0, i1, i2) = (base, base + 1, base + 2)
            } else if base + 2 < indices.count {
                (i0, i1, i2) = (Int(indices[base]), Int(indices[base + 1]), Int(indices[base + 2]))
            } else {
                triangles[slot] = .empty
                continue
            }
            guard vertices.indices.contains(i0), vertices.indices.contains(i1), vertices.indices.contains(i2) else {
                triangles[slot] = .empty
                continue
            }
            let p0 = transform(vertices[i0].position, by: item.worldMatrix)
            let p1 = transform(vertices[i1].position, by: item.worldMatrix)
            let p2 = transform(vertices[i2].position, by: item.worldMatrix)
            let crossProduct = Vector3.cross(p1 - p0, p2 - p0)
            let faceNormal = (crossProduct.length() > 0 ? crossProduct : Vector3(0, 1, 0)).normalized()
            // Packed directly. Routing through a `RenderTriangle` also computed an AABB (over an array
            // literal) and a centroid per triangle — BVH bookkeeping this layout never reads.
            triangles[slot] = packTriangle(
                v0: p0,
                v1: p1,
                v2: p2,
                normal: faceNormal,
                vertexNormal0: worldVertexNormal(vertices[i0].normal, by: item.normalMatrix, fallback: faceNormal),
                vertexNormal1: worldVertexNormal(vertices[i1].normal, by: item.normalMatrix, fallback: faceNormal),
                vertexNormal2: worldVertexNormal(vertices[i2].normal, by: item.normalMatrix, fallback: faceNormal),
                vertexTangents: Self.packedTangents(
                    worldTangent(vertices[i0].tangent), worldTangent(vertices[i1].tangent),
                    worldTangent(vertices[i2].tangent)),
                uv0: transformedUV(vertices[i0].uv, transform: uvTransform),
                uv1: transformedUV(vertices[i1].uv, transform: uvTransform),
                uv2: transformedUV(vertices[i2].uv, transform: uvTransform),
                lightmapUV0: vertices[i0].uv1,
                lightmapUV1: vertices[i1].uv1,
                lightmapUV2: vertices[i2].uv1,
                lanes: lanes,
                motionRows: motionRows
            )
            if lanes.textureMapping < 0 {
                triangles[slot].setPanelCoordinates(vertices[i0].color, vertices[i1].color, vertices[i2].color)
            }
        }
    }

    /// The texture references the atlas must hold, collected in **snapshot-item order**.
    ///
    /// Item order is deterministic and independent of object movement, which is what keeps the atlas
    /// stable: collecting in acceleration-structure order made the reference list — and therefore the
    /// atlas content key — reshuffle whenever the BVH re-split, repacking every texture every frame.
    static func materialTextureReferences(
        from snapshot: SceneRenderSnapshot,
        materialTextureBindingLimit: Int = RendererPathTracerSettings.maximumMaterialTextureBindings
    ) -> [TextureReference] {
        let sanitizedTextureLimit = min(
            max(materialTextureBindingLimit, 1),
            RendererPathTracerSettings.maximumMaterialTextureBindings
        )
        var references: [TextureReference] = []
        var referenceSet = Set<TextureReference>()
        for item in snapshot.items {
            let candidates: [TextureReference]
            switch item.material {
            case .texture(let material):
                candidates = textureReferences(for: material)
            case .portalBackdrop(let material):
                candidates = material.layers.compactMap(\.texture)
            case .basic(let basic):
                guard let panel = basic.panel else { continue }
                candidates = panel.maps
            case .grid, .fallback:
                continue
            }
            // An animated reference contributes its whole frame set, so selecting a frame later is a
            // slot change rather than an atlas repack or a texture upload. External GPU textures are
            // raster-only: they never enter the atlas (no CPU pixels, per-frame content), so the slot
            // resolves to -1 and the shader falls back to the material's scalar factor.
            for reference in candidates.flatMap(\.residentFrames)
                where reference.externalTexture == nil
                    && !referenceSet.contains(reference)
                    && references.count < sanitizedTextureLimit {
                references.append(reference)
                referenceSet.insert(reference)
            }
        }
        return references
    }

    static func packTriangles(from snapshot: SceneRenderSnapshot) -> [GPUPathTracerTriangle] {
        var triangles: [GPUPathTracerTriangle] = []
        triangles.reserveCapacity(snapshot.sceneTriangleCount)
        for item in snapshot.items {
            appendTriangles(from: item, to: &triangles)
        }
        return triangles
    }

    /// Where an emitter's triangle comes from: its snapshot item and the triangle's ordinal within it.
    struct EmissiveTriangleSource: Equatable {
        var item: Int
        var triangle: Int
    }

    /// Collects the scene's emissive triangles (world-space) into a light list for path-tracer NEE.
    /// Self-contained (positions + radiance + area), so it is independent of acceleration-structure
    /// triangle ordering and works for both the compute and hardware backends.
    static func packEmissiveLights(from snapshot: SceneRenderSnapshot) -> [GPUPathTracerEmissiveLight] {
        packEmissiveLightsAndSources(from: snapshot).lights
    }

    /// The emissive light list and, at each index, where its triangle comes from.
    static func packEmissiveLightsAndSources(
        from snapshot: SceneRenderSnapshot
    ) -> (lights: [GPUPathTracerEmissiveLight], sources: [EmissiveTriangleSource]) {
        var lights: [GPUPathTracerEmissiveLight] = []
        var sources: [EmissiveTriangleSource] = []
        for (itemIndex, item) in snapshot.items.enumerated() {
            let emission = emissionColorAndStrength(for: item.material)
            let radiance = SIMD3<Float>(emission.x, emission.y, emission.z) * emission.w
            guard max(radiance.x, max(radiance.y, radiance.z)) > 1e-4 else { continue }
            let vertices = item.vertices
            guard vertices.count >= 3 else { continue }

            func emit(_ i0: Int, _ i1: Int, _ i2: Int, ordinal: Int) {
                guard vertices.indices.contains(i0),
                      vertices.indices.contains(i1),
                      vertices.indices.contains(i2) else { return }
                let p0 = transform(vertices[i0].position, by: item.worldMatrix)
                let p1 = transform(vertices[i1].position, by: item.worldMatrix)
                let p2 = transform(vertices[i2].position, by: item.worldMatrix)
                let area: Float = 0.5 * Vector3.cross(p1 - p0, p2 - p0).length()
                guard area > 1e-9 else { return }
                lights.append(GPUPathTracerEmissiveLight(
                    v0: SIMD4<Float>(p0.x, p0.y, p0.z, 0),
                    v1: SIMD4<Float>(p1.x, p1.y, p1.z, 0),
                    v2: SIMD4<Float>(p2.x, p2.y, p2.z, 0),
                    emissionAndArea: SIMD4<Float>(radiance.x, radiance.y, radiance.z, area)
                ))
                sources.append(EmissiveTriangleSource(item: itemIndex, triangle: ordinal))
            }

            if item.indices.isEmpty {
                var v = 0
                while v + 2 < vertices.count { emit(v, v + 1, v + 2, ordinal: v / 3); v += 3 }
            } else {
                var i = 0
                while i + 2 < item.indices.count {
                    emit(Int(item.indices[i]), Int(item.indices[i + 1]), Int(item.indices[i + 2]), ordinal: i / 3)
                    i += 3
                }
            }
        }

        assignEmissiveImportanceSampling(to: &lights)
        return (lights, sources)
    }

    /// Packs each emitter's triangle as the scene's triangle buffer packs it (same UVs, map layout, material
    /// lanes and texture slots), in light-list order, so NEE evaluates a sampled point as a hit on it would.
    static func packEmissiveTriangles(
        from snapshot: SceneRenderSnapshot,
        sources: [EmissiveTriangleSource],
        textureSlotsByReference: [TextureReference: Float]
    ) -> [GPUPathTracerTriangle] {
        var packedItems: [Int: [GPUPathTracerTriangle]] = [:]
        return sources.map { source in
            if packedItems[source.item] == nil {
                let item = snapshot.items[source.item]
                var triangles = Array(repeating: GPUPathTracerTriangle.empty, count: item.triangleCount)
                packPrimitiveOrderedTriangles(
                    from: item,
                    into: &triangles,
                    range: 0..<item.triangleCount,
                    textureSlotsByReference: textureSlotsByReference,
                    motionRows: motionDeltaRows(nil)
                )
                packedItems[source.item] = triangles
            }
            let triangles = packedItems[source.item] ?? []
            return triangles.indices.contains(source.triangle) ? triangles[source.triangle] : .empty
        }
    }

    /// Emissive importance sampling: weight emitter selection by power (luminance(radiance) * area)
    /// instead of uniformly, so a few bright/large emitters are not drowned out by many dim ones. The
    /// spare `.w` slots + the appended `aliasData` carry the sampling data (no extra buffer):
    ///   v0.w        = CDF upper bound (prefix sum of normalized power; last clamped to 1) — kept as a
    ///                 documented fallback selection scan,
    ///   v1.w        = this emitter's selection pdf (power / totalPower) — the NEE / MIS pdf factor,
    ///   v2.w        = total emissive power — lets the BSDF-hit MIS weight recompute any emitter's pdf,
    ///   aliasData.x = alias emitter index, aliasData.y = accept threshold q — the Walker alias table the
    ///                 GPU uses for O(1) selection on many-emitter scenes (the CDF scan is O(n) per pick).
    /// The alias table is variance-equivalent to the CDF scan; it only removes the linear scan cost so the
    /// many-emitter (`lights512`-shape) case scales. Built once per emissive-list rebuild.
    static func assignEmissiveImportanceSampling(to lights: inout [GPUPathTracerEmissiveLight]) {
        let powers = lights.map {
            relativeLuminance($0.emissionAndArea.x, $0.emissionAndArea.y, $0.emissionAndArea.z)
                * max($0.emissionAndArea.w, 0)
        }
        let totalPower = powers.reduce(0, +)
        guard totalPower > 0 else { return }
        var cumulative: Float = 0
        for index in lights.indices {
            let selectionPdf = powers[index] / totalPower
            cumulative += selectionPdf
            lights[index].v0.w = index == lights.count - 1 ? 1 : cumulative
            lights[index].v1.w = selectionPdf
            lights[index].v2.w = totalPower
        }
        assignEmissiveAliasTable(to: &lights, selectionPdfs: lights.map { $0.v1.w })
    }

    /// Builds a Walker alias table over the emitters from their selection pdfs (which sum to 1). O(n)
    /// build, O(1) GPU sampling. `aliasData.x` is the alias index, `aliasData.y` the accept threshold q_i:
    /// on the GPU, draw a bucket `i` uniformly and a second uniform `v`; keep `i` if `v < q_i`, else jump
    /// to the alias. This reproduces the exact per-emitter selection pdf (`v1.w`), so it is a drop-in,
    /// variance-identical replacement for the CDF scan — it only removes the linear per-pick cost.
    static func assignEmissiveAliasTable(
        to lights: inout [GPUPathTracerEmissiveLight],
        selectionPdfs: [Float]
    ) {
        let n = lights.count
        guard n > 0 else { return }
        // Scaled probabilities (mean 1). Vose's algorithm: partition into "small" (< 1) and "large" (>= 1).
        var scaled = selectionPdfs.map { $0 * Float(n) }
        var alias = [Int](repeating: 0, count: n)
        var prob = [Float](repeating: 1, count: n)
        var small: [Int] = []
        var large: [Int] = []
        for i in 0..<n {
            if scaled[i] < 1 { small.append(i) } else { large.append(i) }
        }
        while let s = small.popLast(), let l = large.popLast() {
            prob[s] = scaled[s]
            alias[s] = l
            scaled[l] = (scaled[l] + scaled[s]) - 1
            if scaled[l] < 1 { small.append(l) } else { large.append(l) }
        }
        // Remaining buckets (floating-point residue) accept themselves with probability 1.
        for l in large { prob[l] = 1; alias[l] = l }
        for s in small { prob[s] = 1; alias[s] = s }
        for i in 0..<n {
            lights[i].aliasData.x = Float(alias[i])
            lights[i].aliasData.y = min(max(prob[i], 0), 1)
        }
    }

    /// Rec. 709 relative luminance — must match the shader's `preview_luminance` so the emitter power
    /// used to build the CDF equals the power the BSDF-hit MIS weight recomputes on the GPU.
    static func relativeLuminance(_ r: Float, _ g: Float, _ b: Float) -> Float {
        0.2126 * r + 0.7152 * g + 0.0722 * b
    }

    /// Flattens one item into `item.triangleCount` consecutive entries — never fewer.
    ///
    /// The consumers of this layout (the SSR ray-traced miss fallback, and the path tracer's hardware
    /// lane) address it as `instancePrimitiveOffsets[instance_id] + primitive_id`, and those offsets are
    /// accumulated from `item.triangleCount`. Dropping a degenerate or out-of-range triangle would shift
    /// every later instance's attributes by one, so such a triangle keeps an empty slot instead.
    private static func appendTriangles(from item: RenderGeometrySnapshot, to triangles: inout [GPUPathTracerTriangle]) {
        let vertices = item.vertices
        let triangleCount = item.triangleCount
        guard triangleCount > 0 else { return }
        guard vertices.count >= 3 else {
            triangles.append(contentsOf: repeatElement(.empty, count: triangleCount))
            return
        }

        for triangleIndex in 0..<triangleCount {
            let base = triangleIndex * 3
            if item.indices.isEmpty {
                appendTriangle(base, base + 1, base + 2, from: item, to: &triangles)
            } else if base + 2 < item.indices.count {
                appendTriangle(
                    Int(item.indices[base]),
                    Int(item.indices[base + 1]),
                    Int(item.indices[base + 2]),
                    from: item,
                    to: &triangles
                )
            } else {
                triangles.append(.empty)
            }
        }
    }

    private static func appendTriangle(
        _ i0: Int,
        _ i1: Int,
        _ i2: Int,
        from item: RenderGeometrySnapshot,
        to triangles: inout [GPUPathTracerTriangle]
    ) {
        let vertices = item.vertices
        guard vertices.indices.contains(i0), vertices.indices.contains(i1), vertices.indices.contains(i2) else {
            triangles.append(.empty)
            return
        }
        let p0 = transform(vertices[i0].position, by: item.worldMatrix)
        let p1 = transform(vertices[i1].position, by: item.worldMatrix)
        let p2 = transform(vertices[i2].position, by: item.worldMatrix)
        let uv0 = transformedUV(vertices[i0].uv, material: item.material)
        let uv1 = transformedUV(vertices[i1].uv, material: item.material)
        let uv2 = transformedUV(vertices[i2].uv, material: item.material)
        let normal = Vector3.cross(p1 - p0, p2 - p0).normalized()
        guard normal.length() > 0 else {
            triangles.append(.empty)
            return
        }
        let n0 = worldVertexNormal(vertices[i0].normal, by: item.normalMatrix, fallback: normal)
        let n1 = worldVertexNormal(vertices[i1].normal, by: item.normalMatrix, fallback: normal)
        let n2 = worldVertexNormal(vertices[i2].normal, by: item.normalMatrix, fallback: normal)
        let worldTangent = WorldTangentTransform(worldMatrix: item.worldMatrix, material: item.material)
        triangles.append(GPUPathTracerTriangle(
            v0: SIMD4<Float>(p0.x, p0.y, p0.z, 0),
            v1: SIMD4<Float>(p1.x, p1.y, p1.z, 0),
            v2: SIMD4<Float>(p2.x, p2.y, p2.z, 0),
            normalAndLighting: SIMD4<Float>(normal.x, normal.y, normal.z, lightingFlag(for: item.material)),
            baseColorAndRoughness: unmappedBaseColorAndRoughness(for: item.material),
            material: materialOptions(for: item.material, diffuseTextureSlot: -1),
            emissionColorAndStrength: emissionColorAndStrength(for: item.material),
            clearcoat: clearcoatOptions(for: item.material),
            sheen: sheenOptions(for: item.material),
            anisotropy: anisotropyOptions(for: item.material),
            uv0uv1: SIMD4<Float>(uv0.x, uv0.y, uv1.x, uv1.y),
            uv2AndTexture: SIMD4<Float>(uv2.x, uv2.y, -1, 0),
            textureSlots: missingTextureSlots,
            textureSlots2: missingTextureSlots,
            textureSlots3: missingTextureSlots,
            textureFactors: textureFactors(for: item.material),
            transmission: transmissionOptions(for: item.material),
            attenuationAndSubsurface: attenuationAndSubsurfaceOptions(for: item.material),
            subsurfaceColorAndRadius: subsurfaceColorAndRadiusOptions(for: item.material),
            motionRow0: SIMD4<Float>(1, 0, 0, 0),
            motionRow1: SIMD4<Float>(0, 1, 0, 0),
            motionRow2: SIMD4<Float>(0, 0, 1, 0),
            // No atlas is bound on this lane (the SSR ray-traced miss fallback), so baked-lighting layers
            // have no slots to reference; the shader's layer loop sees a zero count and skips.
            lightmapUV01: SIMD4<Float>(
                vertices[i0].uv1.x, vertices[i0].uv1.y, vertices[i1].uv1.x, vertices[i1].uv1.y
            ),
            lightmapUV2AndCount: SIMD4<Float>(vertices[i2].uv1.x, vertices[i2].uv1.y, 0,
                                              diffuseTransmission(for: item.material)),
            lightmapSlots: SIMD4<Float>(repeating: -1),
            lightLayerWeights: SIMD4<Float>(repeating: 1),
            vertexNormal0: SIMD4<Float>(n0.x, n0.y, n0.z, 0),
            vertexNormal1: SIMD4<Float>(n1.x, n1.y, n1.z, 0),
            vertexNormal2: SIMD4<Float>(n2.x, n2.y, n2.z, 0),
            vertexTangents: packedTangents(
                worldTangent(vertices[i0].tangent), worldTangent(vertices[i1].tangent),
                worldTangent(vertices[i2].tangent),
                cameraVisibility: PathTracerCameraVisibility.bits(cullMode: item.material.cullMode)
                    | PathTracerCameraVisibility.itemBits(item))
        ))
    }

    /// Every packed-triangle lane that depends only on the owning item's material — fifteen derivations,
    /// several of them dictionary lookups into the atlas slot table.
    ///
    /// They used to be recomputed for *every triangle*: a 25k-triangle repack ran ~380k redundant
    /// material evaluations. Resolving them once per item and splatting the result is the whole content
    /// of that optimization; the per-triangle work that remains is the transform bake, which is inherent
    /// to storing world-space positions in the attribute array.
    struct MaterialTriangleLanes {
        var lightingFlag: Float
        var baseColorAndRoughness: SIMD4<Float>
        var material: SIMD4<Float>
        var emissionColorAndStrength: SIMD4<Float>
        var clearcoat: SIMD4<Float>
        var sheen: SIMD4<Float>
        var anisotropy: SIMD4<Float>
        var textureSlots: SIMD4<Float>
        var textureSlots2: SIMD4<Float>
        var textureSlots3: SIMD4<Float>
        var textureFactors: SIMD4<Float>
        var transmission: SIMD4<Float>
        var attenuationAndSubsurface: SIMD4<Float>
        var subsurfaceColorAndRadius: SIMD4<Float>
        var lightmapSlots: SIMD4<Float>
        var lightmapLayerCount: Float
        var lightLayerWeights: SIMD4<Float>
        /// Alpha-cutout threshold; 0 (the default for every material without the channel) keeps the
        /// packed lane at the zero it always held.
        var opacityThreshold: Float
        /// What camera rays skip (`PathTracerCameraVisibility` bits, `vertexTangents.w`): the faces the
        /// material's cull mode hides from the raster camera, and the whole item when it is hidden from
        /// the camera. Every other ray meets them.
        var cameraVisibility: UInt32 = 0
        /// How the maps are laid on (`v0.w`), a ``MaterialTextureMapping`` raw value.
        var textureMapping: Float = 0
        /// The maps' UV offset (xy) and scale (zw): what a world-mapped triangle carries for its UVs.
        var uvTransform = SIMD4<Float>(0, 0, 1, 1)
        /// ``MaterialUVTransform/horizontalRotation``: what a world-mapped triangle carries in `v2.w`.
        var horizontalRotation: Float = 0
        /// The base-colour map's mean, where it is not resident.
        var meanMapColor = SIMD3<Float>(1, 1, 1)
        /// ``SurfaceProperties/diffuseTransmission`` (`lightmapUV2AndCount.w`).
        var diffuseTransmission: Float = 0
    }

    /// `vertexTangents.w` bits: what the path tracer's camera rays pass through, so they see exactly
    /// what the raster camera draws while light meets everything.
    enum PathTracerCameraVisibility {
        /// The item is hidden from the camera (``RenderGeometrySnapshot/isHiddenFromCamera``).
        static let hidden: UInt32 = 1
        /// The material culls back faces: a camera ray hitting one passes through.
        static let culledBackFaces: UInt32 = 2
        /// The material culls front faces.
        static let culledFrontFaces: UInt32 = 4

        static func bits(cullMode: MaterialCullMode) -> UInt32 {
            switch cullMode {
            case .none: 0
            case .back: culledBackFaces
            case .front: culledFrontFaces
            }
        }

        /// The item's own bit, added to its material's lanes.
        static func itemBits(_ item: RenderGeometrySnapshot) -> UInt32 {
            item.isHiddenFromCamera ? hidden : 0
        }
    }

    /// Resolves a material's constant triangle lanes. Every call is the same expression the per-triangle
    /// packer used, in the same order, so the packed bytes are unchanged.
    static func materialTriangleLanes(
        for material: RenderMaterialSnapshot,
        textureSlotsByReference: [TextureReference: Float]
    ) -> MaterialTriangleLanes {
        let slots = textureSlots(for: material, in: textureSlotsByReference)
        let baked = bakedLightingSlots(for: material, in: textureSlotsByReference)
        var lanes = MaterialTriangleLanes(
            lightingFlag: lightingFlag(for: material),
            baseColorAndRoughness: baseColorAndRoughness(for: material),
            material: materialOptions(for: material, diffuseTextureSlot: slots.x),
            emissionColorAndStrength: emissionColorAndStrength(for: material),
            clearcoat: clearcoatOptions(for: material),
            sheen: sheenOptions(for: material),
            anisotropy: anisotropyOptions(for: material, textureSlotsByReference: textureSlotsByReference),
            textureSlots: slots,
            textureSlots2: secondaryTextureSlots(for: material, in: textureSlotsByReference),
            textureSlots3: tertiaryTextureSlots(for: material, in: textureSlotsByReference),
            textureFactors: textureFactors(for: material),
            transmission: transmissionOptions(for: material, textureSlotsByReference: textureSlotsByReference),
            attenuationAndSubsurface: attenuationAndSubsurfaceOptions(for: material),
            subsurfaceColorAndRadius: subsurfaceColorAndRadiusOptions(for: material),
            lightmapSlots: baked.slots,
            lightmapLayerCount: baked.count,
            lightLayerWeights: bakedLightingWeights(for: material),
            opacityThreshold: opacityThreshold(for: material),
            cameraVisibility: PathTracerCameraVisibility.bits(cullMode: material.cullMode),
            textureMapping: textureMapping(for: material),
            uvTransform: uvOffsetAndScale(for: material),
            horizontalRotation: PathTracerInstancePlacementKey.horizontalRotation(of: material),
            meanMapColor: meanMapColor(for: material),
            diffuseTransmission: diffuseTransmission(for: material)
        )
        if case .basic(let basic) = material, let panel = basic.panel {
            // Negative mapping values select a panel. Ordinary mappings are nonnegative.
            // The two unused clearcoat lanes name the data maps. W stores the parallax control.
            lanes.textureMapping = panel.model == .woven ? -1 : -2
            lanes.clearcoat.z = textureSlot(for: panel.maps.first, in: textureSlotsByReference)
            lanes.clearcoat.w = textureSlot(for: panel.maps.dropFirst().first, in: textureSlotsByReference)
            lanes.baseColorAndRoughness = panel.control
        }
        return lanes
    }

    private static func textureMapping(for material: RenderMaterialSnapshot) -> Float {
        guard case .texture(let texture) = material else { return 0 }
        return Float(texture.textureMapping.rawValue)
    }

    private static func uvOffsetAndScale(for material: RenderMaterialSnapshot) -> SIMD4<Float> {
        let transform = PathTracerInstancePlacementKey.uvTransform(of: material)
        return SIMD4<Float>(transform.offset.x, transform.offset.y, transform.scale.x, transform.scale.y)
    }

    /// The mean of a material's base-colour map: the material's own ``TextureMaterial/meanDiffuseColor``,
    /// else the mean read from a file-backed map (``TextureMeanColorCache``), else white (no map, or one
    /// whose pixels the CPU cannot read).
    private static func meanMapColor(for material: RenderMaterialSnapshot) -> SIMD3<Float> {
        let white = SIMD3<Float>(1, 1, 1)
        guard case .texture(let texture) = material else { return white }

        if let mean = texture.meanDiffuseColor {
            return SIMD3<Float>(mean.x, mean.y, mean.z)
        }
        guard let map = texture.diffuseTexture else { return white }

        return TextureMeanColorCache.shared.mean(of: map) ?? white
    }

    /// Alpha-cutout threshold for a material, or `0` when it does not alpha-test. Portal backdrops and
    /// basic materials have no base-colour texture to read opacity from, so only textured materials
    /// can carry one.
    ///
    /// An additive surface (`SurfaceBlendMode.additive`) gets a threshold no opacity reaches, so every
    /// ray passes through it: it only adds light, which the path tracer does not model for it.
    private static func opacityThreshold(for material: RenderMaterialSnapshot) -> Float {
        let additiveThreshold: Float = 2
        switch material {
        case .basic(let basic) where basic.surface.blendMode == .additive: return additiveThreshold
        case .grid(let grid) where grid.surface.blendMode == .additive: return additiveThreshold
        case .texture(let texture) where texture.surface.blendMode == .additive: return additiveThreshold
        default: break
        }
        guard case .texture(let material) = material else { return 0 }
        // An alpha-blended surface is approximated as a cutout at half coverage: the path tracer has
        // no stochastic-opacity hit yet (see `SurfaceBlendMode.alphaBlend`).
        if material.surface.blendMode == .alphaBlend {
            return max(material.surface.opacityThreshold, 0.5)
        }
        return material.surface.opacityThreshold
    }

    private static let worldMapping = Float(MaterialTextureMapping.worldTriplanar.rawValue)
    private static let partMapping = Float(MaterialTextureMapping.partUV.rawValue)

    /// Assembles one packed triangle from its geometry and the owning item's precomputed lanes.
    private static func packTriangle(
        v0: Vector3,
        v1: Vector3,
        v2: Vector3,
        normal: Vector3,
        vertexNormal0: Vector3,
        vertexNormal1: Vector3,
        vertexNormal2: Vector3,
        vertexTangents: SIMD4<UInt32>,
        uv0: Vector2,
        uv1: Vector2,
        uv2: Vector2,
        lightmapUV0: Vector2,
        lightmapUV1: Vector2,
        lightmapUV2: Vector2,
        lanes: MaterialTriangleLanes,
        motionRows: (SIMD4<Float>, SIMD4<Float>, SIMD4<Float>)
    ) -> GPUPathTracerTriangle {
        GPUPathTracerTriangle(
            v0: SIMD4<Float>(v0.x, v0.y, v0.z, lanes.textureMapping),
            v1: SIMD4<Float>(v1.x, v1.y, v1.z, lanes.textureMapping == partMapping ? lanes.uvTransform.w : 0),
            v2: SIMD4<Float>(v2.x, v2.y, v2.z, lanes.textureMapping == worldMapping ? lanes.horizontalRotation : 0),
            normalAndLighting: SIMD4<Float>(normal.x, normal.y, normal.z, lanes.lightingFlag),
            baseColorAndRoughness: lanes.baseColorAndRoughness,
            material: lanes.material,
            emissionColorAndStrength: lanes.emissionColorAndStrength,
            clearcoat: lanes.clearcoat,
            sheen: lanes.sheen,
            anisotropy: lanes.anisotropy,
            uv0uv1: lanes.textureMapping == worldMapping
                ? lanes.uvTransform : SIMD4<Float>(uv0.x, uv0.y, uv1.x, uv1.y),
            uv2AndTexture: SIMD4<Float>(uv2.x, uv2.y, lanes.textureSlots.x, lanes.opacityThreshold),
            textureSlots: lanes.textureSlots,
            textureSlots2: lanes.textureSlots2,
            textureSlots3: lanes.textureSlots3,
            textureFactors: lanes.textureFactors,
            transmission: lanes.transmission,
            attenuationAndSubsurface: lanes.attenuationAndSubsurface,
            subsurfaceColorAndRadius: lanes.subsurfaceColorAndRadius,
            motionRow0: motionRows.0,
            motionRow1: motionRows.1,
            motionRow2: motionRows.2,
            lightmapUV01: SIMD4<Float>(lightmapUV0.x, lightmapUV0.y, lightmapUV1.x, lightmapUV1.y),
            lightmapUV2AndCount: SIMD4<Float>(
                lightmapUV2.x, lightmapUV2.y, lanes.lightmapLayerCount, lanes.diffuseTransmission
            ),
            lightmapSlots: lanes.lightmapSlots,
            lightLayerWeights: lanes.lightLayerWeights,
            vertexNormal0: SIMD4<Float>(vertexNormal0.x, vertexNormal0.y, vertexNormal0.z, 1 - lanes.meanMapColor.x),
            vertexNormal1: SIMD4<Float>(vertexNormal1.x, vertexNormal1.y, vertexNormal1.z, 1 - lanes.meanMapColor.y),
            vertexNormal2: SIMD4<Float>(vertexNormal2.x, vertexNormal2.y, vertexNormal2.z, 1 - lanes.meanMapColor.z),
            vertexTangents: SIMD4<UInt32>(vertexTangents.x, vertexTangents.y, vertexTangents.z,
                                          lanes.cameraVisibility)
        )
    }

    /// Three world-space tangents in one lane set, as the shader unpacks them.
    private static func packedTangents(_ t0: VertexTangent, _ t1: VertexTangent, _ t2: VertexTangent,
                                       cameraVisibility: UInt32 = 0) -> SIMD4<UInt32>
    {
        SIMD4(t0.packed, t1.packed, t2.packed, cameraVisibility)
    }

    /// Test seam: the equivalence suite packs the same triangles through an independently written
    /// reference formulation and compares the bytes.
    static func packTriangleForTesting(
        _ triangle: RenderTriangle,
        lanes: MaterialTriangleLanes,
        motionRows: (SIMD4<Float>, SIMD4<Float>, SIMD4<Float>)
    ) -> GPUPathTracerTriangle {
        packTriangle(triangle, lanes: lanes, motionRows: motionRows)
    }

    /// Test seam for the atlas slot table (see ``packTriangleForTesting``).
    static func textureSlotsByReferenceForTesting(
        _ references: [TextureReference]
    ) -> [TextureReference: Float] {
        textureSlotsByReference(references)
    }

    private static func packTriangle(
        _ triangle: RenderTriangle,
        lanes: MaterialTriangleLanes,
        motionRows: (SIMD4<Float>, SIMD4<Float>, SIMD4<Float>)
    ) -> GPUPathTracerTriangle {
        packTriangle(
            v0: triangle.v0, v1: triangle.v1, v2: triangle.v2, normal: triangle.normal,
            vertexNormal0: triangle.vertexNormal0,
            vertexNormal1: triangle.vertexNormal1,
            vertexNormal2: triangle.vertexNormal2,
            vertexTangents: packedTangents(triangle.vertexTangent0, triangle.vertexTangent1, triangle.vertexTangent2),
            uv0: triangle.uv0, uv1: triangle.uv1, uv2: triangle.uv2,
            lightmapUV0: triangle.lightmapUV0,
            lightmapUV1: triangle.lightmapUV1,
            lightmapUV2: triangle.lightmapUV2,
            lanes: lanes,
            motionRows: motionRows
        )
    }

    /// Packs the top three rows of a per-object motion delta (`prevWorld * inverse(curWorld)`) for the GPU
    /// triangle, or the identity rows when there is no delta (static object / deformer). Row-major
    /// `Matrix4x4` element `[r, c]` maps directly to `motionRow_r[c]`, so the shader's
    /// `dot(motionRow_r, float4(point, 1))` evaluates row `r` of the delta against the world point.
    private static func motionDeltaRows(
        _ delta: Matrix4x4?
    ) -> (SIMD4<Float>, SIMD4<Float>, SIMD4<Float>) {
        guard let delta else {
            return (
                SIMD4<Float>(1, 0, 0, 0),
                SIMD4<Float>(0, 1, 0, 0),
                SIMD4<Float>(0, 0, 1, 0)
            )
        }
        return (
            SIMD4<Float>(delta[0, 0], delta[0, 1], delta[0, 2], delta[0, 3]),
            SIMD4<Float>(delta[1, 0], delta[1, 1], delta[1, 2], delta[1, 3]),
            SIMD4<Float>(delta[2, 0], delta[2, 1], delta[2, 2], delta[2, 3])
        )
    }

    private static func packNode(_ node: RenderAccelerationNode) -> GPUPathTracerBVHNode {
        GPUPathTracerBVHNode(
            boundsMin: SIMD4<Float>(node.bounds.min.x, node.bounds.min.y, node.bounds.min.z, 0),
            boundsMax: SIMD4<Float>(node.bounds.max.x, node.bounds.max.y, node.bounds.max.z, 0),
            data: SIMD4<UInt32>(
                packedNodeIndex(node.leftChildIndex),
                packedNodeIndex(node.rightChildIndex),
                UInt32(clamping: node.triangleStart),
                UInt32(clamping: node.triangleCount)
            )
        )
    }

    private static func packedNodeIndex(_ index: Int?) -> UInt32 {
        index.map { UInt32(clamping: $0) } ?? UInt32.max
    }

    /// The analytic lights, then the sky portals that fit (type 5: a rect the environment shines
    /// through, sampled by the environment estimator and never lit by the light loop). Directional and
    /// ambient lights, the daylight, are drawn `daylightScale` times brighter
    /// (``RendererPathTracerSettings/daylightScale``), the directional ones `directionalScale` where it is given.
    static func packLights(_ lights: [RenderLight], portals: [RendererSkyPortal] = [],
                           daylightScale: Float = 1, directionalScale: Float? = nil) -> [GPULight] {
        var result = Array(repeating: GPULight.empty, count: MetalRenderer.maxPathTracerAnalyticLights)
        for (index, light) in lights.prefix(MetalRenderer.maxPathTracerAnalyticLights).enumerated() {
            let scale: Float = switch light.type {
            case .directional: directionalScale ?? daylightScale
            case .ambient: daylightScale
            default: 1
            }
            result[index] = GPULight(
                positionAndType: SIMD4<Float>(
                    light.position.x,
                    light.position.y,
                    light.position.z,
                    shaderLightType(for: light.type)
                ),
                directionAndRange: SIMD4<Float>(
                    light.direction.x,
                    light.direction.y,
                    light.direction.z,
                    light.range
                ),
                colorAndIntensity: SIMD4<Float>(
                    light.color.x,
                    light.color.y,
                    light.color.z,
                    light.intensity * scale
                ),
                shadowData: SIMD4<Float>(
                    light.castsShadows ? 1 : 0,
                    light.sourceRadius,
                    cos(light.innerConeAngle),
                    cos(light.outerConeAngle)
                ),
                volumetricData: SIMD4<Float>(
                    light.participatesInVolumetrics ? 1 : 0,
                    light.volumetricMultiplier,
                    light.distanceFalloff.shaderValue,
                    0
                ),
                areaTangentAndHalfWidth: light.type == .area
                    ? SIMD4<Float>(light.areaTangent.x, light.areaTangent.y, light.areaTangent.z,
                                   max(light.areaWidth * 0.5, 0.0001))
                    : .zero,
                areaData: light.type == .area
                    ? SIMD4<Float>(max(light.areaHeight * 0.5, 0.0001), light.isTwoSided ? 1 : 0, 0, 0)
                    : .zero
            )
        }
        let firstPortal = min(lights.count, MetalRenderer.maxPathTracerAnalyticLights)
        for (offset, portal) in portals.prefix(packedPortalCount(lights: lights, portals: portals)).enumerated() {
            let normal = portal.normal.normalized()
            let widthAxis = portal.widthAxis.normalized()
            var packed = GPULight.empty
            packed.positionAndType = SIMD4<Float>(portal.center.x, portal.center.y, portal.center.z, 5)
            packed.directionAndRange = SIMD4<Float>(normal.x, normal.y, normal.z, 0)
            packed.areaTangentAndHalfWidth = SIMD4<Float>(widthAxis.x, widthAxis.y, widthAxis.z,
                                                          max(portal.width * 0.5, 0.0001))
            packed.areaData = SIMD4<Float>(max(portal.height * 0.5, 0.0001), 1, 0, 0)
            result[firstPortal + offset] = packed
        }
        return result
    }

    private static func shaderLightType(for type: LightType) -> Float {
        switch type {
        case .point: return 0
        case .directional: return 1
        case .spot: return 2
        case .ambient: return 3
        // The path tracer's own type encoding (3 = ambient, unlike the forward SceneLight where
        // 3 = area). Rect area lights are 4; kernels without a rect branch skip types > 2.5.
        case .area: return 4
        }
    }

    /// ``baseColorAndRoughness(for:)`` for a tracer that samples no maps (probes, the reflections' ray-traced
    /// fallback): the colour a mapped surface comes to on average, not the factor over its map.
    private static func unmappedBaseColorAndRoughness(for material: RenderMaterialSnapshot) -> SIMD4<Float> {
        var lane = baseColorAndRoughness(for: material)
        let mean = meanMapColor(for: material)
        lane.x *= mean.x
        lane.y *= mean.y
        lane.z *= mean.z
        return lane
    }

    private static func baseColorAndRoughness(for material: RenderMaterialSnapshot) -> SIMD4<Float> {
        let surface = surfaceProperties(for: material)
        let color = surface.colorEncoding.decodeToLinear(surface.baseColor)
        return SIMD4<Float>(color.x, color.y, color.z, surface.roughness)
    }

    private static func materialOptions(for material: RenderMaterialSnapshot, diffuseTextureSlot: Float) -> SIMD4<Float> {
        let surface = surfaceProperties(for: material)
        return SIMD4<Float>(
            surface.metallic,
            surface.specularStrength,
            isEmissive(material) ? 1 : 0,
            diffuseTextureSlot
        )
    }

    private static func emissionColorAndStrength(for material: RenderMaterialSnapshot) -> SIMD4<Float> {
        // A thin surface that lets light through (a lampshade) is lit through by its lights here; its emission
        // is the raster's stand-in for that (``SurfaceProperties/diffuseTransmission``).
        guard diffuseTransmission(for: material) <= 0 else { return .zero }
        let surface = surfaceProperties(for: material)
        let color = surface.colorEncoding.decodeToLinear(surface.emissionColor)
        return SIMD4<Float>(
            color.x,
            color.y,
            color.z,
            max(0, surface.emissionStrength)
        )
    }

    // Portal-backdrop triangles (lightingFlag == -1) reuse the PBR lanes the portal path never
    // reads. The layout is mirrored by the kernel-side accessors in PathTracerMaterial.h — keep the
    // two in lockstep:
    //   clearcoat                = layer0 uvTransform (offset.xy, scale.xy)
    //   sheen                    = layer1 uvTransform (offset.xy, scale.xy)
    //   anisotropy               = layer0 scroll.xy, opacity, has-texture
    //   transmission             = layer1 scroll.xy, opacity, has-texture
    //   attenuationAndSubsurface = projection (mode, up-axis index, up scale, uv scale)
    //   subsurfaceColorAndRadius = x = animation phase resolved at packing (manual phase, or 0 for
    //                              the renderer clock — the path tracer freezes backdrop animation
    //                              per accumulation), yzw = reserved
    //   textureSlots.xy          = layer0/layer1 atlas slots
    //   baseColorAndRoughness.rgb = linear fallback colour the layers composite over

    private static func portalLayer(_ material: RasterPortalBackdropMaterialSnapshot, _ index: Int) -> PortalBackdropLayer? {
        material.layers.indices.contains(index) ? material.layers[index] : nil
    }

    private static func portalLayerTransform(_ layer: PortalBackdropLayer?) -> SIMD4<Float> {
        guard let layer else { return SIMD4<Float>(0, 0, 1, 1) }
        return SIMD4<Float>(
            layer.uvTransform.offset.x,
            layer.uvTransform.offset.y,
            layer.uvTransform.scale.x,
            layer.uvTransform.scale.y
        )
    }

    private static func portalLayerScrollOpacity(
        _ layer: PortalBackdropLayer?,
        in slotsByReference: [TextureReference: Float]
    ) -> SIMD4<Float> {
        guard let layer else { return .zero }
        let hasTexture = textureSlot(for: layer.texture, in: slotsByReference) >= 0
        return SIMD4<Float>(
            layer.scrollVelocity.x,
            layer.scrollVelocity.y,
            max(0, min(1, layer.opacity)),
            hasTexture ? 1 : 0
        )
    }

    private static func clearcoatOptions(for material: RenderMaterialSnapshot) -> SIMD4<Float> {
        if case .portalBackdrop(let backdrop) = material {
            return portalLayerTransform(portalLayer(backdrop, 0))
        }
        let surface = surfaceProperties(for: material)
        return SIMD4<Float>(
            max(0, min(1, surface.clearcoat)),
            max(SurfaceProperties.minimumRoughness, min(1, surface.clearcoatRoughness)),
            0,
            0
        )
    }

    private static func sheenOptions(for material: RenderMaterialSnapshot) -> SIMD4<Float> {
        if case .portalBackdrop(let backdrop) = material {
            return portalLayerTransform(portalLayer(backdrop, 1))
        }
        let surface = surfaceProperties(for: material)
        let tint = surface.colorEncoding.decodeToLinear(surface.sheenTint)
        return SIMD4<Float>(
            tint.x,
            tint.y,
            tint.z,
            max(0, min(1, surface.sheen))
        )
    }

    private static func anisotropyOptions(
        for material: RenderMaterialSnapshot,
        textureSlotsByReference: [TextureReference: Float] = [:]
    ) -> SIMD4<Float> {
        if case .portalBackdrop(let backdrop) = material {
            return portalLayerScrollOpacity(portalLayer(backdrop, 0), in: textureSlotsByReference)
        }
        let surface = surfaceProperties(for: material)
        return SIMD4<Float>(
            max(0, min(1, surface.anisotropy)),
            surface.anisotropyRotation,
            max(SurfaceProperties.minimumRoughness, min(1, surface.sheenRoughness)),
            0
        )
    }

    private static func transmissionOptions(
        for material: RenderMaterialSnapshot,
        textureSlotsByReference: [TextureReference: Float] = [:]
    ) -> SIMD4<Float> {
        if case .portalBackdrop(let backdrop) = material {
            return portalLayerScrollOpacity(portalLayer(backdrop, 1), in: textureSlotsByReference)
        }
        let surface = surfaceProperties(for: material)
        return SIMD4<Float>(
            max(0, min(1, surface.transmission)),
            max(1, surface.ior),
            max(0, surface.thickness),
            surface.attenuationDistance
        )
    }

    private static func attenuationAndSubsurfaceOptions(for material: RenderMaterialSnapshot) -> SIMD4<Float> {
        if case .portalBackdrop(let backdrop) = material {
            let projection = backdrop.projection
            let parameters = projection.shaderParameters
            return SIMD4<Float>(projection.shaderValue, parameters.x, parameters.y, parameters.z)
        }
        let surface = surfaceProperties(for: material)
        let color = surface.colorEncoding.decodeToLinear(surface.attenuationColor)
        return SIMD4<Float>(color.x, color.y, color.z, max(0, min(1, surface.subsurface)))
    }

    private static func subsurfaceColorAndRadiusOptions(for material: RenderMaterialSnapshot) -> SIMD4<Float> {
        if case .portalBackdrop(let backdrop) = material {
            // The path tracer resolves the animation clock at packing: a manual phase carries over
            // (changing it is an explicit, bounded accumulation invalidation via the frame key);
            // the renderer clock renders at phase 0 so progressive accumulation never resets or
            // smears from wall-time scroll.
            let phase = backdrop.timeSource == .manual ? backdrop.animationPhase : 0
            return SIMD4<Float>(phase, 0, 0, 0)
        }
        let surface = surfaceProperties(for: material)
        let color = surface.colorEncoding.decodeToLinear(surface.subsurfaceColor)
        return SIMD4<Float>(color.x, color.y, color.z, max(0, surface.subsurfaceRadius))
    }

    /// The share of light a thin surface lets through (``SurfaceProperties/diffuseTransmission``); none for a
    /// portal backdrop, whose lanes carry its layers.
    private static func diffuseTransmission(for material: RenderMaterialSnapshot) -> Float {
        if case .portalBackdrop = material { return 0 }
        return max(0, min(1, surfaceProperties(for: material).diffuseTransmission))
    }

    private static var missingTextureSlots: SIMD4<Float> { SIMD4<Float>(repeating: -1) }

    private static func material(for triangle: RenderTriangle, in snapshot: SceneRenderSnapshot) -> RenderMaterialSnapshot {
        guard snapshot.items.indices.contains(triangle.geometryIndex) else {
            return triangle.material
        }

        return snapshot.items[triangle.geometryIndex].material
    }

    private static func textureReferences(for material: RenderTextureMaterialSnapshot) -> [TextureReference] {
        var references: [TextureReference] = [
            material.diffuseTexture,
            material.roughnessTexture,
            material.metallicTexture,
            material.ambientOcclusionTexture,
            material.occlusionRoughnessMetallicTexture,
            material.specularTexture,
            material.normalTexture,
            material.emissionTexture,
            material.displacementTexture,
            // Only atlased when the material actually alpha-tests, so an unused mask never spends
            // atlas bytes (the atlas is byte-budgeted).
            material.surface.opacityThreshold > 0 || material.surface.blendMode == .alphaBlend
                ? material.opacityTexture : nil,
            // Likewise the subsurface mask, only for a material that scatters.
            material.surface.subsurface > 0 ? material.subsurfaceTexture : nil
        ].compactMap { $0 }
        references.append(contentsOf: bakedLightingLayerReferences(for: material))
        return references
    }

    /// The baked-lighting layers the path tracer samples, in layer order. Layer 0 is `lightmapTexture`; a
    /// `nil` layer 0 disables the whole stack, which is exactly the raster contract.
    private static func bakedLightingLayerReferences(
        for material: RenderTextureMaterialSnapshot
    ) -> [TextureReference] {
        guard let layer0 = material.lightmapTexture, material.lightmapLayerCount > 0 else { return [] }
        var layers: [TextureReference] = [layer0]
        layers.append(contentsOf: material.lightmapLayerTextures)
        return Array(layers.prefix(material.lightmapLayerCount))
    }

    /// Atlas slots for baked-lighting layers 0…3 (`-1` when absent), and the active layer count.
    private static func bakedLightingSlots(
        for material: RenderMaterialSnapshot,
        in slotsByReference: [TextureReference: Float]
    ) -> (slots: SIMD4<Float>, count: Float) {
        guard case .texture(let texture) = material else {
            return (SIMD4<Float>(repeating: -1), 0)
        }
        let layers = bakedLightingLayerReferences(for: texture)
        guard !layers.isEmpty else { return (SIMD4<Float>(repeating: -1), 0) }
        var slots = SIMD4<Float>(repeating: -1)
        for (index, reference) in layers.enumerated() where index < 4 {
            slots[index] = slotsByReference[reference] ?? -1
        }
        return (slots, Float(min(layers.count, 4)))
    }

    private static func bakedLightingWeights(for material: RenderMaterialSnapshot) -> SIMD4<Float> {
        guard case .texture(let texture) = material else { return SIMD4<Float>(repeating: 1) }
        return texture.lightLayerWeights
    }

    private static func textureSlots(
        for material: RenderMaterialSnapshot,
        in slotsByReference: [TextureReference: Float]
    ) -> SIMD4<Float> {
        if case .portalBackdrop(let backdrop) = material {
            // Portal lane reuse: x/y are the backdrop layer atlas slots.
            return SIMD4<Float>(
                textureSlot(for: portalLayer(backdrop, 0)?.texture, in: slotsByReference),
                textureSlot(for: portalLayer(backdrop, 1)?.texture, in: slotsByReference),
                -1,
                -1
            )
        }
        guard case .texture(let material) = material else { return missingTextureSlots }
        return SIMD4<Float>(
            textureSlot(for: material.diffuseTexture, in: slotsByReference),
            textureSlot(for: material.roughnessTexture, in: slotsByReference),
            textureSlot(for: material.metallicTexture, in: slotsByReference),
            textureSlot(for: material.ambientOcclusionTexture, in: slotsByReference)
        )
    }

    private static func secondaryTextureSlots(
        for material: RenderMaterialSnapshot,
        in slotsByReference: [TextureReference: Float]
    ) -> SIMD4<Float> {
        guard case .texture(let material) = material else { return missingTextureSlots }
        return SIMD4<Float>(
            textureSlot(for: material.occlusionRoughnessMetallicTexture, in: slotsByReference),
            textureSlot(for: material.specularTexture, in: slotsByReference),
            textureSlot(for: material.normalTexture, in: slotsByReference),
            textureSlot(for: material.displacementTexture, in: slotsByReference)
        )
    }

    private static func tertiaryTextureSlots(
        for material: RenderMaterialSnapshot,
        in slotsByReference: [TextureReference: Float]
    ) -> SIMD4<Float> {
        guard case .texture(let material) = material else { return missingTextureSlots }
        return SIMD4<Float>(
            textureSlot(for: material.emissionTexture, in: slotsByReference),
            // Dedicated alpha-cutout mask; -1 means the cutout reads the base-colour texture's alpha
            // (`pt_cutout_rejects`). Previously an unused lane, so the record layout is unchanged.
            material.surface.opacityThreshold > 0 || material.surface.blendMode == .alphaBlend
                ? textureSlot(for: material.opacityTexture, in: slotsByReference)
                : -1,
            // Subsurface mask (red channel weights the scalar subsurface amount); -1 = uniform.
            // Previously an unused lane, so the record layout is unchanged.
            material.surface.subsurface > 0
                ? textureSlot(for: material.subsurfaceTexture, in: slotsByReference)
                : -1,
            -1
        )
    }

    static func textureSlotsByReference(_ references: [TextureReference]) -> [TextureReference: Float] {
        Dictionary(uniqueKeysWithValues: references.enumerated().map { index, reference in
            (reference, Float(index))
        })
    }

    /// The atlas slot a material binding should sample. An animated reference resolves to its currently
    /// selected frame — every frame is packed, so advancing the animation moves this slot instead of
    /// re-uploading a tile.
    private static func textureSlot(for reference: TextureReference?, in slotsByReference: [TextureReference: Float]) -> Float {
        guard let reference,
              let slot = slotsByReference[reference.resolvedFrame] else {
            return -1
        }
        return slot
    }

    private static func textureFactors(for material: RenderMaterialSnapshot) -> SIMD4<Float> {
        guard case .texture(let material) = material else {
            return SIMD4<Float>(1, 1, 1, 0)
        }
        return SIMD4<Float>(
            material.textureFactors.roughness,
            material.textureFactors.metallic,
            material.textureFactors.ambientOcclusionStrength,
            material.textureFactors.displacementScale
        )
    }

    private static func lightingEnabled(for material: RenderMaterialSnapshot) -> Bool {
        switch material {
        case .basic(let material): return material.lightingEnabled
        case .grid(let material): return material.lightingEnabled
        case .texture(let material): return material.lightingEnabled
        case .portalBackdrop: return false
        case .fallback: return true
        }
    }

    /// `normalAndLighting.w` for the GPU triangle: 1 lit, 0 unlit, and -1 marks a portal-backdrop
    /// surface (an unlit backdrop whose radiance the kernel evaluates from the projected, animated
    /// layers instead of the base colour — see `preview_portal_backdrop_radiance`).
    private static func lightingFlag(for material: RenderMaterialSnapshot) -> Float {
        if case .portalBackdrop = material { return -1 }
        return lightingEnabled(for: material) ? 1 : 0
    }

    private static func isEmissive(_ material: RenderMaterialSnapshot) -> Bool {
        switch material {
        case .basic(let material): return material.isEmissive
        case .grid, .texture, .portalBackdrop, .fallback: return false
        }
    }

    private static func surfaceProperties(for material: RenderMaterialSnapshot) -> SurfaceProperties {
        switch material {
        case .basic(let material): return material.surface
        case .grid(let material): return material.surface
        case .texture(let material): return material.surface
        case .portalBackdrop(let material):
            // The fallback colour doubles as the backdrop base the kernel composites layers over.
            return SurfaceProperties(
                baseColor: material.fallbackColor,
                colorEncoding: material.colorEncoding,
                roughness: 1,
                metallic: 0,
                specularStrength: 0
            )
        case .fallback:
            return SurfaceProperties(
                baseColor: Vector3(0.78, 0.80, 0.84),
                colorEncoding: .linear,
                roughness: 0.5,
                metallic: 0,
                specularStrength: 0.5
            )
        }
    }

    private static func backgroundUniforms(for background: SceneBackground) -> (zenith: SIMD4<Float>, horizon: SIMD4<Float>, ground: SIMD4<Float>) {
        switch background {
        case .rendererDefault:
            let color = SIMD4<Float>(0.07, 0.07, 0.09, 0)
            return (color, color, color)
        case .color(let color, let encoding):
            let linear = encoding.decodeToLinear(color)
            let packed = SIMD4<Float>(linear.x, linear.y, linear.z, 0)
            return (packed, packed, packed)
        case .proceduralSky(let sky):
            let zenith = sky.colorEncoding.decodeToLinear(sky.zenithColor)
            let horizon = sky.colorEncoding.decodeToLinear(sky.horizonColor)
            let ground = sky.colorEncoding.decodeToLinear(sky.groundColor)
            return (
                SIMD4<Float>(zenith.x, zenith.y, zenith.z, 1),
                SIMD4<Float>(horizon.x, horizon.y, horizon.z, 0),
                SIMD4<Float>(ground.x, ground.y, ground.z, 0)
            )
        case .cubemap:
            // Cubemap environments reach the path tracer through the environment-texture path; this
            // gradient triple is only the procedural fallback, so use a neutral tone.
            let color = SIMD4<Float>(0.07, 0.07, 0.09, 0)
            return (color, color, color)
        }
    }
}

private extension GPUPathTracerBVHNode {
    static let empty = GPUPathTracerBVHNode(
        boundsMin: .zero,
        boundsMax: .zero,
        data: SIMD4<UInt32>(UInt32.max, UInt32.max, 0, 0)
    )
}

extension GPUPathTracerTriangle {
    /// A slot that carries no geometry. Used to keep primitive-ordered attribute arrays aligned with the
    /// acceleration builder's instance offsets when a triangle cannot be built.
    static let empty = GPUPathTracerTriangle(
        v0: .zero,
        v1: .zero,
        v2: .zero,
        normalAndLighting: .zero,
        baseColorAndRoughness: .zero,
        material: SIMD4<Float>(0, 0, 0, -1),
        emissionColorAndStrength: .zero,
        clearcoat: .zero,
        sheen: .zero,
        anisotropy: .zero,
        uv0uv1: .zero,
        uv2AndTexture: SIMD4<Float>(0, 0, -1, 0),
        textureSlots: SIMD4<Float>(repeating: -1),
        textureSlots2: SIMD4<Float>(repeating: -1),
        textureSlots3: SIMD4<Float>(repeating: -1),
        textureFactors: SIMD4<Float>(1, 1, 1, 0),
        transmission: SIMD4<Float>(0, 1.5, 0, .infinity),
        attenuationAndSubsurface: SIMD4<Float>(1, 1, 1, 0),
        subsurfaceColorAndRadius: SIMD4<Float>(1, 1, 1, 0),
        motionRow0: SIMD4<Float>(1, 0, 0, 0),
        motionRow1: SIMD4<Float>(0, 1, 0, 0),
        motionRow2: SIMD4<Float>(0, 0, 1, 0),
        lightmapUV01: .zero,
        lightmapUV2AndCount: .zero,
        lightmapSlots: SIMD4<Float>(repeating: -1),
        lightLayerWeights: SIMD4<Float>(repeating: 1),
        vertexNormal0: .zero,
        vertexNormal1: .zero,
        vertexNormal2: .zero,
        vertexTangents: .zero
    )
}

private func transform(_ point: Vector3, by matrix: Matrix4x4) -> Vector3 {
    let transformed = matrix * Vector4(point.x, point.y, point.z, 1)
    return Vector3(transformed.x, transformed.y, transformed.z)
}

private func transformedUV(_ uv: Vector2, material: RenderMaterialSnapshot) -> Vector2 {
    guard case .texture(let material) = material else { return uv }
    return Vector2(
        uv.x * material.uvTransform.scale.x + material.uvTransform.offset.x,
        uv.y * material.uvTransform.scale.y + material.uvTransform.offset.y
    )
}

/// Applies an already-resolved UV transform, so a per-item pack loop does not re-switch over the
/// material enum for every vertex. The identity transform `(scale 1, offset 0)` reproduces the
/// non-texture case exactly.
private func transformedUV(
    _ uv: Vector2,
    transform: (scale: SIMD2<Float>, offset: SIMD2<Float>)
) -> Vector2 {
    Vector2(
        uv.x * transform.scale.x + transform.offset.x,
        uv.y * transform.scale.y + transform.offset.y
    )
}

extension MetalPathTracerPass {
    /// The host's environment cube and the intensity it is shown and gathered at. Unchecked `Sendable`: the
    /// tracer only reads the texture, which the environment coordinator never writes once loaded.
    struct EnvironmentCube: @unchecked Sendable {
        var texture: MTLTexture
        var intensity: Float
    }

    /// An ``EnvironmentCube`` by identity, for the accumulation key.
    struct EnvironmentCubeKey: Equatable {
        var texture: ObjectIdentifier
        var intensity: Float

        init(_ cube: EnvironmentCube) {
            texture = ObjectIdentifier(cube.texture)
            intensity = cube.intensity
        }
    }
}

private extension GPUPathTracerTriangle {
    /// Panels have no baked light layers or PBR map factors. Store the three corners in
    /// their place so an ordinary triangle pays no additional storage or bandwidth.
    mutating func setPanelCoordinates(_ a: Vector3, _ b: Vector3, _ c: Vector3) {
        lightmapSlots = SIMD4(a.x, a.y, a.z, 0)
        lightLayerWeights = SIMD4(b.x, b.y, b.z, 0)
        textureFactors = SIMD4(c.x, c.y, c.z, 0)
    }
}
