import MetalKit
import os
import simd

/// Owns the forward pass's pipeline/depth/sampler state objects and the shader-material pipeline
/// registry: the `configureCore`/`configureView` builds, the lazily built format-matched variants
/// (reduced-target transparent, section-cut cap), and the placeholder textures that satisfy the
/// forward shader's fixed bind slots when a real resource is absent (extracted from
/// `MetalForwardRenderPass`).
///
/// `@unchecked Sendable` under the same discipline as `MetalForwardRenderPass`: configuration runs
/// on the main actor before encoding starts; the lazy pipeline/texture builds happen on the frame
/// encoding path (main thread or render worker, never both concurrently for one frame).
final class MetalForwardPipelineStore: @unchecked Sendable {
    private let device: MTLDevice
    private(set) var defaultLibrary: MTLLibrary?
    private(set) var colorPixelFormat: MTLPixelFormat = .invalid
    private(set) var depthPixelFormat: MTLPixelFormat = .invalid

    private(set) var pipeline: MTLRenderPipelineState?
    private(set) var multisamplePipeline: MTLRenderPipelineState?
    private(set) var transparentPipeline: MTLRenderPipelineState?
    private(set) var transparentMultisamplePipeline: MTLRenderPipelineState?
    private(set) var transparentWeightedOITPipeline: MTLRenderPipelineState?
    /// Stock alpha-blend transparent pipeline built for the reduced-resolution side
    /// target's pixel format (RGBA16Float HDR), distinct from `transparentPipeline`, which is built
    /// for the drawable format (BGRA8Unorm_sRGB in the live viewport). Lazily built and cached on
    /// first reduced pass; rebuilt if the reduced target's format changes. Single sample, no OIT — the
    /// reduced pass always encodes `usesWeightedOIT: false` at sampleCount 1.
    private var reducedTargetTransparentPipelines: [FormatVariantKey: MTLRenderPipelineState] = [:]
    /// HDR ordering: format-matched variants of every stock pipeline that renders into the scene
    /// color while the HDR scene-color path is active (TAA/SSGI — the transient is then
    /// `rgba16Float`, not the drawable format these instance pipelines were built for). Lazily built
    /// on the first HDR frame and cached per `(colorFormat, sampleCount)`; the display-referred path
    /// never builds them, keeping the default frame allocation-identical.
    ///
    /// The sample count joined the key when HDR ordering was decoupled from TAA: with
    /// ``RendererHDROrderingMode/always`` the HDR scene color can be the *resolve* target of an MSAA
    /// forward pass, so every writer needs a variant matched to both the format and the pass's sample
    /// count. Every pre-existing caller passes `sampleCount: 1` (the default), so their cache entries
    /// and built pipelines are unchanged.
    ///
    /// Keyed maps rather than one slot each: a host that interleaves live MSAA frames with offscreen
    /// stills asks for `(rgba16Float, 4)` and `(rgba16Float, 1)` alternately, and a single-slot cache
    /// would rebuild a pipeline on every switch. The set of live keys is tiny and bounded by the
    /// formats/sample counts a renderer actually targets.
    private var formatMatchedOpaquePipelines: [FormatVariantKey: MTLRenderPipelineState] = [:]
    private var formatMatchedSkyboxPipelines: [FormatVariantKey: MTLRenderPipelineState] = [:]
    private var formatMatchedGridPlanePipelines: [FormatVariantKey: MTLRenderPipelineState] = [:]
    private var formatMatchedLightVisualPipelines: [FormatVariantKey: MTLRenderPipelineState] = [:]
    private var formatMatchedSingleSampleLightVisualPipeline: MTLRenderPipelineState?
    private var formatMatchedSingleSampleLightVisualPipelineColorFormat: MTLPixelFormat = .invalid
    /// Section-cut cap pipeline (`v_clip_cap`/`f_clip_cap`), lazily built the first time a frame has a
    /// clip plane and cached per `(colorFormat, depthFormat, sampleCount)` so the same target reuses
    /// it. Clip-free scenes never build it, keeping the default path allocation-identical.
    private var clipCapPipelineState: MTLRenderPipelineState?
    private var clipCapPipelineKey: ClipCapPipelineKey?

    private struct ClipCapPipelineKey: Equatable {
        var colorFormat: MTLPixelFormat
        var depthFormat: MTLPixelFormat
        var sampleCount: Int
    }

    /// Cache key for the lazily built format-matched stock pipelines: the render target's colour
    /// format plus the pass's raster sample count (both must match the framebuffer, or Metal rejects
    /// the bind).
    private struct FormatVariantKey: Hashable {
        var colorFormat: MTLPixelFormat
        var sampleCount: Int
        var writesCoverage = false
    }

    private(set) var viewportGridPlanePipeline: MTLRenderPipelineState?
    private(set) var singleSampleViewportGridPlanePipeline: MTLRenderPipelineState?
    private(set) var skyboxPipeline: MTLRenderPipelineState?
    /// The sample count `skyboxPipeline` was built for: 1 headless, the view's MSAA count once a view is attached.
    private(set) var skyboxPipelineSampleCount = 1
    private(set) var lightVisualPipeline: MTLRenderPipelineState?
    /// A guaranteed single-sample light-visual pipeline. `lightVisualPipeline` carries the on-screen
    /// view's MSAA sample count once a view is attached (`configureView`), so binding it into the
    /// single-sample offscreen still encoder asserts on a sample-count mismatch. The offscreen path
    /// uses this variant instead — mirroring `singleSampleViewportGridPlanePipeline`.
    private(set) var singleSampleLightVisualPipeline: MTLRenderPipelineState?
    private(set) var depthState: MTLDepthStencilState?
    private(set) var depthReadOnlyState: MTLDepthStencilState?
    private(set) var depthAlwaysReadOnlyState: MTLDepthStencilState?
    private(set) var defaultSamplerState: MTLSamplerState?
    /// Sampler slot 0 for materials that ask for `MaterialTextureFiltering.nearest`.
    private(set) var nearestSamplerState: MTLSamplerState?
    /// Sampler slot 0 for materials that ask for `MaterialTextureFiltering.bilinear`.
    private(set) var bilinearSamplerState: MTLSamplerState?
    private(set) var shadowSamplerState: MTLSamplerState?

    private let shaderMaterialRegistry = MetalShaderMaterialRegistry()

    private var dummyEnvironmentTexture: MTLTexture?
    private var dummyEnvironmentCubeTexture: MTLTexture?
    private var dummyPointShadowCubeArray: MTLTexture?
    private var dummySpotShadowArray: MTLTexture?
    private var dummySceneDepth: MTLTexture?
    /// The opaque depth copied for shader materials (`texture(32)`), reused while its size and format
    /// hold; never allocated by a frame that does not need it.
    private var sceneDepthCopy: MTLTexture?
    private var dummyRTShadowMaskArray: MTLTexture?
    private var dummySSGITexture: MTLTexture?
    private var dummyVolumeTexture: MTLTexture?

    /// Baked LTC (Linearly Transformed Cosines) fit tables for analytic area lights. Loaded once
    /// on first use and reused for the store's lifetime; `nil` if the assets are missing (area lights
    /// then contribute nothing, byte-identical to a scene without `.area` lights).
    private var ltcTablesLoaded = false
    private var cachedLTCTables: LTCLightTables?

    /// What a stock `f_main` pipeline was built for, so its twins can be built: the opaque one's that
    /// cannot discard (``nonDiscardingTwin(of:)``), the alpha-blend one's that adds
    /// (``additiveTwin(of:)``).
    private struct ForwardTarget: Hashable {
        var colorFormat: MTLPixelFormat
        var depthFormat: MTLPixelFormat
        var sampleCount: Int
    }
    /// The opaque forward pipelines this store built, by identity, with their targets.
    private var opaqueTargets: [ObjectIdentifier: ForwardTarget] = [:]
    private var nonDiscardingTwins: [ForwardTarget: MTLRenderPipelineState] = [:]
    /// The alpha-blend (`f_main`, source-over) pipelines this store built, by identity, with their
    /// targets, and their additive twins (see ``additiveTwin(of:)``).
    private var transparentTargets: [ObjectIdentifier: ForwardTarget] = [:]
    private var additiveTwins: [ForwardTarget: MTLRenderPipelineState] = [:]

    init(device: MTLDevice) {
        self.device = device
    }

    /// Remembers what an opaque forward pipeline was built for.
    private func registerOpaque(_ pipeline: MTLRenderPipelineState?, colorFormat: MTLPixelFormat,
                                depthFormat: MTLPixelFormat, sampleCount: Int) {
        guard let pipeline else { return }
        opaqueTargets[ObjectIdentifier(pipeline)] = ForwardTarget(
            colorFormat: colorFormat, depthFormat: depthFormat, sampleCount: max(1, sampleCount))
    }

    /// The twin of an opaque forward pipeline this store built whose fragment function cannot discard
    /// (`kForwardOpaqueNoDiscard`): same targets, same shading, but the GPU's hidden-surface removal
    /// stays on for it. Built on first use and cached; `nil` for any other pipeline.
    func nonDiscardingTwin(of pipeline: MTLRenderPipelineState) -> MTLRenderPipelineState? {
        guard let target = opaqueTargets[ObjectIdentifier(pipeline)] else { return nil }
        if let cached = nonDiscardingTwins[target] { return cached }
        guard let library = defaultLibrary,
              let twin = try? MetalPipelineFactory.makeForwardPipelineState(
                  device: device, library: library, colorPixelFormat: target.colorFormat,
                  depthPixelFormat: target.depthFormat, sampleCount: target.sampleCount, mayDiscard: false)
        else { return nil }
        nonDiscardingTwins[target] = twin
        return twin
    }

    /// The most specialized pipelines kept. A frame's feature set comes from its lights, settings and
    /// materials, so a session sees a handful; past the limit the general twin draws.
    private static let maximumSpecializedPipelines = 24
    /// What a specialized pipeline was built for.
    private struct SpecializedKey: Hashable {
        var target: ForwardTarget
        var features: ForwardFeatures
    }
    private struct SpecializedPipelines: Sendable {
        var ready: [SpecializedKey: SpecializedForwardPipeline] = [:]
        var building: Set<SpecializedKey> = []
        var failed: Set<SpecializedKey> = []
    }
    /// Written by the background builds, read on the encoding path.
    private let specialized = OSAllocatedUnfairLock(initialState: SpecializedPipelines())

    /// Specialized pipelines ready to draw.
    var specializedPipelineCount: Int { specialized.withLock { $0.ready.count } }

    /// The twin of an opaque forward pipeline that cannot discard and shades only `features` (see
    /// ``ForwardFeatures``). It is built in the background on first use: until it lands, and for feature
    /// sets past the limit, the general twin draws, which shades a superset, so the picture never waits
    /// or changes. `nil` where ``nonDiscardingTwin(of:)`` is.
    func specializedTwin(of pipeline: MTLRenderPipelineState,
                         features: ForwardFeatures) -> SpecializedForwardPipeline? {
        guard let target = opaqueTargets[ObjectIdentifier(pipeline)] else { return nil }
        guard let twin = nonDiscardingTwin(of: pipeline) else { return nil }

        let general = SpecializedForwardPipeline(state: twin, bindingUsage: .all)
        guard features != .all, let library = defaultLibrary else { return general }

        let key = SpecializedKey(target: target, features: features)
        let (ready, startsBuild) = specialized.withLock { state -> (SpecializedForwardPipeline?, Bool) in
            if let ready = state.ready[key] { return (ready, false) }
            let starts = state.ready.count + state.building.count < Self.maximumSpecializedPipelines
                && !state.failed.contains(key) && state.building.insert(key).inserted
            return (nil, starts)
        }
        if let ready { return ready }

        if startsBuild {
            let device = device
            let specialized = specialized
            DispatchQueue.global(qos: .userInitiated).async {
                let built = try? MetalPipelineFactory.makeSpecializedForwardPipeline(
                    device: device, library: library, colorPixelFormat: target.colorFormat,
                    depthPixelFormat: target.depthFormat, sampleCount: target.sampleCount, features: features)
                specialized.withLock { state in
                    state.building.remove(key)
                    if let built { state.ready[key] = built } else { state.failed.insert(key) }
                }
            }
        }
        return general
    }

    /// Remembers what an alpha-blend forward pipeline was built for.
    private func registerTransparent(_ pipeline: MTLRenderPipelineState?, colorFormat: MTLPixelFormat,
                                     depthFormat: MTLPixelFormat, sampleCount: Int) {
        guard let pipeline else { return }
        transparentTargets[ObjectIdentifier(pipeline)] = ForwardTarget(
            colorFormat: colorFormat, depthFormat: depthFormat, sampleCount: max(1, sampleCount))
    }

    /// The twin of an alpha-blend forward pipeline this store built that adds instead
    /// (`SurfaceBlendMode.additive`): same targets and shading, blend one × coverage onto the target.
    /// Built on first use and cached, so a scene without additive surfaces never builds one; `nil` for
    /// any other pipeline.
    func additiveTwin(of pipeline: MTLRenderPipelineState) -> MTLRenderPipelineState? {
        guard let target = transparentTargets[ObjectIdentifier(pipeline)] else { return nil }
        if let cached = additiveTwins[target] { return cached }
        guard let library = defaultLibrary,
              let twin = try? MetalPipelineFactory.makeForwardPipelineState(
                  device: device, library: library, colorPixelFormat: target.colorFormat,
                  depthPixelFormat: target.depthFormat, sampleCount: target.sampleCount,
                  isBlendingEnabled: true, isAdditive: true)
        else { return nil }
        additiveTwins[target] = twin
        return twin
    }

    var isReady: Bool { pipeline != nil }
    var hasMultisamplePipeline: Bool { multisamplePipeline != nil }

    func pipelineForRenderPass(useMSAA: Bool) -> MTLRenderPipelineState? {
        useMSAA ? (multisamplePipeline ?? pipeline) : pipeline
    }

    func transparentPipelineForRenderPass(useMSAA: Bool) -> MTLRenderPipelineState? {
        useMSAA ? (transparentMultisamplePipeline ?? transparentPipeline) : transparentPipeline
    }

    /// The stock alpha-blend transparent pipeline for the reduced-resolution side target.
    ///
    /// The reduced pass renders into an HDR side target (`RGBA16Float`) whose format differs from the
    /// drawable format the instance's `transparentPipeline` was built for (`BGRA8Unorm_sRGB` in the
    /// live viewport), so binding `transparentPipeline` there trips Metal's pipeline/framebuffer
    /// format validation. Only scene draws may reuse `transparentPipeline` at a matching format. A side target
    /// needs its own variant to accumulate coverage even when both targets are HDR.
    /// Otherwise a format-matching variant is lazily built and cached, rebuilt only if the target
    /// format changes. Single sample, no OIT — the reduced pass encodes `usesWeightedOIT: false` at
    /// sampleCount 1. `sampleCount > 1` builds an MSAA variant for the HDR-ordering-under-MSAA path
    /// (`RendererHDROrderingMode.always`), where the inline transparent layer renders into the
    /// multisampled HDR colour attachment.
    func reducedTargetTransparentPipeline(
        colorFormat: MTLPixelFormat,
        sampleCount: Int = 1,
        writesCoverage: Bool = false
    ) -> MTLRenderPipelineState? {
        guard writesCoverage || colorFormat != colorPixelFormat || sampleCount != 1 else { return transparentPipeline }
        let key = FormatVariantKey(colorFormat: colorFormat, sampleCount: max(1, sampleCount),
                                   writesCoverage: writesCoverage)
        if let cached = reducedTargetTransparentPipelines[key] { return cached }
        guard let library = defaultLibrary else { return nil }
        guard let pipeline = try? MetalPipelineFactory.makeForwardPipelineState(
            device: device,
            library: library,
            colorPixelFormat: key.colorFormat,
            depthPixelFormat: depthPixelFormat,
            sampleCount: key.sampleCount,
            isBlendingEnabled: true, writesCoverage: writesCoverage
        ) else {
            return nil
        }
        registerTransparent(pipeline, colorFormat: key.colorFormat, depthFormat: depthPixelFormat,
                            sampleCount: key.sampleCount)
        reducedTargetTransparentPipelines[key] = pipeline
        return pipeline
    }

    /// HDR ordering: the stock **opaque** forward pipeline matched to `colorFormat` and
    /// `sampleCount`. Returns the instance pipeline unchanged when the format already matches at
    /// single sample (the pre-existing contract); otherwise lazily builds and caches the variant.
    func formatMatchedOpaquePipeline(
        colorFormat: MTLPixelFormat,
        sampleCount: Int = 1
    ) -> MTLRenderPipelineState? {
        guard colorFormat != colorPixelFormat || sampleCount != 1 else { return pipeline }
        let key = FormatVariantKey(colorFormat: colorFormat, sampleCount: max(1, sampleCount))
        if let cached = formatMatchedOpaquePipelines[key] { return cached }
        guard let library = defaultLibrary,
              let variant = try? MetalPipelineFactory.makeForwardPipelineState(
                  device: device,
                  library: library,
                  colorPixelFormat: key.colorFormat,
                  depthPixelFormat: depthPixelFormat == .invalid ? .depth32Float : depthPixelFormat,
                  sampleCount: key.sampleCount
              ) else {
            return nil
        }
        formatMatchedOpaquePipelines[key] = variant
        registerOpaque(variant, colorFormat: key.colorFormat,
                       depthFormat: depthPixelFormat == .invalid ? .depth32Float : depthPixelFormat,
                       sampleCount: key.sampleCount)
        return variant
    }

    /// The skybox pipeline matched to `colorFormat`/`sampleCount`: the HDR scene colour (HDR ordering), or a
    /// single-sample still while the instance pipeline carries an attached view's MSAA count. Same
    /// lazily-built-and-cached policy as ``formatMatchedOpaquePipeline(colorFormat:sampleCount:)``.
    func formatMatchedSkyboxPipeline(
        colorFormat: MTLPixelFormat,
        sampleCount: Int = 1
    ) -> MTLRenderPipelineState? {
        guard colorFormat != colorPixelFormat || max(1, sampleCount) != skyboxPipelineSampleCount else {
            return skyboxPipeline
        }
        let key = FormatVariantKey(colorFormat: colorFormat, sampleCount: max(1, sampleCount))
        if let cached = formatMatchedSkyboxPipelines[key] { return cached }
        guard let library = defaultLibrary,
              let variant = try? MetalPipelineFactory.makeSkyboxPipelineState(
                  device: device,
                  library: library,
                  colorPixelFormat: key.colorFormat,
                  depthPixelFormat: depthPixelFormat == .invalid ? .depth32Float : depthPixelFormat,
                  sampleCount: key.sampleCount
              ) else {
            return nil
        }
        formatMatchedSkyboxPipelines[key] = variant
        return variant
    }

    /// HDR ordering: the viewport-grid-plane pipeline matched to `colorFormat`/`sampleCount`.
    /// Same lazily-built-and-cached policy as ``formatMatchedOpaquePipeline(colorFormat:sampleCount:)``.
    func formatMatchedGridPlanePipeline(
        colorFormat: MTLPixelFormat,
        sampleCount: Int = 1
    ) -> MTLRenderPipelineState? {
        guard colorFormat != colorPixelFormat || sampleCount != 1 else { return viewportGridPlanePipeline }
        let key = FormatVariantKey(colorFormat: colorFormat, sampleCount: max(1, sampleCount))
        if let cached = formatMatchedGridPlanePipelines[key] { return cached }
        guard let library = defaultLibrary,
              let variant = try? MetalPipelineFactory.makeViewportGridPlanePipelineState(
                  device: device,
                  library: library,
                  colorPixelFormat: key.colorFormat,
                  depthPixelFormat: depthPixelFormat == .invalid ? .depth32Float : depthPixelFormat,
                  sampleCount: key.sampleCount
              ) else {
            return nil
        }
        formatMatchedGridPlanePipelines[key] = variant
        return variant
    }

    /// HDR ordering: the light-visual pipeline matched to `colorFormat`/`sampleCount`.
    /// Same lazily-built-and-cached policy as ``formatMatchedOpaquePipeline(colorFormat:sampleCount:)``.
    func formatMatchedLightVisualPipeline(
        colorFormat: MTLPixelFormat,
        sampleCount: Int = 1
    ) -> MTLRenderPipelineState? {
        guard colorFormat != colorPixelFormat || sampleCount != 1 else { return lightVisualPipeline }
        let key = FormatVariantKey(colorFormat: colorFormat, sampleCount: max(1, sampleCount))
        if let cached = formatMatchedLightVisualPipelines[key] { return cached }
        guard let library = defaultLibrary,
              let variant = try? MetalPipelineFactory.makeLightVisualPipelineState(
                  device: device,
                  library: library,
                  colorPixelFormat: key.colorFormat,
                  depthPixelFormat: depthPixelFormat == .invalid ? .depth32Float : depthPixelFormat,
                  sampleCount: key.sampleCount
              ) else {
            return nil
        }
        formatMatchedLightVisualPipelines[key] = variant
        return variant
    }

    /// The single-sample light-visual pipeline matched to `colorFormat` — the offscreen still path's
    /// counterpart to ``formatMatchedLightVisualPipeline(colorFormat:)``. `nil` (or a format equal to
    /// the configured one) returns the stored single-sample pipeline; a distinct format builds and
    /// caches a single-sample variant. Never returns an MSAA pipeline, so it is always safe to bind
    /// into the single-sample offscreen encoder.
    func singleSampleLightVisualPipeline(colorFormat: MTLPixelFormat?) -> MTLRenderPipelineState? {
        guard let colorFormat, colorFormat != colorPixelFormat else { return singleSampleLightVisualPipeline }
        if let cached = formatMatchedSingleSampleLightVisualPipeline,
           formatMatchedSingleSampleLightVisualPipelineColorFormat == colorFormat {
            return cached
        }
        guard let library = defaultLibrary,
              let variant = try? MetalPipelineFactory.makeLightVisualPipelineState(
                  device: device,
                  library: library,
                  colorPixelFormat: colorFormat,
                  depthPixelFormat: depthPixelFormat == .invalid ? .depth32Float : depthPixelFormat,
                  sampleCount: 1
              ) else {
            return nil
        }
        formatMatchedSingleSampleLightVisualPipeline = variant
        formatMatchedSingleSampleLightVisualPipelineColorFormat = colorFormat
        return variant
    }

    /// Returns (lazily building) the cap pipeline matched to the target format and sample count.
    /// Built only when a clip plane is present, so clip-free scenes never allocate it.
    /// `colorFormat` overrides the instance format for the HDR scene-color path; `nil` (every
    /// display-referred caller) keeps the configured format.
    func clipCapPipeline(sampleCount: Int, colorFormat: MTLPixelFormat? = nil) -> MTLRenderPipelineState? {
        guard let defaultLibrary else { return nil }
        let key = ClipCapPipelineKey(
            colorFormat: colorFormat ?? colorPixelFormat,
            depthFormat: depthPixelFormat == .invalid ? .depth32Float : depthPixelFormat,
            sampleCount: sampleCount
        )
        if let clipCapPipelineState, clipCapPipelineKey == key { return clipCapPipelineState }
        let pipeline = try? MetalPipelineFactory.makeClipCapPipelineState(
            device: device,
            library: defaultLibrary,
            colorPixelFormat: key.colorFormat,
            depthPixelFormat: key.depthFormat,
            sampleCount: key.sampleCount
        )
        clipCapPipelineState = pipeline
        clipCapPipelineKey = pipeline == nil ? nil : key
        return pipeline
    }

    func configureCore(library: MTLLibrary, colorPixelFormat: MTLPixelFormat) throws {
        defaultLibrary = library
        self.colorPixelFormat = colorPixelFormat
        depthPixelFormat = .depth32Float
        pipeline = try MetalPipelineFactory.makeForwardPipelineState(
            device: device,
            library: library,
            colorPixelFormat: colorPixelFormat,
            depthPixelFormat: .depth32Float
        )
        registerOpaque(pipeline, colorFormat: colorPixelFormat, depthFormat: .depth32Float,
                       sampleCount: 1)
        transparentPipeline = try MetalPipelineFactory.makeForwardPipelineState(
            device: device,
            library: library,
            colorPixelFormat: colorPixelFormat,
            depthPixelFormat: .depth32Float,
            isBlendingEnabled: true
        )
        registerTransparent(transparentPipeline, colorFormat: colorPixelFormat,
                            depthFormat: .depth32Float, sampleCount: 1)
        transparentWeightedOITPipeline = try MetalPipelineFactory.makeForwardWeightedOITPipelineState(
            device: device,
            library: library,
            depthPixelFormat: .depth32Float
        )
        skyboxPipeline = try MetalPipelineFactory.makeSkyboxPipelineState(
            device: device,
            library: library,
            colorPixelFormat: colorPixelFormat,
            depthPixelFormat: .depth32Float
        )
        skyboxPipelineSampleCount = 1
        lightVisualPipeline = try MetalPipelineFactory.makeLightVisualPipelineState(
            device: device,
            library: library,
            colorPixelFormat: colorPixelFormat,
            depthPixelFormat: .depth32Float
        )
        // Core (headless) config is already single-sample, so the single-sample variant is the same
        // pipeline; a later `configureView` replaces the MSAA `lightVisualPipeline` but keeps this one.
        singleSampleLightVisualPipeline = lightVisualPipeline
        depthState = MetalPipelineFactory.makeDepthState(device: device)
        depthReadOnlyState = MetalPipelineFactory.makeDepthReadOnlyState(device: device)
        depthAlwaysReadOnlyState = MetalPipelineFactory.makeDepthAlwaysReadOnlyState(device: device)
        defaultSamplerState = MetalPipelineFactory.makeDefaultSamplerState(device: device)
        nearestSamplerState = MetalPipelineFactory.makeNearestSamplerState(device: device)
        bilinearSamplerState = MetalPipelineFactory.makeBilinearSamplerState(device: device)
        shadowSamplerState = MetalPipelineFactory.makeShadowSamplerState(device: device)
    }

    func configureView(library: MTLLibrary, formats: MetalViewFormats) throws {
        let sampleCount = formats.sampleCount
        defaultLibrary = library
        colorPixelFormat = formats.colorPixelFormat
        depthPixelFormat = formats.depthStencilPixelFormat
        multisamplePipeline = sampleCount > 1
            ? try MetalPipelineFactory.makeForwardPipelineState(device: device, library: library, formats: formats)
            : nil
        registerOpaque(multisamplePipeline, colorFormat: formats.colorPixelFormat,
                       depthFormat: formats.depthStencilPixelFormat, sampleCount: formats.sampleCount)
        transparentMultisamplePipeline = sampleCount > 1
            ? try MetalPipelineFactory.makeForwardPipelineState(
                device: device,
                library: library,
                colorPixelFormat: formats.colorPixelFormat,
                depthPixelFormat: formats.depthStencilPixelFormat,
                sampleCount: sampleCount,
                isBlendingEnabled: true
            )
            : nil
        registerTransparent(transparentMultisamplePipeline, colorFormat: formats.colorPixelFormat,
                            depthFormat: formats.depthStencilPixelFormat, sampleCount: sampleCount)
        viewportGridPlanePipeline = try MetalPipelineFactory.makeViewportGridPlanePipelineState(
            device: device,
            library: library,
            formats: formats
        )
        singleSampleViewportGridPlanePipeline = try MetalPipelineFactory.makeViewportGridPlanePipelineState(
            device: device,
            library: library,
            formats: formats,
            sampleCount: 1
        )
        skyboxPipeline = try MetalPipelineFactory.makeSkyboxPipelineState(device: device, library: library, formats: formats)
        skyboxPipelineSampleCount = formats.sampleCount
        lightVisualPipeline = try MetalPipelineFactory.makeLightVisualPipelineState(
            device: device,
            library: library,
            colorPixelFormat: formats.colorPixelFormat,
            depthPixelFormat: formats.depthStencilPixelFormat,
            sampleCount: sampleCount
        )
        // Always keep a single-sample variant so the offscreen still path (which never uses MSAA) has
        // a format+sample-count-matched pipeline instead of reusing the MSAA `lightVisualPipeline`.
        singleSampleLightVisualPipeline = try MetalPipelineFactory.makeLightVisualPipelineState(
            device: device,
            library: library,
            colorPixelFormat: formats.colorPixelFormat,
            depthPixelFormat: formats.depthStencilPixelFormat,
            sampleCount: 1
        )
    }

    // MARK: - Shader-material pipeline registry

    func registerShaderMaterial(_ definition: MetalShaderMaterialDefinition, defaultLibrary: MTLLibrary?) throws {
        try shaderMaterialRegistry.register(definition, defaultLibrary: defaultLibrary ?? self.defaultLibrary)
    }

    func unregisterShaderMaterial(shaderID: String) {
        shaderMaterialRegistry.unregister(shaderID: shaderID)
    }

    /// Whether a shader-material pipeline a live frame asked for is still to come into use.
    var hasPendingShaderMaterialPipelines: Bool { shaderMaterialRegistry.hasPendingPipelines }

    /// See ``MetalShaderMaterialRegistry/beginFrame(waitsForPipelines:)``.
    func beginFrame(waitsForShaderMaterials: Bool) {
        shaderMaterialRegistry.beginFrame(waitsForPipelines: waitsForShaderMaterials)
    }

    /// Whether `shaderID` registered a weighted-OIT fragment variant.
    func hasShaderMaterialOITFragment(shaderID: String) -> Bool {
        shaderMaterialRegistry.hasOITFragment(shaderID: shaderID)
    }

    /// Registered-material pipeline for `shaderID` against `colorFormat` (built/cached by the
    /// registry), paired with the slots its functions read.
    func shaderMaterialPipeline(
        shaderID: String,
        colorFormat: MTLPixelFormat,
        sampleCount: Int,
        isBlendingEnabled: Bool,
        writesCoverage: Bool = false
    ) -> ShaderMaterialPipeline? {
        shaderMaterialRegistry.pipeline(
            for: shaderID,
            device: device,
            defaultLibrary: defaultLibrary,
            colorPixelFormat: colorFormat,
            depthPixelFormat: depthPixelFormat,
            sampleCount: sampleCount,
            isBlendingEnabled: isBlendingEnabled, writesCoverage: writesCoverage
        )
    }

    /// Registered weighted-OIT pipeline for `shaderID` (with the slots it reads), or `nil` if the
    /// host registered none.
    func shaderMaterialOITPipeline(shaderID: String) -> ShaderMaterialPipeline? {
        shaderMaterialRegistry.oitPipeline(
            for: shaderID,
            device: device,
            defaultLibrary: defaultLibrary,
            depthPixelFormat: depthPixelFormat
        )
    }

    // MARK: - LTC area-light tables

    /// The baked LTC fit tables (matrix + magnitude), loaded lazily once. `nil` when the assets are
    /// unavailable; the forward pass then binds placeholders and area lights contribute nothing.
    func ltcTables() -> LTCLightTables? {
        if ltcTablesLoaded { return cachedLTCTables }
        ltcTablesLoaded = true
        cachedLTCTables = LTCLightTables(device: device)
        return cachedLTCTables
    }

    // MARK: - Placeholder bind fixtures

    /// 1x1 black RGBA16F texture bound where the forward shader expects an optional 2D texture.
    func placeholderEnvironmentTexture() -> MTLTexture? {
        if let dummyEnvironmentTexture { return dummyEnvironmentTexture }
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba16Float,
            width: 1,
            height: 1,
            mipmapped: false
        )
        descriptor.usage = [.shaderRead]
        let texture = device.makeTexture(descriptor: descriptor)
        var pixel: [Half] = [0, 0, 0, 1]
        texture?.replace(
            region: MTLRegionMake2D(0, 0, 1, 1),
            mipmapLevel: 0,
            withBytes: &pixel,
            bytesPerRow: 4 * MemoryLayout<Half>.size
        )
        dummyEnvironmentTexture = texture
        return texture
    }

    /// 1³ RGBA16F stand-in for optional atmosphere froxel volumes.
    func placeholderVolumeTexture() -> MTLTexture? {
        if let dummyVolumeTexture { return dummyVolumeTexture }
        let descriptor = MTLTextureDescriptor()
        descriptor.textureType = .type3D
        descriptor.pixelFormat = .rgba16Float
        descriptor.width = 1
        descriptor.height = 1
        descriptor.depth = 1
        descriptor.usage = [.shaderRead]
        descriptor.storageMode = .shared
        let texture = device.makeTexture(descriptor: descriptor)
        var pixel: [Half] = [0, 0, 0, 1]
        texture?.replace(
            region: MTLRegion(
                origin: MTLOrigin(x: 0, y: 0, z: 0),
                size: MTLSize(width: 1, height: 1, depth: 1)),
            mipmapLevel: 0,
            slice: 0,
            withBytes: &pixel,
            bytesPerRow: 4 * MemoryLayout<Half>.size,
            bytesPerImage: 4 * MemoryLayout<Half>.size
        )
        dummyVolumeTexture = texture
        return texture
    }

    /// 1x1 black RGBA16F cube bound where the forward shader expects an optional cube texture.
    func placeholderEnvironmentCubeTexture() -> MTLTexture? {
        if let dummyEnvironmentCubeTexture { return dummyEnvironmentCubeTexture }
        let descriptor = MTLTextureDescriptor.textureCubeDescriptor(
            pixelFormat: .rgba16Float,
            size: 1,
            mipmapped: false
        )
        descriptor.usage = [.shaderRead]
        descriptor.storageMode = .shared
        let texture = device.makeTexture(descriptor: descriptor)
        var pixel: [Half] = [0, 0, 0, 1]
        for face in 0..<6 {
            texture?.replace(
                region: MTLRegionMake2D(0, 0, 1, 1),
                mipmapLevel: 0,
                slice: face,
                withBytes: &pixel,
                bytesPerRow: 4 * MemoryLayout<Half>.size,
                bytesPerImage: 4 * MemoryLayout<Half>.size
            )
        }
        dummyEnvironmentCubeTexture = texture
        return texture
    }

    /// 1-slice cube-array stand-in for the point-shadow cube array bind slot.
    func placeholderPointShadowCubeArray() -> MTLTexture? {
        if let dummyPointShadowCubeArray { return dummyPointShadowCubeArray }
        let descriptor = MTLTextureDescriptor()
        descriptor.textureType = .typeCubeArray
        descriptor.pixelFormat = .r32Float
        descriptor.width = 1
        descriptor.height = 1
        descriptor.arrayLength = 1
        descriptor.usage = [.shaderRead]
        descriptor.storageMode = .private
        dummyPointShadowCubeArray = device.makeTexture(descriptor: descriptor)
        return dummyPointShadowCubeArray
    }

    /// 1-slice depth-array stand-in for the spot-shadow array bind slot.
    func placeholderSpotShadowArray() -> MTLTexture? {
        if let dummySpotShadowArray { return dummySpotShadowArray }
        let descriptor = MTLTextureDescriptor()
        descriptor.textureType = .type2DArray
        descriptor.pixelFormat = .depth32Float
        descriptor.width = 1
        descriptor.height = 1
        descriptor.arrayLength = 1
        descriptor.usage = [.shaderRead]
        descriptor.storageMode = .private
        dummySpotShadowArray = device.makeTexture(descriptor: descriptor)
        return dummySpotShadowArray
    }

    /// 1x1 depth stand-in for the scene-depth slot (`texture(32)`) of passes that have no opaque depth to
    /// give shader materials; `sceneInputs.y == 0` tells them so.
    func placeholderSceneDepthTexture() -> MTLTexture? {
        if let dummySceneDepth { return dummySceneDepth }
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float, width: 1, height: 1, mipmapped: false)
        descriptor.usage = [.shaderRead]
        descriptor.storageMode = .private
        dummySceneDepth = device.makeTexture(descriptor: descriptor)
        return dummySceneDepth
    }

    /// A sampleable texture matching `depth` to copy the opaque depth into for shader materials.
    func sceneDepthCopyTexture(matching depth: MTLTexture) -> MTLTexture? {
        if let sceneDepthCopy, sceneDepthCopy.width == depth.width, sceneDepthCopy.height == depth.height,
           sceneDepthCopy.pixelFormat == depth.pixelFormat {
            return sceneDepthCopy
        }
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: depth.pixelFormat, width: depth.width, height: depth.height, mipmapped: false)
        descriptor.usage = [.shaderRead]
        descriptor.storageMode = .private
        sceneDepthCopy = device.makeTexture(descriptor: descriptor)
        sceneDepthCopy?.label = "Scene depth for shader materials"
        return sceneDepthCopy
    }

    /// 1x1 fully transparent RGBA16F stand-in for the SSGI injection slot (texture 26), bound when
    /// screen-space GI is inactive or has no history yet. Zero confidence (alpha 0) means even an
    /// accidental sample injects nothing; with `ssgiOptions.x == 0` the shader skips the sample.
    func placeholderSSGITexture() -> MTLTexture? {
        if let dummySSGITexture { return dummySSGITexture }
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba16Float,
            width: 1,
            height: 1,
            mipmapped: false
        )
        descriptor.usage = [.shaderRead]
        let texture = device.makeTexture(descriptor: descriptor)
        var pixel: [Half] = [0, 0, 0, 0]
        texture?.replace(
            region: MTLRegionMake2D(0, 0, 1, 1),
            mipmapLevel: 0,
            withBytes: &pixel,
            bytesPerRow: 4 * MemoryLayout<Half>.size
        )
        dummySSGITexture = texture
        return texture
    }

    /// 1-slice r8Unorm 2D-array stand-in for the ray-traced shadow-mask bind slot (texture 23), bound
    /// when ray-traced shadows are inactive so the forward fragment always has a valid mask argument.
    func placeholderRTShadowMaskArray() -> MTLTexture? {
        if let dummyRTShadowMaskArray { return dummyRTShadowMaskArray }
        let descriptor = MTLTextureDescriptor()
        descriptor.textureType = .type2DArray
        descriptor.pixelFormat = .r8Unorm
        descriptor.width = 1
        descriptor.height = 1
        descriptor.arrayLength = 1
        descriptor.usage = [.shaderRead]
        descriptor.storageMode = .private
        dummyRTShadowMaskArray = device.makeTexture(descriptor: descriptor)
        return dummyRTShadowMaskArray
    }
}
