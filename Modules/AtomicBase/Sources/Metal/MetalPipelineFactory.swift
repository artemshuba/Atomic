import MetalKit

enum MetalPipelineFactory {
    /// A compute pipeline for the named kernel function (e.g. the IBL precompute kernels).
    static func makeComputePipelineState(
        device: MTLDevice,
        library: MTLLibrary,
        function name: String
    ) throws -> MTLComputePipelineState {
        guard let function = library.makeFunction(name: name) else {
            throw MetalRendererError.functionNotFound(name)
        }
        return try device.makeComputePipelineState(function: function)
    }

    /// Fullscreen procedural-sky background, drawn in the forward pass before geometry.
    /// Matches the view's colour/depth formats and MSAA sample count.
    nonisolated static func makeSkyboxPipelineState(
        device: MTLDevice,
        library: MTLLibrary,
        formats: MetalViewFormats
    ) throws -> MTLRenderPipelineState {
        try makeSkyboxPipelineState(
            device: device,
            library: library,
            colorPixelFormat: formats.colorPixelFormat,
            depthPixelFormat: formats.depthStencilPixelFormat,
            sampleCount: formats.sampleCount
        )
    }

    nonisolated static func makeSkyboxPipelineState(
        device: MTLDevice,
        library: MTLLibrary,
        colorPixelFormat: MTLPixelFormat,
        depthPixelFormat: MTLPixelFormat,
        sampleCount: Int = 1
    ) throws -> MTLRenderPipelineState {
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexFunction = library.makeFunction(name: "v_sky")
        descriptor.fragmentFunction = library.makeFunction(name: "f_sky")
        descriptor.colorAttachments[0].pixelFormat = colorPixelFormat
        descriptor.depthAttachmentPixelFormat = depthPixelFormat
        descriptor.rasterSampleCount = sampleCount
        return try device.makeRenderPipelineState(descriptor: descriptor)
    }

    nonisolated static func makeForwardPipelineState(
        device: MTLDevice,
        library: MTLLibrary,
        formats: MetalViewFormats
    ) throws -> MTLRenderPipelineState {
        try makeForwardPipelineState(
            device: device,
            library: library,
            colorPixelFormat: formats.colorPixelFormat,
            depthPixelFormat: formats.depthStencilPixelFormat,
            sampleCount: formats.sampleCount
        )
    }

    nonisolated static func makeForwardPipelineState(
        device: MTLDevice,
        library: MTLLibrary,
        colorPixelFormat: MTLPixelFormat,
        depthPixelFormat: MTLPixelFormat,
        sampleCount: Int = 1,
        isBlendingEnabled: Bool = false,
        isAdditive: Bool = false,
        writesCoverage: Bool = false,
        mayDiscard: Bool = true
    ) throws -> MTLRenderPipelineState {
        let descriptor = try makeForwardPipelineDescriptor(
            library: library, colorPixelFormat: colorPixelFormat, depthPixelFormat: depthPixelFormat,
            sampleCount: sampleCount, isBlendingEnabled: isBlendingEnabled, isAdditive: isAdditive,
            writesCoverage: writesCoverage, mayDiscard: mayDiscard)
        return try device.makeRenderPipelineState(descriptor: descriptor)
    }

    /// An opaque forward pipeline that cannot discard and shades only `features`, with the slots its
    /// functions still read: a slot whose code was compiled out must not be bound.
    nonisolated static func makeSpecializedForwardPipeline(
        device: MTLDevice,
        library: MTLLibrary,
        colorPixelFormat: MTLPixelFormat,
        depthPixelFormat: MTLPixelFormat,
        sampleCount: Int,
        features: ForwardFeatures
    ) throws -> SpecializedForwardPipeline {
        let descriptor = try makeForwardPipelineDescriptor(
            library: library, colorPixelFormat: colorPixelFormat, depthPixelFormat: depthPixelFormat,
            sampleCount: sampleCount, mayDiscard: false, features: features)
        var reflection: MTLRenderPipelineReflection?
        let state = try device.makeRenderPipelineState(
            descriptor: descriptor, options: [.bindingInfo], reflection: &reflection)
        return SpecializedForwardPipeline(
            state: state, bindingUsage: reflection.map(RenderPipelineBindingUsage.init(reflection:)) ?? .all)
    }

    nonisolated private static func makeForwardPipelineDescriptor(
        library: MTLLibrary,
        colorPixelFormat: MTLPixelFormat,
        depthPixelFormat: MTLPixelFormat,
        sampleCount: Int = 1,
        isBlendingEnabled: Bool = false,
        isAdditive: Bool = false,
        writesCoverage: Bool = false,
        mayDiscard: Bool = true,
        features: ForwardFeatures = .all
    ) throws -> MTLRenderPipelineDescriptor {
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexDescriptor = makeVertexDescriptor()
        descriptor.vertexFunction = library.makeFunction(name: "v_main")
        // `kForwardOpaqueNoDiscard` (Shaders.metal) compiles the discard out for opaque draws without a
        // cutout, so they keep the GPU's hidden-surface removal. Every `f_main` pipeline specializes it.
        let constants = MTLFunctionConstantValues()
        var noDiscard = !mayDiscard
        constants.setConstantValue(&noDiscard, type: .bool, index: 2)
        // `kForwardFeatures` compiles out the shading this pipeline's draws cannot need.
        var featureMask = features.rawValue
        constants.setConstantValue(&featureMask, type: .uint, index: 3)
        // `kForwardBlended`: a blended pipeline's alpha is coverage; an opaque one may carry the indirect
        // share the post composite's AO reads instead.
        var blended = isBlendingEnabled
        constants.setConstantValue(&blended, type: .bool, index: 4)
        descriptor.fragmentFunction = try library.makeFunction(name: "f_main", constantValues: constants)
        descriptor.colorAttachments[0].pixelFormat = colorPixelFormat
        descriptor.colorAttachments[0].isBlendingEnabled = isBlendingEnabled
        if isBlendingEnabled {
            // Scene alpha packs the opaque AO code. Only transparent side targets accumulate coverage.
            if !writesCoverage { descriptor.colorAttachments[0].writeMask = [.red, .green, .blue] }
            descriptor.colorAttachments[0].rgbBlendOperation = .add
            descriptor.colorAttachments[0].alphaBlendOperation = .add
            descriptor.colorAttachments[0].sourceRGBBlendFactor = .sourceAlpha
            // Straight-alpha source-over: RGB is premultiplied by source alpha by the blend unit, while
            // alpha itself contributes once. `.sourceAlpha` here stores a² in reduced side targets.
            descriptor.colorAttachments[0].sourceAlphaBlendFactor = .one
            descriptor.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
            descriptor.colorAttachments[0].destinationAlphaBlendFactor = .oneMinusSourceAlpha
            if isAdditive {
                // `SurfaceBlendMode.additive`: the colour times its coverage (output alpha) adds to the
                // target, whose alpha stays as it was.
                descriptor.colorAttachments[0].sourceAlphaBlendFactor = .zero
                descriptor.colorAttachments[0].destinationRGBBlendFactor = .one
                descriptor.colorAttachments[0].destinationAlphaBlendFactor = .one
            }
        }
        descriptor.depthAttachmentPixelFormat = depthPixelFormat
        descriptor.rasterSampleCount = sampleCount
        return descriptor
    }

    /// G-buffer prepass pipeline for screen-space reflections: the standard forward vertex `v_main`
    /// feeds `f_gbuffer`, which packs the world normal (octahedral) + roughness + metallic. Single
    /// sample, no blending; the SSR ray-march reads the result as a regular texture.
    static func makeGBufferPipelineState(
        device: MTLDevice,
        library: MTLLibrary,
        colorPixelFormat: MTLPixelFormat,
        depthPixelFormat: MTLPixelFormat,
        sampleCount: Int = 1,
        fragmentFunctionName: String = "f_gbuffer"
    ) throws -> MTLRenderPipelineState {
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexDescriptor = makeVertexDescriptor()
        descriptor.vertexFunction = library.makeFunction(name: "v_main")
        descriptor.fragmentFunction = library.makeFunction(name: fragmentFunctionName)
        descriptor.colorAttachments[0].pixelFormat = colorPixelFormat
        descriptor.depthAttachmentPixelFormat = depthPixelFormat
        descriptor.rasterSampleCount = sampleCount
        return try device.makeRenderPipelineState(descriptor: descriptor)
    }

    /// Raster velocity-pass pipeline: opaque geometry re-drawn by
    /// `v_velocity`/`f_velocity` into an `rg16Float` motion target (screen-space pixel delta
    /// current→previous) with a private single-sample depth buffer, independent of the
    /// multisampled forward pass — the same structure as the SSR G-buffer prepass.
    ///
    /// `writesNormals` selects the screen-space GI variant, which also writes the world normal to a
    /// second ``MetalVelocityPass/normalPixelFormat`` target.
    static func makeVelocityPipelineState(
        device: MTLDevice,
        library: MTLLibrary,
        instanced: Bool = false,
        sectionClipping: Bool = false,
        writesNormals: Bool = false,
        writesReflections: Bool = false
    ) throws -> MTLRenderPipelineState {
        let constants = makeVelocityConstants(
            sectionClipping: sectionClipping, writesNormals: writesNormals, writesReflections: writesReflections)
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexDescriptor = makeVertexDescriptor()
        descriptor.vertexFunction = try library.makeFunction(name: instanced ? "v_velocity_instanced" : "v_velocity", constantValues: constants)
        descriptor.fragmentFunction = try library.makeFunction(
            name: velocityFragmentName("f_velocity", writesNormals: writesNormals, writesReflections: writesReflections),
            constantValues: constants)
        configureVelocityAttachments(descriptor, writesNormals: writesNormals, writesReflections: writesReflections)
        return try device.makeRenderPipelineState(descriptor: descriptor)
    }

    /// Alpha-cutout velocity pipeline. A masked texel writes no colour, so it must write no motion
    /// vector either — otherwise temporal reconstruction reprojects a neighbouring pixel through a
    /// hole that is not there. Separate from ``makeVelocityPipelineState`` so opaque geometry keeps
    /// the position-only vertex input.
    static func makeVelocityCutoutPipelineState(
        device: MTLDevice,
        library: MTLLibrary,
        instanced: Bool = false,
        sectionClipping: Bool = false,
        writesNormals: Bool = false,
        writesReflections: Bool = false
    ) throws -> MTLRenderPipelineState {
        let vertexName = instanced ? "v_velocity_instanced_cutout" : "v_velocity_cutout"
        let constants = makeVelocityConstants(
            sectionClipping: sectionClipping, writesNormals: writesNormals, writesReflections: writesReflections)
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexDescriptor = makeVertexDescriptor()
        descriptor.vertexFunction = try library.makeFunction(name: vertexName, constantValues: constants)
        descriptor.fragmentFunction = try library.makeFunction(
            name: velocityFragmentName("f_velocity_cutout", writesNormals: writesNormals,
                                       writesReflections: writesReflections),
            constantValues: constants)
        configureVelocityAttachments(descriptor, writesNormals: writesNormals, writesReflections: writesReflections)
        return try device.makeRenderPipelineState(descriptor: descriptor)
    }

    /// The velocity fragment function for these outputs: `base`, then `_normals` and `_reflections` as
    /// each is written.
    private static func velocityFragmentName(_ base: String, writesNormals: Bool, writesReflections: Bool) -> String {
        base + (writesNormals ? "_normals" : "") + (writesReflections ? "_reflections" : "")
    }

    /// Velocity function constants: 0 = section clipping, 1 = normals output, 2 = reflection surface
    /// output. The output constants are set only when on, so the motion-only functions specialize
    /// exactly as before they existed.
    private static func makeVelocityConstants(
        sectionClipping: Bool,
        writesNormals: Bool,
        writesReflections: Bool
    ) -> MTLFunctionConstantValues {
        let constants = MTLFunctionConstantValues()
        var clips = sectionClipping
        constants.setConstantValue(&clips, type: .bool, index: 0)
        if writesNormals {
            var normals = true
            constants.setConstantValue(&normals, type: .bool, index: 1)
        }
        if writesReflections {
            var reflections = true
            constants.setConstantValue(&reflections, type: .bool, index: 2)
        }
        return constants
    }

    private static func configureVelocityAttachments(
        _ descriptor: MTLRenderPipelineDescriptor,
        writesNormals: Bool,
        writesReflections: Bool
    ) {
        descriptor.colorAttachments[0].pixelFormat = MetalVelocityPass.motionPixelFormat
        if writesNormals {
            descriptor.colorAttachments[1].pixelFormat = MetalVelocityPass.normalPixelFormat
        }
        if writesReflections {
            descriptor.colorAttachments[2].pixelFormat = MetalScreenSpaceReflectionPass.gBufferPixelFormat
        }
        descriptor.depthAttachmentPixelFormat = MetalVelocityPass.depthPixelFormat
        descriptor.rasterSampleCount = 1
    }

    /// TAA resolve pipeline: a fullscreen triangle (`v_taa_fullscreen`)
    /// feeds `f_taa_resolve`, which blends the reprojected, YCoCg-clamped history with the current
    /// scene color into the `rgba16Float` history target (no blending — the pass ping-pongs).
    static func makeTemporalAAPipelineState(
        device: MTLDevice,
        library: MTLLibrary
    ) throws -> MTLRenderPipelineState {
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexFunction = library.makeFunction(name: "v_taa_fullscreen")
        descriptor.fragmentFunction = library.makeFunction(name: "f_taa_resolve")
        descriptor.colorAttachments[0].pixelFormat = MetalTemporalAAPass.historyPixelFormat
        return try device.makeRenderPipelineState(descriptor: descriptor)
    }

    /// Screen-space GI pipelines: one fullscreen pass per stage (`f_ssgi_gather` /
    /// `f_ssgi_temporal` / `f_ssgi_upsample`), all targeting the SSGI HDR irradiance format; the first two
    /// also write the direction the bounce comes from.
    static func makeSSGIPipelineState(
        device: MTLDevice,
        library: MTLLibrary,
        fragmentFunctionName: String,
        writesDirection: Bool = false
    ) throws -> MTLRenderPipelineState {
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexFunction = library.makeFunction(name: "v_ssgi_fullscreen")
        descriptor.fragmentFunction = library.makeFunction(name: fragmentFunctionName)
        descriptor.colorAttachments[0].pixelFormat = MetalScreenSpaceGIPass.pixelFormat
        if writesDirection {
            descriptor.colorAttachments[1].pixelFormat = MetalScreenSpaceGIPass.directionPixelFormat
        }
        return try device.makeRenderPipelineState(descriptor: descriptor)
    }

    /// The `f_ssr` fragment specialized for `rayTracedFallback` (function constant 0). `f_ssr`
    /// declares the RT bindings behind the constant, so it must always be built through the
    /// constant-values form; the `false` variant compiles the fallback out entirely.
    private static func makeSSRFragmentFunction(
        library: MTLLibrary,
        rayTracedFallback: Bool
    ) throws -> MTLFunction {
        let constants = MTLFunctionConstantValues()
        var fallback = rayTracedFallback
        constants.setConstantValue(&fallback, type: .bool, index: 0)
        return try library.makeFunction(name: "f_ssr", constantValues: constants)
    }

    /// Screen-space reflection ray-march pipeline: a fullscreen triangle (`v_ssr`) feeds `f_ssr`,
    /// whose reflected color is additively blended onto the resolved scene color.
    /// `rayTracedFallback` selects the hardware-miss-fallback variant (stage 2).
    static func makeScreenSpaceReflectionPipelineState(
        device: MTLDevice,
        library: MTLLibrary,
        colorPixelFormat: MTLPixelFormat,
        rayTracedFallback: Bool = false
    ) throws -> MTLRenderPipelineState {
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexFunction = library.makeFunction(name: "v_ssr")
        descriptor.fragmentFunction = try makeSSRFragmentFunction(
            library: library, rayTracedFallback: rayTracedFallback)
        descriptor.colorAttachments[0].pixelFormat = colorPixelFormat
        descriptor.colorAttachments[0].isBlendingEnabled = true
        descriptor.colorAttachments[0].rgbBlendOperation = .add
        descriptor.colorAttachments[0].alphaBlendOperation = .add
        descriptor.colorAttachments[0].sourceRGBBlendFactor = .one
        // The scene colour's alpha is the forward pass's indirect share (post AO); reflections leave it be.
        descriptor.colorAttachments[0].sourceAlphaBlendFactor = .zero
        descriptor.colorAttachments[0].destinationRGBBlendFactor = .one
        descriptor.colorAttachments[0].destinationAlphaBlendFactor = .one
        return try device.makeRenderPipelineState(descriptor: descriptor)
    }

    /// SSR trace-to-target variant: the same fullscreen ray-march (`v_ssr` + `f_ssr`),
    /// but writing the premultiplied reflection contribution into the dedicated
    /// ``MetalScreenSpaceReflectionPass/reflectionPixelFormat`` target with no blending, so the
    /// temporal stabilizer can filter it before the composite.
    /// `rayTracedFallback` selects the hardware-miss-fallback variant (stage 2).
    static func makeScreenSpaceReflectionTracePipelineState(
        device: MTLDevice,
        library: MTLLibrary,
        rayTracedFallback: Bool = false
    ) throws -> MTLRenderPipelineState {
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexFunction = library.makeFunction(name: "v_ssr")
        descriptor.fragmentFunction = try makeSSRFragmentFunction(
            library: library, rayTracedFallback: rayTracedFallback)
        descriptor.colorAttachments[0].pixelFormat = MetalScreenSpaceReflectionPass.reflectionPixelFormat
        return try device.makeRenderPipelineState(descriptor: descriptor)
    }

    /// Injected reflections: the trace the forward pass reads (`f_reflection_trace`), written without
    /// blending.
    static func makeReflectionTracePipelineState(
        device: MTLDevice,
        library: MTLLibrary
    ) throws -> MTLRenderPipelineState {
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexFunction = library.makeFunction(name: "v_ssr")
        descriptor.fragmentFunction = library.makeFunction(name: "f_reflection_trace")
        descriptor.colorAttachments[0].pixelFormat = MetalScreenSpaceReflectionPass.reflectionPixelFormat
        return try device.makeRenderPipelineState(descriptor: descriptor)
    }

    /// SSR temporal composite: additively blends the temporally stabilized reflection
    /// texture into the scene color (`f_ssr_compose`), format-matched to the destination like the
    /// direct ray-march pipeline — the same one/one blend, applied after history filtering.
    static func makeScreenSpaceReflectionCompositePipelineState(
        device: MTLDevice,
        library: MTLLibrary,
        colorPixelFormat: MTLPixelFormat
    ) throws -> MTLRenderPipelineState {
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexFunction = library.makeFunction(name: "v_ssr")
        descriptor.fragmentFunction = library.makeFunction(name: "f_ssr_compose")
        descriptor.colorAttachments[0].pixelFormat = colorPixelFormat
        descriptor.colorAttachments[0].isBlendingEnabled = true
        descriptor.colorAttachments[0].rgbBlendOperation = .add
        descriptor.colorAttachments[0].alphaBlendOperation = .add
        descriptor.colorAttachments[0].sourceRGBBlendFactor = .one
        // The scene colour's alpha is the forward pass's indirect share (post AO); reflections leave it be.
        descriptor.colorAttachments[0].sourceAlphaBlendFactor = .zero
        descriptor.colorAttachments[0].destinationRGBBlendFactor = .one
        descriptor.colorAttachments[0].destinationAlphaBlendFactor = .one
        return try device.makeRenderPipelineState(descriptor: descriptor)
    }

    /// Light-source visual: a fullscreen-triangle disc + HDR glare drawn into scene color with
    /// a depth attachment (so a read-only depth test can occlude it behind geometry) and additive HDR
    /// blending (so the glare accumulates over the scene and bloom feathers it).
    nonisolated static func makeLightVisualPipelineState(
        device: MTLDevice,
        library: MTLLibrary,
        colorPixelFormat: MTLPixelFormat,
        depthPixelFormat: MTLPixelFormat,
        sampleCount: Int = 1
    ) throws -> MTLRenderPipelineState {
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexFunction = library.makeFunction(name: "v_light_visual")
        descriptor.colorAttachments[0].writeMask = [.red, .green, .blue]
        descriptor.fragmentFunction = library.makeFunction(name: "f_light_visual")
        descriptor.colorAttachments[0].pixelFormat = colorPixelFormat
        descriptor.depthAttachmentPixelFormat = depthPixelFormat
        descriptor.rasterSampleCount = sampleCount
        descriptor.colorAttachments[0].isBlendingEnabled = true
        descriptor.colorAttachments[0].rgbBlendOperation = .add
        descriptor.colorAttachments[0].alphaBlendOperation = .add
        descriptor.colorAttachments[0].sourceRGBBlendFactor = .one
        descriptor.colorAttachments[0].sourceAlphaBlendFactor = .one
        descriptor.colorAttachments[0].destinationRGBBlendFactor = .one
        descriptor.colorAttachments[0].destinationAlphaBlendFactor = .one
        return try device.makeRenderPipelineState(descriptor: descriptor)
    }

    /// Forward pipeline for a host shader material, with the slots its functions read.
    ///
    /// `vertexFunctionName` is the material's optional host vertex stage (looked up in
    /// `vertexLibrary`, which the caller points at the host's metallib in that case); `nil` keeps
    /// Atomic's `v_main`. Either way the vertex descriptor, attachment formats, and blend state are
    /// the engine's, so a displaced material stays a normal forward draw and keeps instancing.
    ///
    /// The pipeline is built with binding reflection so the draw path binds only what the host's
    /// compiled functions consume (``RenderPipelineBindingUsage``).
    nonisolated static func makeShaderMaterialForwardPipelineState(
        device: MTLDevice,
        vertexLibrary: MTLLibrary,
        fragmentLibrary: MTLLibrary,
        vertexFunctionName: String? = nil,
        fragmentFunctionName: String,
        colorPixelFormat: MTLPixelFormat,
        depthPixelFormat: MTLPixelFormat,
        sampleCount: Int = 1,
        isBlendingEnabled: Bool = false,
        writesCoverage: Bool = false
    ) throws -> ShaderMaterialPipeline {
        let resolvedVertexName = vertexFunctionName ?? "v_main"
        guard let vertexFunction = vertexLibrary.makeFunction(name: resolvedVertexName) else {
            throw MetalRendererError.functionNotFound(resolvedVertexName)
        }
        guard let fragmentFunction = fragmentLibrary.makeFunction(name: fragmentFunctionName) else {
            throw MetalRendererError.functionNotFound(fragmentFunctionName)
        }

        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexDescriptor = makeVertexDescriptor()
        descriptor.vertexFunction = vertexFunction
        descriptor.fragmentFunction = fragmentFunction
        descriptor.colorAttachments[0].pixelFormat = colorPixelFormat
        descriptor.colorAttachments[0].isBlendingEnabled = isBlendingEnabled
        if isBlendingEnabled {
            // Scene alpha packs the opaque AO code. Only transparent side targets accumulate coverage.
            if !writesCoverage { descriptor.colorAttachments[0].writeMask = [.red, .green, .blue] }
            descriptor.colorAttachments[0].rgbBlendOperation = .add
            descriptor.colorAttachments[0].alphaBlendOperation = .add
            descriptor.colorAttachments[0].sourceRGBBlendFactor = .sourceAlpha
            // Straight-alpha source-over. Alpha must contribute once; `.sourceAlpha` here stores a² in
            // reduced side targets and makes their later premultiplied composite under-cover the source.
            descriptor.colorAttachments[0].sourceAlphaBlendFactor = .one
            descriptor.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
            descriptor.colorAttachments[0].destinationAlphaBlendFactor = .oneMinusSourceAlpha
        }
        descriptor.depthAttachmentPixelFormat = depthPixelFormat
        descriptor.rasterSampleCount = sampleCount
        return try makeShaderMaterialPipeline(device: device, descriptor: descriptor)
    }

    /// Builds `descriptor` with binding reflection and pairs the state with the slots its functions
    /// read. Reflection is requested once here, at build time; the result is cached with the pipeline.
    nonisolated private static func makeShaderMaterialPipeline(
        device: MTLDevice,
        descriptor: MTLRenderPipelineDescriptor
    ) throws -> ShaderMaterialPipeline {
        var reflection: MTLRenderPipelineReflection?
        let state = try device.makeRenderPipelineState(
            descriptor: descriptor, options: [.bindingInfo], reflection: &reflection)
        // A missing reflection (not expected from a successful build) degrades to the stock
        // pipelines' conservative "reads everything" — correct, just not minimal.
        let usage = reflection.map(RenderPipelineBindingUsage.init(reflection:)) ?? .all
        return ShaderMaterialPipeline(state: state, bindingUsage: usage)
    }

    /// Weighted-OIT variant of a host shader-material pipeline: Atomic's `v_main` vertex + the host's
    /// fragment returning `AtomicOITFragmentOut`, with the same accumulation/revealage attachment formats
    /// and blend state as the built-in `f_main_oit` so custom and stock transparent materials composite
    /// consistently. Single-sampled, matching the engine's weighted-OIT pass. Built with binding
    /// reflection like the forward variant.
    nonisolated static func makeShaderMaterialWeightedOITPipelineState(
        device: MTLDevice,
        vertexLibrary: MTLLibrary,
        fragmentLibrary: MTLLibrary,
        fragmentFunctionName: String,
        depthPixelFormat: MTLPixelFormat
    ) throws -> ShaderMaterialPipeline {
        guard let vertexFunction = vertexLibrary.makeFunction(name: "v_main") else {
            throw MetalRendererError.functionNotFound("v_main")
        }
        guard let fragmentFunction = fragmentLibrary.makeFunction(name: fragmentFunctionName) else {
            throw MetalRendererError.functionNotFound(fragmentFunctionName)
        }

        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexDescriptor = makeVertexDescriptor()
        descriptor.vertexFunction = vertexFunction
        descriptor.fragmentFunction = fragmentFunction

        descriptor.colorAttachments[0].pixelFormat = .rgba16Float
        descriptor.colorAttachments[0].isBlendingEnabled = true
        descriptor.colorAttachments[0].rgbBlendOperation = .add
        descriptor.colorAttachments[0].alphaBlendOperation = .add
        descriptor.colorAttachments[0].sourceRGBBlendFactor = .one
        descriptor.colorAttachments[0].sourceAlphaBlendFactor = .one
        descriptor.colorAttachments[0].destinationRGBBlendFactor = .one
        descriptor.colorAttachments[0].destinationAlphaBlendFactor = .one

        descriptor.colorAttachments[1].pixelFormat = .r8Unorm
        descriptor.colorAttachments[1].isBlendingEnabled = true
        descriptor.colorAttachments[1].rgbBlendOperation = .add
        descriptor.colorAttachments[1].alphaBlendOperation = .add
        descriptor.colorAttachments[1].sourceRGBBlendFactor = .zero
        descriptor.colorAttachments[1].sourceAlphaBlendFactor = .zero
        descriptor.colorAttachments[1].destinationRGBBlendFactor = .oneMinusSourceColor
        descriptor.colorAttachments[1].destinationAlphaBlendFactor = .oneMinusSourceAlpha

        descriptor.depthAttachmentPixelFormat = depthPixelFormat
        descriptor.rasterSampleCount = 1
        return try makeShaderMaterialPipeline(device: device, descriptor: descriptor)
    }

    nonisolated static func makeForwardWeightedOITPipelineState(
        device: MTLDevice,
        library: MTLLibrary,
        depthPixelFormat: MTLPixelFormat
    ) throws -> MTLRenderPipelineState {
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexDescriptor = makeVertexDescriptor()
        descriptor.vertexFunction = library.makeFunction(name: "v_main")
        descriptor.fragmentFunction = library.makeFunction(name: "f_main_oit")

        descriptor.colorAttachments[0].pixelFormat = .rgba16Float
        descriptor.colorAttachments[0].isBlendingEnabled = true
        descriptor.colorAttachments[0].rgbBlendOperation = .add
        descriptor.colorAttachments[0].alphaBlendOperation = .add
        descriptor.colorAttachments[0].sourceRGBBlendFactor = .one
        descriptor.colorAttachments[0].sourceAlphaBlendFactor = .one
        descriptor.colorAttachments[0].destinationRGBBlendFactor = .one
        descriptor.colorAttachments[0].destinationAlphaBlendFactor = .one

        descriptor.colorAttachments[1].pixelFormat = .r8Unorm
        descriptor.colorAttachments[1].isBlendingEnabled = true
        descriptor.colorAttachments[1].rgbBlendOperation = .add
        descriptor.colorAttachments[1].alphaBlendOperation = .add
        descriptor.colorAttachments[1].sourceRGBBlendFactor = .zero
        descriptor.colorAttachments[1].sourceAlphaBlendFactor = .zero
        descriptor.colorAttachments[1].destinationRGBBlendFactor = .oneMinusSourceColor
        descriptor.colorAttachments[1].destinationAlphaBlendFactor = .oneMinusSourceAlpha

        descriptor.depthAttachmentPixelFormat = depthPixelFormat
        descriptor.rasterSampleCount = 1
        return try device.makeRenderPipelineState(descriptor: descriptor)
    }

    static func makeShadowPipelineState(device: MTLDevice, library: MTLLibrary) throws -> MTLRenderPipelineState {
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexDescriptor = makeVertexDescriptor()
        descriptor.vertexFunction = library.makeFunction(name: "v_shadow")
        descriptor.fragmentFunction = nil
        descriptor.depthAttachmentPixelFormat = .depth32Float
        return try device.makeRenderPipelineState(descriptor: descriptor)
    }

    /// Clears a rectangle of a cascade to the far depth before it is redrawn (`v_shadow_clear`): a
    /// triangle over the viewport at depth 1, drawn with ``makeDepthAlwaysWriteState(device:)``.
    static func makeShadowClearPipelineState(device: MTLDevice, library: MTLLibrary) throws -> MTLRenderPipelineState {
        guard let vertexFunction = library.makeFunction(name: "v_shadow_clear") else {
            throw MetalRendererError.functionNotFound("v_shadow_clear")
        }
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexFunction = vertexFunction
        descriptor.fragmentFunction = nil
        descriptor.depthAttachmentPixelFormat = .depth32Float
        return try device.makeRenderPipelineState(descriptor: descriptor)
    }

    /// Alpha-cutout cascade/spot shadow pipeline (`v_shadow_cutout` + `f_shadow_cutout`).
    ///
    /// A separate pipeline rather than a fragment on ``makeShadowPipelineState`` so ordinary casters
    /// keep the fragment-less depth-only fast path: only the handful of masked casters in a scene pay
    /// for the UV interpolant and the texel fetch.
    static func makeShadowCutoutPipelineState(
        device: MTLDevice,
        library: MTLLibrary
    ) throws -> MTLRenderPipelineState {
        guard let vertexFunction = library.makeFunction(name: "v_shadow_cutout") else {
            throw MetalRendererError.functionNotFound("v_shadow_cutout")
        }
        guard let fragmentFunction = library.makeFunction(name: "f_shadow_cutout") else {
            throw MetalRendererError.functionNotFound("f_shadow_cutout")
        }
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexDescriptor = makeVertexDescriptor()
        descriptor.vertexFunction = vertexFunction
        descriptor.fragmentFunction = fragmentFunction
        descriptor.depthAttachmentPixelFormat = .depth32Float
        return try device.makeRenderPipelineState(descriptor: descriptor)
    }

    /// Section-cut cap pipeline (`v_clip_cap` + `f_clip_cap`): fills the exposed cut faces of clipped
    /// closed meshes with the scene cap color. Drawn with front-face culling and standard depth
    /// (`less`, write) after the opaque forward items; the fragment discards the culled side of the
    /// plane so only the interior back-faces at the cut fill in. Format/sample-count matched to the
    /// forward target it composites into.
    nonisolated static func makeClipCapPipelineState(
        device: MTLDevice,
        library: MTLLibrary,
        colorPixelFormat: MTLPixelFormat,
        depthPixelFormat: MTLPixelFormat,
        sampleCount: Int = 1
    ) throws -> MTLRenderPipelineState {
        guard let vertexFunction = library.makeFunction(name: "v_clip_cap") else {
            throw MetalRendererError.functionNotFound("v_clip_cap")
        }
        guard let fragmentFunction = library.makeFunction(name: "f_clip_cap") else {
            throw MetalRendererError.functionNotFound("f_clip_cap")
        }
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexDescriptor = makeVertexDescriptor()
        descriptor.vertexFunction = vertexFunction
        descriptor.fragmentFunction = fragmentFunction
        descriptor.colorAttachments[0].pixelFormat = colorPixelFormat
        descriptor.colorAttachments[0].isBlendingEnabled = false
        descriptor.depthAttachmentPixelFormat = depthPixelFormat
        descriptor.rasterSampleCount = sampleCount
        return try device.makeRenderPipelineState(descriptor: descriptor)
    }

    /// Depth-only pre-pass pipeline: the forward vertex shader (`v_main`) with no fragment, writing
    /// scene-geometry depth. Used by the path-tracer viewport so editor chrome depth-tests against real
    /// rasterized depth — exactly as the raster path does — rather than a depth reconstructed from ray
    /// hit distances (which mismatched the grid's rasterized depth and z-fought through the floor).
    static func makeForwardDepthOnlyPipelineState(
        device: MTLDevice,
        library: MTLLibrary,
        depthPixelFormat: MTLPixelFormat = .depth32Float
    ) throws -> MTLRenderPipelineState {
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexDescriptor = makeVertexDescriptor()
        descriptor.vertexFunction = library.makeFunction(name: "v_main")
        descriptor.fragmentFunction = nil
        descriptor.depthAttachmentPixelFormat = depthPixelFormat
        return try device.makeRenderPipelineState(descriptor: descriptor)
    }

    /// Alpha-cutout depth prepass pipeline: the same `v_main` vertex stage as the depth-only pipeline
    /// plus `f_depth_cutout`, which discards masked texels so a cutout caster does not write depth
    /// across its holes and occlude what stands behind them.
    static func makeForwardDepthOnlyCutoutPipelineState(
        device: MTLDevice,
        library: MTLLibrary,
        depthPixelFormat: MTLPixelFormat = .depth32Float
    ) throws -> MTLRenderPipelineState {
        guard let fragmentFunction = library.makeFunction(name: "f_depth_cutout") else {
            throw MetalRendererError.functionNotFound("f_depth_cutout")
        }
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexDescriptor = makeVertexDescriptor()
        descriptor.vertexFunction = library.makeFunction(name: "v_main")
        descriptor.fragmentFunction = fragmentFunction
        descriptor.depthAttachmentPixelFormat = depthPixelFormat
        return try device.makeRenderPipelineState(descriptor: descriptor)
    }

    /// Fullscreen depth reconstruction pipeline for path-tracer attribute buffers.
    ///
    /// The current viewport path uses ``makeForwardDepthOnlyPipelineState`` to give editor chrome a
    /// stable raster depth buffer. This pipeline remains available for tests and future modes that
    /// need to write a depth attachment from path-traced hit-distance attributes.
    static func makePathTracerDepthPipelineState(
        device: MTLDevice,
        library: MTLLibrary,
        depthPixelFormat: MTLPixelFormat = .depth32Float
    ) throws -> MTLRenderPipelineState {
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexFunction = library.makeFunction(name: "v_raster_post_fullscreen")
        descriptor.fragmentFunction = library.makeFunction(name: "f_path_tracer_depth")
        descriptor.depthAttachmentPixelFormat = depthPixelFormat
        return try device.makeRenderPipelineState(descriptor: descriptor)
    }

    /// Point-light cube shadow pass: renders normalized distance-from-light into an r32Float face.
    static func makePointShadowPipelineState(device: MTLDevice, library: MTLLibrary) throws -> MTLRenderPipelineState {
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexDescriptor = makeVertexDescriptor()
        descriptor.vertexFunction = library.makeFunction(name: "v_point_shadow")
        descriptor.fragmentFunction = library.makeFunction(name: "f_point_shadow")
        descriptor.colorAttachments[0].pixelFormat = .r32Float
        descriptor.depthAttachmentPixelFormat = .depth32Float
        // Layered: the vertex shader picks the cube face (`render_target_array_index`).
        descriptor.inputPrimitiveTopology = .triangle
        return try device.makeRenderPipelineState(descriptor: descriptor)
    }

    /// Alpha-cutout cube-face shadow pipeline (`v_point_shadow_cutout` + `f_point_shadow_cutout`),
    /// so a masked caster punches the same hole in the cube map that it does on screen.
    static func makePointShadowCutoutPipelineState(
        device: MTLDevice,
        library: MTLLibrary
    ) throws -> MTLRenderPipelineState {
        guard let vertexFunction = library.makeFunction(name: "v_point_shadow_cutout") else {
            throw MetalRendererError.functionNotFound("v_point_shadow_cutout")
        }
        guard let fragmentFunction = library.makeFunction(name: "f_point_shadow_cutout") else {
            throw MetalRendererError.functionNotFound("f_point_shadow_cutout")
        }
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexDescriptor = makeVertexDescriptor()
        descriptor.vertexFunction = vertexFunction
        descriptor.fragmentFunction = fragmentFunction
        descriptor.colorAttachments[0].pixelFormat = .r32Float
        descriptor.depthAttachmentPixelFormat = .depth32Float
        // Layered: the vertex shader picks the cube face (`render_target_array_index`).
        descriptor.inputPrimitiveTopology = .triangle
        return try device.makeRenderPipelineState(descriptor: descriptor)
    }

    /// Pass `sampleCount` explicitly when the line pipeline is used outside the MSAA forward
    /// pass: the grid draws in the multisampled forward pass (`formats.sampleCount`), while the
    /// editor overlay lines draw into the resolved single-sample drawable (`1`). A pipeline
    /// whose `rasterSampleCount` does not match its render target trips a Metal assertion.
    nonisolated static func makeViewportGridPipelineState(
        device: MTLDevice,
        library: MTLLibrary,
        formats: MetalViewFormats,
        sampleCount: Int? = nil
    ) throws -> MTLRenderPipelineState {
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexFunction = library.makeFunction(name: "v_viewport_grid")
        descriptor.fragmentFunction = library.makeFunction(name: "f_viewport_grid")
        descriptor.rasterSampleCount = sampleCount ?? formats.sampleCount
        descriptor.colorAttachments[0].pixelFormat = formats.colorPixelFormat
        descriptor.colorAttachments[0].isBlendingEnabled = true
        descriptor.colorAttachments[0].rgbBlendOperation = .add
        descriptor.colorAttachments[0].alphaBlendOperation = .add
        descriptor.colorAttachments[0].sourceRGBBlendFactor = .sourceAlpha
        descriptor.colorAttachments[0].sourceAlphaBlendFactor = .sourceAlpha
        descriptor.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
        descriptor.colorAttachments[0].destinationAlphaBlendFactor = .oneMinusSourceAlpha
        descriptor.depthAttachmentPixelFormat = formats.depthStencilPixelFormat
        return try device.makeRenderPipelineState(descriptor: descriptor)
    }

    nonisolated static func makeViewportGridPlanePipelineState(
        device: MTLDevice,
        library: MTLLibrary,
        formats: MetalViewFormats,
        sampleCount: Int? = nil
    ) throws -> MTLRenderPipelineState {
        try makeViewportGridPlanePipelineState(
            device: device,
            library: library,
            colorPixelFormat: formats.colorPixelFormat,
            depthPixelFormat: formats.depthStencilPixelFormat,
            sampleCount: sampleCount ?? formats.sampleCount
        )
    }

    /// Format-parameterized viewport-grid-plane pipeline (HDR ordering): the HDR scene-color
    /// path needs a variant targeting the `rgba16Float` transient instead of the view's drawable
    /// format. Same shader and alpha-blend state as the view-based overload above.
    nonisolated static func makeViewportGridPlanePipelineState(
        device: MTLDevice,
        library: MTLLibrary,
        colorPixelFormat: MTLPixelFormat,
        depthPixelFormat: MTLPixelFormat,
        sampleCount: Int = 1
    ) throws -> MTLRenderPipelineState {
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexFunction = library.makeFunction(name: "v_viewport_grid_plane")
        descriptor.fragmentFunction = library.makeFunction(name: "f_viewport_grid_plane")
        descriptor.rasterSampleCount = sampleCount
        descriptor.colorAttachments[0].pixelFormat = colorPixelFormat
        descriptor.colorAttachments[0].isBlendingEnabled = true
        descriptor.colorAttachments[0].rgbBlendOperation = .add
        descriptor.colorAttachments[0].alphaBlendOperation = .add
        descriptor.colorAttachments[0].sourceRGBBlendFactor = .sourceAlpha
        descriptor.colorAttachments[0].sourceAlphaBlendFactor = .sourceAlpha
        descriptor.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
        descriptor.colorAttachments[0].destinationAlphaBlendFactor = .oneMinusSourceAlpha
        descriptor.depthAttachmentPixelFormat = depthPixelFormat
        return try device.makeRenderPipelineState(descriptor: descriptor)
    }

    nonisolated static func makeViewportIconPipelineState(
        device: MTLDevice,
        library: MTLLibrary,
        formats: MetalViewFormats
    ) throws -> MTLRenderPipelineState {
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexFunction = library.makeFunction(name: "v_viewport_icon")
        descriptor.fragmentFunction = library.makeFunction(name: "f_viewport_icon")
        descriptor.colorAttachments[0].pixelFormat = formats.colorPixelFormat
        descriptor.colorAttachments[0].isBlendingEnabled = true
        descriptor.colorAttachments[0].rgbBlendOperation = .add
        descriptor.colorAttachments[0].alphaBlendOperation = .add
        descriptor.colorAttachments[0].sourceRGBBlendFactor = .sourceAlpha
        descriptor.colorAttachments[0].sourceAlphaBlendFactor = .sourceAlpha
        descriptor.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
        descriptor.colorAttachments[0].destinationAlphaBlendFactor = .oneMinusSourceAlpha
        descriptor.depthAttachmentPixelFormat = formats.depthStencilPixelFormat
        return try device.makeRenderPipelineState(descriptor: descriptor)
    }

    nonisolated static func makeViewportIconInstancedPipelineState(
        device: MTLDevice,
        library: MTLLibrary,
        formats: MetalViewFormats
    ) throws -> MTLRenderPipelineState {
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexFunction = library.makeFunction(name: "v_viewport_icon_instanced")
        descriptor.fragmentFunction = library.makeFunction(name: "f_viewport_icon")
        descriptor.colorAttachments[0].pixelFormat = formats.colorPixelFormat
        descriptor.colorAttachments[0].isBlendingEnabled = true
        descriptor.colorAttachments[0].rgbBlendOperation = .add
        descriptor.colorAttachments[0].alphaBlendOperation = .add
        descriptor.colorAttachments[0].sourceRGBBlendFactor = .sourceAlpha
        descriptor.colorAttachments[0].sourceAlphaBlendFactor = .sourceAlpha
        descriptor.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
        descriptor.colorAttachments[0].destinationAlphaBlendFactor = .oneMinusSourceAlpha
        descriptor.depthAttachmentPixelFormat = formats.depthStencilPixelFormat
        return try device.makeRenderPipelineState(descriptor: descriptor)
    }

    nonisolated static func makeViewportBillboardPipelineState(
        device: MTLDevice,
        library: MTLLibrary,
        formats: MetalViewFormats,
        blendMode: RendererOverlayBlendMode
    ) throws -> MTLRenderPipelineState {
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexFunction = library.makeFunction(name: "v_viewport_billboard")
        descriptor.fragmentFunction = library.makeFunction(name: "f_viewport_billboard")
        descriptor.colorAttachments[0].pixelFormat = formats.colorPixelFormat
        descriptor.colorAttachments[0].isBlendingEnabled = true
        descriptor.colorAttachments[0].rgbBlendOperation = .add
        descriptor.colorAttachments[0].alphaBlendOperation = .add
        switch blendMode {
        case .alpha:
            descriptor.colorAttachments[0].sourceRGBBlendFactor = .sourceAlpha
            descriptor.colorAttachments[0].sourceAlphaBlendFactor = .sourceAlpha
            descriptor.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
            descriptor.colorAttachments[0].destinationAlphaBlendFactor = .oneMinusSourceAlpha
        case .additive:
            descriptor.colorAttachments[0].sourceRGBBlendFactor = .sourceAlpha
            descriptor.colorAttachments[0].sourceAlphaBlendFactor = .sourceAlpha
            descriptor.colorAttachments[0].destinationRGBBlendFactor = .one
            descriptor.colorAttachments[0].destinationAlphaBlendFactor = .one
        }
        descriptor.depthAttachmentPixelFormat = formats.depthStencilPixelFormat
        return try device.makeRenderPipelineState(descriptor: descriptor)
    }

    static func makeSelectionOutlineMaskPipelineState(
        device: MTLDevice,
        library: MTLLibrary,
        depthPixelFormat: MTLPixelFormat
    ) throws -> MTLRenderPipelineState {
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexDescriptor = makeVertexDescriptor()
        descriptor.vertexFunction = library.makeFunction(name: "v_selection_outline_mask")
        descriptor.fragmentFunction = library.makeFunction(name: "f_selection_outline_mask")
        descriptor.colorAttachments[0].pixelFormat = .r8Unorm
        descriptor.depthAttachmentPixelFormat = depthPixelFormat
        return try device.makeRenderPipelineState(descriptor: descriptor)
    }

    static func makeSelectionOutlineCompositePipelineState(
        device: MTLDevice,
        library: MTLLibrary,
        colorPixelFormat: MTLPixelFormat
    ) throws -> MTLRenderPipelineState {
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexFunction = library.makeFunction(name: "v_selection_outline_fullscreen")
        descriptor.fragmentFunction = library.makeFunction(name: "f_selection_outline_fullscreen")
        descriptor.colorAttachments[0].pixelFormat = colorPixelFormat
        descriptor.colorAttachments[0].isBlendingEnabled = true
        descriptor.colorAttachments[0].rgbBlendOperation = .add
        descriptor.colorAttachments[0].alphaBlendOperation = .add
        descriptor.colorAttachments[0].sourceRGBBlendFactor = .sourceAlpha
        descriptor.colorAttachments[0].sourceAlphaBlendFactor = .sourceAlpha
        descriptor.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
        descriptor.colorAttachments[0].destinationAlphaBlendFactor = .oneMinusSourceAlpha
        return try device.makeRenderPipelineState(descriptor: descriptor)
    }

    static func makeObjectHighlightPipelineState(
        device: MTLDevice,
        library: MTLLibrary,
        colorPixelFormat: MTLPixelFormat
    ) throws -> MTLRenderPipelineState {
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexFunction = library.makeFunction(name: "v_selection_outline_fullscreen")
        descriptor.fragmentFunction = library.makeFunction(name: "f_object_highlight_fullscreen")
        descriptor.colorAttachments[0].pixelFormat = colorPixelFormat
        return try device.makeRenderPipelineState(descriptor: descriptor)
    }

    static func makeSelectionWirePipelineState(
        device: MTLDevice,
        library: MTLLibrary,
        colorPixelFormat: MTLPixelFormat,
        depthPixelFormat: MTLPixelFormat
    ) throws -> MTLRenderPipelineState {
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexFunction = library.makeFunction(name: "v_selection_wire")
        descriptor.fragmentFunction = library.makeFunction(name: "f_selection_wire")
        descriptor.colorAttachments[0].pixelFormat = colorPixelFormat
        descriptor.colorAttachments[0].isBlendingEnabled = true
        descriptor.colorAttachments[0].rgbBlendOperation = .add
        descriptor.colorAttachments[0].alphaBlendOperation = .add
        descriptor.colorAttachments[0].sourceRGBBlendFactor = .sourceAlpha
        descriptor.colorAttachments[0].sourceAlphaBlendFactor = .sourceAlpha
        descriptor.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
        descriptor.colorAttachments[0].destinationAlphaBlendFactor = .oneMinusSourceAlpha
        descriptor.depthAttachmentPixelFormat = depthPixelFormat
        return try device.makeRenderPipelineState(descriptor: descriptor)
    }

    static func makeDownsamplePipelineState(
        device: MTLDevice,
        library: MTLLibrary,
        colorPixelFormat: MTLPixelFormat
    ) throws -> MTLRenderPipelineState {
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexFunction = library.makeFunction(name: "v_selection_outline_fullscreen")
        descriptor.fragmentFunction = library.makeFunction(name: "f_downsample")
        descriptor.colorAttachments[0].pixelFormat = colorPixelFormat
        return try device.makeRenderPipelineState(descriptor: descriptor)
    }

    static func makePathTracerDisplayPipelineState(
        device: MTLDevice,
        library: MTLLibrary,
        colorPixelFormat: MTLPixelFormat
    ) throws -> MTLRenderPipelineState {
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexFunction = library.makeFunction(name: "v_path_tracer_display")
        descriptor.fragmentFunction = library.makeFunction(name: "f_path_tracer_display")
        descriptor.colorAttachments[0].pixelFormat = colorPixelFormat
        return try device.makeRenderPipelineState(descriptor: descriptor)
    }

    static func makeRasterBloomCompositePipelineState(
        device: MTLDevice,
        library: MTLLibrary,
        colorPixelFormat: MTLPixelFormat
    ) throws -> MTLRenderPipelineState {
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexFunction = library.makeFunction(name: "v_raster_post_fullscreen")
        descriptor.fragmentFunction = library.makeFunction(name: "f_raster_bloom_composite")
        descriptor.colorAttachments[0].pixelFormat = colorPixelFormat
        return try device.makeRenderPipelineState(descriptor: descriptor)
    }

    /// Debug buffer visualization: presents an intermediate target instead of
    /// the composited image. `fragmentFunctionName` selects the plain (`f_debug_buffer_view`) or
    /// layered (`f_debug_buffer_view_array`) variant, because the shadow mask is a texture array and
    /// Metal cannot bind one to a `texture2d` slot.
    static func makeDebugBufferViewPipelineState(
        device: MTLDevice,
        library: MTLLibrary,
        fragmentFunctionName: String,
        colorPixelFormat: MTLPixelFormat
    ) throws -> MTLRenderPipelineState {
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexFunction = library.makeFunction(name: "v_raster_post_fullscreen")
        descriptor.fragmentFunction = library.makeFunction(name: fragmentFunctionName)
        descriptor.colorAttachments[0].pixelFormat = colorPixelFormat
        return try device.makeRenderPipelineState(descriptor: descriptor)
    }

    /// HDR ordering: weighted-OIT HDR compose (`f_weighted_oit_compose`) — folds the transparent
    /// layer into the HDR scene color before the TAA resolve. Blend `source * 1 + destination *
    /// sourceAlpha` with the fragment emitting premultiplied `(transparent * (1 - revealage),
    /// revealage)` reproduces the classic weighted-OIT compose exactly (see PostProcess.metal).
    nonisolated static func makeWeightedOITComposePipelineState(
        device: MTLDevice,
        library: MTLLibrary,
        colorPixelFormat: MTLPixelFormat
    ) throws -> MTLRenderPipelineState {
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexFunction = library.makeFunction(name: "v_raster_post_fullscreen")
        descriptor.fragmentFunction = library.makeFunction(name: "f_weighted_oit_compose")
        descriptor.colorAttachments[0].pixelFormat = colorPixelFormat
        descriptor.colorAttachments[0].isBlendingEnabled = true
        descriptor.colorAttachments[0].rgbBlendOperation = .add
        descriptor.colorAttachments[0].alphaBlendOperation = .add
        descriptor.colorAttachments[0].sourceRGBBlendFactor = .one
        // Source alpha is revealage for RGB blending only. Keep the opaque AO code for post.
        descriptor.colorAttachments[0].sourceAlphaBlendFactor = .zero
        descriptor.colorAttachments[0].destinationRGBBlendFactor = .sourceAlpha
        descriptor.colorAttachments[0].destinationAlphaBlendFactor = .one
        return try device.makeRenderPipelineState(descriptor: descriptor)
    }

    /// Composites a reduced-resolution premultiplied HDR source back onto a full-resolution target
    /// source-over: `dst = src + dst * (1 - src.a)`.
    nonisolated static func makeReducedResolutionCompositePipelineState(
        device: MTLDevice,
        library: MTLLibrary,
        colorPixelFormat: MTLPixelFormat
    ) throws -> MTLRenderPipelineState {
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexFunction = library.makeFunction(name: "v_raster_post_fullscreen")
        descriptor.fragmentFunction = library.makeFunction(name: "f_reduced_resolution_composite")
        // Coverage weights RGB, but must never blend into the packed indirect-light share.
        descriptor.colorAttachments[0].writeMask = [.red, .green, .blue]
        descriptor.colorAttachments[0].pixelFormat = colorPixelFormat
        descriptor.colorAttachments[0].isBlendingEnabled = true
        descriptor.colorAttachments[0].rgbBlendOperation = .add
        descriptor.colorAttachments[0].alphaBlendOperation = .add
        descriptor.colorAttachments[0].sourceRGBBlendFactor = .one
        descriptor.colorAttachments[0].sourceAlphaBlendFactor = .one
        descriptor.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
        descriptor.colorAttachments[0].destinationAlphaBlendFactor = .oneMinusSourceAlpha
        return try device.makeRenderPipelineState(descriptor: descriptor)
    }

    /// The deferred reduced-resolution volumetric raymarch pipeline (`f_volumetric`): a fullscreen
    /// triangle writing premultiplied in-scatter + coverage to an `rgba16Float` target and the marched
    /// device depth to an `r32Float` target (no blending, no depth attachment). The result is
    /// composited by ``makeReducedResolutionCompositePipelineState(device:library:colorPixelFormat:)``.
    nonisolated static func makeVolumetricPipelineState(
        device: MTLDevice,
        library: MTLLibrary
    ) throws -> MTLRenderPipelineState {
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexFunction = library.makeFunction(name: "v_volumetric")
        descriptor.fragmentFunction = library.makeFunction(name: "f_volumetric")
        descriptor.colorAttachments[0].pixelFormat = .rgba16Float
        descriptor.colorAttachments[1].pixelFormat = .r32Float
        return try device.makeRenderPipelineState(descriptor: descriptor)
    }

    /// A fullscreen `rgba16Float` pipeline for a mip-chain bloom pass. `additiveBlending` enables
    /// one-to-one additive blend (used by the upsample-accumulate pass).
    static func makeBloomMipPipelineState(
        device: MTLDevice,
        library: MTLLibrary,
        fragmentFunctionName: String,
        additiveBlending: Bool
    ) throws -> MTLRenderPipelineState {
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexFunction = library.makeFunction(name: "v_raster_post_fullscreen")
        descriptor.fragmentFunction = library.makeFunction(name: fragmentFunctionName)
        descriptor.colorAttachments[0].pixelFormat = .rgba16Float
        if additiveBlending {
            descriptor.colorAttachments[0].isBlendingEnabled = true
            descriptor.colorAttachments[0].rgbBlendOperation = .add
            descriptor.colorAttachments[0].alphaBlendOperation = .add
            descriptor.colorAttachments[0].sourceRGBBlendFactor = .one
            descriptor.colorAttachments[0].sourceAlphaBlendFactor = .one
            descriptor.colorAttachments[0].destinationRGBBlendFactor = .one
            descriptor.colorAttachments[0].destinationAlphaBlendFactor = .one
        }
        return try device.makeRenderPipelineState(descriptor: descriptor)
    }

    static func makeDepthState(device: MTLDevice) -> MTLDepthStencilState? {
        let descriptor = MTLDepthStencilDescriptor()
        descriptor.depthCompareFunction = .less
        descriptor.isDepthWriteEnabled = true
        return device.makeDepthStencilState(descriptor: descriptor)
    }

    static func makeDepthReadOnlyState(device: MTLDevice) -> MTLDepthStencilState? {
        let descriptor = MTLDepthStencilDescriptor()
        descriptor.depthCompareFunction = .lessEqual
        descriptor.isDepthWriteEnabled = false
        return device.makeDepthStencilState(descriptor: descriptor)
    }

    static func makeDepthAlwaysReadOnlyState(device: MTLDevice) -> MTLDepthStencilState? {
        let descriptor = MTLDepthStencilDescriptor()
        descriptor.depthCompareFunction = .always
        descriptor.isDepthWriteEnabled = false
        return device.makeDepthStencilState(descriptor: descriptor)
    }

    static func makeDepthAlwaysWriteState(device: MTLDevice) -> MTLDepthStencilState? {
        let descriptor = MTLDepthStencilDescriptor()
        descriptor.depthCompareFunction = .always
        descriptor.isDepthWriteEnabled = true
        return device.makeDepthStencilState(descriptor: descriptor)
    }

    static func makeDefaultSamplerState(device: MTLDevice) -> MTLSamplerState? {
        let descriptor = MTLSamplerDescriptor()
        descriptor.minFilter = .linear
        descriptor.magFilter = .linear
        descriptor.mipFilter = .linear
        descriptor.sAddressMode = .repeat
        descriptor.tAddressMode = .repeat
        descriptor.maxAnisotropy = 8
        return device.makeSamplerState(descriptor: descriptor)
    }

    /// Point sampling of mip level 0, for materials with `MaterialTextureFiltering.nearest`.
    static func makeNearestSamplerState(device: MTLDevice) -> MTLSamplerState? {
        let descriptor = MTLSamplerDescriptor()
        descriptor.minFilter = .nearest
        descriptor.magFilter = .nearest
        descriptor.mipFilter = .notMipmapped
        descriptor.sAddressMode = .repeat
        descriptor.tAddressMode = .repeat
        return device.makeSamplerState(descriptor: descriptor)
    }

    /// Bilinear sampling of mip level 0, for materials with `MaterialTextureFiltering.bilinear`.
    static func makeBilinearSamplerState(device: MTLDevice) -> MTLSamplerState? {
        let descriptor = MTLSamplerDescriptor()
        descriptor.minFilter = .linear
        descriptor.magFilter = .linear
        descriptor.mipFilter = .notMipmapped
        descriptor.sAddressMode = .repeat
        descriptor.tAddressMode = .repeat
        return device.makeSamplerState(descriptor: descriptor)
    }

    /// The comparison sampler every shadow map is read with. It repeats: a directional cascade is
    /// stored wrapped (`DirectionalShadowWindow`), so its PCF taps continue across the texture's edge.
    /// The spot maps it also reads end outside their cone, where a tap that wraps lands on texels no
    /// lit fragment's shadow depends on.
    static func makeShadowSamplerState(device: MTLDevice) -> MTLSamplerState? {
        let descriptor = MTLSamplerDescriptor()
        descriptor.minFilter = .linear
        descriptor.magFilter = .linear
        descriptor.mipFilter = .notMipmapped
        descriptor.sAddressMode = .repeat
        descriptor.tAddressMode = .repeat
        descriptor.compareFunction = .lessEqual
        return device.makeSamplerState(descriptor: descriptor)
    }

    private nonisolated static func makeVertexDescriptor() -> MTLVertexDescriptor {
        let descriptor = MTLVertexDescriptor()
        descriptor.attributes[0].format = .float3
        descriptor.attributes[0].offset = 0
        descriptor.attributes[0].bufferIndex = 0

        descriptor.attributes[1].format = .float3
        descriptor.attributes[1].offset = 12
        descriptor.attributes[1].bufferIndex = 0

        descriptor.attributes[2].format = .float3
        descriptor.attributes[2].offset = 24
        descriptor.attributes[2].bufferIndex = 0

        descriptor.attributes[3].format = .float2
        descriptor.attributes[3].offset = 36
        descriptor.attributes[3].bufferIndex = 0

        // Secondary UV (lightmaps).
        descriptor.attributes[4].format = .float2
        descriptor.attributes[4].offset = 44
        descriptor.attributes[4].bufferIndex = 0

        // Authored tangent (`VertexTangent`): xyz direction and the bitangent sign in w; zero when absent.
        descriptor.attributes[5].format = .int1010102Normalized
        descriptor.attributes[5].offset = 52
        descriptor.attributes[5].bufferIndex = 0

        descriptor.layouts[0].stride = 56
        descriptor.layouts[0].stepRate = 1
        descriptor.layouts[0].stepFunction = .perVertex
        return descriptor
    }
}
