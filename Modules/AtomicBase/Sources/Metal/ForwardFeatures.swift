import Metal

/// The feature groups a forward pipeline shades with. Mirrors `forwardFeature*` in
/// `AtomicForwardShading.h` (`kForwardFeatures`); a pipeline built without a group compiles its code
/// out, which is only valid for frames whose draws cannot need it.
struct ForwardFeatures: OptionSet, Hashable, Sendable {
    let rawValue: UInt32

    static let pointSpotLights = ForwardFeatures(rawValue: 1 << 0)
    static let areaLights = ForwardFeatures(rawValue: 1 << 1)
    static let rayTracedShadows = ForwardFeatures(rawValue: 1 << 2)
    static let skyOcclusion = ForwardFeatures(rawValue: 1 << 3)
    static let probeVolume = ForwardFeatures(rawValue: 1 << 4)
    static let screenSpaceGI = ForwardFeatures(rawValue: 1 << 5)
    static let volumetrics = ForwardFeatures(rawValue: 1 << 6)
    static let atmosphere = ForwardFeatures(rawValue: 1 << 7)
    /// Clearcoat, sheen, fibre and anisotropy.
    static let surfaceLobes = ForwardFeatures(rawValue: 1 << 8)
    static let subsurface = ForwardFeatures(rawValue: 1 << 9)
    static let transmission = ForwardFeatures(rawValue: 1 << 10)
    static let imageBasedLighting = ForwardFeatures(rawValue: 1 << 11)
    static let debugViews = ForwardFeatures(rawValue: 1 << 12)
    /// The additive dynamic-light overlay of unlit materials.
    static let unlitOverlay = ForwardFeatures(rawValue: 1 << 13)
    /// Traced reflections in the specular lobes.
    static let reflections = ForwardFeatures(rawValue: 1 << 14)
    /// The scene lightmap's baked indirect light.
    static let lightmap = ForwardFeatures(rawValue: 1 << 15)
    /// The interior daylight's sky layer and room grid.
    static let interiorDaylight = ForwardFeatures(rawValue: 1 << 16)

    /// Every group: what a pipeline that may draw anything uses.
    static let all = ForwardFeatures(rawValue: .max)
}

extension ForwardFeatures {
    /// The groups `frame`'s draws can need. Every gate below is the condition the shader itself tests
    /// before it runs the group, read from the same uniforms, so leaving a group out changes no pixel.
    /// `snapshot`'s materials bound the surface groups; host shader materials bind their own pipelines
    /// but fall back to `f_main`, so their fallback surfaces count too.
    init(frame: GPUFrameUniforms, snapshot: RenderFrameSnapshot) {
        var features: ForwardFeatures = []

        for light in snapshot.lights {
            switch light.type {
            case .point, .spot: features.insert(.pointSpotLights)
            case .area: features.insert(.areaLights)
            case .directional, .ambient: break
            }
        }
        if frame.rtShadowOptions.x > 0.5 { features.insert(.rayTracedShadows) }
        if frame.skyOcclusionParams.x > 0.5 { features.insert(.skyOcclusion) }
        if frame.probeVolumeOrigin.w > 0.5 { features.insert(.probeVolume) }
        if frame.ssgiOptions.x > 0.5 { features.insert(.screenSpaceGI) }
        if frame.reflectionOptions.x > 0.5 { features.insert(.reflections) }
        if frame.lightmapParams.x > 0.5 { features.insert(.lightmap) }
        if frame.interiorDaylightParams.x >= 0 || frame.interiorDaylightParams.y > 0.5 {
            features.insert(.interiorDaylight)
        }
        if frame.volumetricParams.x > 0.5 { features.insert(.volumetrics) }
        if frame.atmosphereEnabledRadii.x > 0.5 { features.insert(.atmosphere) }
        if frame.iblParameters.x > 0.5 || frame.iblParameters.y > 0.5 { features.insert(.imageBasedLighting) }
        if frame.rendererOptions.x > 0.5 { features.insert(.debugViews) }

        var seen = Set<ObjectIdentifier>()
        for cold in snapshot.visibleItems.cold where seen.insert(ObjectIdentifier(cold.materialBox)).inserted {
            features.formUnion(Self.surfaceFeatures(of: cold.material))
        }

        self = features
    }

    /// The surface groups `material` can need when `f_main` draws it.
    private static func surfaceFeatures(of material: RasterMaterialSnapshot) -> ForwardFeatures {
        switch material {
        case .basic(let basic): return surfaceFeatures(of: basic.surface)
        case .grid(let grid): return surfaceFeatures(of: grid.surface)
        case .texture(let texture): return surfaceFeatures(of: texture.surface)
        case .shader(let shader): return surfaceFeatures(of: shader.fallback.surface)
        case .portalBackdrop, .fallback: return []
        }
    }

    private static func surfaceFeatures(of surface: SurfaceProperties) -> ForwardFeatures {
        var features: ForwardFeatures = []
        if surface.clearcoat > 0 || surface.sheen > 0 || surface.anisotropy > 0 { features.insert(.surfaceLobes) }
        if surface.subsurface > 0 { features.insert(.subsurface) }
        if surface.transmission > 0 { features.insert(.transmission) }
        if surface.dynamicLightOverlay.isEnabled { features.insert(.unlitOverlay) }
        return features
    }
}

/// A forward pipeline compiled for some ``ForwardFeatures``, with the encoder slots it reads.
struct SpecializedForwardPipeline: @unchecked Sendable {
    let state: MTLRenderPipelineState
    let bindingUsage: RenderPipelineBindingUsage
}
