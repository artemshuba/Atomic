// atomic-feature: lighting.analytic_lights

//
//  LightComponent.swift
//  AtomicBase
//
//  Created by Artem Shuba on 27/11/2025.
//

import Foundation

/// The kind of light a ``LightComponent`` represents.
public enum LightType: Equatable, Sendable {
    /// Omni-directional point light, attenuated over ``LightComponent/range``.
    case point
    /// Infinitely distant light with parallel rays along the node's forward axis (e.g. the sun).
    case directional
    /// Cone-shaped light along the node's forward axis (see the cone-angle properties).
    case spot
    /// Uniform fill light with no position or direction; contributes to the scene's ambient term.
    case ambient
    /// Rectangular area light. The rect is centered on the node's position, emits along the node's
    /// forward axis, and spans ``LightComponent/areaWidth`` × ``LightComponent/areaHeight`` along the
    /// node's right/up axes. Realtime raster shades it analytically with the baked LTC (Linearly
    /// Transformed Cosines) fit — soft wrap diffuse plus a shape-correct stretched specular
    /// highlight. One-sided by default (``LightComponent/isTwoSided``); attenuated over
    /// ``LightComponent/range`` for culling with a smooth distance window.
    case area
}

/// Authored units for ``LightComponent/intensity``. `legacy` preserves the pre-physical Atomic
/// multiplier; the other cases follow HDRP-style authoring and are converted to renderer units when a
/// frame is collected.
public enum LightIntensityUnit: String, CaseIterable, Codable, Equatable, Sendable {
    /// Atomic's original unitless multiplier. This is the default for old scenes.
    case legacy
    /// Luminous flux in lumens.
    case lumen
    /// Luminous intensity in candelas.
    case candela
    /// Illuminance in lux. Directional lights use lux directly; finite lights use `luxAtDistance`.
    case lux
    /// Luminance in nits (cd/m^2), primarily for area lights.
    case nits
    /// Exposure-value authoring at ISO 100. Converted as an artist-facing approximation.
    case ev100

    /// Stable spelling used in `.ascene` files.
    public var sceneName: String { rawValue }

    /// Human-readable title for editor UI.
    public var title: String {
        switch self {
        case .legacy: return "Legacy"
        case .lumen: return "Lumen"
        case .candela: return "Candela"
        case .lux: return "Lux"
        case .nits: return "Nits"
        case .ev100: return "EV100"
        }
    }
}

/// Distance-falloff curve of a finite (point/spot) light over its ``LightComponent/range``. All
/// curves reach exactly zero at `range`, so light culling and tiling are unaffected by the choice.
public enum LightDistanceFalloff: Equatable, Sendable {
    /// Smooth quadratic window `(1 − d/range)²` — the default, and the previous behavior for every
    /// existing scene. Falls off quickly and eases into zero at range.
    case smooth
    /// Linear window `1 − d/range`: brightness decreases linearly to zero at range. The classic
    /// lightmap-era falloff — a light of a given range visibly reaches most of that range, which
    /// suits additive dynamic lights over baked lighting (see ``DynamicLightOverlay``).
    case linear
    /// Inverse square, as real light falls off: `1 / d²`, the light's intensity being what it gives at one metre,
    /// under a window `(1 − (d/range)⁴)²` that leaves it whole over most of the range. For lights authored in
    /// physical units; give it a range at which its light no longer matters. Within 10 cm it stays as it is there.
    case inverseSquare

    /// GPU encoding packed into the light buffer (0 = smooth, 1 = linear, 2 = inverse square).
    var shaderValue: Float {
        switch self {
        case .smooth: return 0
        case .linear: return 1
        case .inverseSquare: return 2
        }
    }

    /// Stable spelling used by the scene format. Kept separate from the case names so a future
    /// rename of the Swift case cannot silently invalidate archives.
    public var sceneName: String {
        switch self {
        case .smooth: return "smooth"
        case .linear: return "linear"
        case .inverseSquare: return "inverseSquare"
        }
    }

    /// Fails on an unrecognized spelling so a loader can report it rather than substitute a curve
    /// the scene did not ask for.
    public init?(sceneName: String) {
        switch sceneName.lowercased() {
        case "smooth": self = .smooth
        case "linear": self = .linear
        case "inversesquare": self = .inverseSquare
        default: return nil
        }
    }
}

/// How a shadow-casting ``LightComponent`` computes its shadow. Technique-neutral and generic.
public enum LightShadowTechnique: Equatable, Sendable, CaseIterable, RenderSettingChoice {
    /// The scene-wide technique, ``RendererShadowSettings/technique``. The default for new lights:
    /// one decision per scene, with a per-light exception still available below. Resolved when the
    /// scene is collected for rendering, so no renderer consumer ever sees this case.
    case inherit
    /// Rasterized shadow map (cascaded for directional, cube for point, perspective for spot).
    /// Unchanged behavior for every existing scene, and the scene-wide default.
    case shadowMap
    /// Hardware ray-traced soft shadow, traced through the renderer's shared acceleration structure.
    /// Requires ``LightComponent/castsShadows`` and
    /// ``RendererShadowSettings/allowsRayTracedShadows`` on an RT-capable device; otherwise the light
    /// silently falls back to a shadow map. Penumbra width comes from ``LightComponent/angularRadius``
    /// (directional) or ``LightComponent/sourceRadius`` (point/spot).
    case rayTraced

    /// Stable spelling used by the scene format.
    public var sceneName: String {
        switch self {
        case .inherit: return "inherit"
        case .shadowMap: return "shadowMap"
        case .rayTraced: return "rayTraced"
        }
    }

    /// The technique a light with this value actually renders with, given the scene-wide choice.
    public func resolved(sceneWide: LightShadowTechnique) -> LightShadowTechnique {
        switch self {
        case .inherit: return sceneWide == .inherit ? .shadowMap : sceneWide
        case .shadowMap, .rayTraced: return self
        }
    }

    public var renderSettingTitle: String {
        switch self {
        case .inherit: return "Inherit"
        case .shadowMap: return "Shadow Maps"
        case .rayTraced: return "Ray Traced"
        }
    }

    /// Fails on an unrecognized spelling so a loader can report it rather than substitute a
    /// technique the scene did not ask for.
    public init?(sceneName: String) {
        switch sceneName.lowercased() {
        case "inherit": self = .inherit
        case "shadowmap", "shadow_map": self = .shadowMap
        case "raytraced", "ray_traced": self = .rayTraced
        default: return nil
        }
    }
}

/// Makes a node emit light. Position and direction come from the owning node's transform; the
/// remaining properties shape intensity, falloff, shadows, and (for spots) the cone.
public class LightComponent: Component {
    /// Purely declarative: it carries data the renderer reads, and never behaves per step.
    public var wantsFixedUpdate: Bool { false }

    public weak var node: Node?
    /// The light's kind (see ``LightType``).
    public var type: LightType
    /// Linear RGB color/tint of the emitted light.
    public var color: Vector3
    /// Brightness multiplier applied to ``color``.
    public var intensity: Float {
        didSet { intensity = Self.sanitizeIntensity(intensity, unit: intensityUnit) }
    }
    /// Unit used to interpret ``intensity`` before it is converted to renderer units.
    public var intensityUnit: LightIntensityUnit {
        didSet { intensity = Self.sanitizeIntensity(intensity, unit: intensityUnit) }
    }
    /// Additional dimmer applied after unit conversion. Useful for fades without changing the
    /// authored photometric value.
    public var intensityMultiplier: Float {
        didSet { intensityMultiplier = Self.sanitizeNonNegative(intensityMultiplier, fallback: 1) }
    }
    /// Falloff distance in meters for point/spot lights (ignored by directional/ambient).
    public var range: Float
    /// Distance-falloff curve over ``range`` for point/spot lights (ignored by directional, ambient,
    /// and area lights). Default ``LightDistanceFalloff/smooth`` keeps the existing look; applies to
    /// realtime raster direct lighting, volumetric injection, and the path tracer alike.
    ///
    /// Native scenes and recipe light descriptors preserve this value; omitted fields default to smooth.
    public var distanceFalloff: LightDistanceFalloff
    /// Distance at which finite lights using ``LightIntensityUnit/lux`` match the authored lux value.
    public var luxAtDistance: Float {
        didSet { luxAtDistance = Self.sanitizePositive(luxAtDistance, fallback: Self.defaultLuxAtDistance) }
    }
    /// Physical radius in meters: progressive path-tracer area-light sampling, and for a point light's
    /// shadow map how near a caster may be and still cast (three radii). Zero keeps legacy point/spot
    /// behavior.
    public var sourceRadius: Float
    /// Requests a shadow map within the renderer's budget (directional → cascades, point → cube,
    /// spot → perspective). Raster cascades select the strongest opted-in directional light.
    /// For compatibility, if no directional opts in, the first submitted directional still owns
    /// cascades; disable ``RendererShadowSettings/isEnabled`` to turn off raster shadows globally.
    /// Point/spot maps and ray-traced selection require this flag.
    public var castsShadows: Bool
    /// How this light computes its shadow when ``castsShadows`` is set. Default
    /// ``LightShadowTechnique/inherit`` takes the scene-wide ``RendererShadowSettings/technique``;
    /// ``LightShadowTechnique/shadowMap`` / ``LightShadowTechnique/rayTraced`` pin this light
    /// regardless of it (a ray-traced shadow falls back to a shadow map on non-RT devices or when the
    /// renderer's ``RendererShadowSettings/allowsRayTracedShadows`` master enable is off).
    public var shadowTechnique: LightShadowTechnique
    /// Angular radius of a directional light's source disk, in radians (e.g. the sun subtends ≈0.0047 rad).
    /// Softens a ray-traced directional shadow's penumbra; ignored by the shadow-map path and by
    /// non-directional lights (which soften from ``sourceRadius``). Default 0 = a hard ray-traced edge.
    public var angularRadius: Float
    /// Whether this light contributes to renderer-level participating media when volumetrics are
    /// enabled. Default `true` keeps direct lights visible in fog/light shafts; ambient lights are
    /// ignored by volumetric light injection regardless of this flag.
    public var participatesInVolumetrics: Bool
    /// Multiplier applied only to participating-media injection for this light.
    public var volumetricMultiplier: Float {
        didSet { volumetricMultiplier = Self.sanitizeNonNegative(volumetricMultiplier, fallback: 1) }
    }
    /// Spot cone half-angles in radians (ignored by other light types). Full intensity inside
    /// `innerConeAngle`, smoothly fading to zero at `outerConeAngle`. The light points along the
    /// node's forward axis. `outerConeAngle` also sets the spot shadow map's field of view.
    public var innerConeAngle: Float
    /// Outer spot cone half-angle in radians.
    public var outerConeAngle: Float
    /// Width in meters of an ``LightType/area`` rect along the node's right axis (ignored by other
    /// light types). Clamped to a small positive minimum when the light is submitted.
    public var areaWidth: Float
    /// Height in meters of an ``LightType/area`` rect along the node's up axis (ignored by other
    /// light types).
    public var areaHeight: Float
    /// Whether an ``LightType/area`` rect emits from both faces. Default `false`: it emits only
    /// along the node's forward axis (the studio-softbox look); surfaces behind the rect receive
    /// nothing. Ignored by other light types.
    public var isTwoSided: Bool
    /// The lighting channels this light reaches: it lights a mesh only when they share a channel
    /// (``LightingChannels``). Default ``LightingChannels/all``. Realtime raster only.
    public var lightingChannels: LightingChannels = .all
    /// The shade round a ``LightType/point`` light, along the node's up axis (``LightShade``). `nil`, the
    /// default, lets the light out whole in every direction. Ignored by other light types.
    public var shade: LightShade?

    /// Sensible default spot cone (≈25° inner / ≈35° outer half-angles). `nonisolated` so they can
    /// be referenced as default argument values from nonisolated initializers (`RenderLight`, etc.).
    public nonisolated static let defaultInnerConeAngle: Float = 25.0 * .pi / 180.0
    /// Default outer spot cone half-angle in radians.
    public nonisolated static let defaultOuterConeAngle: Float = 35.0 * .pi / 180.0
    /// Default source radius for finite lights.
    public nonisolated static let defaultSourceRadius: Float = 0.0
    /// Default edge length in meters for an ``LightType/area`` rect.
    public nonisolated static let defaultAreaExtent: Float = 1.0
    /// HDRP-style punctual default used to map lumens into Atomic renderer units.
    public nonisolated static let defaultPunctualLumens: Float = 600.0
    /// HDRP-style area default used to map lumens into Atomic renderer units.
    public nonisolated static let defaultAreaLumens: Float = 200.0
    /// HDRP's default directional value is pi lux, which maps cleanly to Atomic's legacy `1`.
    public nonisolated static let defaultDirectionalLux: Float = .pi
    /// Default distance for finite lux-at-distance authoring.
    public nonisolated static let defaultLuxAtDistance: Float = 1.0

    /// Creates a light. Defaults make a white point light that does not cast shadows.
    public init(type: LightType = .point,
                color: Vector3 = Vector3(1, 1, 1),
                intensity: Float = 1.0,
                intensityUnit: LightIntensityUnit = .legacy,
                intensityMultiplier: Float = 1.0,
                range: Float = 10.0,
                distanceFalloff: LightDistanceFalloff = .smooth,
                luxAtDistance: Float = LightComponent.defaultLuxAtDistance,
                sourceRadius: Float = LightComponent.defaultSourceRadius,
                castsShadows: Bool = false,
                shadowTechnique: LightShadowTechnique = .inherit,
                angularRadius: Float = 0,
                participatesInVolumetrics: Bool = true,
                volumetricMultiplier: Float = 1.0,
                innerConeAngle: Float = LightComponent.defaultInnerConeAngle,
                outerConeAngle: Float = LightComponent.defaultOuterConeAngle,
                areaWidth: Float = LightComponent.defaultAreaExtent,
                areaHeight: Float = LightComponent.defaultAreaExtent,
                isTwoSided: Bool = false) {
        self.type = type
        self.color = color
        self.intensityUnit = intensityUnit
        self.intensity = Self.sanitizeIntensity(intensity, unit: intensityUnit)
        self.intensityMultiplier = Self.sanitizeNonNegative(intensityMultiplier, fallback: 1)
        self.range = range
        self.distanceFalloff = distanceFalloff
        self.luxAtDistance = Self.sanitizePositive(luxAtDistance, fallback: Self.defaultLuxAtDistance)
        self.sourceRadius = max(0, sourceRadius)
        self.castsShadows = castsShadows
        self.shadowTechnique = shadowTechnique
        self.angularRadius = max(0, angularRadius)
        self.participatesInVolumetrics = participatesInVolumetrics
        self.volumetricMultiplier = Self.sanitizeNonNegative(volumetricMultiplier, fallback: 1)
        self.innerConeAngle = innerConeAngle
        self.outerConeAngle = outerConeAngle
        self.areaWidth = max(0, areaWidth)
        self.areaHeight = max(0, areaHeight)
        self.isTwoSided = isTwoSided
    }

    /// Intensity converted to Atomic's renderer units, including ``intensityMultiplier``.
    public var rendererIntensity: Float {
        Self.rendererIntensity(
            type: type,
            authoredIntensity: intensity,
            unit: intensityUnit,
            intensityMultiplier: intensityMultiplier,
            luxAtDistance: luxAtDistance,
            areaWidth: areaWidth,
            areaHeight: areaHeight,
            isTwoSided: isTwoSided
        )
    }

    /// Per-light scale for volumetric injection. `0` means "do not inject this light into media".
    public var rendererVolumetricMultiplier: Float {
        participatesInVolumetrics ? volumetricMultiplier : 0
    }

    /// Converts HDRP-like authored units into Atomic's existing unitless renderer scale. The mapping
    /// preserves old `legacy` behavior and anchors common HDRP defaults near Atomic's old `1`.
    public nonisolated static func rendererIntensity(
        type: LightType,
        authoredIntensity: Float,
        unit: LightIntensityUnit,
        intensityMultiplier: Float,
        luxAtDistance: Float,
        areaWidth: Float,
        areaHeight: Float,
        isTwoSided: Bool
    ) -> Float {
        let multiplier = sanitizeNonNegative(intensityMultiplier, fallback: 1)
        guard multiplier > 0 else { return 0 }

        if unit == .ev100 {
            return max(0, ev100ToRendererUnits(authoredIntensity, type: type, luxAtDistance: luxAtDistance,
                                               areaWidth: areaWidth, areaHeight: areaHeight,
                                               isTwoSided: isTwoSided)) * multiplier
        }

        let value = sanitizeNonNegative(authoredIntensity, fallback: 0)
        guard value > 0 else { return 0 }

        let converted: Float
        switch unit {
        case .legacy:
            converted = value
        case .lumen:
            converted = type == .area ? value / defaultAreaLumens : value / defaultPunctualLumens
        case .candela:
            converted = candelasToPunctualRendererUnits(value)
        case .lux:
            if type == .directional {
                converted = value / defaultDirectionalLux
            } else {
                let distance = sanitizePositive(luxAtDistance, fallback: defaultLuxAtDistance)
                converted = candelasToPunctualRendererUnits(value * distance * distance)
            }
        case .nits:
            if type == .area {
                let area = max(0.0001, areaWidth) * max(0.0001, areaHeight)
                let faces: Float = isTwoSided ? 2 : 1
                converted = (value * area * .pi * faces) / defaultAreaLumens
            } else {
                converted = candelasToPunctualRendererUnits(value)
            }
        case .ev100:
            converted = 0
        }

        return max(0, converted) * multiplier
    }

    nonisolated private static func candelasToPunctualRendererUnits(_ candelas: Float) -> Float {
        candelas * (4 * .pi) / defaultPunctualLumens
    }

    nonisolated private static func ev100ToRendererUnits(
        _ ev100: Float,
        type: LightType,
        luxAtDistance: Float,
        areaWidth: Float,
        areaHeight: Float,
        isTwoSided: Bool
    ) -> Float {
        let clampedEV = min(max(ev100, -16), 32)
        switch type {
        case .directional:
            // EV15 lands around direct sunlight (~80k lux), close enough for artist presets.
            let lux = pow(2, clampedEV) * 2.5
            return lux / defaultDirectionalLux
        case .area:
            // Approximate EV100 scene luminance in cd/m^2.
            let nits = pow(2, clampedEV - 3)
            return rendererIntensity(type: .area, authoredIntensity: nits, unit: .nits,
                                     intensityMultiplier: 1, luxAtDistance: luxAtDistance,
                                     areaWidth: areaWidth, areaHeight: areaHeight,
                                     isTwoSided: isTwoSided)
        default:
            let lux = pow(2, clampedEV) * 2.5
            return rendererIntensity(type: type, authoredIntensity: lux, unit: .lux,
                                     intensityMultiplier: 1, luxAtDistance: luxAtDistance,
                                     areaWidth: areaWidth, areaHeight: areaHeight,
                                     isTwoSided: isTwoSided)
        }
    }

    nonisolated private static func sanitizeNonNegative(_ value: Float, fallback: Float) -> Float {
        value.isFinite ? max(0, value) : fallback
    }

    nonisolated private static func sanitizePositive(_ value: Float, fallback: Float) -> Float {
        value.isFinite && value > 0 ? value : fallback
    }

    nonisolated private static func sanitizeIntensity(_ value: Float, unit: LightIntensityUnit) -> Float {
        guard value.isFinite else { return 0 }
        return unit == .ev100 ? value : max(0, value)
    }
}
