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

/// How a shadow-casting ``LightComponent`` computes its shadow. Technique-neutral and generic.
public enum LightShadowTechnique: Equatable, Sendable {
    /// Rasterized shadow map (cascaded for directional, cube for point, perspective for spot). The
    /// default; unchanged behavior for every existing scene.
    case shadowMap
    /// Hardware ray-traced soft shadow, traced through the renderer's shared acceleration structure.
    /// Requires ``LightComponent/castsShadows`` and
    /// ``RendererShadowSettings/allowsRayTracedShadows`` on an RT-capable device; otherwise the light
    /// silently falls back to a shadow map. Penumbra width comes from ``LightComponent/angularRadius``
    /// (directional) or ``LightComponent/sourceRadius`` (point/spot).
    case rayTraced
}

/// Makes a node emit light. Position and direction come from the owning node's transform; the
/// remaining properties shape intensity, falloff, shadows, and (for spots) the cone.
public class LightComponent: Component {
    public weak var node: Node?
    /// The light's kind (see ``LightType``).
    public var type: LightType
    /// Linear RGB color/tint of the emitted light.
    public var color: Vector3
    /// Brightness multiplier applied to ``color``.
    public var intensity: Float
    /// Falloff distance in meters for point/spot lights (ignored by directional/ambient).
    public var range: Float
    /// Physical radius in meters for progressive path-tracer area-light sampling. Zero keeps
    /// legacy point/spot behavior.
    public var sourceRadius: Float
    /// Whether this light casts shadows. The renderer's shadow budget is limited, so only lights
    /// that opt in are given a shadow map (directional → cascaded map, point → cube map,
    /// spot → single perspective map).
    public var castsShadows: Bool
    /// How this light computes its shadow when ``castsShadows`` is set. Default ``LightShadowTechnique/shadowMap``
    /// keeps the rasterized shadow map. ``LightShadowTechnique/rayTraced`` opts the light into hardware
    /// ray-traced soft shadows (falling back to a shadow map on non-RT devices or when the renderer's
    /// ``RendererShadowSettings/allowsRayTracedShadows`` master enable is off).
    public var shadowTechnique: LightShadowTechnique
    /// Angular radius of a directional light's source disk, in radians (e.g. the sun subtends ≈0.0047 rad).
    /// Softens a ray-traced directional shadow's penumbra; ignored by the shadow-map path and by
    /// non-directional lights (which soften from ``sourceRadius``). Default 0 = a hard ray-traced edge.
    public var angularRadius: Float
    /// Whether this light contributes to renderer-level participating media when volumetrics are
    /// enabled. Default `true` keeps direct lights visible in fog/light shafts; ambient lights are
    /// ignored by volumetric light injection regardless of this flag.
    public var participatesInVolumetrics: Bool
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

    /// Sensible default spot cone (≈25° inner / ≈35° outer half-angles). `nonisolated` so they can
    /// be referenced as default argument values from nonisolated initializers (`RenderLight`, etc.).
    public nonisolated static let defaultInnerConeAngle: Float = 25.0 * .pi / 180.0
    /// Default outer spot cone half-angle in radians.
    public nonisolated static let defaultOuterConeAngle: Float = 35.0 * .pi / 180.0
    /// Default source radius for finite lights.
    public nonisolated static let defaultSourceRadius: Float = 0.0
    /// Default edge length in meters for an ``LightType/area`` rect.
    public nonisolated static let defaultAreaExtent: Float = 1.0

    /// Creates a light. Defaults make a white point light that does not cast shadows.
    public init(type: LightType = .point,
                color: Vector3 = Vector3(1, 1, 1),
                intensity: Float = 1.0,
                range: Float = 10.0,
                sourceRadius: Float = LightComponent.defaultSourceRadius,
                castsShadows: Bool = false,
                shadowTechnique: LightShadowTechnique = .shadowMap,
                angularRadius: Float = 0,
                participatesInVolumetrics: Bool = true,
                innerConeAngle: Float = LightComponent.defaultInnerConeAngle,
                outerConeAngle: Float = LightComponent.defaultOuterConeAngle,
                areaWidth: Float = LightComponent.defaultAreaExtent,
                areaHeight: Float = LightComponent.defaultAreaExtent,
                isTwoSided: Bool = false) {
        self.type = type
        self.color = color
        self.intensity = intensity
        self.range = range
        self.sourceRadius = max(0, sourceRadius)
        self.castsShadows = castsShadows
        self.shadowTechnique = shadowTechnique
        self.angularRadius = max(0, angularRadius)
        self.participatesInVolumetrics = participatesInVolumetrics
        self.innerConeAngle = innerConeAngle
        self.outerConeAngle = outerConeAngle
        self.areaWidth = max(0, areaWidth)
        self.areaHeight = max(0, areaHeight)
        self.isTwoSided = isTwoSided
    }
}
