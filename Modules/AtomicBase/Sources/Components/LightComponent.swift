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
    /// Physical radius in meters for progressive realistic-preview area-light sampling. Zero keeps
    /// legacy point/spot behavior.
    public var sourceRadius: Float
    /// Whether this light casts shadows. The renderer's shadow budget is limited, so only lights
    /// that opt in are given a shadow map (directional → cascaded map, point → cube map,
    /// spot → single perspective map).
    public var castsShadows: Bool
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

    /// Sensible default spot cone (≈25° inner / ≈35° outer half-angles). `nonisolated` so they can
    /// be referenced as default argument values from nonisolated initializers (`RenderLight`, etc.).
    public nonisolated static let defaultInnerConeAngle: Float = 25.0 * .pi / 180.0
    /// Default outer spot cone half-angle in radians.
    public nonisolated static let defaultOuterConeAngle: Float = 35.0 * .pi / 180.0
    /// Default source radius for finite lights.
    public nonisolated static let defaultSourceRadius: Float = 0.0

    /// Creates a light. Defaults make a white point light that does not cast shadows.
    public init(type: LightType = .point,
                color: Vector3 = Vector3(1, 1, 1),
                intensity: Float = 1.0,
                range: Float = 10.0,
                sourceRadius: Float = LightComponent.defaultSourceRadius,
                castsShadows: Bool = false,
                participatesInVolumetrics: Bool = true,
                innerConeAngle: Float = LightComponent.defaultInnerConeAngle,
                outerConeAngle: Float = LightComponent.defaultOuterConeAngle) {
        self.type = type
        self.color = color
        self.intensity = intensity
        self.range = range
        self.sourceRadius = max(0, sourceRadius)
        self.castsShadows = castsShadows
        self.participatesInVolumetrics = participatesInVolumetrics
        self.innerConeAngle = innerConeAngle
        self.outerConeAngle = outerConeAngle
    }
}
