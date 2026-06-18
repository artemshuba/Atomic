//
//  LightComponent.swift
//  AtomicBase
//
//  Created by Artem Shuba on 27/11/2025.
//

import Foundation

public enum LightType: Equatable, Sendable {
    case point
    case directional
    case spot
    case ambient
}

public class LightComponent: Component {
    public weak var node: Node?
    public var type: LightType
    public var color: Vector3
    public var intensity: Float
    public var range: Float
    /// Physical radius in meters for progressive realistic-preview area-light sampling. Zero keeps
    /// legacy point/spot behavior.
    public var sourceRadius: Float
    /// Whether this light casts shadows. The renderer's shadow budget is limited, so only lights
    /// that opt in are given a shadow map (directional → cascaded map, point → cube map,
    /// spot → single perspective map).
    public var castsShadows: Bool
    /// Spot cone half-angles in radians (ignored by other light types). Full intensity inside
    /// `innerConeAngle`, smoothly fading to zero at `outerConeAngle`. The light points along the
    /// node's forward axis. `outerConeAngle` also sets the spot shadow map's field of view.
    public var innerConeAngle: Float
    public var outerConeAngle: Float

    /// Sensible default spot cone (≈25° inner / ≈35° outer half-angles). `nonisolated` so they can
    /// be referenced as default argument values from nonisolated initializers (`RenderLight`, etc.).
    public nonisolated static let defaultInnerConeAngle: Float = 25.0 * .pi / 180.0
    public nonisolated static let defaultOuterConeAngle: Float = 35.0 * .pi / 180.0
    public nonisolated static let defaultSourceRadius: Float = 0.0

    public init(type: LightType = .point,
                color: Vector3 = Vector3(1, 1, 1),
                intensity: Float = 1.0,
                range: Float = 10.0,
                sourceRadius: Float = LightComponent.defaultSourceRadius,
                castsShadows: Bool = false,
                innerConeAngle: Float = LightComponent.defaultInnerConeAngle,
                outerConeAngle: Float = LightComponent.defaultOuterConeAngle) {
        self.type = type
        self.color = color
        self.intensity = intensity
        self.range = range
        self.sourceRadius = max(0, sourceRadius)
        self.castsShadows = castsShadows
        self.innerConeAngle = innerConeAngle
        self.outerConeAngle = outerConeAngle
    }
}
