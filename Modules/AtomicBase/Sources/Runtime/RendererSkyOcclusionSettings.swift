import Foundation

/// Sky occlusion for the realtime raster path: the ambient and environment terms reach a surface only
/// as far as it sees the sky.
///
/// The renderer draws the shadow casters' depth from straight above into an orthographic height map,
/// and the forward shader tests one vertical and eight 45° rays against it. A room under its ceiling
/// sees no sky and keeps no ambient; a wall outside keeps the half of the sky in front of it; the ground
/// at a wall's foot darkens toward the wall. The test is deterministic and smooth, with no sampling
/// noise, and the map is redrawn only when the casters, ``bounds`` or ``mapSize`` change.
///
/// Off by default: output is unchanged until a host enables it. Direct lights are unaffected — light
/// that enters through a window has to come from a light — except that a host may scale the directional
/// lights on surfaces under a roof (``shelteredDirectionalIntensity``). The path tracer computes visibility
/// itself and ignores this.
public struct RendererSkyOcclusionSettings: Equatable, Sendable {
    /// Whether the ambient and environment terms are occluded. Default `false`.
    public var isEnabled: Bool
    /// How fully occlusion removes them: 0 leaves them whole, 1 removes the occluded share. Clamped to
    /// `0...1`. Default `1`.
    public var strength: Float
    /// How far the slanted rays look for an occluder, in metres. Clamped to `0.05...50`. Default `2`.
    public var reach: Float
    /// Width of the soft step between seen and blocked, in metres. Clamped to `0.001...2`. Default
    /// `0.15`.
    public var softness: Float
    /// Resolution of the height map, in texels per side. Clamped to `128...4096`. Default `1024`.
    public var mapSize: Int
    /// The world region the map covers; `nil` covers every shadow caster. Hosts with a large ground or
    /// backdrop caster pass the region that matters, so the map's texels stay small.
    public var bounds: AxisAlignedBoundingBox?
    /// Scale of the directional lights (the sun) on surfaces under a roof, by the same test the probes and
    /// the lightmap use for theirs. A host that exposes rooms up for their daylight through
    /// ``RendererProbeVolumeSettings/shelteredIntensity`` or ``RendererLightmapSettings/shelteredIntensity``
    /// sets the same value here, so the sun's patch through a window keeps its share of the light. Clamped
    /// to `0...64`. Default `1`: the directional lights are left alone.
    public var shelteredDirectionalIntensity: Float

    /// Optional binary sky classification for hosts with room data. Meshes with an explicit
    /// channel overlapping this mask are sheltered. Untagged meshes stay open. Skips both maps.
    public var shelteredChannels: LightingChannels?

    /// Optional upper edge of the sheltered storey in world Y. Exposes the cut tops of walls.
    /// Used only with ``shelteredChannels``.
    public var shelteredBelow: Float?

    /// Creates sanitized sky-occlusion settings.
    public init(
        isEnabled: Bool = false,
        strength: Float = 1,
        reach: Float = 2,
        softness: Float = 0.15,
        mapSize: Int = 1024,
        bounds: AxisAlignedBoundingBox? = nil,
        shelteredDirectionalIntensity: Float = 1,
        shelteredChannels: LightingChannels? = nil,
        shelteredBelow: Float? = nil
    ) {
        self.isEnabled = isEnabled
        self.shelteredChannels = shelteredChannels
        self.shelteredBelow = shelteredBelow?.isFinite == true ? shelteredBelow : nil
        self.strength = strength.isFinite ? min(max(strength, 0), 1) : 1
        self.reach = reach.isFinite ? min(max(reach, 0.05), 50) : 2
        self.softness = softness.isFinite ? min(max(softness, 0.001), 2) : 0.15
        self.mapSize = min(max(mapSize, 128), 4096)
        self.bounds = bounds
        self.shelteredDirectionalIntensity = shelteredDirectionalIntensity.isFinite
            ? min(max(shelteredDirectionalIntensity, 0), 64) : 1
    }

    /// Returns a sanitized copy of these settings.
    public func sanitized() -> RendererSkyOcclusionSettings {
        RendererSkyOcclusionSettings(isEnabled: isEnabled, strength: strength, reach: reach,
                                     softness: softness, mapSize: mapSize, bounds: bounds,
                                     shelteredDirectionalIntensity: shelteredDirectionalIntensity,
                                     shelteredChannels: shelteredChannels, shelteredBelow: shelteredBelow)
    }
}
