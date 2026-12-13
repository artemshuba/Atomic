import Foundation

/// A volume of irradiance probes for the realtime raster path (DDGI-style): world-space
/// indirect light that reacts to geometry and the sun without screen-space noise.
///
/// The renderer places a regular grid of probes over ``bounds``. Each update cycle every probe traces
/// ``raysPerProbe`` rays through the shared hardware ray-tracing structure; a hit returns the surface's
/// emission plus its albedo under the sun (with a shadow ray) and under the probes' own previous
/// irradiance (so bounces accumulate cycle by cycle), a miss returns the sky. The rays are folded into
/// two small octahedral maps per probe: irradiance, and the distance to the nearest surface, which
/// keeps light from leaking through walls. The forward shader blends the eight probes around a
/// surface, weighted by visibility, in place of the ambient and environment diffuse term.
///
/// Updates run for ``updateCycles`` cycles after anything changes (geometry, the sun, the sky, these
/// settings) and then stop, so a still scene costs only the lookup. The live viewport keeps rendering
/// while cycles remain; the offscreen still path runs all of them before it shades.
///
/// Off by default: output is unchanged until a host enables it. Needs a device with hardware ray
/// tracing; elsewhere it stays off. Point, spot and area lights do not reach the probes yet: only the
/// first directional light, the sky and emissive surfaces do. A textured surface reflects its colour
/// factor times its map's mean colour (``TextureMaterial/meanDiffuseColor``, read from file-backed maps
/// when unset).
public struct RendererProbeVolumeSettings: Equatable, Sendable {
    /// Whether probes light the scene. Default `false`; also off while ``bounds`` is `nil`.
    public var isEnabled: Bool
    /// The world region the probes cover. The probes' light keeps full strength up to one probe spacing
    /// past the outer probes and fades out over the next; surfaces further out keep the ambient term.
    public var bounds: AxisAlignedBoundingBox?
    /// Distance between neighbouring probes, in metres. Clamped to `0.1...10`; widened when the region
    /// would need more than ``maxProbeCount`` probes. Default `0.5`.
    public var spacing: Float
    /// Rays each probe traces per update cycle. Rounded up to a multiple of 32 and clamped to
    /// `32...512`. Default `128`.
    public var raysPerProbe: Int
    /// Update cycles after a change before the probes stop updating. Each cycle adds one bounce; a fresh
    /// solve keeps only the newest cycle for its first ones (up to 16, at most half of these) and averages
    /// the rest. Clamped to `1...512`. Default `32`.
    public var updateCycles: Int
    /// Scale of the probes' light on surfaces open to the sky. Clamped to `0...64`. Default `1`.
    public var intensity: Float
    /// Scale of the probes' light on surfaces under a roof: something stands above them in sky
    /// occlusion's height map (``RendererSkyOcclusionSettings``). A wall outside counts as open. Without
    /// sky occlusion ``intensity`` applies everywhere. Hosts use it as an interior exposure. Clamped to `0...64`. Default `1`.
    public var shelteredIntensity: Float
    /// Upper bound on the number of probes. Clamped to `8...65536`. Default `32768`.
    public var maxProbeCount: Int

    /// Creates sanitized probe-volume settings.
    public init(
        isEnabled: Bool = false,
        bounds: AxisAlignedBoundingBox? = nil,
        spacing: Float = 0.5,
        raysPerProbe: Int = 128,
        updateCycles: Int = 32,
        intensity: Float = 1,
        shelteredIntensity: Float = 1,
        maxProbeCount: Int = 32768
    ) {
        self.isEnabled = isEnabled
        self.bounds = bounds
        self.spacing = spacing.isFinite ? min(max(spacing, 0.1), 10) : 0.5
        let rays = min(max(raysPerProbe, 32), 512)
        self.raysPerProbe = (rays + 31) / 32 * 32
        self.updateCycles = min(max(updateCycles, 1), 512)
        self.intensity = intensity.isFinite ? min(max(intensity, 0), 64) : 1
        self.shelteredIntensity = shelteredIntensity.isFinite ? min(max(shelteredIntensity, 0), 64) : 1
        self.maxProbeCount = min(max(maxProbeCount, 8), 65536)
    }

    /// Whether the settings ask for probes: enabled, with a region.
    public var isActive: Bool {
        isEnabled && bounds != nil
    }

    /// Returns a sanitized copy of these settings.
    public func sanitized() -> RendererProbeVolumeSettings {
        RendererProbeVolumeSettings(isEnabled: isEnabled, bounds: bounds, spacing: spacing,
                                    raysPerProbe: raysPerProbe, updateCycles: updateCycles,
                                    intensity: intensity, shelteredIntensity: shelteredIntensity,
                                    maxProbeCount: maxProbeCount)
    }
}
