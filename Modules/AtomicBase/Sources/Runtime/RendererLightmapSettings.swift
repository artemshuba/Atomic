import Foundation

/// A lightmap of the building shell for the realtime raster path: indirect light baked by ray tracing
/// into an atlas over every ``Mesh/isLightmapped`` surface (walls, floors, ceilings), read by the forward
/// shader in place of the ambient, the probes and screen-space GI.
///
/// The renderer lays one atlas texel per ``texelSize`` over the lightmapped geometry and, a slice of the
/// atlas per frame, traces cosine-weighted rays from each texel through the shared hardware ray-tracing
/// structure. A ray that leaves the scene brings the sky; one that meets a surface brings what it sends
/// back: its emission, its textured albedo under the sun and the lamps (with shadow rays), and under the
/// light it already receives — the lightmap's own last result on lightmapped geometry, another bounce
/// elsewhere. So light accumulates bounce after bounce while samples accumulate per texel. Each pass is
/// denoised along the surfaces and spread into the gaps between charts.
///
/// Work stays within ``frameBudgetMilliseconds`` of GPU time per frame and stops once every texel has
/// ``samplesPerTexel`` samples, so a converged lightmap costs only the lookup. A change to the lightmapped
/// geometry or the texel size lays the atlas out again; a change to the light (the sun, the sky, lamps,
/// anything that casts shadows) only restarts the samples, starting from the last result. The live
/// viewport keeps rendering while work remains; the offscreen still path finishes it before it shades.
///
/// Off by default: output is unchanged until a host enables it. Needs a device with hardware ray tracing;
/// elsewhere it stays off. Furniture and other geometry outside the lightmap keep the probes or the ambient.
public struct RendererLightmapSettings: Equatable, Sendable {
    /// Whether the lightmap lights the lightmapped geometry. Default `false`.
    public var isEnabled: Bool
    /// Edge of one lightmap texel, in metres. Clamped to `0.01...1`. Grown as needed to keep the atlas
    /// within ``maxAtlasSize``. Default `0.05`.
    public var texelSize: Float
    /// GPU time the bake may take per live frame, in milliseconds. Clamped to `0.1...16`. Default `2`.
    public var frameBudgetMilliseconds: Double
    /// Samples each texel gathers before the bake stops. Clamped to `1...4096`. Default `256`.
    public var samplesPerTexel: Int
    /// Surfaces a path may pass outside the lightmap (on furniture) before it ends. Clamped to `0...4`.
    /// Default `1`.
    public var bounces: Int
    /// Scale of the lightmap's light on surfaces open to the sky. Clamped to `0...64`. Default `1`.
    public var intensity: Float
    /// Scale of the lightmap's light on surfaces under a roof (as
    /// ``RendererProbeVolumeSettings/shelteredIntensity``). Hosts use it as an interior exposure.
    /// Clamped to `0...64`. Default `1`.
    public var shelteredIntensity: Float
    /// Largest atlas edge, in texels. Clamped to `256...8192`. Default `4096`.
    public var maxAtlasSize: Int

    /// Creates sanitized lightmap settings.
    public init(
        isEnabled: Bool = false,
        texelSize: Float = 0.05,
        frameBudgetMilliseconds: Double = 2,
        samplesPerTexel: Int = 256,
        bounces: Int = 1,
        intensity: Float = 1,
        shelteredIntensity: Float = 1,
        maxAtlasSize: Int = 4096
    ) {
        self.isEnabled = isEnabled
        self.texelSize = texelSize.isFinite ? min(max(texelSize, 0.01), 1) : 0.05
        self.frameBudgetMilliseconds = frameBudgetMilliseconds.isFinite
            ? min(max(frameBudgetMilliseconds, 0.1), 16) : 2
        self.samplesPerTexel = min(max(samplesPerTexel, 1), 4096)
        self.bounces = min(max(bounces, 0), 4)
        self.intensity = intensity.isFinite ? min(max(intensity, 0), 64) : 1
        self.shelteredIntensity = shelteredIntensity.isFinite ? min(max(shelteredIntensity, 0), 64) : 1
        self.maxAtlasSize = min(max(maxAtlasSize, 256), 8192)
    }

    /// Returns a sanitized copy of these settings.
    public func sanitized() -> RendererLightmapSettings {
        RendererLightmapSettings(isEnabled: isEnabled, texelSize: texelSize,
                                 frameBudgetMilliseconds: frameBudgetMilliseconds,
                                 samplesPerTexel: samplesPerTexel, bounces: bounces, intensity: intensity,
                                 shelteredIntensity: shelteredIntensity, maxAtlasSize: maxAtlasSize)
    }
}
