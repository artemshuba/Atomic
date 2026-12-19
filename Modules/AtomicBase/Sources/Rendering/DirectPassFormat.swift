/// The pixel format of a ``DirectPassTexture``: those every supported device can draw into, blend and filter.
public enum DirectPassFormat: String, Sendable, CaseIterable {
    /// The output's own, ``MetalRenderer/directOutputPixelFormat``.
    case output
    /// Four half floats, for scene-referred colour and values beyond 0...1.
    case rgba16Float
    /// Two half floats.
    case rg16Float
    /// One half float.
    case r16Float
    /// Four normalized bytes, not sRGB encoded.
    case rgba8Unorm
    /// One normalized byte, for masks.
    case r8Unorm
}
