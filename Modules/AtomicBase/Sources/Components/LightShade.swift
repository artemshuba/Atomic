import Foundation

/// A shade round a point light, such as a lamp's fabric drum: the light leaves whole through its two
/// openings round the light node's up axis and through the shade itself at ``transmittance``.
///
/// The shade is a profile of the light, as a light fixture's photometric profile is, not geometry: the
/// mesh that draws the shade should not cast shadows, or it would block the light the profile already
/// shapes. Realtime raster only; the path tracer still sees the light bare.
public struct LightShade: Equatable, Sendable {
    /// Half-angle of the bottom opening round the light's down axis, radians: 0 closes it, π/2 opens the
    /// whole lower half.
    public var bottomOpeningAngle: Float
    /// Half-angle of the top opening round the light's up axis, radians.
    public var topOpeningAngle: Float
    /// Half-width of the openings' edges, radians: the bulb's radius over its distance from a rim, so the
    /// edge is as soft as the bulb is large. 0 draws a hard edge.
    public var edgeSoftness: Float
    /// Share of each colour of the light the shade lets through: 0 is opaque, a white linen shade about
    /// a third.
    public var transmittance: Vector3

    public init(bottomOpeningAngle: Float, topOpeningAngle: Float, edgeSoftness: Float, transmittance: Vector3) {
        self.bottomOpeningAngle = min(max(bottomOpeningAngle, 0), .pi)
        self.topOpeningAngle = min(max(topOpeningAngle, 0), .pi)
        self.edgeSoftness = max(edgeSoftness, 0)
        self.transmittance = Vector3(min(max(transmittance.x, 0), 1),
                                     min(max(transmittance.y, 0), 1),
                                     min(max(transmittance.z, 0), 1))
    }
}
