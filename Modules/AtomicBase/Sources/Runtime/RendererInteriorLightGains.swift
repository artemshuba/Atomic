import simd

/// How much brighter each kind of light is drawn inside the rooms of ``RendererInteriorDaylightSettings/rooms`` than
/// the scene gives it, 1 as it is. Point, spot and area lights take theirs from their own
/// ``LightComponent/intensityMultiplier``: they belong to a room already.
///
/// A scene lit for display has a sun and a sky far dimmer, against its lamps, than real ones. A host that knows them in
/// physical units sets the sky and the directional lights to their real share here, all by one exposure, and leaves the
/// outside as it is drawn.
public struct RendererInteriorLightGains: Equatable, Sendable {
    /// The ambient and environment light that reaches a surface through the openings, its reflection included.
    public var sky: Float
    /// The light the room's surfaces bounce (``RendererRoomLightGrid/Cell/bounce``).
    public var bounce: Float
    /// Directional lights: the sun through a window.
    public var directional: Float
    /// What lit surfaces give off themselves: a lamp's shade.
    public var glow: Float

    /// Creates the gains.
    public init(sky: Float = 1, bounce: Float = 1, directional: Float = 1, glow: Float = 1) {
        self.sky = sky
        self.bounce = bounce
        self.directional = directional
        self.glow = glow
    }

    /// The gains as the shader reads them (`FrameUniforms.interiorDaylightGains`), none below zero.
    var packed: SIMD4<Float> {
        simd_max(SIMD4<Float>(sky, bounce, directional, glow), .zero)
    }
}
