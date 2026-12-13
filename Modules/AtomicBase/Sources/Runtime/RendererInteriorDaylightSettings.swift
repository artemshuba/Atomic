import Foundation

/// Daylight in closed rooms for the realtime raster path: the sky reaches a surface only through the openings it
/// sees, and the light the rooms bounce comes from a grid the host fills in.
///
/// - **Sky on surfaces** (``tracesSkyOnSurfaces``): with
///   ``RendererShadowSettings/cachesRayTracedShadowsOnSurfaces``, the surface atlas gains a layer of sky
///   visibility. Each texel traces cosine-weighted rays over its hemisphere; a ray that leaves the scene, or ends
///   outside every room of ``rooms``, sees the sky. The ambient and environment terms are scaled by it. Like the
///   lights' layers it is traced once, in slices, and again only where moved casters change it.
/// - **Rooms** (``rooms``): what each room adds to the ambient term (the light its surfaces bounce) and how much
///   sky a surface without a place in the atlas sees there. A surface looks the room up a short step in front of
///   it, so each face of a wall reads its own room.
///
/// Off by default: output is unchanged until a host enables it. Direct lights are unaffected. The path tracer
/// computes this light itself and ignores these settings.
public struct RendererInteriorDaylightSettings: Equatable, Sendable {
    /// Whether the surface atlas traces sky visibility. Needs cached surface shadows. Default `false`.
    public var tracesSkyOnSurfaces: Bool
    /// The rooms' bounced light and sky; `nil` adds none.
    public var rooms: RendererRoomLightGrid?

    /// Creates interior daylight settings.
    public init(tracesSkyOnSurfaces: Bool = false, rooms: RendererRoomLightGrid? = nil) {
        self.tracesSkyOnSurfaces = tracesSkyOnSurfaces
        self.rooms = rooms
    }

    /// Whether any of it changes the picture.
    var isEnabled: Bool { tracesSkyOnSurfaces || rooms != nil }
}
