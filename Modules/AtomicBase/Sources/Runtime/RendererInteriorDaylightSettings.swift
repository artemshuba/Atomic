import Foundation

/// Daylight in closed rooms for the realtime raster path: the sky reaches a surface only through the openings it
/// sees, and the light the rooms bounce comes from a grid the host fills in.
///
/// - **Sky on surfaces** (``tracesSkyOnSurfaces``): with
///   ``RendererShadowSettings/cachesRayTracedShadowsOnSurfaces``, the surface atlas gains a layer of sky
///   visibility. A texel in a room aims its rays at the openings (``portals``), weighted by how much of its
///   hemisphere each covers; with ``roomPortals`` only at those its room can see. Any other texel traces
///   cosine-weighted rays over its hemisphere, and a ray that leaves the scene, or ends outside every room of
///   ``rooms``, sees the sky. The ambient and environment terms are scaled by it. Like the lights' layers it is
///   traced once, in slices, and again only where moved casters change it or a room comes to see other openings.
/// - **Rooms** (``rooms``): what each room adds to the ambient term (the light its surfaces bounce) and how much
///   sky a surface without a place in the atlas sees there. A surface looks the room up a short step in front of
///   it, so each face of a wall reads its own room.
/// - **Gain** (``daylightGain``): inside a room the sky, the bounce and the directional lights are scaled by it,
///   as a camera exposed for the rooms; lamps keep their light.
///
/// Off by default: output is unchanged until a host enables it. The path tracer computes this light itself and
/// ignores these settings.
public struct RendererInteriorDaylightSettings: Equatable, Sendable {
    /// Whether the surface atlas traces sky visibility. Needs cached surface shadows. Default `false`.
    public var tracesSkyOnSurfaces: Bool
    /// The rooms' bounced light and sky; `nil` adds none.
    public var rooms: RendererRoomLightGrid?
    /// The openings the sky shines in through, for the atlas's rays from inside the rooms. Without them those
    /// rays spread over the hemisphere, and a room that sees a little sky comes out noisy.
    public var portals: [RendererSkyPortal]
    /// For each room, the indices in ``portals`` of the openings some point of it can see, its own and those beyond
    /// open doorways; cells name their room (``RendererRoomLightGrid/Cell/room``). A texel costs as many rays as its
    /// room has openings here, and when a room's list changes only that room's sky is traced again. An opening left
    /// out gives the room no light, so leave out only what it cannot see. A room without a list sees every portal.
    public var roomPortals: [[Int]]
    /// The gain on the daylight inside the rooms, 1 as outside. Needs ``rooms``.
    public var daylightGain: Float

    /// Creates interior daylight settings.
    public init(tracesSkyOnSurfaces: Bool = false, rooms: RendererRoomLightGrid? = nil,
                portals: [RendererSkyPortal] = [], roomPortals: [[Int]] = [], daylightGain: Float = 1) {
        self.tracesSkyOnSurfaces = tracesSkyOnSurfaces
        self.rooms = rooms
        self.portals = portals
        self.roomPortals = roomPortals
        self.daylightGain = daylightGain
    }

    /// Whether any of it changes the picture.
    public var isEnabled: Bool { tracesSkyOnSurfaces || rooms != nil }
}
