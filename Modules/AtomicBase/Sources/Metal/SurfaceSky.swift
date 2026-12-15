import simd

/// The sky as the surface atlas traces it (`RendererInteriorDaylightSettings.tracesSkyOnSurfaces`): the rooms its
/// rays may end in, the openings they aim at, and which of those each room sees.
///
/// Two keys tell what a change asks of the atlas. With another ``shapeKey`` every ray may end elsewhere, and the
/// sky's layer is traced whole; with another ``aimKey`` alone, only the cells that see other openings than before
/// (``SurfaceSkyChange``). A change of the rooms' light changes neither.
struct SurfaceSky: Equatable {
    /// The rooms a sky ray may end in; nil: every hit stays in the house.
    let rooms: RendererRoomLightGrid?
    /// The openings the rays from inside the rooms aim at; with none they spread over the hemisphere.
    let portals: [RendererSkyPortal]
    /// Per room of ``rooms``, the indices of the portals it sees.
    let roomPortals: [[Int]]

    init(rooms: RendererRoomLightGrid?, portals: [RendererSkyPortal] = [], roomPortals: [[Int]] = []) {
        self.rooms = rooms
        self.portals = portals
        self.roomPortals = roomPortals
    }

    init(_ settings: RendererInteriorDaylightSettings) {
        self.init(rooms: settings.rooms, portals: settings.portals, roomPortals: settings.roomPortals)
    }

    /// A key of where the rooms lie, exact as a `Float` (24 bits).
    var shapeKey: Float {
        var hasher = Hasher()
        if let rooms {
            hasher.combine(rooms.origin.x)
            hasher.combine(rooms.origin.y)
            hasher.combine(rooms.cellSize)
            hasher.combine(rooms.columns)
            hasher.combine(rooms.rows)
            hasher.combine(rooms.floorHeight)
            hasher.combine(rooms.ceilingHeight)
            hasher.combine(rooms.faceOffset)
            for cell in rooms.cells {
                hasher.combine(cell.skyShare != nil)
            }
        }
        let exactFloatMask: UInt32 = 0xFF_FFFF
        return Float(UInt32(truncatingIfNeeded: hasher.finalize()) & exactFloatMask) + 1
    }

    /// A key of the openings and of which each cell sees.
    var aimKey: Int {
        var hasher = Hasher()
        for portal in portals {
            Self.combine(portal, into: &hasher)
        }
        hasher.combine(roomPortals)
        for cell in rooms?.cells ?? [] {
            hasher.combine(cell.room)
        }
        return hasher.finalize()
    }

    /// The most openings the rays of one texel aim at.
    var longestPortalList: Int {
        guard !portals.isEmpty, let rooms else { return 0 }

        let named = Set(rooms.cells.lazy.filter { $0.skyShare != nil }.map(\.room))
        return named.map { portalIndices(ofRoom: $0).count }.max() ?? 0
    }

    /// The portals a cell of `room` sees: the room's own list, or all of them for a room without one.
    func portalIndices(ofRoom room: Int?) -> [Int] {
        guard let room, roomPortals.indices.contains(room) else { return Array(portals.indices) }

        return roomPortals[room].filter(portals.indices.contains)
    }

    /// Where the rays from a cell aim, as one value two skies can compare: nil where they spread over the hemisphere.
    func aim(ofRoom room: Int?) -> Set<Int>? {
        guard !portals.isEmpty else { return nil }

        return Set(portalIndices(ofRoom: room).map { index in
            var hasher = Hasher()
            Self.combine(portals[index], into: &hasher)
            return hasher.finalize()
        })
    }

    private static func combine(_ portal: RendererSkyPortal, into hasher: inout Hasher) {
        for vector in [portal.center, portal.normal, portal.widthAxis] {
            hasher.combine(vector.x)
            hasher.combine(vector.y)
            hasher.combine(vector.z)
        }
        hasher.combine(portal.width)
        hasher.combine(portal.height)
    }
}
