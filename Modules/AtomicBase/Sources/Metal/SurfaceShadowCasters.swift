import Foundation

/// The shadow casters a surface-shadow atlas was traced against, as the trace sees each: its mesh content
/// and where it stands. Two sets tell where the scene changed between them, so a moved piece re-traces
/// only the surfaces whose light it can change.
struct SurfaceShadowCasters {
    /// One caster's place in the set: its world box and how many casters share its key.
    private struct Entry {
        let bounds: AxisAlignedBoundingBox?
        var count: Int
    }

    private var entries: [Int: Entry] = [:]

    /// The casters of `scene` the raster RT shadows trace against.
    init(scene: SceneRenderSnapshot) {
        entries.reserveCapacity(scene.items.count)
        for item in scene.items where item.castsRasterShadows {
            entries[Self.key(of: item), default: Entry(bounds: item.worldBounds, count: 0)].count += 1
        }
    }

    /// The world boxes around what changed since `old`: one around the casters that left their place, one
    /// around those that came to theirs. Empty when no caster differs; nil when a changed caster has no
    /// bounds, so its reach is unknown.
    func moved(since old: SurfaceShadowCasters) -> [AxisAlignedBoundingBox]? {
        var left: AxisAlignedBoundingBox?
        var came: AxisAlignedBoundingBox?
        for (key, entry) in entries where old.entries[key]?.count != entry.count {
            guard let bounds = entry.bounds else { return nil }

            came = came?.union(bounds) ?? bounds
        }
        for (key, entry) in old.entries where entries[key]?.count != entry.count {
            guard let bounds = entry.bounds else { return nil }

            left = left?.union(bounds) ?? bounds
        }
        return [left, came].compactMap { $0 }
    }

    private static func key(of item: RenderGeometrySnapshot) -> Int {
        var hasher = Hasher()
        hasher.combine(item.meshID)
        hasher.combine(item.meshContentVersion)
        let columns = item.worldMatrix.metalSIMD.columns
        hasher.combine(columns.0)
        hasher.combine(columns.1)
        hasher.combine(columns.2)
        hasher.combine(columns.3)
        return hasher.finalize()
    }
}
