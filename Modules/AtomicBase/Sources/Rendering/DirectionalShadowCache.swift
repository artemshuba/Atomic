import simd

/// What the directional cascades' map holds from frame to frame, and which of its texels a frame
/// has to draw.
///
/// A cascade's window moves with the camera, but its texels stay where they are on a grid fixed in
/// the world (``DirectionalShadowWindow``). So while the grid lasts a frame draws only the strips the
/// window newly covers and the footprints of the casters that changed since the map was drawn: a
/// static town under a moving camera costs a few rows of texels per cascade instead of the whole map.
/// Anything the cache cannot vouch for (a new grid, a new clip plane, a changed caster without
/// bounds, a frame that was not drawn) draws the whole window.
struct DirectionalShadowCache {
    /// One shadow caster as the cache compares it from frame to frame.
    struct Caster: Equatable {
        /// The caster's identity across frames (``RasterRenderItemHot/visibilityObjectID``).
        var key: UInt64
        /// Everything about the caster that decides the depths it writes.
        var signature: Int
        var bounds: AxisAlignedBoundingBox?

        init(key: UInt64, signature: Int, bounds: AxisAlignedBoundingBox?) {
            self.key = key
            self.signature = signature
            self.bounds = bounds
        }

        init(_ item: RasterRenderItemHot) {
            var hasher = Hasher()
            hasher.combine(item.mesh)
            let columns = item.worldMatrix.simdMatrix.columns
            hasher.combine(columns.0)
            hasher.combine(columns.1)
            hasher.combine(columns.2)
            hasher.combine(columns.3)
            // An instance-set cluster's transforms change exactly when its block's generation does.
            hasher.combine(item.instanceCount)
            hasher.combine(item.instanceGeneration)
            hasher.combine(item.ignoresClipPlane)
            hasher.combine(item.renderLayer.rawValue)
            hasher.combine(item.isAlphaCutout)
            hasher.combine(item.depthPolicyHash)
            self.init(key: item.visibilityObjectID, signature: hasher.finalize(), bounds: item.worldBounds)
        }
    }

    /// Where the casters changed between two frames.
    struct CasterChanges: Equatable {
        /// The old and new bounds of every caster that appeared, went or changed.
        var bounds: [AxisAlignedBoundingBox] = []
        /// A caster without bounds changed: nothing short of the whole map is safe.
        var isUnbounded = false

        static let none = CasterChanges()
    }

    /// Most rectangles one cascade draws in a frame; more merge into their bounds.
    static let maxRectsPerCascade = 8
    /// Most rectangles kept apart while they are being joined. Past it so much of the map has changed that finding
    /// which of them join costs more than drawing their bounds: a scene built anew changes thousands of casters.
    private static let maxRectsWhileMerging = 64

    /// What each cascade's slice holds, `nil` when nothing the cache can vouch for.
    private var held: [DirectionalShadowWindow?] = []
    /// The shadow casters the held texels were drawn from, in snapshot order.
    private var casters: [Caster] = []
    /// The section cut the held texels were drawn with: its plane and its bound.
    private var clipPlane: SIMD4<Float>?
    private var clipBound: SIMD4<Float>?

    /// The grid rectangles each cascade has to draw this frame (an empty list keeps the slice as it
    /// is), assuming they are then drawn: the cache records `windows` as what the slices hold. Pass
    /// `reuses: false` to draw every window whole.
    mutating func plan(windows: [DirectionalShadowWindow], casters current: [Caster], clipPlane: SIMD4<Float>,
                       clipBound: SIMD4<Float> = .zero, reuses: Bool) -> [[DirectionalShadowWindow.GridRect]] {
        let sameCut = clipPlane == self.clipPlane && clipBound == self.clipBound
        let changes = reuses && sameCut ? Self.changes(from: casters, to: current) : CasterChanges()
        var rects: [[DirectionalShadowWindow.GridRect]] = []

        for (index, window) in windows.enumerated() {
            let previous = index < held.count ? held[index] : nil
            if reuses, sameCut, !changes.isUnbounded, let previous, previous.sharesTexels(with: window) {
                rects.append(Self.rects(toUpdate: previous, to: window, changes: changes))
            } else {
                rects.append([window.gridRect])
            }
        }

        held = windows
        casters = reuses ? current : []
        self.clipPlane = reuses ? clipPlane : nil
        self.clipBound = reuses ? clipBound : nil
        return rects
    }

    /// Forgets what a cascade's slice holds, so the next frame draws it whole (an encoder that could
    /// not be made, a map that was reallocated).
    mutating func invalidate(cascade: Int) {
        if cascade < held.count { held[cascade] = nil }
    }

    /// Forgets everything.
    mutating func invalidate() {
        held = []
        casters = []
        clipPlane = nil
        clipBound = nil
    }

    /// The texels a slice holding `previous` must draw to hold `window`: the strips the window newly
    /// covers, and the footprints of the changed casters on the part it keeps.
    static func rects(toUpdate previous: DirectionalShadowWindow, to window: DirectionalShadowWindow,
                      changes: CasterChanges) -> [DirectionalShadowWindow.GridRect] {
        let current = window.gridRect
        let kept = current.intersection(previous.gridRect)
        guard !kept.isEmpty else { return [current] }
        var rects: [DirectionalShadowWindow.GridRect] = []

        // Whole columns left and right of the kept part, then the rows above and below it between them.
        let below = current.columns.lowerBound..<kept.columns.lowerBound
        let above = kept.columns.upperBound..<current.columns.upperBound
        for columns in [below, above] where !columns.isEmpty {
            rects.append(.init(columns: columns, rows: current.rows))
        }
        let under = current.rows.lowerBound..<kept.rows.lowerBound
        let over = kept.rows.upperBound..<current.rows.upperBound
        for rows in [under, over] where !rows.isEmpty {
            rects.append(.init(columns: kept.columns, rows: rows))
        }

        for box in changes.bounds {
            let footprint = window.gridRect(covering: box).intersection(kept)
            if !footprint.isEmpty { rects.append(footprint) }
        }
        return merged(rects)
    }

    /// Joins rectangles whose bounds cost no more texels than the two drawn apart, and joins them all
    /// once there are more than ``maxRectsPerCascade``.
    static func merged(_ rects: [DirectionalShadowWindow.GridRect]) -> [DirectionalShadowWindow.GridRect] {
        var apart: [DirectionalShadowWindow.GridRect] = []

        for rect in rects {
            // A rectangle that grew by joining one may now join another it did not before.
            var grown = rect
            while let index = apart.firstIndex(where: {
                $0.bounds(with: grown).texelCount <= $0.texelCount + grown.texelCount
            }) {
                grown = grown.bounds(with: apart.remove(at: index))
            }
            apart.append(grown)

            guard apart.count <= maxRectsWhileMerging else { return [bounds(of: rects)] }
        }

        return apart.count > maxRectsPerCascade ? [bounds(of: apart)] : apart
    }

    /// The rectangle round all of `rects`, which has at least one.
    private static func bounds(of rects: [DirectionalShadowWindow.GridRect]) -> DirectionalShadowWindow.GridRect {
        rects.dropFirst().reduce(rects[0]) { $0.bounds(with: $1) }
    }

    /// The casters that appeared, went or changed from `previous` to `current`. Several casters that
    /// share a key compare as one, in order.
    ///
    /// A caster that went where another appeared with the very same depths is no change: a host that builds its scene
    /// again draws the same meshes in the same places from nodes with new keys.
    static func changes(from previous: [Caster], to current: [Caster]) -> CasterChanges {
        if previous == current { return .none }
        let old = merged(previous)
        var new = merged(current)
        var changes = CasterChanges()

        func record(_ bounds: AxisAlignedBoundingBox?) {
            if let bounds { changes.bounds.append(bounds) } else { changes.isUnbounded = true }
        }

        var gone: [Int: [Caster]] = [:]
        for (key, was) in old {
            guard let now = new.removeValue(forKey: key) else {
                gone[was.signature, default: []].append(was)
                continue
            }
            guard now.signature != was.signature || now.bounds != was.bounds else { continue }

            record(was.bounds)
            record(now.bounds)
        }

        for now in new.values {
            if let same = gone[now.signature]?.firstIndex(where: { $0.bounds == now.bounds }) {
                gone[now.signature]?.remove(at: same)
            } else {
                record(now.bounds)
            }
        }
        for was in gone.values.joined() {
            record(was.bounds)
        }
        return changes
    }

    private static func merged(_ casters: [Caster]) -> [UInt64: Caster] {
        var byKey: [UInt64: Caster] = [:]
        byKey.reserveCapacity(casters.count)

        for caster in casters {
            guard var existing = byKey[caster.key] else {
                byKey[caster.key] = caster
                continue
            }
            var hasher = Hasher()
            hasher.combine(existing.signature)
            hasher.combine(caster.signature)
            existing.signature = hasher.finalize()
            if let bounds = existing.bounds, let other = caster.bounds {
                existing.bounds = bounds.union(other)
            } else {
                existing.bounds = nil
            }
            byKey[caster.key] = existing
        }
        return byKey
    }
}
