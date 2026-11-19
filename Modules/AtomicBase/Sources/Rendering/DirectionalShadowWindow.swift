import simd

/// Where one directional cascade's map lies: a square of ``mapSize`` texels cut from a texel grid
/// fixed in the world, in a light frame fixed in the world, over a depth range that changes rarely.
///
/// Two windows that share the grid (``sharesTexels(with:)``) give every world point the same texel
/// and the same depth, so the texels one of them drew hold for the other wherever the two overlap.
/// The map is stored on a torus around ``anchor``: grid texel `(i, j)` lives at texture column
/// `(i − anchor.x) mod n` and row `(anchor.y − 1 − j) mod n`, whichever window shows it. A window
/// that moves therefore leaves its texels where they are, and only the ones it newly covers need
/// drawing. The shader reaches its window's texels by adding ``wrapOffset`` to the window's uv under
/// a repeating sampler. A window whose anchor is its own origin is the plain, unwrapped layout.
struct DirectionalShadowWindow: Equatable, Sendable {
    /// A rectangle of grid texels: columns along light-space x, rows along light-space y (upward).
    struct GridRect: Equatable, Sendable {
        var columns: Range<Int>
        var rows: Range<Int>

        var isEmpty: Bool { columns.isEmpty || rows.isEmpty }

        var texelCount: Int { isEmpty ? 0 : columns.count * rows.count }

        /// The texels in both, or an empty rectangle.
        func intersection(_ other: GridRect) -> GridRect {
            GridRect(columns: Self.overlap(columns, other.columns), rows: Self.overlap(rows, other.rows))
        }

        /// The smallest rectangle holding both.
        func bounds(with other: GridRect) -> GridRect {
            if isEmpty { return other }
            if other.isEmpty { return self }
            return GridRect(
                columns: min(columns.lowerBound, other.columns.lowerBound)..<max(columns.upperBound, other.columns.upperBound),
                rows: min(rows.lowerBound, other.rows.lowerBound)..<max(rows.upperBound, other.rows.upperBound))
        }

        /// Whether the two overlap or touch along an edge, so their bounds add no texel of either's.
        func touches(_ other: GridRect) -> Bool {
            columns.lowerBound <= other.columns.upperBound && other.columns.lowerBound <= columns.upperBound
                && rows.lowerBound <= other.rows.upperBound && other.rows.lowerBound <= rows.upperBound
        }

        private static func overlap(_ a: Range<Int>, _ b: Range<Int>) -> Range<Int> {
            let lower = max(a.lowerBound, b.lowerBound)
            return lower..<max(lower, min(a.upperBound, b.upperBound))
        }
    }

    /// A part of the map's texture that a run of grid texels occupies without wrapping: draw `grid`
    /// with ``viewProjection(of:)`` into the viewport at `x`, `y` (texels from the top left).
    struct TextureRect: Equatable, Sendable {
        var grid: GridRect
        var x: Int
        var y: Int

        var width: Int { grid.columns.count }
        var height: Int { grid.rows.count }
    }

    /// The direction the light travels, normalized.
    var lightDirection: Vector3
    /// The world size of one texel.
    var unitsPerTexel: Float
    var mapSize: Int
    /// Grid index of the window's first column and row: its lower-left texel.
    var origin: SIMD2<Int>
    /// The light-view depths (distance along the light from the light frame's eye) the map's depth
    /// 0 and 1 stand for.
    var depthRange: ClosedRange<Float>
    /// The grid texel stored at the texture's top-left corner's column and bottom-left corner's row
    /// (see the type's documentation); defaults to ``origin``, the unwrapped layout.
    var anchor: SIMD2<Int>

    init(lightDirection: Vector3, unitsPerTexel: Float, mapSize: Int, origin: SIMD2<Int>,
         depthRange: ClosedRange<Float>, anchor: SIMD2<Int>? = nil) {
        self.lightDirection = lightDirection
        self.unitsPerTexel = unitsPerTexel
        self.mapSize = mapSize
        self.origin = origin
        self.depthRange = depthRange
        self.anchor = anchor ?? origin
    }

    /// The light frame: looking along the light at the world origin, so it never moves with the camera.
    var view: Matrix4x4 { Self.view(lightDirection: lightDirection) }

    /// Every texel of the window.
    var gridRect: GridRect {
        GridRect(columns: origin.x..<(origin.x + mapSize), rows: origin.y..<(origin.y + mapSize))
    }

    /// The light view-projection the shader samples the window with.
    var viewProjection: Matrix4x4 { viewProjection(of: gridRect) }

    /// What the shader adds to the window's uv to reach its texels in the stored, wrapped texture.
    var wrapOffset: SIMD2<Float> {
        SIMD2(Float(Self.wrapped(origin.x - anchor.x, mapSize)) / Float(mapSize),
              Float(Self.wrapped(anchor.y - origin.y, mapSize)) / Float(mapSize))
    }

    /// The light frame for a light travelling along `lightDirection`.
    static func view(lightDirection: Vector3) -> Matrix4x4 {
        let direction = DirectionalShadowFitting.sanitizedDirection(lightDirection)
        let up = abs(Vector3.dot(direction, Vector3(0, 1, 0))) > 0.92 ? Vector3(0, 0, 1) : Vector3(0, 1, 0)
        return Matrix4x4.lookAt(eye: direction * -1, target: Vector3(0, 0, 0), up: up)
    }

    /// The projection that draws exactly `rect`'s texels over the viewport, with this window's depth.
    func viewProjection(of rect: GridRect) -> Matrix4x4 {
        let size = unitsPerTexel
        let projection = DirectionalShadowFitting.orthographic(
            left: Float(rect.columns.lowerBound) * size, right: Float(rect.columns.upperBound) * size,
            bottom: Float(rect.rows.lowerBound) * size, top: Float(rect.rows.upperBound) * size,
            near: depthRange.lowerBound, far: depthRange.upperBound)
        return projection * view
    }

    /// Whether a world point falls on the same grid texel at the same depth in both: the same light
    /// frame, texel size, map size and depth range. The origins and anchors may differ.
    func sharesGrid(with other: DirectionalShadowWindow) -> Bool {
        lightDirection == other.lightDirection && unitsPerTexel == other.unitsPerTexel
            && mapSize == other.mapSize && depthRange == other.depthRange
    }

    /// Whether texels drawn for `other` are valid here where the two overlap: the same grid, stored
    /// around the same anchor. The origins may differ; that is what scrolling is.
    func sharesTexels(with other: DirectionalShadowWindow) -> Bool {
        sharesGrid(with: other) && anchor == other.anchor
    }

    /// The window's texels under the light's footprint of `box`, with a texel of margin for the
    /// rasterizer's coverage of the box's edges.
    func gridRect(covering box: AxisAlignedBoundingBox) -> GridRect {
        let view = view
        var low = SIMD2<Float>(repeating: .greatestFiniteMagnitude)
        var high = SIMD2<Float>(repeating: -.greatestFiniteMagnitude)

        for corner in box.corners {
            let p = view * Vector4(corner.x, corner.y, corner.z, 1)
            low = simd_min(low, SIMD2(p.x, p.y))
            high = simd_max(high, SIMD2(p.x, p.y))
        }

        let first = SIMD2<Int>(Int((low.x / unitsPerTexel).rounded(.down)) - 1,
                               Int((low.y / unitsPerTexel).rounded(.down)) - 1)
        let last = SIMD2<Int>(Int((high.x / unitsPerTexel).rounded(.down)) + 2,
                              Int((high.y / unitsPerTexel).rounded(.down)) + 2)
        return GridRect(columns: first.x..<max(first.x, last.x), rows: first.y..<max(first.y, last.y))
            .intersection(gridRect)
    }

    /// Where `rect` (inside the window) lies in the stored texture, split where the texture wraps.
    func textureRects(of rect: GridRect) -> [TextureRect] {
        let rect = rect.intersection(gridRect)
        guard !rect.isEmpty else { return [] }
        var result: [TextureRect] = []

        for columns in Self.unwrappedRuns(of: rect.columns, from: anchor.x, size: mapSize) {
            for rows in Self.unwrappedRuns(of: rect.rows, from: anchor.y, size: mapSize) {
                // A run's top row is its last; rows count down the texture from the anchor's.
                let top = Self.wrapped(anchor.y - rows.upperBound, mapSize)
                result.append(TextureRect(grid: GridRect(columns: columns, rows: rows),
                                          x: Self.wrapped(columns.lowerBound - anchor.x, mapSize), y: top))
            }
        }
        return result
    }

    /// `range` cut where `(index − start) mod size` wraps to zero.
    private static func unwrappedRuns(of range: Range<Int>, from start: Int, size: Int) -> [Range<Int>] {
        var runs: [Range<Int>] = []
        var lower = range.lowerBound

        while lower < range.upperBound {
            let toWrap = size - wrapped(lower - start, size)
            let upper = min(range.upperBound, lower + toWrap)
            runs.append(lower..<upper)
            lower = upper
        }
        return runs
    }

    private static func wrapped(_ value: Int, _ size: Int) -> Int {
        let remainder = value % size
        return remainder < 0 ? remainder + size : remainder
    }
}
