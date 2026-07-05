import Foundation

/// Screen-space rectangle ("marquee" / rubber-band) selection query.
///
/// Companion to ``ScenePicker`` (which ray-picks a single node under a point): given a screen rectangle
/// this returns every selectable mesh node whose screen-projected bounds intersect the rectangle. The
/// geometry test is a pure function (``rect(_:intersects:)``) so hosts can unit-test hit behavior without
/// a live scene or renderer.
///
/// Bounds are projected with ``ScreenSpaceProjector`` (Atomic's clip→pixel convention: origin top-left,
/// y growing downward), so callers must pass the same view-projection and viewport size their pointer
/// coordinates use. A node whose bounds cross the near plane can't be conservatively bounded on screen and
/// is treated as *not* selectable by the marquee (consistent with the projector returning `nil`).
@MainActor
public enum MarqueeSelectionQuery {
    /// How a marquee rectangle decides whether a node's projected bounds are a hit.
    ///
    /// - `intersect`: any overlap selects (Unity rubber-band semantics). Large background geometry such
    ///   as a floor or wall behind the pointer *will* be caught — this is the default and expected.
    /// - `enclose`: a node is selected only when its projected bounds are *fully* inside the rectangle
    ///   (Unreal "strict box selection"). Lets a tight drag over foreground objects skip the big
    ///   floor/wall bounds behind them.
    public enum Mode: Sendable, Equatable {
        /// Any overlap selects (rubber-band; the default).
        case intersect
        /// Only fully-enclosed bounds select (strict box selection).
        case enclose
    }

    /// A screen-space selection rectangle in pixel coordinates (origin top-left). Order-independent:
    /// ``normalized`` reorders the corners, so a drag in any direction works.
    public struct Rect: Equatable {
        /// Left edge, in pixels (origin top-left).
        public var minX: Float
        /// Top edge, in pixels (origin top-left).
        public var minY: Float
        /// Right edge, in pixels.
        public var maxX: Float
        /// Bottom edge, in pixels.
        public var maxY: Float

        /// Creates a rectangle from explicit edges (does not reorder — see ``init(from:to:)``).
        public init(minX: Float, minY: Float, maxX: Float, maxY: Float) {
            self.minX = minX
            self.minY = minY
            self.maxX = maxX
            self.maxY = maxY
        }

        /// Creates a normalized rectangle spanning two drag endpoints, in any order.
        public init(from start: Vector2, to end: Vector2) {
            self.minX = Swift.min(start.x, end.x)
            self.minY = Swift.min(start.y, end.y)
            self.maxX = Swift.max(start.x, end.x)
            self.maxY = Swift.max(start.y, end.y)
        }

        /// The rectangle's width in pixels.
        public var width: Float { maxX - minX }
        /// The rectangle's height in pixels.
        public var height: Float { maxY - minY }
    }

    /// Whether a screen-space `rect` overlaps a projected screen `bounds` (axis-aligned overlap test).
    ///
    /// A touching edge counts as an intersection (`<=`), so a thin drag that grazes a box still selects
    /// it. This is the pure, unit-testable core of the marquee.
    public static func rect(
        _ rect: Rect,
        intersects bounds: ScreenSpaceProjector.ProjectedBounds
    ) -> Bool {
        rect.minX <= bounds.maxX
            && rect.maxX >= bounds.minX
            && rect.minY <= bounds.maxY
            && rect.maxY >= bounds.minY
    }

    /// Whether a screen-space `rect` *fully contains* a projected screen `bounds` (strict enclosure test).
    ///
    /// The bounds must sit entirely inside the rectangle on every edge (inclusive `<=`/`>=`, so a box that
    /// exactly fills the rect still counts). This is the pure core of ``Mode/enclose`` selection: a tight
    /// drag over foreground objects selects them without grabbing the larger floor/wall bounds behind the
    /// pointer, which only partially overlap the rectangle.
    public static func rect(
        _ rect: Rect,
        fullyContains bounds: ScreenSpaceProjector.ProjectedBounds
    ) -> Bool {
        rect.minX <= bounds.minX
            && rect.maxX >= bounds.maxX
            && rect.minY <= bounds.minY
            && rect.maxY >= bounds.maxY
    }

    /// Returns every selectable mesh node in `root` whose screen-projected world bounds are a hit for `rect`
    /// under the given `mode` (intersect by default, enclose for strict box selection).
    ///
    /// Mirrors ``ScenePicker``'s selectability rules: hidden nodes, non-selectable nodes/meshes, and
    /// meshes without world bounds are skipped. Nodes whose bounds cross the near plane are skipped (they
    /// can't be conservatively bounded on screen). Result order follows a depth-first traversal.
    ///
    /// - Parameters:
    ///   - root: subtree to search.
    ///   - rect: the selection rectangle in viewport pixel space (origin top-left).
    ///   - viewProjectionMatrix: the camera's `projection * view` (clip) transform.
    ///   - viewportSize: viewport size in the same pixel space as `rect`.
    ///   - mode: hit rule — ``Mode/intersect`` (any overlap, the default) or ``Mode/enclose`` (bounds must
    ///     be fully inside the rectangle).
    public static func nodes(
        inRoot root: Node,
        rect: Rect,
        viewProjectionMatrix: Matrix4x4,
        viewportSize: Vector2,
        mode: Mode = .intersect
    ) -> [Node] {
        let width = Int(viewportSize.x.rounded())
        let height = Int(viewportSize.y.rounded())
        guard width > 0, height > 0 else { return [] }

        let projector = ScreenSpaceProjector(
            viewProjectionMatrix: viewProjectionMatrix,
            width: width,
            height: height
        )

        var result: [Node] = []
        var stack: [Node] = [root]

        while !stack.isEmpty {
            let node = stack.removeLast()
            guard node.isVisible else { continue }

            if node.isSelectable,
               let mesh = node.getComponent(MeshComponent.self),
               mesh.isSelectable,
               let worldBounds = mesh.worldBounds,
               let projected = projector.projectBounds(worldBounds),
               isHit(rect: rect, bounds: projected, mode: mode) {
                result.append(node)
            }

            // Preserve top-down document order in the result.
            stack.append(contentsOf: node.children.reversed())
        }

        return result
    }

    private static func isHit(
        rect: Rect,
        bounds: ScreenSpaceProjector.ProjectedBounds,
        mode: Mode
    ) -> Bool {
        switch mode {
        case .intersect:
            return Self.rect(rect, intersects: bounds)
        case .enclose:
            return Self.rect(rect, fullyContains: bounds)
        }
    }
}
