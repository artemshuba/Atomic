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
    /// A screen-space selection rectangle in pixel coordinates (origin top-left). Order-independent:
    /// ``normalized`` reorders the corners, so a drag in any direction works.
    public struct Rect: Equatable {
        public var minX: Float
        public var minY: Float
        public var maxX: Float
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

    /// Returns every selectable mesh node in `root` whose screen-projected world bounds intersect `rect`.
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
    public static func nodes(
        inRoot root: Node,
        rect: Rect,
        viewProjectionMatrix: Matrix4x4,
        viewportSize: Vector2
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
               Self.rect(rect, intersects: projected) {
                result.append(node)
            }

            // Preserve top-down document order in the result.
            stack.append(contentsOf: node.children.reversed())
        }

        return result
    }
}
