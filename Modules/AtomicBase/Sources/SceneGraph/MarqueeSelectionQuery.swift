import Foundation

/// Screen-space rectangle ("marquee" / rubber-band) selection query.
///
/// Companion to ``ScenePicker`` (which ray-picks a single node under a point): given a screen rectangle
/// this returns every selectable node whose screen-projected bounds or helper icon intersect the
/// rectangle. Meshes use their world bounds; cameras/lights without mesh bounds use a screen-space icon
/// hit box. The geometry test is a pure function (``rect(_:intersects:)``) so hosts can unit-test hit
/// behavior without a live scene or renderer.
///
/// Bounds are projected with ``ScreenSpaceProjector`` (Atomic's clip→pixel convention: origin top-left,
/// y growing downward), so callers must pass the same view-projection and viewport size their pointer
/// coordinates use. A mesh whose bounds cross the near plane can't be conservatively bounded on screen,
/// so intersect-mode marquee selection falls back to sampled rays through the marquee rectangle.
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

    /// Returns every selectable node in `root` whose screen-projected world bounds or helper icon are a
    /// hit for `rect` under the given `mode` (intersect by default, enclose for strict box selection).
    ///
    /// Mirrors ``ScenePicker``'s selectability rules for meshes: hidden nodes, non-selectable nodes/meshes,
    /// and meshes without world bounds are skipped. Camera/light helper icons are selectable by their
    /// projected node position. Mesh bounds that cross the near plane fall back to sampling rays through
    /// the marquee rectangle in intersect mode, so large/flat visible geometry (floors/planes) can still
    /// be selected even when a conservative projected AABB cannot be built. Result order follows a
    /// depth-first traversal.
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
        let inverseViewProjection = viewProjectionMatrix.inverse

        var result: [Node] = []
        var stack: [Node] = [root]

        while !stack.isEmpty {
            let node = stack.removeLast()
            guard node.isVisible else { continue }

            if isNodeHit(
                node,
                rect: rect,
                mode: mode,
                projector: projector,
                inverseViewProjection: inverseViewProjection,
                viewportSize: viewportSize
            ) {
                result.append(node)
            }

            // Preserve top-down document order in the result.
            stack.append(contentsOf: node.children.reversed())
        }

        return result
    }

    private static let helperIconHitSize: Float = 32

    private static func isNodeHit(
        _ node: Node,
        rect: Rect,
        mode: Mode,
        projector: ScreenSpaceProjector,
        inverseViewProjection: Matrix4x4,
        viewportSize: Vector2
    ) -> Bool {
        guard node.isSelectable else { return false }

        if let mesh = node.getComponent(MeshComponent.self) {
            guard mesh.isSelectable, let worldBounds = mesh.worldBounds else { return false }
            if let projected = projector.projectBounds(worldBounds) {
                return isHit(rect: rect, bounds: projected, mode: mode)
            }
            return mode == .intersect && rectRaySamplesHit(
                rect: rect,
                worldBounds: worldBounds,
                inverseViewProjection: inverseViewProjection,
                viewportSize: viewportSize
            )
        }

        guard node.getComponent(CameraComponent.self) != nil || node.getComponent(LightComponent.self) != nil,
              let bounds = projectedHelperIconBounds(for: node, projector: projector) else {
            return false
        }
        return isHit(rect: rect, bounds: bounds, mode: mode)
    }

    private static func projectedHelperIconBounds(
        for node: Node,
        projector: ScreenSpaceProjector
    ) -> ScreenSpaceProjector.ProjectedBounds? {
        guard let projected = projector.project(node.worldPosition) else { return nil }
        let half = helperIconHitSize * 0.5
        return ScreenSpaceProjector.ProjectedBounds(
            minX: projected.x - half,
            minY: projected.y - half,
            maxX: projected.x + half,
            maxY: projected.y + half,
            nearestDepth: projected.z
        )
    }

    private static func rectRaySamplesHit(
        rect: Rect,
        worldBounds: AxisAlignedBoundingBox,
        inverseViewProjection: Matrix4x4,
        viewportSize: Vector2
    ) -> Bool {
        for point in samplePoints(in: rect) {
            guard let ray = makeRay(
                screenPoint: point,
                viewportSize: viewportSize,
                inverseViewProjection: inverseViewProjection
            ) else {
                continue
            }
            if worldBounds.intersectionDistance(with: ray) != nil {
                return true
            }
        }
        return false
    }

    private static func samplePoints(in rect: Rect) -> [Vector2] {
        let midX = (rect.minX + rect.maxX) * 0.5
        let midY = (rect.minY + rect.maxY) * 0.5
        return [
            Vector2(midX, midY),
            Vector2(rect.minX, rect.minY),
            Vector2(rect.maxX, rect.minY),
            Vector2(rect.minX, rect.maxY),
            Vector2(rect.maxX, rect.maxY),
            Vector2(midX, rect.minY),
            Vector2(midX, rect.maxY),
            Vector2(rect.minX, midY),
            Vector2(rect.maxX, midY)
        ]
    }

    private static func makeRay(
        screenPoint: Vector2,
        viewportSize: Vector2,
        inverseViewProjection: Matrix4x4
    ) -> Ray? {
        guard viewportSize.x > 0 && viewportSize.y > 0 else { return nil }

        let ndcX = (screenPoint.x / viewportSize.x) * 2 - 1
        let ndcY = 1 - (screenPoint.y / viewportSize.y) * 2
        let near = unproject(Vector4(ndcX, ndcY, 0, 1), using: inverseViewProjection)
        let far = unproject(Vector4(ndcX, ndcY, 1, 1), using: inverseViewProjection)
        guard let near, let far else { return nil }

        let direction = far - near
        guard direction.length() > 0 else { return nil }
        return Ray(origin: near, direction: direction)
    }

    private static func unproject(_ point: Vector4, using inverseViewProjection: Matrix4x4) -> Vector3? {
        let world = inverseViewProjection * point
        guard abs(world.w) > 0.000001 else { return nil }
        return Vector3(world.x / world.w, world.y / world.w, world.z / world.w)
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
