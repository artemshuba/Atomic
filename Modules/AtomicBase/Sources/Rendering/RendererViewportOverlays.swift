/// Whether a 3D overlay primitive respects scene depth or always draws on top.
public enum RendererOverlayDepthMode: Int, Sendable, Equatable {
    case depthTested
    case alwaysVisible
}

/// The built-in glyph an overlay icon can display (e.g. a camera or light marker).
public enum RendererOverlayIconGlyph: Int, CaseIterable, Sendable, Equatable {
    case camera
    case lightbulb
}

/// A billboarded icon drawn at a world position at a fixed pixel size — used for off-mesh objects
/// like cameras and lights in the editor viewport.
public struct RendererOverlayIcon: Sendable, Equatable {
    /// Caller-assigned identity (e.g. for hit-testing/highlighting).
    public var id: UInt64
    public var glyph: RendererOverlayIconGlyph
    public var worldPosition: Vector3
    public var color: Vector3
    public var sizeInPixels: Float
    public var isHighlighted: Bool

    public init(
        id: UInt64,
        glyph: RendererOverlayIconGlyph,
        worldPosition: Vector3,
        color: Vector3,
        sizeInPixels: Float = 22,
        isHighlighted: Bool = false
    ) {
        self.id = id
        self.glyph = glyph
        self.worldPosition = worldPosition
        self.color = color
        self.sizeInPixels = max(8, sizeInPixels)
        self.isHighlighted = isHighlighted
    }
}

/// A 2D line in screen space (pixel coordinates) drawn over the viewport.
public struct RendererOverlayScreenLine: Sendable, Equatable {
    public var start: Vector2
    public var end: Vector2
    public var color: Vector3
    public var alpha: Float
    public var thicknessInPixels: Float

    public init(
        start: Vector2,
        end: Vector2,
        color: Vector3,
        alpha: Float = 1,
        thicknessInPixels: Float = 2
    ) {
        self.start = start
        self.end = end
        self.color = color
        self.alpha = max(0, min(alpha, 1))
        self.thicknessInPixels = max(0.5, thicknessInPixels)
    }
}

/// A line defined by two world-space endpoints but drawn at a constant pixel thickness (projected
/// to the screen), optionally with an arrowhead — used for gizmo axes and direction indicators.
public struct RendererOverlayProjectedLine: Sendable, Equatable {
    public var start: Vector3
    public var end: Vector3
    public var color: Vector3
    public var alpha: Float
    public var thicknessInPixels: Float
    /// Arrowhead length in pixels; `0` draws a plain line.
    public var arrowHeadLengthInPixels: Float
    public var arrowHeadWidthInPixels: Float

    public init(
        start: Vector3,
        end: Vector3,
        color: Vector3,
        alpha: Float = 1,
        thicknessInPixels: Float = 2,
        arrowHeadLengthInPixels: Float = 0,
        arrowHeadWidthInPixels: Float = 0
    ) {
        self.start = start
        self.end = end
        self.color = color
        self.alpha = max(0, min(alpha, 1))
        self.thicknessInPixels = max(0.5, thicknessInPixels)
        self.arrowHeadLengthInPixels = max(0, arrowHeadLengthInPixels)
        self.arrowHeadWidthInPixels = max(0, arrowHeadWidthInPixels)
    }
}

/// A world-space quadrilateral projected onto the viewport and filled in screen space — used for
/// planar gizmo handles that should stay visible over scene geometry.
public struct RendererOverlayProjectedQuad: Sendable, Equatable {
    public var p0: Vector3
    public var p1: Vector3
    public var p2: Vector3
    public var p3: Vector3
    public var color: Vector3
    public var alpha: Float

    public init(
        p0: Vector3,
        p1: Vector3,
        p2: Vector3,
        p3: Vector3,
        color: Vector3,
        alpha: Float = 1
    ) {
        self.p0 = p0
        self.p1 = p1
        self.p2 = p2
        self.p3 = p3
        self.color = color
        self.alpha = max(0, min(alpha, 1))
    }
}

/// A line between two world-space points, drawn in 3D (depth-tested or always-on-top per
/// ``depthMode``) — used for world-space gizmos like light direction rays.
public struct RendererOverlayLine3D: Sendable, Equatable {
    public var start: Vector3
    public var end: Vector3
    public var color: Vector3
    public var alpha: Float
    public var depthMode: RendererOverlayDepthMode

    public init(
        start: Vector3,
        end: Vector3,
        color: Vector3,
        alpha: Float = 1,
        depthMode: RendererOverlayDepthMode = .depthTested
    ) {
        self.start = start
        self.end = end
        self.color = color
        self.alpha = max(0, min(alpha, 1))
        self.depthMode = depthMode
    }
}

/// The set of editor-helper overlays the renderer draws over the scene each frame: world lines,
/// billboarded icons, screen-space lines, and projected gizmo primitives. Hosts rebuild this per frame.
public struct RendererViewportOverlaySettings: Sendable, Equatable {
    public var isEnabled: Bool
    public var lines3D: [RendererOverlayLine3D]
    public var icons: [RendererOverlayIcon]
    public var screenLines: [RendererOverlayScreenLine]
    public var projectedQuads: [RendererOverlayProjectedQuad]
    public var projectedLines: [RendererOverlayProjectedLine]
    /// Monotonic revision the host bumps whenever `lines3D` changes, so the renderer can cache the
    /// built world-line geometry and reuse it without a per-frame content scan. `0` means "unknown /
    /// not tracked" — the renderer rebuilds every frame (no caching) for hosts that don't set it.
    public var lines3DRevision: Int

    public init(
        isEnabled: Bool = true,
        lines3D: [RendererOverlayLine3D] = [],
        icons: [RendererOverlayIcon] = [],
        screenLines: [RendererOverlayScreenLine] = [],
        projectedQuads: [RendererOverlayProjectedQuad] = [],
        projectedLines: [RendererOverlayProjectedLine] = [],
        lines3DRevision: Int = 0
    ) {
        self.isEnabled = isEnabled
        self.lines3D = lines3D
        self.icons = icons
        self.screenLines = screenLines
        self.projectedQuads = projectedQuads
        self.projectedLines = projectedLines
        self.lines3DRevision = lines3DRevision
    }
}
