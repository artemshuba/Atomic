// atomic-feature: editor.gizmos_overlays

/// Whether a 3D overlay primitive respects scene depth or always draws on top.
public enum RendererOverlayDepthMode: Int, Sendable, Equatable {
    case depthTested
    case alwaysVisible
}

/// Blend policy for viewport overlay primitives.
public enum RendererOverlayBlendMode: Int, Sendable, Equatable {
    /// Standard source-alpha compositing.
    case alpha
    /// Additive light/glow-style compositing.
    case additive
}

/// Built-in billboard fill shape for high-count viewport marker batches.
public enum RendererOverlayBillboardShape: Int, Sendable, Equatable {
    /// A filled rectangular quad.
    case quad
    /// A filled circle with a soft alpha falloff near its edge.
    case softCircle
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
    /// Built-in glyph rendered inside the billboard.
    public var glyph: RendererOverlayIconGlyph
    /// World-space anchor point for the icon.
    public var worldPosition: Vector3
    /// Linear RGB icon tint.
    public var color: Vector3
    /// Target icon size in screen pixels.
    public var sizeInPixels: Float
    /// Whether the icon should render in its highlighted state.
    public var isHighlighted: Bool

    /// Creates a billboarded viewport icon.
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

/// One world-anchored billboard instance inside a ``RendererOverlayBillboardBatch``.
///
/// Billboards are intended for renderer-only helper/VFX markers. They are not scene nodes, are not
/// serialized, and are not considered by mesh picking. Size is screen-space pixels in this first API
/// slice, so dense markers remain readable from orbit/editor cameras without per-frame CPU quad
/// construction.
public struct RendererOverlayBillboard: Sendable, Equatable {
    /// Caller-assigned stable identity, useful for host-side hit-testing or diagnostics.
    public var id: UInt64
    /// World-space anchor point for the billboard center.
    public var worldPosition: Vector3
    /// Linear RGB tint.
    public var color: Vector3
    /// Billboard alpha in `[0, 1]`.
    public var alpha: Float
    /// Target billboard diameter/edge size in screen pixels.
    public var sizeInPixels: Float
    /// Rotation about the view axis in radians.
    public var rotationRadians: Float

    /// Creates a world-anchored screen-sized billboard instance.
    public init(
        id: UInt64,
        worldPosition: Vector3,
        color: Vector3,
        alpha: Float = 1,
        sizeInPixels: Float = 8,
        rotationRadians: Float = 0
    ) {
        self.id = id
        self.worldPosition = worldPosition
        self.color = color
        self.alpha = max(0, min(alpha, 1))
        self.sizeInPixels = max(0.5, sizeInPixels)
        self.rotationRadians = rotationRadians
    }
}

/// A renderer-only batch of world-anchored billboards.
///
/// Use this for dense non-pickable viewport markers, glints, and lightweight VFX where creating one
/// scene node or one CPU-built quad per marker would be excessive. Batches are drawn with GPU
/// instancing. Hosts that can track changes should bump ``revision`` whenever ``instances`` changes;
/// `revision == 0` is always valid but tells the renderer to refresh the instance buffer every frame.
public struct RendererOverlayBillboardBatch: Sendable, Equatable {
    /// Billboard instances in this batch.
    public var instances: [RendererOverlayBillboard]
    /// Whether billboards test against scene depth or always draw over the viewport.
    public var depthMode: RendererOverlayDepthMode
    /// Blend policy used when compositing the batch.
    public var blendMode: RendererOverlayBlendMode
    /// Built-in fill shape used by all instances in the batch.
    public var shape: RendererOverlayBillboardShape
    /// Monotonic revision bumped by the host whenever instances change. `0` disables caching.
    public var revision: Int

    /// Creates a viewport billboard batch.
    public init(
        instances: [RendererOverlayBillboard] = [],
        depthMode: RendererOverlayDepthMode = .depthTested,
        blendMode: RendererOverlayBlendMode = .alpha,
        shape: RendererOverlayBillboardShape = .softCircle,
        revision: Int = 0
    ) {
        self.instances = instances
        self.depthMode = depthMode
        self.blendMode = blendMode
        self.shape = shape
        self.revision = revision
    }
}

/// A 2D line in screen space (pixel coordinates) drawn over the viewport.
public struct RendererOverlayScreenLine: Sendable, Equatable {
    /// Start point in viewport pixel coordinates.
    public var start: Vector2
    /// End point in viewport pixel coordinates.
    public var end: Vector2
    /// Linear RGB line tint.
    public var color: Vector3
    /// Line alpha in `[0, 1]`.
    public var alpha: Float
    /// Target line thickness in screen pixels.
    public var thicknessInPixels: Float

    /// Creates a screen-space overlay line.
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
    /// World-space line start.
    public var start: Vector3
    /// World-space line end.
    public var end: Vector3
    /// Linear RGB line tint.
    public var color: Vector3
    /// Line alpha in `[0, 1]`.
    public var alpha: Float
    /// Target line thickness in screen pixels.
    public var thicknessInPixels: Float
    /// Arrowhead length in pixels; `0` draws a plain line.
    public var arrowHeadLengthInPixels: Float
    /// Arrowhead width in pixels; `0` lets the renderer use a line-only shape.
    public var arrowHeadWidthInPixels: Float

    /// Creates a projected world-space line overlay.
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
    /// First world-space quad corner.
    public var p0: Vector3
    /// Second world-space quad corner.
    public var p1: Vector3
    /// Third world-space quad corner.
    public var p2: Vector3
    /// Fourth world-space quad corner.
    public var p3: Vector3
    /// Linear RGB fill tint.
    public var color: Vector3
    /// Fill alpha in `[0, 1]`.
    public var alpha: Float

    /// Creates a projected quad overlay.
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
    /// World-space line start.
    public var start: Vector3
    /// World-space line end.
    public var end: Vector3
    /// Linear RGB line tint.
    public var color: Vector3
    /// Line alpha in `[0, 1]`.
    public var alpha: Float
    /// Depth policy used when compositing the line over the scene.
    public var depthMode: RendererOverlayDepthMode

    /// Creates a 3D world-space overlay line.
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
/// billboarded icons/batches, screen-space lines, and projected gizmo primitives. Hosts rebuild this
/// per frame.
public struct RendererViewportOverlaySettings: Sendable, Equatable {
    /// Whether viewport overlay rendering is enabled.
    public var isEnabled: Bool
    /// World-space 3D lines.
    public var lines3D: [RendererOverlayLine3D]
    /// Billboarded world-space icons.
    public var icons: [RendererOverlayIcon]
    /// High-count world-space billboard batches.
    public var billboardBatches: [RendererOverlayBillboardBatch]
    /// Screen-space overlay lines.
    public var screenLines: [RendererOverlayScreenLine]
    /// Projected world-space quads filled in screen space.
    public var projectedQuads: [RendererOverlayProjectedQuad]
    /// Projected world-space lines drawn at fixed pixel thickness.
    public var projectedLines: [RendererOverlayProjectedLine]
    /// Monotonic revision the host bumps whenever `lines3D` changes, so the renderer can cache the
    /// built world-line geometry and reuse it without a per-frame content scan. `0` means "unknown /
    /// not tracked" — the renderer rebuilds every frame (no caching) for hosts that don't set it.
    public var lines3DRevision: Int

    /// Creates viewport overlay settings.
    public init(
        isEnabled: Bool = true,
        lines3D: [RendererOverlayLine3D] = [],
        icons: [RendererOverlayIcon] = [],
        billboardBatches: [RendererOverlayBillboardBatch] = [],
        screenLines: [RendererOverlayScreenLine] = [],
        projectedQuads: [RendererOverlayProjectedQuad] = [],
        projectedLines: [RendererOverlayProjectedLine] = [],
        lines3DRevision: Int = 0
    ) {
        self.isEnabled = isEnabled
        self.lines3D = lines3D
        self.icons = icons
        self.billboardBatches = billboardBatches
        self.screenLines = screenLines
        self.projectedQuads = projectedQuads
        self.projectedLines = projectedLines
        self.lines3DRevision = lines3DRevision
    }
}
