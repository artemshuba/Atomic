public enum RendererOverlayDepthMode: Int, Sendable, Equatable {
    case depthTested
    case alwaysVisible
}

public enum RendererOverlayIconGlyph: Int, CaseIterable, Sendable, Equatable {
    case camera
    case lightbulb
}

public struct RendererOverlayIcon: Sendable, Equatable {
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

public struct RendererOverlayProjectedLine: Sendable, Equatable {
    public var start: Vector3
    public var end: Vector3
    public var color: Vector3
    public var alpha: Float
    public var thicknessInPixels: Float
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

public struct RendererViewportOverlaySettings: Sendable, Equatable {
    public var isEnabled: Bool
    public var lines3D: [RendererOverlayLine3D]
    public var icons: [RendererOverlayIcon]
    public var screenLines: [RendererOverlayScreenLine]
    public var projectedLines: [RendererOverlayProjectedLine]

    public init(
        isEnabled: Bool = true,
        lines3D: [RendererOverlayLine3D] = [],
        icons: [RendererOverlayIcon] = [],
        screenLines: [RendererOverlayScreenLine] = [],
        projectedLines: [RendererOverlayProjectedLine] = []
    ) {
        self.isEnabled = isEnabled
        self.lines3D = lines3D
        self.icons = icons
        self.screenLines = screenLines
        self.projectedLines = projectedLines
    }
}
