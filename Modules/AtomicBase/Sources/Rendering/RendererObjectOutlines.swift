import Foundation

/// A stable, `Sendable` identifier for a scene ``Node``, used to mark which objects the renderer
/// should outline without holding a reference to the node itself.
public struct RendererObjectID: Hashable, Sendable, Equatable {
    /// Raw object identity of the source node.
    public var rawValue: ObjectIdentifier

    /// Creates an object ID from a raw object identifier.
    public init(rawValue: ObjectIdentifier) {
        self.rawValue = rawValue
    }

    /// Creates an object ID for a scene node.
    @MainActor
    public init(node: Node) {
        self.rawValue = ObjectIdentifier(node)
    }
}

/// Configures the selection/highlight outline drawn around chosen objects (e.g. the editor's
/// current selection). Values are clamped on init.
public struct RendererObjectOutlineSettings: Sendable, Equatable {
    /// Whether object outlines are enabled.
    public var isEnabled: Bool
    /// The objects to outline this frame.
    public var targetIDs: Set<RendererObjectID>
    /// Linear RGB outline color.
    public var color: Vector3
    /// Outline alpha in `[0, 1]`.
    public var alpha: Float
    /// Outline thickness in pixels.
    public var thicknessInPixels: Float
    /// Whether the outline is hidden behind geometry or drawn through it.
    public var occlusionMode: RendererObjectOcclusionMode
    /// Optional interior feature-edge overlay (creases); `nil` draws only the silhouette outline.
    public var edgeStyle: RendererObjectEdgeStyle?

    /// Creates object outline settings.
    public init(
        isEnabled: Bool = true,
        targetIDs: Set<RendererObjectID> = [],
        color: Vector3 = Vector3(1.0, 0.56, 0.16),
        alpha: Float = 1,
        thicknessInPixels: Float = 2,
        occlusionMode: RendererObjectOcclusionMode = .visibleThroughScene,
        edgeStyle: RendererObjectEdgeStyle? = .featureEdges()
    ) {
        self.isEnabled = isEnabled
        self.targetIDs = targetIDs
        self.color = color
        self.alpha = max(0, min(alpha, 1))
        self.thicknessInPixels = max(1, min(thicknessInPixels, 8))
        self.occlusionMode = occlusionMode
        self.edgeStyle = edgeStyle
    }
}

/// Whether an object outline respects scene depth or shows through occluders.
public enum RendererObjectOcclusionMode: Sendable, Equatable {
    /// Outline is occluded by geometry in front of it.
    case depthTested
    /// Outline draws on top, visible through the scene (x-ray highlight).
    case visibleThroughScene
}

/// Interior feature-edge overlay for an outlined object: highlights creases sharper than
/// `featureAngleDegrees`. Layered on top of the silhouette outline.
public struct RendererObjectEdgeStyle: Sendable, Equatable {
    /// Whether interior feature edges are drawn.
    public var isEnabled: Bool
    /// Linear RGB feature-edge color.
    public var color: Vector3
    /// Feature-edge alpha in `[0, 1]`.
    public var alpha: Float
    /// Dihedral angle (degrees) above which an edge counts as a feature crease.
    public var featureAngleDegrees: Float

    /// Creates a feature-edge style.
    public init(
        isEnabled: Bool = true,
        color: Vector3 = Vector3(1.0, 0.56, 0.16),
        alpha: Float = 1,
        featureAngleDegrees: Float = 35
    ) {
        self.isEnabled = isEnabled
        self.color = color
        self.alpha = max(0, min(alpha, 1))
        self.featureAngleDegrees = max(0, min(featureAngleDegrees, 180))
    }

    /// A feature-edge style with sensible defaults.
    public static func featureEdges(
        color: Vector3 = Vector3(1.0, 0.56, 0.16),
        alpha: Float = 1,
        featureAngleDegrees: Float = 35
    ) -> RendererObjectEdgeStyle {
        RendererObjectEdgeStyle(
            color: color,
            alpha: alpha,
            featureAngleDegrees: featureAngleDegrees
        )
    }
}
