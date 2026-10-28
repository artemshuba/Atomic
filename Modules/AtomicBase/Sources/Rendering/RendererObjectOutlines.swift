// atomic-feature: editor.selection_outlines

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

/// How a selection outline reads on screen.
///
/// Both styles draw the same outer screen-space contour derived from the selection mask (the
/// composite dilates the mask alpha by `thicknessInPixels`); they differ only in whether interior
/// creases are additionally highlighted.
///
/// - `.featureEdges` layers a feature-edge (crease) overlay on top of the contour — the default,
///   matching the historical look. Suited to simple objects where the creases read as structure.
/// - `.silhouette` draws only the outer contour. On construction-heavy objects (parametric windows,
///   multi-box stairs) the feature-edge overlay reads as a wireframe; the silhouette is a calm
///   exterior contour instead. It performs no feature-edge extraction, so it is strictly cheaper
///   than `.featureEdges` and multi-node selections merge into one contour naturally (they share the
///   single selection mask).
public enum RendererOutlineStyle: Sendable, Equatable {
    /// Outer contour plus an interior feature-edge (crease) overlay. The default (current behavior).
    case featureEdges(RendererObjectEdgeStyle = .featureEdges())
    /// Outer screen-space contour only; no feature-edge extraction.
    case silhouette

    /// The feature-edge overlay this style resolves to, or `nil` for `.silhouette`.
    ///
    /// This is the single source of truth the render passes consume: a `nil` overlay skips the
    /// feature-edge wire pass (and its O(triangles) extraction) entirely.
    public var edgeStyle: RendererObjectEdgeStyle? {
        switch self {
        case .featureEdges(let style):
            return style
        case .silhouette:
            return nil
        }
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
    /// How the outline reads on screen: feature-edge overlay (default) or silhouette-only contour.
    public var outlineStyle: RendererOutlineStyle

    /// The interior feature-edge overlay for this outline, derived from ``outlineStyle``; `nil` for
    /// `.silhouette` (contour only, no feature-edge extraction).
    ///
    /// Assigning drives ``outlineStyle``: a non-`nil` value selects `.featureEdges(_:)`, `nil`
    /// selects `.silhouette`. Kept for source compatibility with hosts that toggled the overlay
    /// directly before ``outlineStyle`` existed.
    public var edgeStyle: RendererObjectEdgeStyle? {
        get { outlineStyle.edgeStyle }
        set { outlineStyle = newValue.map { .featureEdges($0) } ?? .silhouette }
    }

    /// Creates object outline settings with an explicit outline style.
    public init(
        isEnabled: Bool = true,
        targetIDs: Set<RendererObjectID> = [],
        color: Vector3 = Vector3(1.0, 0.56, 0.16),
        alpha: Float = 1,
        thicknessInPixels: Float = 2,
        occlusionMode: RendererObjectOcclusionMode = .visibleThroughScene,
        outlineStyle: RendererOutlineStyle = .featureEdges()
    ) {
        self.isEnabled = isEnabled
        self.targetIDs = targetIDs
        self.color = color
        self.alpha = max(0, min(alpha, 1))
        self.thicknessInPixels = max(1, min(thicknessInPixels, 8))
        self.occlusionMode = occlusionMode
        self.outlineStyle = outlineStyle
    }

    /// Creates object outline settings from a raw feature-edge overlay.
    ///
    /// Source-compatibility overload for hosts that predate ``outlineStyle``: `edgeStyle` maps to
    /// `.featureEdges(_:)` and `nil` maps to `.silhouette`, so existing call sites keep their exact
    /// behavior.
    public init(
        isEnabled: Bool = true,
        targetIDs: Set<RendererObjectID> = [],
        color: Vector3 = Vector3(1.0, 0.56, 0.16),
        alpha: Float = 1,
        thicknessInPixels: Float = 2,
        occlusionMode: RendererObjectOcclusionMode = .visibleThroughScene,
        edgeStyle: RendererObjectEdgeStyle?
    ) {
        self.init(
            isEnabled: isEnabled,
            targetIDs: targetIDs,
            color: color,
            alpha: alpha,
            thicknessInPixels: thicknessInPixels,
            occlusionMode: occlusionMode,
            outlineStyle: edgeStyle.map { .featureEdges($0) } ?? .silhouette
        )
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
