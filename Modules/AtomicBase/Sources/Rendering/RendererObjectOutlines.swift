import Foundation

public struct RendererObjectID: Hashable, Sendable, Equatable {
    public var rawValue: ObjectIdentifier

    public init(rawValue: ObjectIdentifier) {
        self.rawValue = rawValue
    }

    @MainActor
    public init(node: Node) {
        self.rawValue = ObjectIdentifier(node)
    }
}

public struct RendererObjectOutlineSettings: Sendable, Equatable {
    public var isEnabled: Bool
    public var targetIDs: Set<RendererObjectID>
    public var color: Vector3
    public var alpha: Float
    public var thicknessInPixels: Float
    public var occlusionMode: RendererObjectOcclusionMode
    public var edgeStyle: RendererObjectEdgeStyle?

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

public enum RendererObjectOcclusionMode: Sendable, Equatable {
    case depthTested
    case visibleThroughScene
}

public struct RendererObjectEdgeStyle: Sendable, Equatable {
    public var isEnabled: Bool
    public var color: Vector3
    public var alpha: Float
    public var featureAngleDegrees: Float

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
