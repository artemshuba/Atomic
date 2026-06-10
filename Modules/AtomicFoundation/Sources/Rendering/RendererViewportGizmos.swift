public enum RendererViewportIconKind: Int, CaseIterable, Sendable, Equatable {
    case camera
    case light
    case directionalLight
    case pointLight
}

public struct RendererViewportIcon: Sendable, Equatable {
    public var id: UInt64
    public var kind: RendererViewportIconKind
    public var worldPosition: Vector3
    public var color: Vector3
    public var sizeInPixels: Float
    public var isSelected: Bool

    public init(
        id: UInt64,
        kind: RendererViewportIconKind,
        worldPosition: Vector3,
        color: Vector3,
        sizeInPixels: Float = 22,
        isSelected: Bool = false
    ) {
        self.id = id
        self.kind = kind
        self.worldPosition = worldPosition
        self.color = color
        self.sizeInPixels = max(8, sizeInPixels)
        self.isSelected = isSelected
    }
}

public struct RendererViewportGizmoSettings: Sendable, Equatable {
    public var isEnabled: Bool
    public var icons: [RendererViewportIcon]

    public init(
        isEnabled: Bool = true,
        icons: [RendererViewportIcon] = []
    ) {
        self.isEnabled = isEnabled
        self.icons = icons
    }
}
