import Foundation

public enum SceneBackground: Sendable, Equatable {
    case rendererDefault
    case color(Vector3, colorEncoding: ColorEncoding = .sRGB)
}

public struct SceneEnvironment: Sendable, Equatable {
    public var background: SceneBackground
    public var ambientLight: Vector3?

    public init(
        background: SceneBackground = .rendererDefault,
        ambientLight: Vector3? = nil
    ) {
        self.background = background
        self.ambientLight = ambientLight
    }
}
