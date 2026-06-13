import Foundation

public enum SceneBackground: Sendable, Equatable {
    case rendererDefault
    case color(Vector3, colorEncoding: ColorEncoding = .sRGB)
}

public struct SceneEnvironmentLighting: Sendable, Equatable {
    public var color: Vector3
    public var colorEncoding: ColorEncoding
    public var intensity: Float

    public init(
        color: Vector3 = Vector3(1, 1, 1),
        colorEncoding: ColorEncoding = .sRGB,
        intensity: Float = 0
    ) {
        self.color = color
        self.colorEncoding = colorEncoding
        self.intensity = max(0, intensity)
    }
}

public struct SceneImageBasedLighting: Sendable, Equatable {
    public var diffuseColor: Vector3
    public var specularColor: Vector3
    public var colorEncoding: ColorEncoding
    public var diffuseIntensity: Float
    public var specularIntensity: Float

    public init(
        diffuseColor: Vector3 = Vector3(1, 1, 1),
        specularColor: Vector3 = Vector3(1, 1, 1),
        colorEncoding: ColorEncoding = .sRGB,
        diffuseIntensity: Float = 0,
        specularIntensity: Float = 0
    ) {
        self.diffuseColor = diffuseColor
        self.specularColor = specularColor
        self.colorEncoding = colorEncoding
        self.diffuseIntensity = max(0, diffuseIntensity)
        self.specularIntensity = max(0, specularIntensity)
    }
}

public struct SceneEnvironment: Sendable, Equatable {
    public var background: SceneBackground
    public var ambientLight: Vector3?
    public var lighting: SceneEnvironmentLighting?
    public var imageBasedLighting: SceneImageBasedLighting?

    public init(
        background: SceneBackground = .rendererDefault,
        ambientLight: Vector3? = nil,
        lighting: SceneEnvironmentLighting? = nil,
        imageBasedLighting: SceneImageBasedLighting? = nil
    ) {
        self.background = background
        self.ambientLight = ambientLight
        self.lighting = lighting
        self.imageBasedLighting = imageBasedLighting
    }
}
