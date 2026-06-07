import Foundation

public struct MeshAsset: Sendable {
    public var id: UUID
    public var vertices: [Vertex]
    public var indices: [UInt16]

    public init(id: UUID = UUID(), vertices: [Vertex], indices: [UInt16] = []) {
        self.id = id
        self.vertices = vertices
        self.indices = indices
    }

    public init(mesh: Mesh) {
        self.init(id: mesh.id, vertices: mesh.vertices, indices: mesh.indices)
    }

    public func makeMesh() -> Mesh {
        Mesh(id: id, vertices: vertices, indices: indices)
    }
}

public enum MaterialAsset: Sendable {
    case basic(BasicMaterialDescriptor)
    case textured(TextureMaterialDescriptor)

    public func makeMaterial() -> any Material {
        switch self {
        case .basic(let descriptor):
            return BasicMaterial(
                color: descriptor.color,
                colorEncoding: descriptor.colorEncoding,
                isEmissive: descriptor.isEmissive,
                lightingEnabled: descriptor.lightingEnabled,
                usesVertexColor: descriptor.usesVertexColor,
                specularStrength: descriptor.specularStrength,
                shininess: descriptor.shininess,
                cullMode: descriptor.cullMode
            )
        case .textured(let descriptor):
            return TextureMaterial(
                color: descriptor.color,
                colorEncoding: descriptor.colorEncoding,
                diffuse: descriptor.diffuseTexture,
                specular: descriptor.specularTexture,
                normal: descriptor.normalTexture,
                lightingEnabled: descriptor.lightingEnabled,
                specularStrength: descriptor.specularStrength,
                shininess: descriptor.shininess,
                cullMode: descriptor.cullMode
            )
        }
    }
}

public struct BasicMaterialDescriptor: Sendable {
    public var color: Vector3
    public var colorEncoding: ColorEncoding
    public var isEmissive: Bool
    public var lightingEnabled: Bool
    public var usesVertexColor: Bool
    public var specularStrength: Float
    public var shininess: Float
    public var cullMode: MaterialCullMode

    public init(
        color: Vector3 = Vector3(1, 1, 1),
        colorEncoding: ColorEncoding = .sRGB,
        isEmissive: Bool = false,
        lightingEnabled: Bool = true,
        usesVertexColor: Bool = false,
        specularStrength: Float = 0,
        shininess: Float = 32,
        cullMode: MaterialCullMode = .back
    ) {
        self.color = color
        self.colorEncoding = colorEncoding
        self.isEmissive = isEmissive
        self.lightingEnabled = lightingEnabled
        self.usesVertexColor = usesVertexColor
        self.specularStrength = max(0, specularStrength)
        self.shininess = max(1, shininess)
        self.cullMode = cullMode
    }
}

public struct TextureMaterialDescriptor: Sendable {
    public var color: Vector3
    public var colorEncoding: ColorEncoding
    public var diffuseTexture: TextureReference?
    public var specularTexture: TextureReference?
    public var normalTexture: TextureReference?
    public var lightingEnabled: Bool
    public var specularStrength: Float
    public var shininess: Float
    public var cullMode: MaterialCullMode

    public init(
        color: Vector3 = Vector3(1, 1, 1),
        colorEncoding: ColorEncoding = .sRGB,
        diffuseTexture: TextureReference? = nil,
        specularTexture: TextureReference? = nil,
        normalTexture: TextureReference? = nil,
        lightingEnabled: Bool = true,
        specularStrength: Float = 0,
        shininess: Float = 32,
        cullMode: MaterialCullMode = .back
    ) {
        self.color = color
        self.colorEncoding = colorEncoding
        self.diffuseTexture = diffuseTexture
        self.specularTexture = specularTexture
        self.normalTexture = normalTexture
        self.lightingEnabled = lightingEnabled
        self.specularStrength = max(0, specularStrength)
        self.shininess = max(1, shininess)
        self.cullMode = cullMode
    }
}

public struct SceneAsset: Sendable {
    public var cameras: [SceneCameraAsset]
    public var lights: [SceneLightAsset]
    public var meshes: [SceneMeshAsset]

    public init(
        cameras: [SceneCameraAsset] = [],
        lights: [SceneLightAsset] = [],
        meshes: [SceneMeshAsset] = []
    ) {
        self.cameras = cameras
        self.lights = lights
        self.meshes = meshes
    }
}

public struct SceneCameraAsset: Sendable {
    public var name: String
    public var position: Vector3
    public var rotation: Vector3
    public var lookAt: Vector3?
    public var fov: Float
    public var near: Float
    public var far: Float
    public var isActive: Bool

    public init(
        name: String = "Camera",
        position: Vector3,
        rotation: Vector3 = .zero,
        lookAt: Vector3? = nil,
        fov: Float = 65,
        near: Float = 0.1,
        far: Float = 1000,
        isActive: Bool = false
    ) {
        self.name = name
        self.position = position
        self.rotation = rotation
        self.lookAt = lookAt
        self.fov = fov
        self.near = near
        self.far = far
        self.isActive = isActive
    }
}

public struct SceneLightAsset: Sendable {
    public var name: String
    public var type: LightType
    public var color: Vector3
    public var intensity: Float
    public var range: Float
    public var position: Vector3
    public var rotation: Vector3

    public init(
        name: String = "Light",
        type: LightType = .point,
        color: Vector3 = Vector3(1, 1, 1),
        intensity: Float = 1,
        range: Float = 10,
        position: Vector3 = .zero,
        rotation: Vector3 = .zero
    ) {
        self.name = name
        self.type = type
        self.color = color
        self.intensity = intensity
        self.range = range
        self.position = position
        self.rotation = rotation
    }
}

public struct SceneMeshAsset: Sendable {
    public var name: String
    public var mesh: MeshAsset
    public var material: MaterialAsset?
    public var position: Vector3
    public var rotation: Vector3
    public var scale: Vector3

    public init(
        name: String,
        mesh: MeshAsset,
        material: MaterialAsset? = nil,
        position: Vector3 = .zero,
        rotation: Vector3 = .zero,
        scale: Vector3 = Vector3(1, 1, 1)
    ) {
        self.name = name
        self.mesh = mesh
        self.material = material
        self.position = position
        self.rotation = rotation
        self.scale = scale
    }
}
