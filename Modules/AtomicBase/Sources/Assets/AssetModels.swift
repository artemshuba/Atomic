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
                isEmissive: descriptor.isEmissive,
                lightingEnabled: descriptor.lightingEnabled,
                usesVertexColor: descriptor.usesVertexColor,
                cullMode: descriptor.cullMode,
                surface: descriptor.surface
            )
        case .textured(let descriptor):
            return TextureMaterial(
                diffuse: descriptor.diffuseTexture,
                specular: descriptor.specularTexture,
                normal: descriptor.normalTexture,
                roughnessTexture: descriptor.roughnessTexture,
                metallicTexture: descriptor.metallicTexture,
                ambientOcclusionTexture: descriptor.ambientOcclusionTexture,
                occlusionRoughnessMetallicTexture: descriptor.occlusionRoughnessMetallicTexture,
                displacementTexture: descriptor.displacementTexture,
                uvTransform: descriptor.uvTransform,
                textureFactors: descriptor.textureFactors,
                lightingEnabled: descriptor.lightingEnabled,
                usesVertexColor: descriptor.usesVertexColor,
                cullMode: descriptor.cullMode,
                surface: descriptor.surface
            )
        }
    }
}

public struct BasicMaterialDescriptor: Sendable {
    public var surface: SurfaceProperties
    public var isEmissive: Bool
    public var lightingEnabled: Bool
    public var usesVertexColor: Bool
    public var cullMode: MaterialCullMode

    public var color: Vector3 {
        get { surface.baseColor }
        set { surface.baseColor = newValue }
    }

    public var colorEncoding: ColorEncoding {
        get { surface.colorEncoding }
        set { surface.colorEncoding = newValue }
    }

    public var roughness: Float {
        get { surface.roughness }
        set { surface.roughness = newValue }
    }

    public var metallic: Float {
        get { surface.metallic }
        set { surface.metallic = newValue }
    }

    public var specularStrength: Float {
        get { surface.specularStrength }
        set { surface.specularStrength = newValue }
    }

    public var shininess: Float {
        get { surface.shininess }
        set { surface.roughness = SurfaceProperties.roughness(fromShininess: newValue) }
    }

    public init(
        color: Vector3 = Vector3(1, 1, 1),
        colorEncoding: ColorEncoding = .sRGB,
        isEmissive: Bool = false,
        lightingEnabled: Bool = true,
        usesVertexColor: Bool = false,
        specularStrength: Float = 0.5,
        shininess: Float = 32,
        roughness: Float? = nil,
        metallic: Float = 0,
        cullMode: MaterialCullMode = .back,
        surface: SurfaceProperties? = nil
    ) {
        self.surface = surface ?? SurfaceProperties(
            color: color,
            colorEncoding: colorEncoding,
            specularStrength: specularStrength,
            shininess: shininess,
            roughness: roughness,
            metallic: metallic
        )
        self.isEmissive = isEmissive
        self.lightingEnabled = lightingEnabled
        self.usesVertexColor = usesVertexColor
        self.cullMode = cullMode
    }
}

public struct TextureMaterialDescriptor: Sendable {
    public var surface: SurfaceProperties
    public var diffuseTexture: TextureReference?
    public var specularTexture: TextureReference?
    public var normalTexture: TextureReference?
    public var roughnessTexture: TextureReference?
    public var metallicTexture: TextureReference?
    public var ambientOcclusionTexture: TextureReference?
    public var occlusionRoughnessMetallicTexture: TextureReference?
    public var displacementTexture: TextureReference?
    public var uvTransform: MaterialUVTransform
    public var textureFactors: MaterialTextureFactors
    public var lightingEnabled: Bool
    public var usesVertexColor: Bool
    public var cullMode: MaterialCullMode

    public var color: Vector3 {
        get { surface.baseColor }
        set { surface.baseColor = newValue }
    }

    public var colorEncoding: ColorEncoding {
        get { surface.colorEncoding }
        set { surface.colorEncoding = newValue }
    }

    public var roughness: Float {
        get { surface.roughness }
        set { surface.roughness = newValue }
    }

    public var metallic: Float {
        get { surface.metallic }
        set { surface.metallic = newValue }
    }

    public var specularStrength: Float {
        get { surface.specularStrength }
        set { surface.specularStrength = newValue }
    }

    public var shininess: Float {
        get { surface.shininess }
        set { surface.roughness = SurfaceProperties.roughness(fromShininess: newValue) }
    }

    public init(
        color: Vector3 = Vector3(1, 1, 1),
        colorEncoding: ColorEncoding = .sRGB,
        diffuseTexture: TextureReference? = nil,
        specularTexture: TextureReference? = nil,
        normalTexture: TextureReference? = nil,
        roughnessTexture: TextureReference? = nil,
        metallicTexture: TextureReference? = nil,
        ambientOcclusionTexture: TextureReference? = nil,
        occlusionRoughnessMetallicTexture: TextureReference? = nil,
        displacementTexture: TextureReference? = nil,
        uvTransform: MaterialUVTransform = MaterialUVTransform(),
        textureFactors: MaterialTextureFactors = MaterialTextureFactors(),
        lightingEnabled: Bool = true,
        usesVertexColor: Bool = false,
        specularStrength: Float = 0.5,
        shininess: Float = 32,
        roughness: Float? = nil,
        metallic: Float = 0,
        cullMode: MaterialCullMode = .back,
        surface: SurfaceProperties? = nil
    ) {
        self.surface = surface ?? SurfaceProperties(
            color: color,
            colorEncoding: colorEncoding,
            specularStrength: specularStrength,
            shininess: shininess,
            roughness: roughness,
            metallic: metallic
        )
        self.diffuseTexture = diffuseTexture
        self.specularTexture = specularTexture
        self.normalTexture = normalTexture
        self.roughnessTexture = roughnessTexture
        self.metallicTexture = metallicTexture
        self.ambientOcclusionTexture = ambientOcclusionTexture
        self.occlusionRoughnessMetallicTexture = occlusionRoughnessMetallicTexture
        self.displacementTexture = displacementTexture
        self.uvTransform = uvTransform
        self.textureFactors = textureFactors
        self.lightingEnabled = lightingEnabled
        self.usesVertexColor = usesVertexColor
        self.cullMode = cullMode
    }
}

/// A non-fatal problem found while loading a scene asset. The loader degrades
/// gracefully (for example with a fallback material) instead of failing the
/// whole scene, and reports what it could not resolve here.
public struct SceneAssetIssue: Equatable, Sendable {
    public enum Kind: Equatable, Sendable {
        case missingMaterialAsset
        case missingMeshFile
    }

    public var kind: Kind
    /// JSON path of the unresolved reference, for example `nodes[2].material.asset`.
    public var path: String
    /// Name of the owning scene object when available.
    public var ownerName: String?
    /// The reference string exactly as written in the scene file.
    public var referencedPath: String
    public var underlyingErrorDescription: String

    public init(
        kind: Kind,
        path: String,
        ownerName: String?,
        referencedPath: String,
        underlyingErrorDescription: String
    ) {
        self.kind = kind
        self.path = path
        self.ownerName = ownerName
        self.referencedPath = referencedPath
        self.underlyingErrorDescription = underlyingErrorDescription
    }
}

public struct SceneAsset: Sendable {
    public var environment: SceneEnvironment
    public var cameras: [SceneCameraAsset]
    public var lights: [SceneLightAsset]
    public var meshes: [SceneMeshAsset]
    public var nodes: [SceneNodeAsset]
    public var issues: [SceneAssetIssue]

    public init(
        environment: SceneEnvironment = SceneEnvironment(),
        cameras: [SceneCameraAsset] = [],
        lights: [SceneLightAsset] = [],
        meshes: [SceneMeshAsset] = [],
        nodes: [SceneNodeAsset] = [],
        issues: [SceneAssetIssue] = []
    ) {
        self.environment = environment
        self.cameras = cameras
        self.lights = lights
        self.meshes = meshes
        self.nodes = nodes
        self.issues = issues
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
    public var sourceRadius: Float
    public var castsShadows: Bool
    /// Spot cone half-angles in radians (only meaningful for `.spot`).
    public var innerConeAngle: Float
    public var outerConeAngle: Float
    public var position: Vector3
    public var rotation: Vector3

    public init(
        name: String = "Light",
        type: LightType = .point,
        color: Vector3 = Vector3(1, 1, 1),
        intensity: Float = 1,
        range: Float = 10,
        sourceRadius: Float = LightComponent.defaultSourceRadius,
        castsShadows: Bool = false,
        innerConeAngle: Float = LightComponent.defaultInnerConeAngle,
        outerConeAngle: Float = LightComponent.defaultOuterConeAngle,
        position: Vector3 = .zero,
        rotation: Vector3 = .zero
    ) {
        self.name = name
        self.type = type
        self.color = color
        self.intensity = intensity
        self.range = range
        self.sourceRadius = max(0, sourceRadius)
        self.castsShadows = castsShadows
        self.innerConeAngle = innerConeAngle
        self.outerConeAngle = outerConeAngle
        self.position = position
        self.rotation = rotation
    }
}

public struct SceneNodeCameraAsset: Sendable {
    public var fov: Float
    public var near: Float
    public var far: Float
    public var isActive: Bool

    public init(
        fov: Float = 65,
        near: Float = 0.1,
        far: Float = 1000,
        isActive: Bool = false
    ) {
        self.fov = fov
        self.near = near
        self.far = far
        self.isActive = isActive
    }
}

public struct SceneNodeLightAsset: Sendable {
    public var type: LightType
    public var color: Vector3
    public var intensity: Float
    public var range: Float
    public var sourceRadius: Float
    public var castsShadows: Bool
    /// Spot cone half-angles in radians (only meaningful for `.spot`).
    public var innerConeAngle: Float
    public var outerConeAngle: Float

    public init(
        type: LightType = .point,
        color: Vector3 = Vector3(1, 1, 1),
        intensity: Float = 1,
        range: Float = 10,
        sourceRadius: Float = LightComponent.defaultSourceRadius,
        castsShadows: Bool = false,
        innerConeAngle: Float = LightComponent.defaultInnerConeAngle,
        outerConeAngle: Float = LightComponent.defaultOuterConeAngle
    ) {
        self.type = type
        self.color = color
        self.intensity = intensity
        self.range = range
        self.sourceRadius = max(0, sourceRadius)
        self.castsShadows = castsShadows
        self.innerConeAngle = innerConeAngle
        self.outerConeAngle = outerConeAngle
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

public struct SceneNodeAsset: Sendable {
    public var name: String
    public var position: Vector3
    public var rotation: Vector3
    public var scale: Vector3
    public var mesh: MeshAsset?
    public var material: MaterialAsset?
    public var camera: SceneNodeCameraAsset?
    public var light: SceneNodeLightAsset?
    public var children: [SceneNodeAsset]

    public init(
        name: String,
        position: Vector3 = .zero,
        rotation: Vector3 = .zero,
        scale: Vector3 = Vector3(1, 1, 1),
        mesh: MeshAsset? = nil,
        material: MaterialAsset? = nil,
        camera: SceneNodeCameraAsset? = nil,
        light: SceneNodeLightAsset? = nil,
        children: [SceneNodeAsset] = []
    ) {
        self.name = name
        self.position = position
        self.rotation = rotation
        self.scale = scale
        self.mesh = mesh
        self.material = material
        self.camera = camera
        self.light = light
        self.children = children
    }
}
