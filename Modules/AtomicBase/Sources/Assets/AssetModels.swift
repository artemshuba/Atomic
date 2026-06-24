import Foundation

/// A `Sendable` value snapshot of mesh geometry, convertible to/from a runtime ``Mesh``. Used by
/// loaders so geometry can cross actor boundaries before becoming a `@MainActor` `Mesh`.
public struct MeshAsset: Sendable {
    public var id: UUID
    public var vertices: [Vertex]
    public var indices: [UInt32]

    public init(id: UUID = UUID(), vertices: [Vertex], indices: [UInt32] = []) {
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

/// A `Sendable` material description (basic or textured), convertible to a runtime ``Material`` via
/// `makeMaterial()`.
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
                emissionTexture: descriptor.emissionTexture,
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

/// `Sendable` parameters for a ``BasicMaterial`` (see that type for field meanings).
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

    public var emissionColor: Vector3 {
        get { surface.emissionColor }
        set { surface.emissionColor = newValue }
    }

    public var emissionStrength: Float {
        get { surface.emissionStrength }
        set { surface.emissionStrength = newValue }
    }

    public var clearcoat: Float {
        get { surface.clearcoat }
        set { surface.clearcoat = newValue }
    }

    public var clearcoatRoughness: Float {
        get { surface.clearcoatRoughness }
        set { surface.clearcoatRoughness = newValue }
    }

    public var sheen: Float {
        get { surface.sheen }
        set { surface.sheen = newValue }
    }

    public var sheenTint: Vector3 {
        get { surface.sheenTint }
        set { surface.sheenTint = newValue }
    }

    public var sheenRoughness: Float {
        get { surface.sheenRoughness }
        set { surface.sheenRoughness = newValue }
    }

    public var anisotropy: Float {
        get { surface.anisotropy }
        set { surface.anisotropy = newValue }
    }

    public var anisotropyRotation: Float {
        get { surface.anisotropyRotation }
        set { surface.anisotropyRotation = newValue }
    }

    public var transmission: Float {
        get { surface.transmission }
        set { surface.transmission = newValue }
    }

    public var ior: Float {
        get { surface.ior }
        set { surface.ior = newValue }
    }

    public var thickness: Float {
        get { surface.thickness }
        set { surface.thickness = newValue }
    }

    public var attenuationColor: Vector3 {
        get { surface.attenuationColor }
        set { surface.attenuationColor = newValue }
    }

    public var attenuationDistance: Float {
        get { surface.attenuationDistance }
        set { surface.attenuationDistance = newValue }
    }

    public var subsurface: Float {
        get { surface.subsurface }
        set { surface.subsurface = newValue }
    }

    public var subsurfaceColor: Vector3 {
        get { surface.subsurfaceColor }
        set { surface.subsurfaceColor = newValue }
    }

    public var subsurfaceRadius: Float {
        get { surface.subsurfaceRadius }
        set { surface.subsurfaceRadius = newValue }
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
        emissionColor: Vector3 = Vector3(0, 0, 0),
        emissionStrength: Float = 0,
        clearcoat: Float = 0,
        clearcoatRoughness: Float = 0.1,
        sheen: Float = 0,
        sheenTint: Vector3 = Vector3(1, 1, 1),
        sheenRoughness: Float = 0.5,
        anisotropy: Float = 0,
        anisotropyRotation: Float = 0,
        transmission: Float = 0,
        ior: Float = 1.5,
        thickness: Float = 0,
        attenuationColor: Vector3 = Vector3(1, 1, 1),
        attenuationDistance: Float = .infinity,
        subsurface: Float = 0,
        subsurfaceColor: Vector3? = nil,
        subsurfaceRadius: Float = 0,
        cullMode: MaterialCullMode = .back,
        surface: SurfaceProperties? = nil
    ) {
        self.surface = surface ?? SurfaceProperties(
            color: color,
            colorEncoding: colorEncoding,
            specularStrength: specularStrength,
            shininess: shininess,
            roughness: roughness,
            metallic: metallic,
            emissionColor: emissionColor,
            emissionStrength: emissionStrength,
            clearcoat: clearcoat,
            clearcoatRoughness: clearcoatRoughness,
            sheen: sheen,
            sheenTint: sheenTint,
            sheenRoughness: sheenRoughness,
            anisotropy: anisotropy,
            anisotropyRotation: anisotropyRotation,
            transmission: transmission,
            ior: ior,
            thickness: thickness,
            attenuationColor: attenuationColor,
            attenuationDistance: attenuationDistance,
            subsurface: subsurface,
            subsurfaceColor: subsurfaceColor,
            subsurfaceRadius: subsurfaceRadius
        )
        self.isEmissive = isEmissive
        self.lightingEnabled = lightingEnabled
        self.usesVertexColor = usesVertexColor
        self.cullMode = cullMode
    }
}

/// `Sendable` parameters for a ``TextureMaterial`` (see that type for field meanings).
public struct TextureMaterialDescriptor: Sendable {
    public var surface: SurfaceProperties
    public var diffuseTexture: TextureReference?
    public var specularTexture: TextureReference?
    public var normalTexture: TextureReference?
    public var roughnessTexture: TextureReference?
    public var metallicTexture: TextureReference?
    public var ambientOcclusionTexture: TextureReference?
    public var occlusionRoughnessMetallicTexture: TextureReference?
    public var emissionTexture: TextureReference?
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

    public var emissionColor: Vector3 {
        get { surface.emissionColor }
        set { surface.emissionColor = newValue }
    }

    public var emissionStrength: Float {
        get { surface.emissionStrength }
        set { surface.emissionStrength = newValue }
    }

    public var clearcoat: Float {
        get { surface.clearcoat }
        set { surface.clearcoat = newValue }
    }

    public var clearcoatRoughness: Float {
        get { surface.clearcoatRoughness }
        set { surface.clearcoatRoughness = newValue }
    }

    public var sheen: Float {
        get { surface.sheen }
        set { surface.sheen = newValue }
    }

    public var sheenTint: Vector3 {
        get { surface.sheenTint }
        set { surface.sheenTint = newValue }
    }

    public var sheenRoughness: Float {
        get { surface.sheenRoughness }
        set { surface.sheenRoughness = newValue }
    }

    public var anisotropy: Float {
        get { surface.anisotropy }
        set { surface.anisotropy = newValue }
    }

    public var anisotropyRotation: Float {
        get { surface.anisotropyRotation }
        set { surface.anisotropyRotation = newValue }
    }

    public var transmission: Float {
        get { surface.transmission }
        set { surface.transmission = newValue }
    }

    public var ior: Float {
        get { surface.ior }
        set { surface.ior = newValue }
    }

    public var thickness: Float {
        get { surface.thickness }
        set { surface.thickness = newValue }
    }

    public var attenuationColor: Vector3 {
        get { surface.attenuationColor }
        set { surface.attenuationColor = newValue }
    }

    public var attenuationDistance: Float {
        get { surface.attenuationDistance }
        set { surface.attenuationDistance = newValue }
    }

    public var subsurface: Float {
        get { surface.subsurface }
        set { surface.subsurface = newValue }
    }

    public var subsurfaceColor: Vector3 {
        get { surface.subsurfaceColor }
        set { surface.subsurfaceColor = newValue }
    }

    public var subsurfaceRadius: Float {
        get { surface.subsurfaceRadius }
        set { surface.subsurfaceRadius = newValue }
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
        emissionTexture: TextureReference? = nil,
        displacementTexture: TextureReference? = nil,
        uvTransform: MaterialUVTransform = MaterialUVTransform(),
        textureFactors: MaterialTextureFactors = MaterialTextureFactors(),
        lightingEnabled: Bool = true,
        usesVertexColor: Bool = false,
        specularStrength: Float = 0.5,
        shininess: Float = 32,
        roughness: Float? = nil,
        metallic: Float = 0,
        emissionColor: Vector3 = Vector3(0, 0, 0),
        emissionStrength: Float = 0,
        clearcoat: Float = 0,
        clearcoatRoughness: Float = 0.1,
        sheen: Float = 0,
        sheenTint: Vector3 = Vector3(1, 1, 1),
        sheenRoughness: Float = 0.5,
        anisotropy: Float = 0,
        anisotropyRotation: Float = 0,
        transmission: Float = 0,
        ior: Float = 1.5,
        thickness: Float = 0,
        attenuationColor: Vector3 = Vector3(1, 1, 1),
        attenuationDistance: Float = .infinity,
        subsurface: Float = 0,
        subsurfaceColor: Vector3? = nil,
        subsurfaceRadius: Float = 0,
        cullMode: MaterialCullMode = .back,
        surface: SurfaceProperties? = nil
    ) {
        self.surface = surface ?? SurfaceProperties(
            color: color,
            colorEncoding: colorEncoding,
            specularStrength: specularStrength,
            shininess: shininess,
            roughness: roughness,
            metallic: metallic,
            emissionColor: emissionColor,
            emissionStrength: emissionStrength,
            clearcoat: clearcoat,
            clearcoatRoughness: clearcoatRoughness,
            sheen: sheen,
            sheenTint: sheenTint,
            sheenRoughness: sheenRoughness,
            anisotropy: anisotropy,
            anisotropyRotation: anisotropyRotation,
            transmission: transmission,
            ior: ior,
            thickness: thickness,
            attenuationColor: attenuationColor,
            attenuationDistance: attenuationDistance,
            subsurface: subsurface,
            subsurfaceColor: subsurfaceColor,
            subsurfaceRadius: subsurfaceRadius
        )
        self.diffuseTexture = diffuseTexture
        self.specularTexture = specularTexture
        self.normalTexture = normalTexture
        self.roughnessTexture = roughnessTexture
        self.metallicTexture = metallicTexture
        self.ambientOcclusionTexture = ambientOcclusionTexture
        self.occlusionRoughnessMetallicTexture = occlusionRoughnessMetallicTexture
        self.emissionTexture = emissionTexture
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

/// The parsed contents of a scene file: environment, top-level cameras/lights/meshes, the node
/// hierarchy, and any non-fatal ``SceneAssetIssue``s encountered. Apply it with `Scene.addSceneAsset`.
public struct SceneAsset: Sendable {
    public var environment: SceneEnvironment
    public var cameras: [SceneCameraAsset]
    public var lights: [SceneLightAsset]
    public var meshes: [SceneMeshAsset]
    public var nodes: [SceneNodeAsset]
    /// Non-fatal problems (e.g. unresolved references) recorded during loading.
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

public extension SceneAsset {
    /// Number of live scene objects that will be materialized when committing this asset.
    ///
    /// This is intentionally coarse-grained: it counts top-level cameras, lights, meshes, and
    /// hierarchy nodes including descendants. Use it for progress reporting, not exact work
    /// estimation, because individual mesh/material conversion costs can differ significantly.
    var buildUnitCount: Int {
        nodeCountIncludingDescendants
            + meshes.count
            + lights.count
            + cameras.count
    }

    /// Number of hierarchy nodes in ``nodes``, including nested descendants.
    var nodeCountIncludingDescendants: Int {
        nodes.reduce(0) { $0 + $1.countIncludingDescendants }
    }
}

/// A top-level camera parsed from a scene file.
public struct SceneCameraAsset: Sendable {
    public var name: String
    public var position: Vector3
    public var rotation: Vector3
    /// Optional look-at target; when set, overrides ``rotation`` to face this point.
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

/// A top-level light parsed from a scene file (see ``LightComponent`` for field meanings).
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

/// Camera data attached to a node in the scene hierarchy (transform comes from the owning node).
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

/// Light data attached to a node in the scene hierarchy (transform comes from the owning node).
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

/// A top-level mesh entry (geometry + optional material + transform) parsed from a scene file.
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

/// A node in the parsed scene hierarchy: a transform plus optional mesh/material/camera/light and
/// nested ``children``. The recursive shape mirrors the on-disk scene node tree.
public struct SceneNodeAsset: Sendable {
    public var name: String
    public var isVisible: Bool
    public var isSelectable: Bool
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
        isVisible: Bool = true,
        isSelectable: Bool = true,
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
        self.isVisible = isVisible
        self.isSelectable = isSelectable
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

public extension SceneNodeAsset {
    /// Number of this hierarchy node plus all descendants.
    var countIncludingDescendants: Int {
        1 + children.reduce(0) { $0 + $1.countIncludingDescendants }
    }
}
