import Foundation
import Synchronization

/// A `Sendable` value snapshot of mesh geometry, used by loaders before scene assembly.
/// Unchanged copies preserve immutable runtime generations; independent construction and reloads
/// remain distinct even when their logical ``id`` or bytes match. Editing either an asset or its
/// materialized ``Mesh`` never changes an earlier value snapshot.
public struct MeshAsset: Sendable {
    /// Stable logical mesh identity. Assignment gives this value fresh runtime generations;
    /// a matching UUID alone never authorizes sharing GPU geometry.
    public var id: UUID {
        didSet {
            let generation = Mesh.nextContentGeneration()
            contentVersion = generation
            vertexContentVersion = generation
            topologyContentVersion = generation
        }
    }
    /// Vertex contents. Every write invalidates vertex identity and cached bounds. Element-wise
    /// edits do not scan the vertex array; the next ``makeMesh()`` computes bounds once.
    public var vertices: [Vertex] {
        didSet {
            let generation = Mesh.nextContentGeneration()
            contentVersion = generation
            vertexContentVersion = generation
            cachedBounds = MeshAssetBounds()
        }
    }
    /// Optional UInt32 triangle indices. Writes invalidate topology identity while preserving
    /// unchanged vertex identity and bounds. Earlier value copies keep their original contents.
    public var indices: [UInt32] {
        didSet {
            let generation = Mesh.nextContentGeneration()
            contentVersion = generation
            topologyContentVersion = generation
        }
    }

    private var contentVersion: UInt64
    private var vertexContentVersion: UInt64
    private var topologyContentVersion: UInt64
    private var cachedBounds: MeshAssetBounds

    /// Creates independent source geometry and prepares bounds once. Native loaders do this work
    /// on their preparation worker, before main-actor scene assembly.
    /// - Performance: O(vertices) bounds preparation; array storage is shared through Swift COW.
    public init(id: UUID = UUID(), vertices: [Vertex], indices: [UInt32] = []) {
        self.init(mesh: Mesh(id: id, vertices: vertices, indices: indices))
    }

    /// Captures an existing immutable geometry generation, including its current conservative
    /// bounds. Captured arrays remain value copies; subsequent edits detach their generation. A deformed
    /// mesh is captured as it is drawn (``Mesh/deformedVertices``).
    /// - Performance: O(1); no vertex scan or element copy. O(vertices) for a deformed mesh.
    public init(mesh: Mesh) {
        id = mesh.id
        vertices = mesh.deformedVertices
        indices = mesh.indices
        contentVersion = mesh.contentVersion
        vertexContentVersion = mesh.vertexContentVersion
        topologyContentVersion = mesh.topologyContentVersion
        cachedBounds = MeshAssetBounds(computed: mesh.bounds)
    }

    /// Materializes a value sharing this exact prepared source, including geometry generations.
    /// Unchanged source copies can reuse renderer buffers and acceleration structures. This is not
    /// UUID-based deduplication, and the returned mesh remains independently editable.
    /// - Performance: O(1) for unchanged geometry. After vertex edits, the first call computes bounds
    /// in O(vertices); a synchronized memo shares that result with unchanged Sendable copies.
    public func makeMesh() -> Mesh {
        Mesh(id: id, vertices: vertices, indices: indices, preparedBounds: cachedBounds.resolve(vertices),
             contentVersion: contentVersion, vertexContentVersion: vertexContentVersion,
             topologyContentVersion: topologyContentVersion)
    }
}

/// A memo belongs to exactly one immutable vertex generation. Vertex writes replace it rather than
/// mutating its meaning; index/identity writes can keep it because they do not change bounds.
private final class MeshAssetBounds: Sendable {
    private enum State: Sendable {
        case uncomputed
        case computed(AxisAlignedBoundingBox?)
    }
    private let state: Mutex<State>

    init() { state = Mutex(.uncomputed) }
    init(computed bounds: AxisAlignedBoundingBox?) { state = Mutex(.computed(bounds)) }

    func resolve(_ vertices: [Vertex]) -> AxisAlignedBoundingBox? {
        state.withLock { state in
            if case .computed(let bounds) = state { return bounds }
            let bounds = AxisAlignedBoundingBox.enclosing(vertices: vertices)
            state = .computed(bounds)
            return bounds
        }
    }
}

/// A `Sendable` material description (basic or textured), convertible to a runtime ``Material`` via
/// `makeMaterial()`.
///
/// `Hashable` for content-based deduplication at scene assembly: two descriptors that decode to equal
/// values key to the same live ``Material`` instance. Equality is exhaustive (synthesized over every
/// field); `hash(into:)` folds a cheap discriminating subset, so hash collisions between genuinely
/// different descriptors fall back to `==`.
public enum MaterialAsset: Sendable, Hashable {
    /// Descriptor for an untextured ``BasicMaterial``.
    case basic(BasicMaterialDescriptor)
    /// Descriptor for a ``TextureMaterial``.
    case textured(TextureMaterialDescriptor)

    public func hash(into hasher: inout Hasher) {
        switch self {
        case .basic(let descriptor):
            hasher.combine(0)
            hasher.combine(descriptor.surface.baseColor.x)
            hasher.combine(descriptor.surface.baseColor.y)
            hasher.combine(descriptor.surface.baseColor.z)
            hasher.combine(descriptor.surface.roughness)
            hasher.combine(descriptor.surface.metallic)
        case .textured(let descriptor):
            hasher.combine(1)
            hasher.combine(descriptor.diffuseTexture)
            hasher.combine(descriptor.normalTexture)
            hasher.combine(descriptor.surface.roughness)
            hasher.combine(descriptor.surface.metallic)
        }
    }

    /// Materializes this descriptor into a live runtime material instance.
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
                lightmapTexture: descriptor.lightmapTexture,
                displacementTexture: descriptor.displacementTexture,
                opacityTexture: descriptor.opacityTexture,
                subsurfaceTexture: descriptor.subsurfaceTexture,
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
public struct BasicMaterialDescriptor: Sendable, Equatable {
    /// Complete scalar surface parameter set.
    public var surface: SurfaceProperties
    /// Whether the material emits light and ignores scene lighting.
    public var isEmissive: Bool
    /// Whether scene lights affect the material.
    public var lightingEnabled: Bool
    /// Whether vertex colours modulate the material.
    public var usesVertexColor: Bool
    /// Face culling mode.
    public var cullMode: MaterialCullMode

    /// Convenience access to ``SurfaceProperties/baseColor``.
    public var color: Vector3 {
        get { surface.baseColor }
        set { surface.baseColor = newValue }
    }

    /// Convenience access to ``SurfaceProperties/colorEncoding``.
    public var colorEncoding: ColorEncoding {
        get { surface.colorEncoding }
        set { surface.colorEncoding = newValue }
    }

    /// Convenience access to ``SurfaceProperties/roughness``.
    public var roughness: Float {
        get { surface.roughness }
        set { surface.roughness = newValue }
    }

    /// Convenience access to ``SurfaceProperties/metallic``.
    public var metallic: Float {
        get { surface.metallic }
        set { surface.metallic = newValue }
    }

    /// Convenience access to ``SurfaceProperties/specularStrength``.
    public var specularStrength: Float {
        get { surface.specularStrength }
        set { surface.specularStrength = newValue }
    }

    /// Convenience access to ``SurfaceProperties/emissionColor``.
    public var emissionColor: Vector3 {
        get { surface.emissionColor }
        set { surface.emissionColor = newValue }
    }

    /// Convenience access to ``SurfaceProperties/emissionStrength``.
    public var emissionStrength: Float {
        get { surface.emissionStrength }
        set { surface.emissionStrength = newValue }
    }

    /// Convenience access to ``SurfaceProperties/clearcoat``.
    public var clearcoat: Float {
        get { surface.clearcoat }
        set { surface.clearcoat = newValue }
    }

    /// Convenience access to ``SurfaceProperties/clearcoatRoughness``.
    public var clearcoatRoughness: Float {
        get { surface.clearcoatRoughness }
        set { surface.clearcoatRoughness = newValue }
    }

    /// Convenience access to ``SurfaceProperties/sheen``.
    public var sheen: Float {
        get { surface.sheen }
        set { surface.sheen = newValue }
    }

    /// Convenience access to ``SurfaceProperties/sheenTint``.
    public var sheenTint: Vector3 {
        get { surface.sheenTint }
        set { surface.sheenTint = newValue }
    }

    /// Convenience access to ``SurfaceProperties/sheenRoughness``.
    public var sheenRoughness: Float {
        get { surface.sheenRoughness }
        set { surface.sheenRoughness = newValue }
    }

    /// Convenience access to ``SurfaceProperties/anisotropy``.
    public var anisotropy: Float {
        get { surface.anisotropy }
        set { surface.anisotropy = newValue }
    }

    /// Convenience access to ``SurfaceProperties/anisotropyRotation``.
    public var anisotropyRotation: Float {
        get { surface.anisotropyRotation }
        set { surface.anisotropyRotation = newValue }
    }

    /// Convenience access to ``SurfaceProperties/transmission``.
    public var transmission: Float {
        get { surface.transmission }
        set { surface.transmission = newValue }
    }

    /// Convenience access to ``SurfaceProperties/ior``.
    public var ior: Float {
        get { surface.ior }
        set { surface.ior = newValue }
    }

    /// Convenience access to ``SurfaceProperties/thickness``.
    public var thickness: Float {
        get { surface.thickness }
        set { surface.thickness = newValue }
    }

    /// Convenience access to ``SurfaceProperties/attenuationColor``.
    public var attenuationColor: Vector3 {
        get { surface.attenuationColor }
        set { surface.attenuationColor = newValue }
    }

    /// Convenience access to ``SurfaceProperties/attenuationDistance``.
    public var attenuationDistance: Float {
        get { surface.attenuationDistance }
        set { surface.attenuationDistance = newValue }
    }

    /// Convenience access to ``SurfaceProperties/subsurface``.
    public var subsurface: Float {
        get { surface.subsurface }
        set { surface.subsurface = newValue }
    }

    /// Convenience access to ``SurfaceProperties/subsurfaceColor``.
    public var subsurfaceColor: Vector3 {
        get { surface.subsurfaceColor }
        set { surface.subsurfaceColor = newValue }
    }

    /// Convenience access to ``SurfaceProperties/subsurfaceRadius``.
    public var subsurfaceRadius: Float {
        get { surface.subsurfaceRadius }
        set { surface.subsurfaceRadius = newValue }
    }

    /// Convenience access to ``SurfaceProperties/opacityThreshold``.
    public var opacityThreshold: Float {
        get { surface.opacityThreshold }
        set { surface.opacityThreshold = newValue }
    }

    /// Convenience access to ``SurfaceProperties/blendMode``.
    public var blendMode: SurfaceBlendMode {
        get { surface.blendMode }
        set { surface.blendMode = newValue }
    }

    /// Legacy shininess view that writes through to ``SurfaceProperties/roughness``.
    public var shininess: Float {
        get { surface.shininess }
        set { surface.roughness = SurfaceProperties.roughness(fromShininess: newValue) }
    }

    /// Creates a basic material descriptor from scalar parameters or a surface override.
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
        opacityThreshold: Float = 0,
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
            subsurfaceRadius: subsurfaceRadius,
            opacityThreshold: opacityThreshold
        )
        self.isEmissive = isEmissive
        self.lightingEnabled = lightingEnabled
        self.usesVertexColor = usesVertexColor
        self.cullMode = cullMode
    }
}

/// `Sendable` parameters for a ``TextureMaterial`` (see that type for field meanings).
public struct TextureMaterialDescriptor: Sendable, Equatable {
    /// Complete scalar surface parameter set.
    public var surface: SurfaceProperties
    /// Base-colour texture, normally sRGB encoded.
    public var diffuseTexture: TextureReference?
    /// Specular texture, normally linear encoded.
    public var specularTexture: TextureReference?
    /// Tangent-space normal map, linear encoded.
    public var normalTexture: TextureReference?
    /// Roughness map, linear encoded.
    public var roughnessTexture: TextureReference?
    /// Metallic map, linear encoded.
    public var metallicTexture: TextureReference?
    /// Ambient occlusion map, linear encoded.
    public var ambientOcclusionTexture: TextureReference?
    /// Packed occlusion/roughness/metallic map (R=AO, G=roughness, B=metallic).
    public var occlusionRoughnessMetallicTexture: TextureReference?
    /// Emission texture multiplier.
    public var emissionTexture: TextureReference?
    /// Lightmap texture sampled by the second UV and multiplied into the albedo.
    public var lightmapTexture: TextureReference?
    /// Height/displacement texture for shader-only parallax/bump effects.
    public var displacementTexture: TextureReference?
    /// Optional dedicated alpha-cutout mask sampled from its red channel; `nil` reads the base-colour
    /// texture's alpha instead. See ``TextureMaterial/opacityTexture``.
    public var opacityTexture: TextureReference?
    /// Optional subsurface mask sampled from its red channel, weighting the subsurface amount per
    /// texel; `nil` scatters uniformly. See ``TextureMaterial/subsurfaceTexture``.
    public var subsurfaceTexture: TextureReference?
    /// Tiling/offset applied to all texture lookups.
    public var uvTransform: MaterialUVTransform
    /// Scalar factors applied over sampled data maps.
    public var textureFactors: MaterialTextureFactors
    /// Whether scene lights affect the material.
    public var lightingEnabled: Bool
    /// Whether vertex colours modulate the material.
    public var usesVertexColor: Bool
    /// Face culling mode.
    public var cullMode: MaterialCullMode

    /// Convenience access to ``SurfaceProperties/baseColor``.
    public var color: Vector3 {
        get { surface.baseColor }
        set { surface.baseColor = newValue }
    }

    /// Convenience access to ``SurfaceProperties/colorEncoding``.
    public var colorEncoding: ColorEncoding {
        get { surface.colorEncoding }
        set { surface.colorEncoding = newValue }
    }

    /// Convenience access to ``SurfaceProperties/roughness``.
    public var roughness: Float {
        get { surface.roughness }
        set { surface.roughness = newValue }
    }

    /// Convenience access to ``SurfaceProperties/metallic``.
    public var metallic: Float {
        get { surface.metallic }
        set { surface.metallic = newValue }
    }

    /// Convenience access to ``SurfaceProperties/specularStrength``.
    public var specularStrength: Float {
        get { surface.specularStrength }
        set { surface.specularStrength = newValue }
    }

    /// Convenience access to ``SurfaceProperties/emissionColor``.
    public var emissionColor: Vector3 {
        get { surface.emissionColor }
        set { surface.emissionColor = newValue }
    }

    /// Convenience access to ``SurfaceProperties/emissionStrength``.
    public var emissionStrength: Float {
        get { surface.emissionStrength }
        set { surface.emissionStrength = newValue }
    }

    /// Convenience access to ``SurfaceProperties/clearcoat``.
    public var clearcoat: Float {
        get { surface.clearcoat }
        set { surface.clearcoat = newValue }
    }

    /// Convenience access to ``SurfaceProperties/clearcoatRoughness``.
    public var clearcoatRoughness: Float {
        get { surface.clearcoatRoughness }
        set { surface.clearcoatRoughness = newValue }
    }

    /// Convenience access to ``SurfaceProperties/sheen``.
    public var sheen: Float {
        get { surface.sheen }
        set { surface.sheen = newValue }
    }

    /// Convenience access to ``SurfaceProperties/sheenTint``.
    public var sheenTint: Vector3 {
        get { surface.sheenTint }
        set { surface.sheenTint = newValue }
    }

    /// Convenience access to ``SurfaceProperties/sheenRoughness``.
    public var sheenRoughness: Float {
        get { surface.sheenRoughness }
        set { surface.sheenRoughness = newValue }
    }

    /// Convenience access to ``SurfaceProperties/anisotropy``.
    public var anisotropy: Float {
        get { surface.anisotropy }
        set { surface.anisotropy = newValue }
    }

    /// Convenience access to ``SurfaceProperties/anisotropyRotation``.
    public var anisotropyRotation: Float {
        get { surface.anisotropyRotation }
        set { surface.anisotropyRotation = newValue }
    }

    /// Convenience access to ``SurfaceProperties/transmission``.
    public var transmission: Float {
        get { surface.transmission }
        set { surface.transmission = newValue }
    }

    /// Convenience access to ``SurfaceProperties/ior``.
    public var ior: Float {
        get { surface.ior }
        set { surface.ior = newValue }
    }

    /// Convenience access to ``SurfaceProperties/thickness``.
    public var thickness: Float {
        get { surface.thickness }
        set { surface.thickness = newValue }
    }

    /// Convenience access to ``SurfaceProperties/attenuationColor``.
    public var attenuationColor: Vector3 {
        get { surface.attenuationColor }
        set { surface.attenuationColor = newValue }
    }

    /// Convenience access to ``SurfaceProperties/attenuationDistance``.
    public var attenuationDistance: Float {
        get { surface.attenuationDistance }
        set { surface.attenuationDistance = newValue }
    }

    /// Convenience access to ``SurfaceProperties/subsurface``.
    public var subsurface: Float {
        get { surface.subsurface }
        set { surface.subsurface = newValue }
    }

    /// Convenience access to ``SurfaceProperties/subsurfaceColor``.
    public var subsurfaceColor: Vector3 {
        get { surface.subsurfaceColor }
        set { surface.subsurfaceColor = newValue }
    }

    /// Convenience access to ``SurfaceProperties/subsurfaceRadius``.
    public var subsurfaceRadius: Float {
        get { surface.subsurfaceRadius }
        set { surface.subsurfaceRadius = newValue }
    }

    /// Convenience access to ``SurfaceProperties/opacityThreshold``.
    public var opacityThreshold: Float {
        get { surface.opacityThreshold }
        set { surface.opacityThreshold = newValue }
    }

    /// Convenience access to ``SurfaceProperties/blendMode``.
    public var blendMode: SurfaceBlendMode {
        get { surface.blendMode }
        set { surface.blendMode = newValue }
    }

    /// Legacy shininess view that writes through to ``SurfaceProperties/roughness``.
    public var shininess: Float {
        get { surface.shininess }
        set { surface.roughness = SurfaceProperties.roughness(fromShininess: newValue) }
    }

    /// Creates a texture material descriptor from texture references and scalar PBR parameters.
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
        lightmapTexture: TextureReference? = nil,
        displacementTexture: TextureReference? = nil,
        opacityTexture: TextureReference? = nil,
        subsurfaceTexture: TextureReference? = nil,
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
        opacityThreshold: Float = 0,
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
            subsurfaceRadius: subsurfaceRadius,
            opacityThreshold: opacityThreshold
        )
        self.diffuseTexture = diffuseTexture
        self.specularTexture = specularTexture
        self.normalTexture = normalTexture
        self.roughnessTexture = roughnessTexture
        self.metallicTexture = metallicTexture
        self.ambientOcclusionTexture = ambientOcclusionTexture
        self.occlusionRoughnessMetallicTexture = occlusionRoughnessMetallicTexture
        self.emissionTexture = emissionTexture
        self.lightmapTexture = lightmapTexture
        self.displacementTexture = displacementTexture
        self.opacityTexture = opacityTexture
        self.subsurfaceTexture = subsurfaceTexture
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
    /// Category of non-fatal asset loading issue.
    public enum Kind: Equatable, Sendable {
        /// A referenced material asset could not be loaded.
        case missingMaterialAsset
        /// A referenced mesh file could not be loaded.
        case missingMeshFile
        /// A referenced `.arecipe` procedural-asset file could not be loaded, or referencing it
        /// would close a cycle. The owning node keeps its transform and authored children and
        /// expands to nothing.
        case missingRecipeFile
    }

    /// Issue category.
    public var kind: Kind
    /// JSON path of the unresolved reference, for example `nodes[2].material.asset`.
    public var path: String
    /// Name of the owning scene object when available.
    public var ownerName: String?
    /// The reference string exactly as written in the scene file.
    public var referencedPath: String
    /// Human-readable error description supplied by the failed loader.
    public var underlyingErrorDescription: String

    /// Creates a non-fatal scene asset issue.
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
    /// Environment/background information for the scene.
    public var environment: SceneEnvironment
    /// Scene-authored exposure, tone mapping, and post-processing look controls.
    public var renderSettings: SceneRenderSettings
    /// Top-level cameras.
    public var cameras: [SceneCameraAsset]
    /// Top-level lights.
    public var lights: [SceneLightAsset]
    /// Top-level mesh entries.
    public var meshes: [SceneMeshAsset]
    /// Hierarchical node tree.
    public var nodes: [SceneNodeAsset]
    /// Non-fatal problems (e.g. unresolved references) recorded during loading.
    public var issues: [SceneAssetIssue]

    /// Creates a scene asset value.
    public init(
        environment: SceneEnvironment = SceneEnvironment(),
        renderSettings: SceneRenderSettings = SceneRenderSettings(),
        cameras: [SceneCameraAsset] = [],
        lights: [SceneLightAsset] = [],
        meshes: [SceneMeshAsset] = [],
        nodes: [SceneNodeAsset] = [],
        issues: [SceneAssetIssue] = []
    ) {
        self.environment = environment
        self.renderSettings = renderSettings.sanitized()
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
    /// Camera node name.
    public var name: String
    /// World-space camera position.
    public var position: Vector3
    /// Euler rotation in radians.
    public var rotation: Vector3
    /// Optional look-at target; when set, overrides ``rotation`` to face this point.
    public var lookAt: Vector3?
    /// Field of view in degrees, measured along ``fovAxis``.
    public var fov: Float
    /// The axis ``fov`` spans (`.vertical` unless the scene says otherwise).
    public var fovAxis: CameraFieldOfViewAxis
    /// Near clip distance.
    public var near: Float
    /// Far clip distance.
    public var far: Float
    /// Lens aperture radius in world units. `0` disables path-traced depth of field.
    public var aperture: Float
    /// Distance from the camera to the sharp focus plane, in world units.
    public var focusDistance: Float
    /// Whether this camera should become the scene's active camera.
    public var isActive: Bool

    /// Creates a top-level camera asset.
    public init(
        name: String = "Camera",
        position: Vector3,
        rotation: Vector3 = .zero,
        lookAt: Vector3? = nil,
        fov: Float = 65,
        fovAxis: CameraFieldOfViewAxis = .vertical,
        near: Float = 0.1,
        far: Float = 1000,
        aperture: Float = CameraComponent.defaultAperture,
        focusDistance: Float = CameraComponent.defaultFocusDistance,
        isActive: Bool = false
    ) {
        self.name = name
        self.position = position
        self.rotation = rotation
        self.lookAt = lookAt
        self.fov = fov
        self.fovAxis = fovAxis
        self.near = near
        self.far = far
        self.aperture = max(0, aperture)
        self.focusDistance = max(CameraComponent.minimumFocusDistance, focusDistance)
        self.isActive = isActive
    }
}

/// A top-level light parsed from a scene file (see ``LightComponent`` for field meanings).
public struct SceneLightAsset: Sendable {
    /// Light node name.
    public var name: String
    /// Light kind.
    public var type: LightType
    /// Light colour.
    public var color: Vector3
    /// Light intensity.
    public var intensity: Float
    /// Unit used to interpret ``intensity``.
    public var intensityUnit: LightIntensityUnit
    /// Post-conversion dimmer applied to the light.
    public var intensityMultiplier: Float
    /// Point/spot influence range.
    public var range: Float
    /// Distance at which finite lux-authored lights match ``intensity``.
    public var luxAtDistance: Float
    /// Approximate light source radius.
    public var sourceRadius: Float
    /// Whether this light should cast shadows.
    public var castsShadows: Bool
    /// Spot cone half-angles in radians (only meaningful for `.spot`).
    public var innerConeAngle: Float
    /// Spot outer cone half-angle in radians.
    public var outerConeAngle: Float
    /// World-space light position.
    public var position: Vector3
    /// Euler rotation in radians.
    public var rotation: Vector3
    /// Rect width in meters (only meaningful for `.area`).
    public var areaWidth: Float
    /// Rect height in meters (only meaningful for `.area`).
    public var areaHeight: Float
    /// Whether an `.area` rect emits from both faces.
    public var isTwoSided: Bool
    /// Per-light volumetric injection multiplier.
    public var volumetricMultiplier: Float
    /// Distance-attenuation curve. Absent in archives written before it was serialized, which decode
    /// as `.smooth` — the behavior those archives already had.
    public var distanceFalloff: LightDistanceFalloff
    /// Requested shadow technique. Advisory: the renderer falls back to a shadow map when ray-traced
    /// shadows are unavailable.
    public var shadowTechnique: LightShadowTechnique
    /// Angular radius in radians driving ray-traced penumbra width for directional lights.
    public var angularRadius: Float

    /// Creates a top-level light asset.
    public init(
        name: String = "Light",
        type: LightType = .point,
        color: Vector3 = Vector3(1, 1, 1),
        intensity: Float = 1,
        intensityUnit: LightIntensityUnit = .legacy,
        intensityMultiplier: Float = 1,
        range: Float = 10,
        luxAtDistance: Float = LightComponent.defaultLuxAtDistance,
        sourceRadius: Float = LightComponent.defaultSourceRadius,
        castsShadows: Bool = false,
        innerConeAngle: Float = LightComponent.defaultInnerConeAngle,
        outerConeAngle: Float = LightComponent.defaultOuterConeAngle,
        position: Vector3 = .zero,
        rotation: Vector3 = .zero,
        areaWidth: Float = LightComponent.defaultAreaExtent,
        areaHeight: Float = LightComponent.defaultAreaExtent,
        isTwoSided: Bool = false,
        volumetricMultiplier: Float = 1,
        distanceFalloff: LightDistanceFalloff = .smooth,
        shadowTechnique: LightShadowTechnique = .inherit,
        angularRadius: Float = 0
    ) {
        self.name = name
        self.type = type
        self.color = color
        self.intensityUnit = intensityUnit
        self.intensity = intensityUnit == .ev100 ? (intensity.isFinite ? intensity : 0) : max(0, intensity)
        self.intensityMultiplier = max(0, intensityMultiplier)
        self.range = range
        self.luxAtDistance = luxAtDistance > 0 ? luxAtDistance : LightComponent.defaultLuxAtDistance
        self.sourceRadius = max(0, sourceRadius)
        self.castsShadows = castsShadows
        self.innerConeAngle = innerConeAngle
        self.outerConeAngle = outerConeAngle
        self.position = position
        self.rotation = rotation
        self.areaWidth = max(0, areaWidth)
        self.areaHeight = max(0, areaHeight)
        self.isTwoSided = isTwoSided
        self.volumetricMultiplier = max(0, volumetricMultiplier)
        self.distanceFalloff = distanceFalloff
        self.shadowTechnique = shadowTechnique
        self.angularRadius = max(0, angularRadius)
    }
}

/// Camera data attached to a node in the scene hierarchy (transform comes from the owning node).
public struct SceneNodeCameraAsset: Sendable {
    /// Field of view in degrees, measured along ``fovAxis``.
    public var fov: Float
    /// The axis ``fov`` spans (`.vertical` unless the scene says otherwise).
    public var fovAxis: CameraFieldOfViewAxis
    /// Near clip distance.
    public var near: Float
    /// Far clip distance.
    public var far: Float
    /// Lens aperture radius in world units. `0` disables path-traced depth of field.
    public var aperture: Float
    /// Distance from the camera to the sharp focus plane, in world units.
    public var focusDistance: Float
    /// Whether this camera should become the scene's active camera.
    public var isActive: Bool

    /// Creates camera data for a hierarchy node.
    public init(
        fov: Float = 65,
        fovAxis: CameraFieldOfViewAxis = .vertical,
        near: Float = 0.1,
        far: Float = 1000,
        aperture: Float = CameraComponent.defaultAperture,
        focusDistance: Float = CameraComponent.defaultFocusDistance,
        isActive: Bool = false
    ) {
        self.fov = fov
        self.fovAxis = fovAxis
        self.near = near
        self.far = far
        self.aperture = max(0, aperture)
        self.focusDistance = max(CameraComponent.minimumFocusDistance, focusDistance)
        self.isActive = isActive
    }
}

/// Light data attached to a node in the scene hierarchy (transform comes from the owning node).
public struct SceneNodeLightAsset: Sendable {
    /// Light kind.
    public var type: LightType
    /// Light colour.
    public var color: Vector3
    /// Light intensity.
    public var intensity: Float
    /// Unit used to interpret ``intensity``.
    public var intensityUnit: LightIntensityUnit
    /// Post-conversion dimmer applied to the light.
    public var intensityMultiplier: Float
    /// Point/spot influence range.
    public var range: Float
    /// Distance at which finite lux-authored lights match ``intensity``.
    public var luxAtDistance: Float
    /// Approximate light source radius.
    public var sourceRadius: Float
    /// Whether this light should cast shadows.
    public var castsShadows: Bool
    /// Spot cone half-angles in radians (only meaningful for `.spot`).
    public var innerConeAngle: Float
    /// Spot outer cone half-angle in radians.
    public var outerConeAngle: Float
    /// Rect width in meters (only meaningful for `.area`).
    public var areaWidth: Float
    /// Rect height in meters (only meaningful for `.area`).
    public var areaHeight: Float
    /// Whether an `.area` rect emits from both faces.
    public var isTwoSided: Bool
    /// Per-light volumetric injection multiplier.
    public var volumetricMultiplier: Float
    /// Distance-attenuation curve. Absent in archives written before it was serialized, which decode
    /// as `.smooth` — the behavior those archives already had.
    public var distanceFalloff: LightDistanceFalloff
    /// Requested shadow technique. Advisory: the renderer falls back to a shadow map when ray-traced
    /// shadows are unavailable.
    public var shadowTechnique: LightShadowTechnique
    /// Angular radius in radians driving ray-traced penumbra width for directional lights.
    public var angularRadius: Float

    /// Creates light data for a hierarchy node.
    public init(
        type: LightType = .point,
        color: Vector3 = Vector3(1, 1, 1),
        intensity: Float = 1,
        intensityUnit: LightIntensityUnit = .legacy,
        intensityMultiplier: Float = 1,
        range: Float = 10,
        luxAtDistance: Float = LightComponent.defaultLuxAtDistance,
        sourceRadius: Float = LightComponent.defaultSourceRadius,
        castsShadows: Bool = false,
        innerConeAngle: Float = LightComponent.defaultInnerConeAngle,
        outerConeAngle: Float = LightComponent.defaultOuterConeAngle,
        areaWidth: Float = LightComponent.defaultAreaExtent,
        areaHeight: Float = LightComponent.defaultAreaExtent,
        isTwoSided: Bool = false,
        volumetricMultiplier: Float = 1,
        distanceFalloff: LightDistanceFalloff = .smooth,
        shadowTechnique: LightShadowTechnique = .inherit,
        angularRadius: Float = 0
    ) {
        self.type = type
        self.color = color
        self.intensityUnit = intensityUnit
        self.intensity = intensityUnit == .ev100 ? (intensity.isFinite ? intensity : 0) : max(0, intensity)
        self.intensityMultiplier = max(0, intensityMultiplier)
        self.range = range
        self.luxAtDistance = luxAtDistance > 0 ? luxAtDistance : LightComponent.defaultLuxAtDistance
        self.sourceRadius = max(0, sourceRadius)
        self.castsShadows = castsShadows
        self.innerConeAngle = innerConeAngle
        self.outerConeAngle = outerConeAngle
        self.areaWidth = max(0, areaWidth)
        self.areaHeight = max(0, areaHeight)
        self.isTwoSided = isTwoSided
        self.volumetricMultiplier = max(0, volumetricMultiplier)
        self.distanceFalloff = distanceFalloff
        self.shadowTechnique = shadowTechnique
        self.angularRadius = max(0, angularRadius)
    }
}

/// A top-level mesh entry (geometry + optional material + transform) parsed from a scene file.
public struct SceneMeshAsset: Sendable {
    /// Mesh node name.
    public var name: String
    /// Mesh geometry value.
    public var mesh: MeshAsset
    /// Optional material value.
    public var material: MaterialAsset?
    /// Scene-relative path of the material asset (`material.asset`) this mesh's material was resolved
    /// from, or `nil` for an inline material. Provenance the loader records so a host can restore the
    /// asset linkage on the live node (see ``SceneNodeMaterialReferenceComponent``).
    public var materialAssetReference: String?
    /// World-space mesh position.
    public var position: Vector3
    /// Euler rotation in radians.
    public var rotation: Vector3
    /// Mesh scale.
    public var scale: Vector3
    /// The `procedural`/`primitive` source this mesh was generated from, exactly as authored, or
    /// `nil` when it came from a mesh file. See ``SceneNodeAsset/proceduralSource``.
    public var proceduralSource: ProceduralMeshSource?

    /// Creates a top-level mesh asset.
    public init(
        name: String,
        mesh: MeshAsset,
        material: MaterialAsset? = nil,
        materialAssetReference: String? = nil,
        position: Vector3 = .zero,
        rotation: Vector3 = .zero,
        scale: Vector3 = Vector3(1, 1, 1),
        proceduralSource: ProceduralMeshSource? = nil
    ) {
        self.name = name
        self.mesh = mesh
        self.material = material
        self.materialAssetReference = materialAssetReference
        self.position = position
        self.rotation = rotation
        self.scale = scale
        self.proceduralSource = proceduralSource
    }
}

/// A node in the parsed scene hierarchy: a transform plus optional mesh/material/camera/light and
/// nested ``children``. The recursive shape mirrors the on-disk scene node tree.
public struct SceneNodeAsset: Sendable {
    /// Node name.
    public var name: String
    /// Whether this node is visible when materialized.
    public var isVisible: Bool
    /// Whether this node can be selected/picked when materialized.
    public var isSelectable: Bool
    /// Local position.
    public var position: Vector3
    /// Local Euler rotation in radians.
    public var rotation: Vector3
    /// Local scale.
    public var scale: Vector3
    /// Optional mesh geometry attached to this node.
    public var mesh: MeshAsset?
    /// Optional material attached to this node's mesh.
    public var material: MaterialAsset?
    /// Scene-relative path of the material asset (`material.asset`) this node's material was resolved
    /// from, or `nil` for an inline material. Provenance the loader records so a host can restore the
    /// asset linkage on the live node (see ``SceneNodeMaterialReferenceComponent``).
    public var materialAssetReference: String?
    /// Scene-relative path of the `.arecipe` this node was expanded from, or `nil` for an ordinary
    /// node. Provenance, exactly like ``materialAssetReference``: the expanded ``children`` are the
    /// recipe's content, so a host that re-serializes must write the reference back rather than the
    /// expansion, and an editor can tell authored children from generated ones.
    public var recipeAssetReference: String?
    /// Parameter overrides the placement applied, when this node is a recipe instance. Empty
    /// otherwise; the recipe's declared defaults cover everything not listed here.
    public var recipeParameterOverrides: [String: Float] = [:]
    /// Seed this placement expanded its recipe with. `0` when it asked for no variant.
    public var recipeSeed: Int = 0
    /// Whether this node was produced by expanding a `recipe` reference rather than authored in the
    /// document being loaded.
    ///
    /// Set on the roots of an expansion. A recipe instance's `children` hold the expansion *followed
    /// by* whatever the document authored on the placing node, so a host that re-serializes needs
    /// this to write the reference back while keeping the authored additions — dropping the whole
    /// child list instead would silently delete them.
    public var isGeneratedContent: Bool
    /// Optional camera attached to this node.
    public var camera: SceneNodeCameraAsset?
    /// Optional light attached to this node.
    public var light: SceneNodeLightAsset?
    /// Optional portable runtime particle configuration.
    public var particles: SceneParticleEmitterAsset?
    /// Optional intensity modulation for this node's light.
    public var lightAnimation: SceneLightAnimationAsset?
    /// Opaque, namespaced host component payloads preserved verbatim from the scene file. Empty
    /// when the node declared no `components` field. The loader never interprets these; a host
    /// reconstructs live components via a ``SceneComponentBuilderRegistry`` during assembly, and any
    /// unclaimed namespace survives on the loaded node for round-trip.
    public var components: SceneNodeComponentBag
    /// Child nodes.
    public var children: [SceneNodeAsset]
    /// The `repeat` field exactly as authored, or `nil` for an ordinary node.
    ///
    /// Provenance, like ``proceduralSource``: this node's generated children are copies of its
    /// authored ones, so a host that re-serializes writes the repeat back and skips the copies.
    public var repeatSource: JSONValue?
    /// The `choice` field exactly as authored, or `nil` for an ordinary node. Its picked option is
    /// generated content; a host writes this back and lets the seed pick again.
    public var choiceSource: JSONValue?
    /// The `scatter` field exactly as authored, or `nil` for an ordinary node.
    public var scatterSource: JSONValue?
    /// The `procedural`/`primitive` source this node's ``mesh`` was generated from, exactly as
    /// authored, or `nil` when the geometry came from a mesh file or an import.
    ///
    /// Provenance like ``materialAssetReference``, and load-bearing for the same reason: a generated
    /// mesh with no memory of its parameters can be rendered but never edited again.
    /// Kept **unresolved** — inside a recipe a payload value may
    /// be a `{ param: … }` reference, and the resolved number belongs to the placement, not the node.
    public var proceduralSource: ProceduralMeshSource?

    /// Creates a hierarchy node asset.
    public init(
        name: String,
        isVisible: Bool = true,
        isSelectable: Bool = true,
        position: Vector3 = .zero,
        rotation: Vector3 = .zero,
        scale: Vector3 = Vector3(1, 1, 1),
        mesh: MeshAsset? = nil,
        material: MaterialAsset? = nil,
        materialAssetReference: String? = nil,
        recipeAssetReference: String? = nil,
        recipeParameterOverrides: [String: Float] = [:],
        recipeSeed: Int = 0,
        isGeneratedContent: Bool = false,
        camera: SceneNodeCameraAsset? = nil,
        light: SceneNodeLightAsset? = nil,
        particles: SceneParticleEmitterAsset? = nil,
        lightAnimation: SceneLightAnimationAsset? = nil,
        components: SceneNodeComponentBag = SceneNodeComponentBag(),
        children: [SceneNodeAsset] = [],
        proceduralSource: ProceduralMeshSource? = nil,
        repeatSource: JSONValue? = nil,
        choiceSource: JSONValue? = nil,
        scatterSource: JSONValue? = nil
    ) {
        self.name = name
        self.isVisible = isVisible
        self.isSelectable = isSelectable
        self.position = position
        self.rotation = rotation
        self.scale = scale
        self.mesh = mesh
        self.material = material
        self.materialAssetReference = materialAssetReference
        self.recipeAssetReference = recipeAssetReference
        self.recipeParameterOverrides = recipeParameterOverrides
        self.recipeSeed = recipeSeed
        self.isGeneratedContent = isGeneratedContent
        self.camera = camera
        self.light = light
        self.components = components
        self.children = children
        self.proceduralSource = proceduralSource
        self.repeatSource = repeatSource
        self.choiceSource = choiceSource
        self.scatterSource = scatterSource
        self.particles = particles
        self.lightAnimation = lightAnimation
    }
}

public extension SceneNodeAsset {
    /// Number of this hierarchy node plus all descendants.
    var countIncludingDescendants: Int {
        1 + children.reduce(0) { $0 + $1.countIncludingDescendants }
    }
}
