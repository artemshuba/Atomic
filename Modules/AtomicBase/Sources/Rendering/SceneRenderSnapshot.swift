import Foundation
import simd

/// Immutable, backend-neutral capture of the scene data needed by non-raster render paths.
/// Unlike `SceneRenderSubmission`, it stores value snapshots instead of live `Node`/`Material`
/// references, so progressive renderers can accumulate against a stable frame input.
public struct SceneRenderSnapshot: Sendable {
    public let camera: RenderCameraSnapshot
    public let items: [RenderGeometrySnapshot]
    public let visibleItems: [RenderGeometrySnapshot]
    public let shadowItems: [RenderGeometrySnapshot]
    public let lights: [RenderLight]
    public let environment: SceneEnvironment
    public let ambientLight: Vector3
    public let volumetric: RendererVolumetricSettings
    public let visitedNodeCount: Int
    public let culledMeshCount: Int
    public let sceneVertexCount: Int
    public let sceneTriangleCount: Int

    @MainActor
    public init(
        submission: SceneRenderSubmission,
        camera: CameraComponent,
        volumetric: RendererVolumetricSettings = RendererVolumetricSettings()
    ) {
        self.camera = RenderCameraSnapshot(camera: camera)
        self.items = submission.sceneItems.map(RenderGeometrySnapshot.init(item:))
        self.visibleItems = submission.renderItems.map(RenderGeometrySnapshot.init(item:))
        self.shadowItems = submission.shadowItems.map(RenderGeometrySnapshot.init(item:))
        self.lights = submission.lights
        self.environment = submission.environment
        self.ambientLight = submission.ambientLight
        self.volumetric = volumetric.sanitized()
        self.visitedNodeCount = submission.visitedNodeCount
        self.culledMeshCount = submission.culledMeshCount
        self.sceneVertexCount = submission.sceneVertexCount
        self.sceneTriangleCount = submission.sceneTriangleCount
    }

    @MainActor
    public static func make(
        scene: Scene,
        camera: CameraComponent,
        collector: SceneRenderCollector = SceneRenderCollector(),
        volumetric: RendererVolumetricSettings = RendererVolumetricSettings()
    ) -> SceneRenderSnapshot {
        SceneRenderSnapshot(
            submission: collector.collect(scene: scene, camera: camera),
            camera: camera,
            volumetric: volumetric
        )
    }
}

/// A `Sendable` capture of the camera basis and matrices at snapshot time, so non-raster paths can
/// generate rays without touching the live ``CameraComponent``/``Node``.
public struct RenderCameraSnapshot: Sendable {
    public let position: Vector3
    public let forward: Vector3
    public let right: Vector3
    public let up: Vector3
    public let viewMatrix: Matrix4x4
    public let projectionMatrix: Matrix4x4
    public let viewProjectionMatrix: Matrix4x4
    public let fieldOfViewYRadians: Float
    public let aspectRatio: Float
    public let nearClip: Float
    public let farClip: Float
    public let principalPointOffset: SIMD2<Float>

    @MainActor
    public init(camera: CameraComponent) {
        let node = camera.node
        self.position = node?.worldPosition ?? .zero
        self.forward = node?.forward ?? Vector3(0, 0, -1)
        self.right = node?.right ?? Vector3(1, 0, 0)
        self.up = node?.up ?? Vector3(0, 1, 0)
        self.viewMatrix = camera.viewMatrix
        self.projectionMatrix = camera.projectionMatrix
        self.viewProjectionMatrix = camera.projectionMatrix * camera.viewMatrix
        self.fieldOfViewYRadians = camera.projection.fieldOfViewYRadians
        self.aspectRatio = camera.projection.aspectRatio
        self.nearClip = camera.projection.nearClip
        self.farClip = camera.projection.farClip
        self.principalPointOffset = camera.projection.principalPointOffset
    }
}

/// A `Sendable` per-object capture (geometry, transforms, bounds, material) used to build
/// acceleration structures and shade hits off the main actor.
public struct RenderGeometrySnapshot: Sendable {
    public let objectID: RendererObjectID
    public let nodeName: String
    public let meshID: UUID
    public let meshContentVersion: UInt64
    public let vertices: [Vertex]
    public let indices: [UInt32]
    public let localBounds: AxisAlignedBoundingBox?
    public let worldBounds: AxisAlignedBoundingBox?
    public let worldMatrix: Matrix4x4
    public let normalMatrix: simd_float3x3
    public let traversalIndex: Int
    public let renderLayer: MeshRenderLayer
    public let material: RenderMaterialSnapshot

    @MainActor
    public init(item: RenderItem) {
        self.objectID = RendererObjectID(node: item.node)
        self.nodeName = item.node.name
        self.meshID = item.mesh.id
        self.meshContentVersion = item.mesh.contentVersion
        self.vertices = item.mesh.vertices
        self.indices = item.mesh.indices
        self.localBounds = item.mesh.bounds
        self.worldBounds = item.worldBounds
        self.worldMatrix = item.worldMatrix
        self.normalMatrix = item.normalMatrix
        self.traversalIndex = item.traversalIndex
        self.renderLayer = item.renderLayer
        self.material = RenderMaterialSnapshot(material: item.material)
    }

    /// Triangle count (indexed or sequential).
    public var triangleCount: Int {
        indices.isEmpty ? vertices.count / 3 : indices.count / 3
    }
}

/// A `Sendable`, value-type snapshot of a material for non-raster paths — one case per concrete
/// material kind, plus a ``fallback`` carrying just the cull mode for unknown materials.
public enum RenderMaterialSnapshot: Sendable, Equatable {
    case basic(RenderBasicMaterialSnapshot)
    case grid(RenderGridMaterialSnapshot)
    case texture(RenderTextureMaterialSnapshot)
    case fallback(cullMode: MaterialCullMode)

    public var cullMode: MaterialCullMode {
        switch self {
        case .basic(let material):
            return material.cullMode
        case .grid(let material):
            return material.cullMode
        case .texture(let material):
            return material.cullMode
        case .fallback(let cullMode):
            return cullMode
        }
    }

    public init(material: (any Material)?) {
        switch material {
        case let material as BasicMaterial:
            self = .basic(RenderBasicMaterialSnapshot(material: material))
        case let material as GridMaterial:
            self = .grid(RenderGridMaterialSnapshot(material: material))
        case let material as TextureMaterial:
            self = .texture(RenderTextureMaterialSnapshot(material: material))
        case let material as PortalBackdropMaterial:
            self = .basic(RenderBasicMaterialSnapshot(portalBackdrop: material))
        case .some(let material):
            self = .fallback(cullMode: material.cullMode)
        case nil:
            self = .fallback(cullMode: .back)
        }
    }
}

/// `Sendable` snapshot of a ``BasicMaterial`` (see that type for field meanings).
public struct RenderBasicMaterialSnapshot: Sendable, Equatable {
    public let surface: SurfaceProperties
    public let isEmissive: Bool
    public let lightingEnabled: Bool
    public let usesVertexColor: Bool
    public let cullMode: MaterialCullMode

    public init(material: BasicMaterial) {
        self.init(
            surface: material.surface,
            isEmissive: material.isEmissive,
            lightingEnabled: material.lightingEnabled,
            usesVertexColor: material.usesVertexColor,
            cullMode: material.cullMode
        )
    }

    init(portalBackdrop material: PortalBackdropMaterial) {
        self.init(
            surface: SurfaceProperties(
                baseColor: material.fallbackColor,
                colorEncoding: material.colorEncoding,
                roughness: 1,
                metallic: 0,
                specularStrength: 0
            ),
            isEmissive: true,
            lightingEnabled: false,
            usesVertexColor: false,
            cullMode: material.cullMode
        )
    }

    public init(
        surface: SurfaceProperties,
        isEmissive: Bool = false,
        lightingEnabled: Bool = true,
        usesVertexColor: Bool = false,
        cullMode: MaterialCullMode = .back
    ) {
        self.surface = surface
        self.isEmissive = isEmissive
        self.lightingEnabled = lightingEnabled
        self.usesVertexColor = usesVertexColor
        self.cullMode = cullMode
    }
}

/// `Sendable` snapshot of a ``GridMaterial`` (see that type for field meanings).
public struct RenderGridMaterialSnapshot: Sendable, Equatable {
    public let surface: SurfaceProperties
    public let grid: MaterialGridSettings
    public let lightingEnabled: Bool
    public let cullMode: MaterialCullMode

    public init(material: GridMaterial) {
        self.surface = material.surface
        self.grid = material.grid
        self.lightingEnabled = material.lightingEnabled
        self.cullMode = material.cullMode
    }
}

/// `Sendable` snapshot of a ``TextureMaterial`` (see that type for field meanings).
public struct RenderTextureMaterialSnapshot: Sendable, Equatable {
    public let surface: SurfaceProperties
    public let diffuseTexture: TextureReference?
    public let specularTexture: TextureReference?
    public let normalTexture: TextureReference?
    public let roughnessTexture: TextureReference?
    public let metallicTexture: TextureReference?
    public let ambientOcclusionTexture: TextureReference?
    public let occlusionRoughnessMetallicTexture: TextureReference?
    public let emissionTexture: TextureReference?
    public let displacementTexture: TextureReference?
    public let uvTransform: MaterialUVTransform
    public let textureFactors: MaterialTextureFactors
    public let lightingEnabled: Bool
    public let usesVertexColor: Bool
    public let cullMode: MaterialCullMode

    public init(material: TextureMaterial) {
        self.surface = material.surface
        self.diffuseTexture = material.diffuseTexture
        self.specularTexture = material.specularTexture
        self.normalTexture = material.normalTexture
        self.roughnessTexture = material.roughnessTexture
        self.metallicTexture = material.metallicTexture
        self.ambientOcclusionTexture = material.ambientOcclusionTexture
        self.occlusionRoughnessMetallicTexture = material.occlusionRoughnessMetallicTexture
        self.emissionTexture = material.emissionTexture
        self.displacementTexture = material.displacementTexture
        self.uvTransform = material.uvTransform
        self.textureFactors = material.textureFactors
        self.lightingEnabled = material.lightingEnabled
        self.usesVertexColor = material.usesVertexColor
        self.cullMode = material.cullMode
    }
}
