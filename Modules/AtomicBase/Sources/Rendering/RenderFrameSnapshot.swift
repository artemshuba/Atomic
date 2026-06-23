import Foundation
import simd

/// Stable key for a mesh resource already owned by the renderer's resource cache.
///
/// Unlike ``RenderGeometrySnapshot``, this key does not copy vertex or index data. A raster worker
/// can use it to look up or lazily upload the existing GPU resource for the current mesh version.
public struct RenderMeshResourceKey: Sendable, Hashable, Equatable {
    public var meshID: UUID
    public var contentVersion: UInt64

    public init(meshID: UUID, contentVersion: UInt64) {
        self.meshID = meshID
        self.contentVersion = contentVersion
    }
}

/// Lightweight, `Sendable` per-object input for live raster rendering.
///
/// This captures only immutable value data and GPU-resource keys for one frame. It intentionally
/// does not retain live ``Node``, ``Mesh``, or ``Material`` objects and does not copy mesh
/// vertices/indices every frame.
public struct RasterRenderItemSnapshot: Sendable {
    public let objectID: RendererObjectID
    let visibilityObjectID: UInt64
    public let nodeName: String
    public let mesh: RenderMeshResourceKey
    public let vertexCount: Int
    public let triangleCount: Int
    public let localBounds: AxisAlignedBoundingBox?
    public let worldBounds: AxisAlignedBoundingBox?
    public let worldMatrix: Matrix4x4
    public let normalMatrix: simd_float3x3
    public let traversalIndex: Int
    public let renderLayer: MeshRenderLayer
    public let material: RasterMaterialSnapshot

    @MainActor
    public init(item: RenderItem) {
        self.objectID = RendererObjectID(node: item.node)
        self.visibilityObjectID = UInt64(UInt(bitPattern: Unmanaged.passUnretained(item.node).toOpaque()))
        self.nodeName = item.node.name
        self.mesh = RenderMeshResourceKey(meshID: item.mesh.id, contentVersion: item.mesh.contentVersion)
        self.vertexCount = item.mesh.vertices.count
        self.triangleCount = item.mesh.indices.isEmpty
            ? item.mesh.vertices.count / 3
            : item.mesh.indices.count / 3
        self.localBounds = item.mesh.bounds
        self.worldBounds = item.worldBounds
        self.worldMatrix = item.worldMatrix
        self.normalMatrix = item.normalMatrix
        self.traversalIndex = item.traversalIndex
        self.renderLayer = item.renderLayer
        self.material = RasterMaterialSnapshot(material: item.material)
    }
}

/// `Sendable`, value-type snapshot of a material for live raster rendering.
///
/// Raster snapshots preserve material features that the realtime shader supports, including portal
/// backdrop layers. This is intentionally separate from ``RenderMaterialSnapshot``, which is tuned
/// for non-raster preview/RT paths and can use simpler fallbacks.
public enum RasterMaterialSnapshot: Sendable, Equatable {
    case basic(RenderBasicMaterialSnapshot)
    case grid(RenderGridMaterialSnapshot)
    case texture(RenderTextureMaterialSnapshot)
    case portalBackdrop(RasterPortalBackdropMaterialSnapshot)
    case fallback(cullMode: MaterialCullMode)

    public var cullMode: MaterialCullMode {
        switch self {
        case .basic(let material):
            return material.cullMode
        case .grid(let material):
            return material.cullMode
        case .texture(let material):
            return material.cullMode
        case .portalBackdrop(let material):
            return material.cullMode
        case .fallback(let cullMode):
            return cullMode
        }
    }

    public var rasterTransmission: Float {
        switch self {
        case .basic(let material):
            return material.surface.transmission
        case .grid(let material):
            return material.surface.transmission
        case .texture(let material):
            return material.surface.transmission
        case .portalBackdrop, .fallback:
            return 0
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
            self = .portalBackdrop(RasterPortalBackdropMaterialSnapshot(material: material))
        case .some(let material):
            self = .fallback(cullMode: material.cullMode)
        case nil:
            self = .fallback(cullMode: .back)
        }
    }
}

/// Realtime raster value snapshot of ``PortalBackdropMaterial``.
public struct RasterPortalBackdropMaterialSnapshot: Sendable, Equatable {
    public let layers: [PortalBackdropLayer]
    public let projection: PortalBackdropProjection
    public let depthBehavior: PortalBackdropDepthBehavior
    public let fallbackColor: Vector3
    public let colorEncoding: ColorEncoding
    public let cullMode: MaterialCullMode

    public init(material: PortalBackdropMaterial) {
        self.layers = Array(material.layers.prefix(PortalBackdropMaterial.maximumLayerCount))
        self.projection = material.projection
        self.depthBehavior = material.depthBehavior
        self.fallbackColor = material.fallbackColor
        self.colorEncoding = material.colorEncoding
        self.cullMode = material.cullMode
    }

    public init(
        layers: [PortalBackdropLayer] = [],
        projection: PortalBackdropProjection = .cameraDirection,
        depthBehavior: PortalBackdropDepthBehavior = .portal,
        fallbackColor: Vector3 = Vector3(0.07, 0.08, 0.11),
        colorEncoding: ColorEncoding = .sRGB,
        cullMode: MaterialCullMode = .none
    ) {
        self.layers = Array(layers.prefix(PortalBackdropMaterial.maximumLayerCount))
        self.projection = projection
        self.depthBehavior = depthBehavior
        self.fallbackColor = fallbackColor
        self.colorEncoding = colorEncoding
        self.cullMode = cullMode
    }
}

/// Renderer settings captured with a live raster frame.
///
/// Off-main render workers must consume this value instead of reading mutable renderer properties
/// such as exposure, tone mapping, fog, shadow settings, post settings, or viewport grid state while
/// encoding.
public struct RenderFrameSettingsSnapshot: Sendable, Equatable {
    public var debugViewMode: RendererDebugViewMode
    public var exposure: Float
    public var toneMappingMode: RendererToneMappingMode
    public var fog: RendererFogSettings
    public var volumetric: RendererVolumetricSettings
    public var colorGrading: RendererColorGradeSettings
    public var ambientOcclusion: RendererAmbientOcclusionSettings
    public var shadowSettings: RendererShadowSettings
    public var viewportGrid: RendererViewportGridSettings?
    public var viewportOverlays: RendererViewportOverlaySettings?
    public var objectOutlines: RendererObjectOutlineSettings?
    public var isWireframeModeEnabled: Bool

    public init(
        debugViewMode: RendererDebugViewMode = .shaded,
        exposure: Float = 1,
        toneMappingMode: RendererToneMappingMode = .acesApproximation,
        fog: RendererFogSettings = RendererFogSettings(),
        volumetric: RendererVolumetricSettings = RendererVolumetricSettings(),
        colorGrading: RendererColorGradeSettings = RendererColorGradeSettings(),
        ambientOcclusion: RendererAmbientOcclusionSettings = RendererAmbientOcclusionSettings(),
        shadowSettings: RendererShadowSettings = RendererShadowSettings(),
        viewportGrid: RendererViewportGridSettings? = nil,
        viewportOverlays: RendererViewportOverlaySettings? = nil,
        objectOutlines: RendererObjectOutlineSettings? = nil,
        isWireframeModeEnabled: Bool = false
    ) {
        self.debugViewMode = debugViewMode
        self.exposure = exposure.isFinite ? max(0, exposure) : 1
        self.toneMappingMode = toneMappingMode
        self.fog = fog.sanitized()
        self.volumetric = volumetric.sanitized()
        self.colorGrading = colorGrading.sanitized()
        self.ambientOcclusion = ambientOcclusion.sanitized()
        self.shadowSettings = shadowSettings
        self.viewportGrid = viewportGrid
        self.viewportOverlays = viewportOverlays
        self.objectOutlines = objectOutlines
        self.isWireframeModeEnabled = isWireframeModeEnabled
    }
}

/// Render target descriptor captured with a live raster frame.
///
/// This is intentionally texture-free: drawable acquisition stays on the main actor, while the
/// worker-facing frame input records only stable values needed for sizing transient resources and
/// selecting pipelines.
public struct RenderFrameTargetSnapshot: Sendable, Equatable {
    public var width: Int
    public var height: Int
    public var sampleCount: Int
    public var colorPixelFormatRawValue: UInt
    public var depthStencilPixelFormatRawValue: UInt?

    public init(
        width: Int = 1,
        height: Int = 1,
        sampleCount: Int = 1,
        colorPixelFormatRawValue: UInt = 0,
        depthStencilPixelFormatRawValue: UInt? = nil
    ) {
        self.width = max(1, width)
        self.height = max(1, height)
        self.sampleCount = max(1, sampleCount)
        self.colorPixelFormatRawValue = colorPixelFormatRawValue
        self.depthStencilPixelFormatRawValue = depthStencilPixelFormatRawValue
    }
}

/// Immutable frame input for future off-main live raster command encoding.
///
/// The main actor still owns scene traversal and snapshot creation. Render workers should consume
/// this value instead of reading live scene graph, component, material, or editor objects directly.
public struct RenderFrameSnapshot: Sendable {
    public let camera: RenderCameraSnapshot
    public let settings: RenderFrameSettingsSnapshot
    public let target: RenderFrameTargetSnapshot
    public let time: Float
    public let visibleItems: [RasterRenderItemSnapshot]
    public let shadowItems: [RasterRenderItemSnapshot]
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
        volumetric: RendererVolumetricSettings = RendererVolumetricSettings(),
        settings: RenderFrameSettingsSnapshot? = nil,
        target: RenderFrameTargetSnapshot = RenderFrameTargetSnapshot(),
        time: Float = 0
    ) {
        self.camera = RenderCameraSnapshot(camera: camera)
        self.settings = settings ?? RenderFrameSettingsSnapshot(volumetric: volumetric)
        self.target = target
        self.time = time.isFinite ? max(0, time) : 0
        self.visibleItems = submission.renderItems.map(RasterRenderItemSnapshot.init(item:))
        self.shadowItems = submission.shadowItems.map(RasterRenderItemSnapshot.init(item:))
        self.lights = submission.lights
        self.environment = submission.environment
        self.ambientLight = submission.ambientLight
        self.volumetric = self.settings.volumetric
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
        volumetric: RendererVolumetricSettings = RendererVolumetricSettings(),
        settings: RenderFrameSettingsSnapshot? = nil,
        target: RenderFrameTargetSnapshot = RenderFrameTargetSnapshot(),
        time: Float = 0
    ) -> RenderFrameSnapshot {
        RenderFrameSnapshot(
            submission: collector.collect(scene: scene, camera: camera),
            camera: camera,
            volumetric: volumetric,
            settings: settings,
            target: target,
            time: time
        )
    }
}
