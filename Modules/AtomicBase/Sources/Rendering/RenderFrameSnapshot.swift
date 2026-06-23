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
    public let nodeName: String
    public let mesh: RenderMeshResourceKey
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
        self.mesh = RenderMeshResourceKey(meshID: item.mesh.id, contentVersion: item.mesh.contentVersion)
        self.localBounds = item.mesh.bounds
        self.worldBounds = item.worldBounds
        self.worldMatrix = item.worldMatrix
        self.normalMatrix = item.normalMatrix
        self.traversalIndex = item.traversalIndex
        self.renderLayer = item.renderLayer
        self.material = RenderMaterialSnapshot(material: item.material)
    }
}

/// Immutable frame input for future off-main live raster command encoding.
///
/// The main actor still owns scene traversal and snapshot creation. Render workers should consume
/// this value instead of reading live scene graph, component, material, or editor objects directly.
public struct RenderFrameSnapshot: Sendable {
    public let camera: RenderCameraSnapshot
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
        volumetric: RendererVolumetricSettings = RendererVolumetricSettings()
    ) {
        self.camera = RenderCameraSnapshot(camera: camera)
        self.visibleItems = submission.renderItems.map(RasterRenderItemSnapshot.init(item:))
        self.shadowItems = submission.shadowItems.map(RasterRenderItemSnapshot.init(item:))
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
    ) -> RenderFrameSnapshot {
        RenderFrameSnapshot(
            submission: collector.collect(scene: scene, camera: camera),
            camera: camera,
            volumetric: volumetric
        )
    }
}
