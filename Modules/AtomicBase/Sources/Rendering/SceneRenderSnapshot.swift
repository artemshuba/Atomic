import Foundation
import simd

/// Immutable, backend-neutral capture of the scene data needed by non-raster render paths.
/// Unlike `SceneRenderSubmission`, it stores value snapshots instead of live `Node`/`Material`
/// references, so progressive renderers can accumulate against a stable frame input.
public struct SceneRenderSnapshot: Sendable {
    /// Camera state captured for this snapshot.
    public let camera: RenderCameraSnapshot
    /// Scene geometry captured for diagnostics or full-scene acceleration structures. Foreground
    /// meshes opt out by default via ``MeshComponent/contributesToPathTracing``.
    public let items: [RenderGeometrySnapshot]
    /// Visible main-pass geometry items.
    public let visibleItems: [RenderGeometrySnapshot]
    /// Geometry items eligible to cast shadows.
    public let shadowItems: [RenderGeometrySnapshot]
    /// Lights captured for this snapshot.
    public let lights: [RenderLight]
    /// Scene environment captured for this snapshot.
    public let environment: SceneEnvironment
    /// Ambient light fallback captured for this snapshot.
    public let ambientLight: Vector3
    /// Section-cut clip plane captured for this snapshot (`nil` when the scene has no cut). Carried
    /// so a future RT/preview path can adopt the same cut; v1 RT does not consume it.
    public let clipPlane: ClipPlane?
    /// Cap fill material captured for this snapshot, paired with ``clipPlane``.
    public let clipCapMaterial: ClipCapMaterial
    /// Sanitized volumetric settings. Their consumed transport vectors participate in progressive
    /// accumulation and temporal-history identity; raster reconstruction controls do not.
    public let volumetric: RendererVolumetricSettings
    /// Number of nodes visited while collecting this snapshot.
    public let visitedNodeCount: Int
    /// Number of meshes culled before snapshot creation.
    public let culledMeshCount: Int
    /// Total scene vertex count.
    public let sceneVertexCount: Int
    /// Total scene triangle count.
    public let sceneTriangleCount: Int

    /// Captures one live render submission into non-raster value data.
    @MainActor
    public init(
        submission: SceneRenderSubmission,
        camera: CameraComponent,
        volumetric: RendererVolumetricSettings = RendererVolumetricSettings()
    ) {
        var texturePins = DynamicTextureFramePinRegistry()
        // One memo across all three sets: they are three views of one scene, so an item appearing in
        // the pre-cull, visible, and caster sets captures its material once rather than three times.
        var materialMemo = RenderMaterialSnapshotMemo()
        self.camera = RenderCameraSnapshot(camera: camera)
        self.items = submission.sceneItems.map {
            RenderGeometrySnapshot(item: $0, pinningWith: &texturePins, reusingMaterialsWith: &materialMemo)
        }
        self.visibleItems = submission.renderItems.map {
            RenderGeometrySnapshot(item: $0, pinningWith: &texturePins, reusingMaterialsWith: &materialMemo)
        }
        self.shadowItems = submission.shadowItems.map {
            RenderGeometrySnapshot(item: $0, pinningWith: &texturePins, reusingMaterialsWith: &materialMemo)
        }
        self.lights = submission.lights
        self.environment = submission.environment
        self.ambientLight = submission.ambientLight
        self.clipPlane = submission.clipPlane
        self.clipCapMaterial = submission.clipCapMaterial
        self.volumetric = volumetric.sanitized()
        self.visitedNodeCount = submission.visitedNodeCount
        self.culledMeshCount = submission.culledMeshCount
        self.sceneVertexCount = submission.sceneVertexCount
        self.sceneTriangleCount = submission.sceneTriangleCount
    }

    /// Captures a render submission using an already-captured camera snapshot. Lets the (main-actor)
    /// raster frame-graph assembly build the geometry snapshot the RT-shadow acceleration builder
    /// needs from a ``RenderFrameSnapshot``'s camera without a live ``CameraComponent``.
    /// - Parameter capturesViewDependentSets: When `false`, ``visibleItems`` and ``shadowItems`` are
    ///   left empty and only ``items`` — the pre-cull set an acceleration structure is built from — is
    ///   captured. The ray-traced-shadow-on-raster path needs only that set, and capturing all three
    ///   made it capture the same scene three times per frame. Defaults to `true` so existing callers
    ///   are unaffected.
    @MainActor
    public init(
        submission: SceneRenderSubmission,
        camera: RenderCameraSnapshot,
        volumetric: RendererVolumetricSettings = RendererVolumetricSettings(),
        capturesViewDependentSets: Bool = true
    ) {
        var texturePins = DynamicTextureFramePinRegistry()
        self.init(submission: submission, camera: camera, volumetric: volumetric,
                  capturesViewDependentSets: capturesViewDependentSets, pinningWith: &texturePins)
    }

    /// Shares the owning raster frame's texture revision choices with its hybrid RT capture.
    @MainActor
    init(
        submission: SceneRenderSubmission,
        camera: RenderCameraSnapshot,
        volumetric: RendererVolumetricSettings,
        capturesViewDependentSets: Bool,
        pinningWith texturePins: inout DynamicTextureFramePinRegistry
    ) {
        var materialMemo = RenderMaterialSnapshotMemo()
        self.camera = camera
        self.items = submission.sceneItems.map {
            RenderGeometrySnapshot(item: $0, pinningWith: &texturePins, reusingMaterialsWith: &materialMemo)
        }
        self.visibleItems = capturesViewDependentSets ? submission.renderItems.map {
            RenderGeometrySnapshot(item: $0, pinningWith: &texturePins, reusingMaterialsWith: &materialMemo)
        } : []
        self.shadowItems = capturesViewDependentSets ? submission.shadowItems.map {
            RenderGeometrySnapshot(item: $0, pinningWith: &texturePins, reusingMaterialsWith: &materialMemo)
        } : []
        self.lights = submission.lights
        self.environment = submission.environment
        self.ambientLight = submission.ambientLight
        self.clipPlane = submission.clipPlane
        self.clipCapMaterial = submission.clipCapMaterial
        self.volumetric = volumetric.sanitized()
        self.visitedNodeCount = submission.visitedNodeCount
        self.culledMeshCount = submission.culledMeshCount
        self.sceneVertexCount = submission.sceneVertexCount
        self.sceneTriangleCount = submission.sceneTriangleCount
    }

    /// Geometry/material compatibility was established by the owning raster snapshot. Refresh all
    /// frame scalars while retaining immutable geometry arrays; never retain stale light/camera state.
    @MainActor
    init(reusingGeometryFrom previous: SceneRenderSnapshot, submission: SceneRenderSubmission,
         camera: RenderCameraSnapshot, volumetric: RendererVolumetricSettings) {
        self.camera = camera
        self.items = previous.items
        self.visibleItems = previous.visibleItems
        self.shadowItems = previous.shadowItems
        self.lights = submission.lights
        self.environment = submission.environment
        self.ambientLight = submission.ambientLight
        self.clipPlane = submission.clipPlane
        self.clipCapMaterial = submission.clipCapMaterial
        self.volumetric = volumetric.sanitized()
        self.visitedNodeCount = submission.visitedNodeCount
        self.culledMeshCount = submission.culledMeshCount
        self.sceneVertexCount = submission.sceneVertexCount
        self.sceneTriangleCount = submission.sceneTriangleCount
    }

    /// Collects a scene and captures the resulting non-raster scene snapshot.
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
    /// World-space camera position.
    public let position: Vector3
    /// World-space forward basis vector.
    public let forward: Vector3
    /// World-space right basis vector.
    public let right: Vector3
    /// World-space up basis vector.
    public let up: Vector3
    /// View matrix captured from the camera.
    public let viewMatrix: Matrix4x4
    /// Projection matrix captured from the camera.
    public let projectionMatrix: Matrix4x4
    /// Projection-view matrix captured for this camera.
    public let viewProjectionMatrix: Matrix4x4
    /// Vertical field of view in radians.
    public let fieldOfViewYRadians: Float
    /// Projection aspect ratio.
    public let aspectRatio: Float
    /// Near clip distance.
    public let nearClip: Float
    /// Far clip distance.
    public let farClip: Float
    /// Principal point offset used by the projection.
    public let principalPointOffset: SIMD2<Float>
    /// Lens aperture radius in world units for path-traced depth of field (`0` = pinhole). See
    /// ``CameraComponent/aperture``. Only the path tracer consumes it; the raster path ignores it.
    public let aperture: Float
    /// Focus-plane distance in world units for path-traced depth of field. See
    /// ``CameraComponent/focusDistance``. Ignored while ``aperture`` is `0`.
    public let focusDistance: Float

    /// Captures one live camera component into value data.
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
        self.aperture = camera.aperture
        self.focusDistance = camera.focusDistance
    }

    /// Creates a camera snapshot from values, as ``init(camera:)`` captures one from a camera on a node at
    /// `worldMatrix` with `projection`: no live camera or node is needed.
    ///
    /// - Parameters:
    ///   - worldMatrix: The camera's object-to-world transform; the camera looks along its local `-Z`.
    ///   - projection: The camera's projection, its aspect ratio already matched to the target.
    ///   - aperture: Lens aperture radius for path-traced depth of field; `0` is a pinhole.
    ///   - focusDistance: Focus-plane distance, ignored while `aperture` is `0`.
    public init(
        worldMatrix: Matrix4x4,
        projection: CameraProjection,
        aperture: Float = 0,
        focusDistance: Float = CameraComponent.defaultFocusDistance
    ) {
        func direction(_ local: Vector3) -> Vector3 {
            let transformed = worldMatrix * Vector4(local.x, local.y, local.z, 0)
            return Vector3(transformed.x, transformed.y, transformed.z).normalized()
        }

        self.position = Vector3(worldMatrix[3], worldMatrix[7], worldMatrix[11])
        self.forward = direction(Vector3(0, 0, -1))
        self.right = direction(Vector3(1, 0, 0))
        self.up = direction(Vector3(0, 1, 0))
        self.viewMatrix = worldMatrix.inverse
        self.projectionMatrix = projection.matrix
        self.viewProjectionMatrix = projection.matrix * worldMatrix.inverse
        self.fieldOfViewYRadians = projection.fieldOfViewYRadians
        self.aspectRatio = projection.aspectRatio
        self.nearClip = projection.nearClip
        self.farClip = projection.farClip
        self.principalPointOffset = projection.principalPointOffset
        self.aperture = (aperture.isFinite && aperture > 0) ? aperture : 0
        self.focusDistance = (focusDistance.isFinite && focusDistance > 0)
            ? focusDistance : CameraComponent.minimumFocusDistance
    }
}

/// A `Sendable` per-object capture (geometry, transforms, bounds, material) used to build
/// acceleration structures and shade hits off the main actor.
/// Reuses one ``RenderMaterialSnapshot`` per collector-assigned material slot while a scene capture
/// runs. The non-raster capture builds three views of the same scene — the pre-cull set for
/// acceleration structures, the visible set, and the caster set — so without this an item present in
/// all three captured its material three times, on top of once per item sharing that material.
///
/// Slot `0` is never shared, for the same reason as the raster memo: it means "no material" for a
/// collector item but is also what a manually assembled item carries whatever its material.
struct RenderMaterialSnapshotMemo {
    private var snapshots: [RenderMaterialSnapshot?] = []

    @MainActor
    mutating func snapshot(
        for item: RenderItem,
        pinningWith texturePins: inout DynamicTextureFramePinRegistry
    ) -> RenderMaterialSnapshot {
        let slot = Int(item.materialIdentitySlot)
        guard slot > 0 else {
            return RenderMaterialSnapshot(material: item.material, pinningWith: &texturePins)
        }
        if slot < snapshots.count, let cached = snapshots[slot] {
            return cached
        }
        let snapshot = RenderMaterialSnapshot(material: item.material, pinningWith: &texturePins)
        if slot >= snapshots.count {
            snapshots.append(contentsOf: repeatElement(nil, count: slot - snapshots.count + 1))
        }
        snapshots[slot] = snapshot
        return snapshot
    }
}

public struct RenderGeometrySnapshot: Sendable {
    /// Stable renderer object identity.
    public let objectID: RendererObjectID
    /// Node name captured for diagnostics.
    public let nodeName: String
    /// Mesh identity.
    public let meshID: UUID
    /// Mesh content version captured with the geometry. Bumps on any vertex or topology mutation.
    public let meshContentVersion: UInt64
    /// Opaque index-content generation captured with the geometry. Vertex-position edits preserve it;
    /// consumers additionally compare vertex count when deciding whether correspondence survives.
    ///
    /// The pair is what lets a consumer tell **animation** from a **cut**: a keyframed or deforming mesh
    /// advancing a frame bumps ``meshContentVersion`` while topology holds, so per-vertex correspondence
    /// survives and a temporal history can be reprojected across it. A topology change has no
    /// correspondence and is a genuine discontinuity.
    public let meshTopologyVersion: UInt64
    /// Vertex data copied for non-raster acceleration/shading.
    public let vertices: [Vertex]
    /// UInt32 triangle index data copied for non-raster acceleration/shading.
    public let indices: [UInt32]
    /// Local-space mesh bounds when available.
    public let localBounds: AxisAlignedBoundingBox?
    /// World-space mesh bounds when available.
    public let worldBounds: AxisAlignedBoundingBox?
    /// Object-to-world transform matrix.
    public let worldMatrix: Matrix4x4
    /// Normal transform matrix.
    public let normalMatrix: simd_float3x3
    /// Stable traversal order for deterministic tie-breaking.
    public let traversalIndex: Int
    /// Render layer this geometry belongs to.
    public let renderLayer: MeshRenderLayer
    /// Whether this geometry opts out of the scene clip plane (see ``MeshComponent/ignoresClipPlane``).
    /// Carried for a future RT/preview clip path; v1 RT does not consume it.
    public let ignoresClipPlane: Bool
    /// Whether camera rays pass through this geometry while light still meets it (see
    /// ``RenderItem/isHiddenFromCamera``).
    public let isHiddenFromCamera: Bool
    /// The raster RT shadow mask excludes non-casters. They remain visible to other queries.
    let castsRasterShadows: Bool
    /// Whether the scene lightmap bakes this geometry (``Mesh/isLightmapped``).
    public let isLightmapped: Bool
    /// Value-type material snapshot for non-raster shading.
    public let material: RenderMaterialSnapshot

    /// Captures one live render item, copying mesh geometry for non-raster use.
    @MainActor
    public init(item: RenderItem) {
        var texturePins = DynamicTextureFramePinRegistry()
        self.init(item: item, pinningWith: &texturePins)
    }

    /// Captures one render item using the owning scene snapshot's shared dynamic revision choice.
    @MainActor
    init(item: RenderItem, pinningWith texturePins: inout DynamicTextureFramePinRegistry) {
        var memo = RenderMaterialSnapshotMemo()
        self.init(item: item, pinningWith: &texturePins, reusingMaterialsWith: &memo)
    }

    /// Captures one render item, sharing both the frame's dynamic-texture registry and its per-material
    /// snapshot memo with the rest of the scene capture.
    @MainActor
    init(
        item: RenderItem,
        pinningWith texturePins: inout DynamicTextureFramePinRegistry,
        reusingMaterialsWith memo: inout RenderMaterialSnapshotMemo
    ) {
        self.objectID = RendererObjectID(node: item.node)
        self.nodeName = item.node.name
        self.meshID = item.mesh.id
        self.meshContentVersion = item.mesh.contentVersion
        self.meshTopologyVersion = item.mesh.topologyContentVersion
        self.vertices = item.mesh.vertices
        self.indices = item.mesh.indices
        self.localBounds = item.mesh.bounds
        self.worldBounds = item.worldBounds
        self.worldMatrix = item.worldMatrix
        self.normalMatrix = item.normalMatrix
        self.traversalIndex = item.traversalIndex
        self.renderLayer = item.renderLayer
        self.ignoresClipPlane = item.ignoresClipPlane
        self.isHiddenFromCamera = item.isHiddenFromCamera
        self.castsRasterShadows = item.castsRasterShadows
        self.isLightmapped = item.mesh.isLightmapped
        self.material = memo.snapshot(for: item, pinningWith: &texturePins)
    }

    /// Triangle count (indexed or sequential).
    public var triangleCount: Int {
        indices.isEmpty ? vertices.count / 3 : indices.count / 3
    }
}

/// A `Sendable`, value-type snapshot of a material for non-raster paths — one case per concrete
/// material kind, plus a ``fallback`` carrying just the cull mode for unknown materials.
public enum RenderMaterialSnapshot: Sendable, Equatable {
    /// Snapshot of a ``BasicMaterial``.
    case basic(RenderBasicMaterialSnapshot)
    /// Snapshot of a ``GridMaterial``.
    case grid(RenderGridMaterialSnapshot)
    /// Snapshot of a ``TextureMaterial``.
    case texture(RenderTextureMaterialSnapshot)
    /// Snapshot of a ``PortalBackdropMaterial``. The path tracer presents the projected, animated
    /// backdrop layers at portal hits (its animation phase resolves at accumulation start — see
    /// ``PortalBackdropMaterial/animationPhase``); other non-raster paths may keep the flat
    /// ``RasterPortalBackdropMaterialSnapshot/fallbackColor``.
    case portalBackdrop(RasterPortalBackdropMaterialSnapshot)
    /// Conservative fallback for unsupported or missing material types.
    case fallback(cullMode: MaterialCullMode)

    /// Cull mode the non-raster path should respect for this material.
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

    /// Captures supported runtime material types into non-raster value data.
    public init(material: (any Material)?) {
        var texturePins = DynamicTextureFramePinRegistry()
        self.init(material: material, pinningWith: &texturePins)
    }

    /// Captures supported runtime material types using the owning scene snapshot's shared dynamic
    /// revision registry.
    init(
        material: (any Material)?,
        pinningWith texturePins: inout DynamicTextureFramePinRegistry
    ) {
        switch material {
        case let material as BasicMaterial:
            self = .basic(RenderBasicMaterialSnapshot(material: material))
        case let material as GridMaterial:
            self = .grid(RenderGridMaterialSnapshot(material: material))
        case let material as TextureMaterial:
            self = .texture(RenderTextureMaterialSnapshot(
                material: material,
                pinningWith: &texturePins))
        case let material as PortalBackdropMaterial:
            self = .portalBackdrop(RasterPortalBackdropMaterialSnapshot(
                material: material,
                pinningWith: &texturePins))
        case let material as ShaderMaterial:
            if let textured = material.nonRasterFallback ?? material.baked {
                self = .texture(RenderTextureMaterialSnapshot(
                    material: textured,
                    pinningWith: &texturePins))
            } else {
                var basic = RenderBasicMaterialSnapshot(shaderFallback: material)
                if let model = material.panelSurface {
                    basic.panel = RenderPanelSnapshot(model: model, control: material.parameters.vector0,
                        maps: model == .woven ? material.textures.prefix(2).map { texturePins.pin($0) } : [])
                }
                self = .basic(basic)
            }
        case .some(let material):
            self = .fallback(cullMode: material.cullMode)
        case nil:
            self = .fallback(cullMode: .back)
        }
    }
}

/// Only non-raster captures carry these live inputs. Raster fragments bind their own textures.
struct RenderPanelSnapshot: Equatable, Sendable {
    let model: PanelSurface
    let control: SIMD4<Float>
    var maps: [TextureReference]
}

/// `Sendable` snapshot of a ``BasicMaterial`` (see that type for field meanings).
public struct RenderBasicMaterialSnapshot: Sendable, Equatable {
    var panel: RenderPanelSnapshot?
    /// Complete scalar surface parameter set.
    public let surface: SurfaceProperties
    /// Whether the material emits and ignores lighting.
    public let isEmissive: Bool
    /// Whether scene lights affect the material.
    public let lightingEnabled: Bool
    /// Whether vertex colours modulate the material.
    public let usesVertexColor: Bool
    /// Face culling mode.
    public let cullMode: MaterialCullMode

    /// Captures a live basic material.
    public init(material: BasicMaterial) {
        self.init(
            surface: material.surface,
            isEmissive: material.isEmissive,
            lightingEnabled: material.lightingEnabled,
            usesVertexColor: material.usesVertexColor,
            cullMode: material.cullMode
        )
    }

    init(shaderFallback material: ShaderMaterial) {
        self.init(
            surface: material.fallbackSurface,
            isEmissive: material.fallbackIsEmissive,
            lightingEnabled: material.fallbackLightingEnabled,
            usesVertexColor: material.fallbackUsesVertexColor,
            cullMode: material.cullMode
        )
    }

    /// Creates a basic material snapshot directly from value data.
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
    /// Base surface parameters beneath the grid.
    public let surface: SurfaceProperties
    /// Procedural grid settings.
    public let grid: MaterialGridSettings
    /// Whether scene lights affect the material.
    public let lightingEnabled: Bool
    /// Face culling mode.
    public let cullMode: MaterialCullMode

    /// Captures a live grid material.
    public init(material: GridMaterial) {
        self.surface = material.surface
        self.grid = material.grid
        self.lightingEnabled = material.lightingEnabled
        self.cullMode = material.cullMode
    }
}

/// `Sendable` snapshot of a ``TextureMaterial`` (see that type for field meanings).
public struct RenderTextureMaterialSnapshot: Sendable, Equatable {
    /// The captured references whose content varies per frame (dynamic revisions, animated frames).
    var frameVaryingReferences: [TextureReference] {
        let single: [TextureReference?] = [
            diffuseTexture, specularTexture, normalTexture, roughnessTexture, metallicTexture,
            ambientOcclusionTexture, occlusionRoughnessMetallicTexture, emissionTexture, lightmapTexture,
            displacementTexture, opacityTexture, subsurfaceTexture,
        ]
        return (single.compactMap { $0 } + lightmapLayerTextures).filter { !$0.isFrameInvariant }
    }

    /// Complete scalar surface parameter set.
    public let surface: SurfaceProperties
    /// Base-colour texture.
    public let diffuseTexture: TextureReference?
    /// Specular texture.
    public let specularTexture: TextureReference?
    /// Tangent-space normal texture.
    public let normalTexture: TextureReference?
    /// Roughness texture.
    public let roughnessTexture: TextureReference?
    /// Metallic texture.
    public let metallicTexture: TextureReference?
    /// Ambient occlusion texture.
    public let ambientOcclusionTexture: TextureReference?
    /// Packed occlusion/roughness/metallic texture.
    public let occlusionRoughnessMetallicTexture: TextureReference?
    /// Emission texture.
    public let emissionTexture: TextureReference?
    /// Baked-lighting layer 0, sampled by the secondary UV and composed onto the albedo.
    public let lightmapTexture: TextureReference?
    /// Additional baked-lighting layers (1…3), sampled by the same secondary UV as ``lightmapTexture``.
    public let lightmapLayerTextures: [TextureReference]
    /// Per-layer scalar weights for the baked-lighting stack (`x`=layer0 … `w`=layer3). Snapshotting
    /// this each frame is what makes an in-place weight mutation flow to the GPU without a material
    /// reassignment (no content-revision bump, no render-index rebuild).
    public let lightLayerWeights: SIMD4<Float>
    /// Number of active baked-lighting layers in `[0, `` MaterialUniforms.maximumLightLayerCount`` `]`;
    /// 0 when layer 0 is absent (lightmapping disabled).
    public let lightmapLayerCount: Int
    /// Height/displacement texture.
    public let displacementTexture: TextureReference?
    /// Optional dedicated alpha-cutout mask sampled from its red channel; `nil` means the cutout
    /// reads the base-colour texture's alpha. Only consulted when the surface has a positive
    /// ``SurfaceProperties/opacityThreshold``.
    public let opacityTexture: TextureReference?
    /// Optional subsurface mask sampled from its red channel, weighting
    /// ``SurfaceProperties/subsurface`` per texel; `nil` scatters uniformly. Only consulted when the
    /// surface has a positive subsurface amount.
    public let subsurfaceTexture: TextureReference?
    /// UV transform applied to texture lookups.
    public let uvTransform: MaterialUVTransform
    /// Scalar texture factors.
    public let textureFactors: MaterialTextureFactors
    /// Whether scene lights affect the material.
    public let lightingEnabled: Bool
    /// Whether vertex colours modulate the material.
    public let usesVertexColor: Bool
    /// Face culling mode.
    public let cullMode: MaterialCullMode
    /// How the raster path filters the maps.
    public let textureFiltering: MaterialTextureFiltering
    /// How the raster path lays the maps onto the surface.
    public let textureMapping: MaterialTextureMapping
    /// How rough the diffuse reflection is (0 is Lambert).
    public let diffuseRoughness: Float
    /// The linear mean of the diffuse map, where it is known.
    public let meanDiffuseColor: Vector3?

    /// Captures a live texture material.
    public init(material: TextureMaterial) {
        var texturePins = DynamicTextureFramePinRegistry()
        self.init(material: material, pinningWith: &texturePins)
    }

    /// Captures a live texture material using the owning raster frame's shared revision choice.
    init(
        material: TextureMaterial,
        pinningWith texturePins: inout DynamicTextureFramePinRegistry
    ) {
        self.surface = material.surface
        self.diffuseTexture = texturePins.pin(material.diffuseTexture)
        self.specularTexture = texturePins.pin(material.specularTexture)
        self.normalTexture = texturePins.pin(material.normalTexture)
        self.roughnessTexture = texturePins.pin(material.roughnessTexture)
        self.metallicTexture = texturePins.pin(material.metallicTexture)
        self.ambientOcclusionTexture = texturePins.pin(material.ambientOcclusionTexture)
        self.occlusionRoughnessMetallicTexture = texturePins.pin(
            material.occlusionRoughnessMetallicTexture)
        self.emissionTexture = texturePins.pin(material.emissionTexture)
        self.lightmapTexture = texturePins.pin(material.lightmapTexture)
        let resolvedLayers = material.resolvedLightLayers()
        self.lightmapLayerTextures = resolvedLayers.extraTextures.map {
            texturePins.pin($0)
        }
        self.lightLayerWeights = resolvedLayers.weights
        self.lightmapLayerCount = resolvedLayers.count
        self.displacementTexture = texturePins.pin(material.displacementTexture)
        self.opacityTexture = texturePins.pin(material.opacityTexture)
        self.subsurfaceTexture = texturePins.pin(material.subsurfaceTexture)
        self.uvTransform = material.uvTransform
        self.textureFactors = material.textureFactors
        self.lightingEnabled = material.lightingEnabled
        self.usesVertexColor = material.usesVertexColor
        self.cullMode = material.cullMode
        self.textureFiltering = material.textureFiltering
        self.textureMapping = material.textureMapping
        self.diffuseRoughness = material.diffuseRoughness
        self.meanDiffuseColor = material.meanDiffuseColor
    }

    /// Cache-key projection that preserves material equality while dropping frame-owned historical
    /// pixel arrays. Dynamic revisions travel separately in ``TextureReferenceContentKey``.
    var unpinnedIdentity: RenderTextureMaterialSnapshot {
        RenderTextureMaterialSnapshot(unpinnedIdentityOf: self)
    }

    private init(unpinnedIdentityOf snapshot: RenderTextureMaterialSnapshot) {
        self.surface = snapshot.surface
        self.diffuseTexture = snapshot.diffuseTexture?.unpinnedIdentity
        self.specularTexture = snapshot.specularTexture?.unpinnedIdentity
        self.normalTexture = snapshot.normalTexture?.unpinnedIdentity
        self.roughnessTexture = snapshot.roughnessTexture?.unpinnedIdentity
        self.metallicTexture = snapshot.metallicTexture?.unpinnedIdentity
        self.ambientOcclusionTexture = snapshot.ambientOcclusionTexture?.unpinnedIdentity
        self.occlusionRoughnessMetallicTexture =
            snapshot.occlusionRoughnessMetallicTexture?.unpinnedIdentity
        self.emissionTexture = snapshot.emissionTexture?.unpinnedIdentity
        self.lightmapTexture = snapshot.lightmapTexture?.unpinnedIdentity
        self.lightmapLayerTextures = snapshot.lightmapLayerTextures.map(\.unpinnedIdentity)
        self.lightLayerWeights = snapshot.lightLayerWeights
        self.lightmapLayerCount = snapshot.lightmapLayerCount
        self.displacementTexture = snapshot.displacementTexture?.unpinnedIdentity
        self.opacityTexture = snapshot.opacityTexture?.unpinnedIdentity
        self.subsurfaceTexture = snapshot.subsurfaceTexture?.unpinnedIdentity
        self.uvTransform = snapshot.uvTransform
        self.textureFactors = snapshot.textureFactors
        self.lightingEnabled = snapshot.lightingEnabled
        self.usesVertexColor = snapshot.usesVertexColor
        self.cullMode = snapshot.cullMode
        self.textureFiltering = snapshot.textureFiltering
        self.textureMapping = snapshot.textureMapping
        self.diffuseRoughness = snapshot.diffuseRoughness
        self.meanDiffuseColor = snapshot.meanDiffuseColor
    }
}

extension RenderMaterialSnapshot {
    /// Equality-equivalent material payload suitable for long-lived renderer keys.
    var unpinnedTextureIdentity: RenderMaterialSnapshot {
        switch self {
        case .texture(let texture):
            return .texture(texture.unpinnedIdentity)
        case .portalBackdrop(let backdrop):
            return .portalBackdrop(backdrop.unpinnedIdentity)
        case .basic(var basic) where basic.panel != nil:
            if let maps = basic.panel?.maps, !maps.isEmpty {
                basic.panel?.maps = maps.map(\.unpinnedIdentity)
            }
            return .basic(basic)
        case .basic, .grid, .fallback:
            return self
        }
    }
}
