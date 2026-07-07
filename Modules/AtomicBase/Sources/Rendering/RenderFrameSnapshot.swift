import Foundation
import simd

/// Stable key for a mesh resource already owned by the renderer's resource cache.
///
/// Unlike ``RenderGeometrySnapshot``, this key does not copy vertex or index data. A raster worker
/// can use it to look up or lazily upload the existing GPU resource for the current mesh version.
public struct RenderMeshResourceKey: Sendable, Hashable, Equatable {
    /// Stable mesh identity owned by the live ``Mesh``.
    public var meshID: UUID
    /// Mesh content version that must match the cached GPU resource.
    public var contentVersion: UInt64

    /// Creates a resource key for one mesh content version.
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
    /// Stable renderer object identity used by overlays, outlines, and visibility systems.
    public let objectID: RendererObjectID
    let visibilityObjectID: UInt64
    /// Node name captured for diagnostics and debug overlays.
    public let nodeName: String
    /// GPU resource cache key for the mesh used by this item.
    public let mesh: RenderMeshResourceKey
    /// Number of mesh vertices at snapshot time.
    public let vertexCount: Int
    /// Number of mesh triangles at snapshot time.
    public let triangleCount: Int
    /// Local-space mesh bounds when available.
    public let localBounds: AxisAlignedBoundingBox?
    /// World-space mesh bounds when available.
    public let worldBounds: AxisAlignedBoundingBox?
    /// Object-to-world transform matrix.
    public let worldMatrix: Matrix4x4
    /// Normal transform matrix derived from ``worldMatrix``.
    public let normalMatrix: simd_float3x3
    /// Stable traversal order for deterministic sorting and tie-breaking.
    public let traversalIndex: Int
    /// Render layer this item belongs to.
    public let renderLayer: MeshRenderLayer
    /// Whether this item opts out of the scene clip plane (see ``MeshComponent/ignoresClipPlane``).
    public let ignoresClipPlane: Bool
    /// Value-type material snapshot consumed by the raster path.
    public let material: RasterMaterialSnapshot

    /// Captures one live ``RenderItem`` into a worker-safe value.
    @MainActor
    public init(item: RenderItem) {
        self.objectID = RendererObjectID(node: item.node)
        self.visibilityObjectID = item.node.visibilityID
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
        self.ignoresClipPlane = item.ignoresClipPlane
        self.material = RasterMaterialSnapshot(material: item.material)
    }
}

/// `Sendable`, value-type snapshot of a material for live raster rendering.
///
/// Raster snapshots preserve material features that the realtime shader supports, including portal
/// backdrop layers. This is intentionally separate from ``RenderMaterialSnapshot``, which is tuned
/// for non-raster preview/RT paths and can use simpler fallbacks.
public enum RasterMaterialSnapshot: Sendable, Equatable {
    /// Snapshot of a ``BasicMaterial``.
    case basic(RenderBasicMaterialSnapshot)
    /// Snapshot of a ``GridMaterial``.
    case grid(RenderGridMaterialSnapshot)
    /// Snapshot of a ``TextureMaterial``.
    case texture(RenderTextureMaterialSnapshot)
    /// Snapshot of a ``PortalBackdropMaterial``.
    case portalBackdrop(RasterPortalBackdropMaterialSnapshot)
    /// Snapshot of a ``ShaderMaterial``. The raster path uses the custom shader only when the Metal
    /// renderer has a matching registered shader definition; otherwise it binds the fallback surface.
    case shader(RasterShaderMaterialSnapshot)
    /// Conservative fallback for unsupported or missing material types.
    case fallback(cullMode: MaterialCullMode)

    /// Cull mode the raster pipeline should use for this material.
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
        case .shader(let material):
            return material.cullMode
        case .fallback(let cullMode):
            return cullMode
        }
    }

    /// Transmission value used by realtime transparent sorting and raster shading.
    public var rasterTransmission: Float {
        switch self {
        case .basic(let material):
            return material.surface.transmission
        case .grid(let material):
            return material.surface.transmission
        case .texture(let material):
            return material.surface.transmission
        case .shader(let material):
            return material.rasterTransmission
        case .portalBackdrop, .fallback:
            return 0
        }
    }

    /// Captures supported runtime material types into raster-safe value data.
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
        case let material as ShaderMaterial:
            self = .shader(RasterShaderMaterialSnapshot(material: material))
        case .some(let material):
            self = .fallback(cullMode: material.cullMode)
        case nil:
            self = .fallback(cullMode: .back)
        }
    }
}

/// Realtime raster value snapshot of ``ShaderMaterial``.
public struct RasterShaderMaterialSnapshot: Sendable, Equatable {
    /// Stable ID looked up in the Metal renderer's shader-material registry.
    public let shaderID: String
    /// Fixed user parameter block uploaded to the fragment function.
    public let parameters: ShaderMaterialParameters
    /// Custom textures, capped to ``ShaderMaterial/maximumTextureCount``.
    public let textures: [TextureReference]
    /// Standard fallback material used when the shader is not registered or when another render path
    /// cannot execute custom raster code.
    public let fallback: RenderBasicMaterialSnapshot
    /// Raster blending policy used when a registered shader fragment is available.
    public let rasterBlendMode: ShaderMaterialRasterBlendMode
    /// Face culling mode.
    public let cullMode: MaterialCullMode
    /// Opt-in reduced-resolution + temporal reconstruction for this material's raster draw. `nil`
    /// renders at full native resolution, unchanged.
    public let reducedResolution: RendererReducedResolutionSettings?

    /// Captures a live shader material.
    public init(material: ShaderMaterial) {
        self.init(
            shaderID: material.shaderID,
            parameters: material.parameters,
            textures: material.textures,
            fallback: RenderBasicMaterialSnapshot(shaderFallback: material),
            rasterBlendMode: material.rasterBlendMode,
            cullMode: material.cullMode,
            reducedResolution: material.reducedResolution
        )
    }

    /// Creates a shader material snapshot directly from value data.
    public init(
        shaderID: String,
        parameters: ShaderMaterialParameters = ShaderMaterialParameters(),
        textures: [TextureReference] = [],
        fallback: RenderBasicMaterialSnapshot = RenderBasicMaterialSnapshot(surface: SurfaceProperties()),
        rasterBlendMode: ShaderMaterialRasterBlendMode = .fallbackSurface,
        cullMode: MaterialCullMode = .back,
        reducedResolution: RendererReducedResolutionSettings? = nil
    ) {
        self.shaderID = shaderID
        self.parameters = parameters
        self.textures = Array(textures.prefix(ShaderMaterial.maximumTextureCount))
        self.fallback = fallback
        self.rasterBlendMode = rasterBlendMode
        self.cullMode = cullMode
        self.reducedResolution = reducedResolution
    }

    var rasterTransmission: Float {
        switch rasterBlendMode {
        case .fallbackSurface:
            return fallback.surface.transmission
        case .opaque:
            return 0
        case .alphaBlend:
            return 1
        }
    }
}

/// Realtime raster value snapshot of ``PortalBackdropMaterial``.
public struct RasterPortalBackdropMaterialSnapshot: Sendable, Equatable {
    /// Ordered portal backdrop layers, capped to ``PortalBackdropMaterial/maximumLayerCount``.
    public let layers: [PortalBackdropLayer]
    /// Projection mode used by backdrop sampling.
    public let projection: PortalBackdropProjection
    /// Depth policy used when rendering the portal backdrop.
    public let depthBehavior: PortalBackdropDepthBehavior
    /// Fallback colour used when no layer samples.
    public let fallbackColor: Vector3
    /// Encoding of ``fallbackColor`` and layer colour interpretation.
    public let colorEncoding: ColorEncoding
    /// Cull mode used for the portal surface.
    public let cullMode: MaterialCullMode

    /// Captures a live portal backdrop material.
    public init(material: PortalBackdropMaterial) {
        self.layers = Array(material.layers.prefix(PortalBackdropMaterial.maximumLayerCount))
        self.projection = material.projection
        self.depthBehavior = material.depthBehavior
        self.fallbackColor = material.fallbackColor
        self.colorEncoding = material.colorEncoding
        self.cullMode = material.cullMode
    }

    /// Creates a portal backdrop snapshot directly from value data.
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
    /// Debug view mode to encode for this frame.
    public var debugViewMode: RendererDebugViewMode
    /// Exposure multiplier applied during tone mapping.
    public var exposure: Float
    /// Tone mapper selected for this frame.
    public var toneMappingMode: RendererToneMappingMode
    /// Fog settings captured for this frame.
    public var fog: RendererFogSettings
    /// Volumetric settings captured for this frame.
    public var volumetric: RendererVolumetricSettings
    /// Atmosphere settings captured for this frame.
    public var atmosphere: RendererAtmosphereSettings
    /// Light-source visual settings captured for this frame.
    public var lightVisual: RendererLightVisualSettings
    /// Bloom settings captured for this frame.
    public var bloom: RendererBloomSettings
    /// Colour grading settings captured for this frame.
    public var colorGrading: RendererColorGradeSettings
    /// Ambient occlusion settings captured for this frame.
    public var ambientOcclusion: RendererAmbientOcclusionSettings
    /// Specular anti-aliasing settings captured for this frame.
    public var specularAntialiasing: RendererSpecularAntialiasingSettings
    /// Raster global-illumination settings captured for this frame (screen-space GI).
    public var globalIllumination: RendererGlobalIlluminationSettings
    /// Foreground mesh layer settings captured for this frame.
    public var foregroundLayer: RendererForegroundLayerSettings
    /// Shadow settings captured for this frame.
    public var shadowSettings: RendererShadowSettings
    /// Optional viewport grid settings for editor/diagnostic rendering.
    public var viewportGrid: RendererViewportGridSettings?
    /// Optional viewport overlay settings for editor chrome rendering.
    public var viewportOverlays: RendererViewportOverlaySettings?
    /// Optional manipulation-handle set for editor chrome rendering (see ``HandleSet``).
    public var handles: HandleSet?
    /// Optional object outline settings for selection rendering.
    public var objectOutlines: RendererObjectOutlineSettings?
    /// Whether the raster path should force wireframe rendering.
    public var isWireframeModeEnabled: Bool

    /// Creates a sanitized settings snapshot for one frame.
    public init(
        debugViewMode: RendererDebugViewMode = .shaded,
        exposure: Float = 1,
        toneMappingMode: RendererToneMappingMode = .acesApproximation,
        fog: RendererFogSettings = RendererFogSettings(),
        volumetric: RendererVolumetricSettings = RendererVolumetricSettings(),
        atmosphere: RendererAtmosphereSettings = RendererAtmosphereSettings(),
        lightVisual: RendererLightVisualSettings = RendererLightVisualSettings(),
        bloom: RendererBloomSettings = RendererBloomSettings(),
        colorGrading: RendererColorGradeSettings = RendererColorGradeSettings(),
        ambientOcclusion: RendererAmbientOcclusionSettings = RendererAmbientOcclusionSettings(),
        specularAntialiasing: RendererSpecularAntialiasingSettings = RendererSpecularAntialiasingSettings(),
        globalIllumination: RendererGlobalIlluminationSettings = RendererGlobalIlluminationSettings(),
        foregroundLayer: RendererForegroundLayerSettings = RendererForegroundLayerSettings(),
        shadowSettings: RendererShadowSettings = RendererShadowSettings(),
        viewportGrid: RendererViewportGridSettings? = nil,
        viewportOverlays: RendererViewportOverlaySettings? = nil,
        handles: HandleSet? = nil,
        objectOutlines: RendererObjectOutlineSettings? = nil,
        isWireframeModeEnabled: Bool = false
    ) {
        self.debugViewMode = debugViewMode
        self.exposure = exposure.isFinite ? max(0, exposure) : 1
        self.toneMappingMode = toneMappingMode
        self.fog = fog.sanitized()
        self.volumetric = volumetric.sanitized()
        self.atmosphere = atmosphere.sanitized()
        self.lightVisual = lightVisual.sanitized()
        self.bloom = bloom.sanitized()
        self.colorGrading = colorGrading.sanitized()
        self.ambientOcclusion = ambientOcclusion.sanitized()
        self.specularAntialiasing = specularAntialiasing.sanitized()
        self.globalIllumination = globalIllumination.sanitized()
        self.foregroundLayer = foregroundLayer
        self.shadowSettings = shadowSettings
        self.viewportGrid = viewportGrid
        self.viewportOverlays = viewportOverlays
        self.handles = handles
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
    /// Drawable width in pixels, clamped to at least one.
    public var width: Int
    /// Drawable height in pixels, clamped to at least one.
    public var height: Int
    /// MSAA sample count, clamped to at least one.
    public var sampleCount: Int
    /// Raw ``MTLPixelFormat`` value for the colour target.
    public var colorPixelFormatRawValue: UInt
    /// Raw ``MTLPixelFormat`` value for the depth/stencil target, when present.
    public var depthStencilPixelFormatRawValue: UInt?

    /// Creates a render target snapshot from value-only target metadata.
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
    /// Camera matrices and projection data captured for this frame.
    public let camera: RenderCameraSnapshot
    /// Renderer settings captured for this frame.
    public let settings: RenderFrameSettingsSnapshot
    /// Render target metadata captured for this frame.
    public let target: RenderFrameTargetSnapshot
    /// Scene time value captured for this frame.
    public let time: Float
    /// Visible main-pass items to render.
    public let visibleItems: [RasterRenderItemSnapshot]
    /// Items that may cast shadows for this frame.
    public let shadowItems: [RasterRenderItemSnapshot]
    /// Lights visible to the renderer for this frame.
    public let lights: [RenderLight]
    /// Camera-facing particle/billboard batches captured for this frame.
    public let particleBatches: [ParticleBatchSnapshot]
    /// Scene environment captured for this frame.
    public let environment: SceneEnvironment
    /// Ambient light fallback captured for this frame.
    public let ambientLight: Vector3
    /// Section-cut clip plane captured for this frame (`nil` when the scene has no cut). Threaded so
    /// off-main raster workers apply the same cut, and carried for future RT adoption.
    public let clipPlane: ClipPlane?
    /// Cap fill material captured for this frame, applied to sliced closed meshes when ``clipPlane``
    /// is set.
    public let clipCapMaterial: ClipCapMaterial
    /// Sanitized volumetric settings captured for this frame.
    public let volumetric: RendererVolumetricSettings
    /// Number of scene nodes visited while collecting this frame.
    public let visitedNodeCount: Int
    /// Number of meshes culled before snapshot creation.
    public let culledMeshCount: Int
    /// Total scene vertex count reported by collection.
    public let sceneVertexCount: Int
    /// Total scene triangle count reported by collection.
    public let sceneTriangleCount: Int

    /// Captures one render submission into a worker-safe frame snapshot.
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
        self.particleBatches = submission.particleBatches
        self.environment = submission.environment
        self.ambientLight = submission.ambientLight
        self.clipPlane = submission.clipPlane
        self.clipCapMaterial = submission.clipCapMaterial
        self.volumetric = self.settings.volumetric
        self.visitedNodeCount = submission.visitedNodeCount
        self.culledMeshCount = submission.culledMeshCount
        self.sceneVertexCount = submission.sceneVertexCount
        self.sceneTriangleCount = submission.sceneTriangleCount
    }

    /// Collects a scene and captures the resulting worker-safe frame snapshot.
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
