import Foundation
import simd

/// How ``SceneRenderCollector`` orders the visible render items it produces.
public enum RenderItemSortMode: Sendable, Equatable {
    /// Keep scene-traversal order (back-to-front authoring order).
    case sceneTraversal
    /// Group by render state (layer, cull mode, material, mesh) to minimize GPU state changes.
    case byRenderState
}

/// Packed render-state sort key: a 128-bit value compared as `(hi, lo)`, so each comparison during
/// sorting is two integer compares instead of walking six fields (one an `ObjectIdentifier`, one a
/// 128-bit mesh id). Field priority, high to low: render layer, cull mode, material kind, material,
/// mesh, traversal index. Material and mesh are dense per-frame slots assigned by the collector,
/// which preserves batching (same material/mesh adjacent) without storing identities in the key.
struct RenderItemSortKey: Equatable, Comparable {
    /// `renderLayer(16) | cullRank(8) | materialKindRank(8) | materialSlot(32)`
    var hi: UInt64
    /// `meshSlot(32) | traversalIndex(32)`
    var lo: UInt64

    static let zero = RenderItemSortKey(hi: 0, lo: 0)

    static func < (lhs: RenderItemSortKey, rhs: RenderItemSortKey) -> Bool {
        if lhs.hi != rhs.hi {
            return lhs.hi < rhs.hi
        }
        return lhs.lo < rhs.lo
    }

    static func packed(
        renderLayerRank: Int,
        cullRank: Int,
        materialKindRank: Int,
        materialSlot: UInt32,
        meshSlot: UInt32,
        traversalIndex: Int
    ) -> RenderItemSortKey {
        let hi = (UInt64(UInt16(truncatingIfNeeded: renderLayerRank)) << 48)
            | (UInt64(UInt8(truncatingIfNeeded: cullRank)) << 40)
            | (UInt64(UInt8(truncatingIfNeeded: materialKindRank)) << 32)
            | UInt64(materialSlot)
        let lo = (UInt64(meshSlot) << 32) | UInt64(UInt32(truncatingIfNeeded: traversalIndex))
        return RenderItemSortKey(hi: hi, lo: lo)
    }

    /// The same key with a different collected-order tiebreak, keeping every render-state field.
    ///
    /// Lets a caller that derived the render-state half once (per scene content) stamp the per-frame
    /// visible-order tiebreak on without re-reading the material or mesh.
    func withTraversalIndex(_ traversalIndex: Int) -> RenderItemSortKey {
        RenderItemSortKey(
            hi: hi,
            lo: (lo & ~UInt64(UInt32.max)) | UInt64(UInt32(truncatingIfNeeded: traversalIndex))
        )
    }

    static func traversal(renderLayer: MeshRenderLayer, traversalIndex: Int) -> RenderItemSortKey {
        packed(renderLayerRank: renderLayer.rawValue, cullRank: 0, materialKindRank: 0,
               materialSlot: 0, meshSlot: 0, traversalIndex: traversalIndex)
    }
}

/// One renderable mesh captured for a frame: the source node plus its resolved transforms,
/// bounds, and material. Snapshotting these into a flat array decouples the renderer from
/// scene-graph traversal.
public struct RenderItem {
    /// The source node (kept for identity, e.g. selection); transforms below are snapshotted.
    public var node: Node
    /// Geometry to draw.
    public var mesh: Mesh
    /// Surface material, or `nil` for the renderer default.
    public var material: (any Material)?
    /// Cached world transform at capture time.
    public var worldMatrix: Matrix4x4
    /// Cached world normal matrix at capture time.
    public var normalMatrix: simd_float3x3
    /// World-space bounds, or `nil` if the mesh has none (used for frustum culling).
    public var worldBounds: AxisAlignedBoundingBox?
    /// Position in the collected order; the final tiebreaker for render-state sorting.
    public var traversalIndex: Int
    /// Draw-order bucket.
    public var renderLayer: MeshRenderLayer
    /// Whether this mesh opts out of the scene clip plane (see ``MeshComponent/ignoresClipPlane``).
    public var ignoresClipPlane: Bool
    /// Rasterizer depth offset for the camera's depth passes (see ``MeshComponent/depthBias``).
    public var depthBias: MeshDepthBias
    /// The lights this mesh receives (see ``MeshComponent/lightingChannels``).
    public var lightingChannels: LightingChannels = .all
    /// Whether the camera never sees this mesh while light still does: a shadow-only mesh
    /// (``MeshComponent/isShadowOnly``). Ray tracing keeps it in the scene for shadows and bounces;
    /// the path tracer's camera rays pass through it.
    public var isHiddenFromCamera = false
    /// Raster shadow visibility is independent of membership in the shared traced scene.
    var castsRasterShadows = true
    /// Dense identity of the resolved material within this collector invocation (0 means no
    /// material). Kept outside the packed sort key so the raster snapshot can build exact instance
    /// compatibility keys without retaining the live material object.
    var materialIdentitySlot: UInt32
    /// Dense identity of this item's mesh within the collector invocation. Lets a raster pass resolve
    /// each mesh's GPU buffers once per frame into a slot-indexed array instead of hashing the mesh
    /// key into the resource cache on every draw. Only the collector assigns a real slot; manually
    /// created items keep `0` and must not be fed to a slot-indexed draw path.
    var meshIdentitySlot: UInt32
    /// Explicit opt-in for automatic instance batching. Publicly/manual-created items default to
    /// `false`; only the collector turns this on after resolving all render-state metadata.
    var isInstanceBatchEligible: Bool
    /// Precomputed render-state sort key, compared during sorting to avoid per-comparison work.
    var renderSortKey: RenderItemSortKey
    /// For one cluster of an ``InstanceSetComponent``: the set's world-space instances. ``worldMatrix``
    /// and ``normalMatrix`` are then the set node's and ``worldBounds`` covers the cluster;
    /// ``instanceRange`` selects the cluster's instances. `nil` for an ordinary mesh.
    var instances: RenderInstanceBlock?
    /// The cluster's range in ``instances`` (`0..<1` for an ordinary mesh).
    var instanceRange: Range<Int> = 0..<1
    /// The cluster's index within its set, folded into its visibility identity.
    var instanceCluster: Int = 0
    /// Distinguishes the items one instance set produces (its clusters, or its instances when they
    /// are drawn one by one) in per-object visibility bookkeeping, which needs one identity per
    /// item. 0 for an ordinary mesh.
    var visibilitySalt: UInt64 = 0

    /// Number of mesh copies this item draws.
    var instanceCount: Int { instances == nil ? 1 : instanceRange.count }

    /// World and normal matrices of every copy this item draws (its own for an ordinary mesh).
    var copyTransforms: [(world: Matrix4x4, normal: simd_float3x3)] {
        guard let block = instances else { return [(worldMatrix, normalMatrix)] }
        return instanceRange.map { (block.worldMatrices[$0], block.normalMatrices[$0]) }
    }

    /// One ordinary item per instance of an instance-set cluster, each at the instance's world
    /// transform with its own bounds; `[self]` for an ordinary item.
    func expandedInstances() -> [RenderItem] {
        guard instances != nil else { return [self] }
        var copies: [RenderItem] = []
        copies.reserveCapacity(instanceRange.count)
        forEachExpandedInstance { copies.append($0) }
        return copies
    }

    /// Calls `body` with each instance of an instance-set cluster as an ordinary item, as
    /// ``expandedInstances()`` returns them, without building the array. Instance bounds come from
    /// the block, which computes them once.
    func forEachExpandedInstance(_ body: (RenderItem) -> Void) {
        guard let block = instances else { return body(self) }
        let bounds = block.instanceWorldBounds(local: mesh.bounds)
        var copy = self
        copy.instances = nil
        copy.instanceRange = 0..<1
        for index in instanceRange {
            copy.worldMatrix = block.worldMatrices[index]
            copy.normalMatrix = block.normalMatrices[index]
            copy.worldBounds = bounds[index]
            copy.visibilitySalt = (1 << 23) | UInt64(index)
            body(copy)
        }
    }

    /// Creates a render item snapshot.
    public init(
        node: Node,
        mesh: Mesh,
        material: (any Material)?,
        worldMatrix: Matrix4x4,
        normalMatrix: simd_float3x3,
        worldBounds: AxisAlignedBoundingBox?,
        traversalIndex: Int = 0,
        renderLayer: MeshRenderLayer = .main,
        ignoresClipPlane: Bool = false,
        depthBias: MeshDepthBias = .none
    ) {
        self.node = node
        self.mesh = mesh
        self.material = material
        self.worldMatrix = worldMatrix
        self.normalMatrix = normalMatrix
        self.worldBounds = worldBounds
        self.traversalIndex = traversalIndex
        self.renderLayer = renderLayer
        self.ignoresClipPlane = ignoresClipPlane
        self.depthBias = depthBias
        self.materialIdentitySlot = 0
        self.meshIdentitySlot = 0
        self.isInstanceBatchEligible = false
        self.renderSortKey = .traversal(renderLayer: renderLayer, traversalIndex: traversalIndex)
    }
}

/// A light captured for a frame, with its world-space position and direction resolved from the
/// owning node. A renderer-agnostic value snapshot of a ``LightComponent``.
public struct RenderLight: Sendable, Equatable {
    /// Light kind.
    public var type: LightType
    /// World-space light position.
    public var position: Vector3
    /// World-space light direction, meaningful for directional and spot lights.
    public var direction: Vector3
    /// Linear RGB light color.
    public var color: Vector3
    /// Light intensity already converted to renderer units.
    public var intensity: Float
    /// Influence range for finite lights.
    public var range: Float
    /// Distance-falloff curve over ``range`` for point/spot lights. Mirrors
    /// ``LightComponent/distanceFalloff``.
    public var distanceFalloff: LightDistanceFalloff
    /// Source radius used by soft-shadow and RT approximations.
    public var sourceRadius: Float
    /// Whether this light requests shadow rendering.
    public var castsShadows: Bool
    /// How this light computes its shadow (rasterized map vs. hardware ray-traced). Mirrors
    /// ``LightComponent/shadowTechnique``.
    public var shadowTechnique: LightShadowTechnique
    /// Directional source-disk angular radius in radians for ray-traced soft shadows. Mirrors
    /// ``LightComponent/angularRadius``.
    public var angularRadius: Float
    /// Whether this light contributes to participating media when renderer volumetrics are enabled.
    public var participatesInVolumetrics: Bool
    /// Per-light multiplier for volumetric injection.
    public var volumetricMultiplier: Float
    /// Spot cone half-angles in radians (only meaningful for `.spot`).
    public var innerConeAngle: Float
    /// Outer spot cone half-angle in radians.
    public var outerConeAngle: Float
    /// Rect width in meters along ``areaTangent`` (only meaningful for `.area`).
    public var areaWidth: Float
    /// Rect height in meters along the axis `direction × areaTangent` (only meaningful for `.area`).
    public var areaHeight: Float
    /// World-space unit axis the rect's width spans (the owning node's right axis; only meaningful
    /// for `.area`). Together with ``direction`` (the emitting normal) it fixes the rect's
    /// orientation.
    public var areaTangent: Vector3
    /// Whether an `.area` rect emits from both faces (mirrors ``LightComponent/isTwoSided``).
    public var isTwoSided: Bool
    /// The meshes this light reaches (mirrors ``LightComponent/lightingChannels``).
    public var lightingChannels: LightingChannels = .all
    /// The shade round a point light (mirrors ``LightComponent/shade``), along ``shadeAxis``.
    public var shade: LightShade?
    /// World-space unit axis of ``shade``: the light node's up axis.
    public var shadeAxis = Vector3(0, 1, 0)
    /// Stable identity of the light's source node, used as a key for per-light shadow-map caching.
    /// `nil` for lights with no backing node (such lights are never shadow-cached).
    public var nodeID: ObjectIdentifier?

    /// Creates a renderer-facing light snapshot.
    /// Creates a scene render collector.
    public init(
        type: LightType,
        position: Vector3,
        direction: Vector3,
        color: Vector3,
        intensity: Float,
        range: Float,
        distanceFalloff: LightDistanceFalloff = .smooth,
        sourceRadius: Float = LightComponent.defaultSourceRadius,
        castsShadows: Bool = false,
        shadowTechnique: LightShadowTechnique = .shadowMap,
        angularRadius: Float = 0,
        participatesInVolumetrics: Bool = true,
        volumetricMultiplier: Float = 1,
        innerConeAngle: Float = LightComponent.defaultInnerConeAngle,
        outerConeAngle: Float = LightComponent.defaultOuterConeAngle,
        areaWidth: Float = LightComponent.defaultAreaExtent,
        areaHeight: Float = LightComponent.defaultAreaExtent,
        areaTangent: Vector3 = Vector3(1, 0, 0),
        isTwoSided: Bool = false,
        nodeID: ObjectIdentifier? = nil
    ) {
        self.type = type
        self.position = position
        self.direction = direction
        self.color = color
        self.intensity = intensity
        self.range = range
        self.distanceFalloff = distanceFalloff
        self.sourceRadius = max(0, sourceRadius)
        self.castsShadows = castsShadows
        self.shadowTechnique = shadowTechnique
        self.angularRadius = max(0, angularRadius)
        self.participatesInVolumetrics = participatesInVolumetrics
        self.volumetricMultiplier = max(0, volumetricMultiplier)
        self.innerConeAngle = innerConeAngle
        self.outerConeAngle = outerConeAngle
        self.areaWidth = max(0, areaWidth)
        self.areaHeight = max(0, areaHeight)
        self.areaTangent = areaTangent
        self.isTwoSided = isTwoSided
        self.nodeID = nodeID
    }
}

/// Immutable identity token for one collector geometry build. Retaining the token in snapshots
/// prevents identity reuse and distinguishes interleaved consumers of the same collector.
final class CollectedGeometryIdentity: Sendable {}

/// The per-frame result of ``SceneRenderCollector/collect(scene:camera:)``: a flat, renderer-ready
/// snapshot of everything to draw plus scene statistics.
///
/// - Important: The collector reuses its backing storage across frames, so the returned value
///   shares buffers (copy-on-write). Consume it within the frame; retaining it past the next
///   `collect` forces a copy and defeats the pooling.
public struct SceneRenderSubmission {
    var geometryIdentity: CollectedGeometryIdentity? = nil
    /// Collector-owned unique bindings. `nil` for manually assembled submissions, which cannot
    /// prove material-store compatibility and therefore always take a fresh snapshot.
    var materialBindings: [(slot: UInt32, material: any Material)]? = nil

    /// Mesh items before camera-frustum culling that contribute to non-raster scene geometry.
    /// Realtime raster paths normally use `renderItems`; ray/path tracing snapshots need this full
    /// set because secondary rays can hit geometry outside the current camera frustum. Foreground
    /// meshes opt out by default via ``MeshComponent/contributesToPathTracing``.
    public var sceneItems: [RenderItem]
    /// Visible mesh items after frustum culling, ordered per ``RenderItemSortMode``.
    public var renderItems: [RenderItem]
    /// Shadow-casting subset of ``sceneItems`` (excludes meshes with `castsShadows == false`).
    public var shadowItems: [RenderItem]
    /// Direct lights (point/directional/spot), capped at the collector's `maxLights` after
    /// camera-relative importance selection.
    public var lights: [RenderLight]
    /// Budget slots that changed hands this selection: the symmetric difference between this frame's
    /// kept light set and the previous one. `0` on a scene under budget, and `0` for a camera dolly
    /// through an over-budget scene whose lights did not change — selection hysteresis exists so that
    /// motion alone never re-ranks the kept set (see
    /// ``SceneRenderCollector/lightSelectionTakeoverRatio``). A persistently non-zero value while
    /// nothing enters or leaves the scene means the set is churning, which reads on screen as flicker.
    public var lightSelectionChangeCount: Int = 0
    /// Scene lights the collector dropped this frame because ``lights`` hit the renderer's budget.
    /// `0` when every light was submitted. The selection is renderer-owned and documented (importance by
    /// power and camera distance, directional first), so a host never has to rank lights itself — but the
    /// drop must never be silent, or "the scene is dark" is indistinguishable from "the renderer discarded
    /// my lights".
    public var droppedLightCount: Int = 0
    /// Camera-facing particle/billboard batches captured from ``ParticleSource`` components.
    public var particleBatches: [ParticleBatchSnapshot]
    /// Environment captured from the scene.
    public var environment: SceneEnvironment
    /// Ambient light captured from the scene or collector default.
    public var ambientLight: Vector3
    /// Section-cut clip plane captured from the scene (`nil` when the scene has no cut).
    public var clipPlane: ClipPlane?
    /// Cap fill material captured from the scene, applied to sliced closed meshes when ``clipPlane``
    /// is set.
    public var clipCapMaterial: ClipCapMaterial
    /// Mesh identifiers referenced by this submission, used to prune GPU caches.
    public var activeMeshIDs: Set<UUID>
    /// Exact collector-owned generation residency; nil for manually assembled submissions.
    var activeMeshResourceKeys: Set<RenderMeshResourceKey>? = nil
    /// Current material and particle texture residency, refreshed even on a geometry cache hit.
    /// Used to prune texture caches, including in-place removal of the last material reference.
    public var activeTextureReferences: Set<TextureReference>
    /// Number of nodes visited while collecting this submission.
    public var visitedNodeCount: Int
    /// Number of mesh items rejected by camera frustum culling.
    public var culledMeshCount: Int
    /// Spatial-index entries re-snapshotted this collect after transform, mesh generation or padding
    /// changes. `0` on a static frame or when the graph-walk path is used. Counts refreshed entries,
    /// not all entries inspected by the incremental scan.
    public var indexEntriesUpdated: Int
    /// Full flat-index rebuilds this collect (`0` or `1`) after a content change.
    /// `0` on a transform-only or static frame once the index is warm.
    public var indexRebuildCount: Int
    /// Compatibility counter for object-BVH refits. The persistent flat index performs none and
    /// reports `0`; transform, mesh and padding deltas update entry bounds directly.
    public var indexRefitCount: Int
    /// Total vertex count in the collected scene.
    public var sceneVertexCount: Int
    /// Total triangle count in the collected scene.
    public var sceneTriangleCount: Int
    // Measurement-only split of a cache-missing collect, consumed by the dynamic-scene attribution
    // harness. Internal: diagnostic stopwatches, not a host contract. Both stay at their previous
    // value on a cache hit (no collect ran), so read them only alongside a miss.
    /// Seconds spent building the per-entry render items (cull test, item construction, bookkeeping).
    var collectItemsSeconds: Double = 0
    /// Seconds spent in the render-state sort of the visible items.
    var collectSortSeconds: Double = 0

    /// Creates a render submission value.
    public init(
        sceneItems: [RenderItem] = [],
        renderItems: [RenderItem] = [],
        shadowItems: [RenderItem] = [],
        lights: [RenderLight] = [],
        particleBatches: [ParticleBatchSnapshot] = [],
        environment: SceneEnvironment = SceneEnvironment(),
        ambientLight: Vector3 = Vector3(0.08, 0.08, 0.08),
        clipPlane: ClipPlane? = nil,
        clipCapMaterial: ClipCapMaterial = .default,
        activeMeshIDs: Set<UUID> = [],
        activeTextureReferences: Set<TextureReference> = [],
        visitedNodeCount: Int = 0,
        culledMeshCount: Int = 0,
        indexEntriesUpdated: Int = 0,
        indexRebuildCount: Int = 0,
        indexRefitCount: Int = 0,
        sceneVertexCount: Int = 0,
        sceneTriangleCount: Int = 0
    ) {
        self.sceneItems = sceneItems
        self.renderItems = renderItems
        self.shadowItems = shadowItems
        self.lights = lights
        self.particleBatches = particleBatches
        self.environment = environment
        self.ambientLight = ambientLight
        self.clipPlane = clipPlane
        self.clipCapMaterial = clipCapMaterial
        self.activeMeshIDs = activeMeshIDs
        self.activeTextureReferences = activeTextureReferences
        self.visitedNodeCount = visitedNodeCount
        self.culledMeshCount = culledMeshCount
        self.indexEntriesUpdated = indexEntriesUpdated
        self.indexRebuildCount = indexRebuildCount
        self.indexRefitCount = indexRefitCount
        self.sceneVertexCount = sceneVertexCount
        self.sceneTriangleCount = sceneTriangleCount
    }

    mutating func reset(
        environment: SceneEnvironment,
        ambientLight: Vector3,
        clipPlane: ClipPlane?,
        clipCapMaterial: ClipCapMaterial
    ) {
        sceneItems.removeAll(keepingCapacity: true)
        renderItems.removeAll(keepingCapacity: true)
        shadowItems.removeAll(keepingCapacity: true)
        lights.removeAll(keepingCapacity: true)
        particleBatches.removeAll(keepingCapacity: true)
        activeMeshIDs.removeAll(keepingCapacity: true)
        if activeMeshResourceKeys == nil { activeMeshResourceKeys = [] }
        else { activeMeshResourceKeys?.removeAll(keepingCapacity: true) }
        activeTextureReferences.removeAll(keepingCapacity: true)
        self.environment = environment
        self.ambientLight = ambientLight
        self.clipPlane = clipPlane
        self.clipCapMaterial = clipCapMaterial
        visitedNodeCount = 0
        culledMeshCount = 0
        indexEntriesUpdated = 0
        indexRebuildCount = 0
        indexRefitCount = 0
        sceneVertexCount = 0
        sceneTriangleCount = 0
    }
}

/// Walks a ``Scene`` once per frame and flattens it into a ``SceneRenderSubmission`` (visible
/// items, shadow casters, lights, environment, and stats), applying frustum culling and
/// render-state sorting. Reuses its buffers across frames — see ``SceneRenderSubmission``.
@MainActor
public final class SceneRenderCollector {
    /// Maximum number of direct lights captured per frame; when more finite/directional lights are
    /// visible, the collector keeps the most camera-relevant candidates instead of the first traversal
    /// entries.
    public var maxLights: Int
    /// When true, point/spot lights whose influence range does not intersect the camera frustum are
    /// dropped during collection (they cannot affect any visible pixel). Directional lights are kept.
    /// This also removes their downstream shadow-map work. Default off.
    public var cullsLightsOutsideFrustum = false
    /// When true, `collect` drives per-frame work from a persistent ``SceneRenderIndex`` (rebuilt only
    /// when scene content changes) instead of walking the scene graph every frame. Output is identical
    /// to the graph walk (it reuses `collectMesh`/`collectLight` over the same nodes in the same
    /// order); only `visitedNodeCount` differs. Default off.
    public var useSpatialIndex = false
    /// Test/diagnostic switch forwarded to the persistent ``SceneRenderIndex``: when `false`, a
    /// transform-only frame rebuilds the whole index instead of taking the incremental entry-update
    /// path. Used only for the same-session A/B in `ScaleBaselineTests`; production stays `true`.
    var incrementalIndexUpdatesEnabled: Bool {
        get { sceneRenderIndex.incrementalUpdatesEnabled }
        set { sceneRenderIndex.incrementalUpdatesEnabled = newValue }
    }
    /// When false, skip building `sceneItems` (the full pre-cull scene set). Only the path-tracer
    /// snapshot consumes `sceneItems`; the realtime raster path draws from `renderItems`,
    /// so building ~all meshes into `sceneItems` every realtime frame is pure ARC/alloc waste. Default
    /// true to preserve behavior; the renderer sets it false for the realtime raster path.
    public var collectsSceneItems = true
    /// Monotonic per-collect mesh index used as the stable base `traversalIndex` (decoupled from the
    /// `sceneItems` array so it stays consistent whether or not `sceneItems` is built).
    private var meshCollectionIndex = 0
    /// Ambient term used when the scene's environment doesn't specify one.
    public var defaultAmbientLight: Vector3
    /// How ``renderItems`` are ordered (see ``RenderItemSortMode``).
    public var renderItemSortMode: RenderItemSortMode
    private var reusableSubmission: SceneRenderSubmission
    private var traversalStack: [Node]
    private let sceneRenderIndex = SceneRenderIndex()
    /// Per-collect dedup of materials by instance identity, so material texture references are gathered
    /// once per unique material instead of once per mesh (many meshes typically share a material).
    private var collectedMaterialIDs = Set<ObjectIdentifier>()
    private var collectedMaterials: [any Material] = []
    /// The textures ``collectedMaterials`` reference, kept while they and their revisions stay the same.
    private var activeTextureMemo = ActiveTextureReferenceMemo()
    private var collectedMaterialCullModes: [MaterialCullMode] = []
    private var lightSources: [(node: Node, component: LightComponent)] = []
    private var particleSources: [any ParticleSource] = []
    /// Dense per-collect slots that pack into the render-state sort key (see ``RenderItemSortKey``),
    /// so same-material / same-mesh items still batch together without storing identities in the key.
    /// Slot 0 of `materialSortSlots` is reserved for "no material".
    private var materialSortSlots = [ObjectIdentifier: UInt32]()
    private var meshSortSlots = [RenderMeshResourceKey: UInt32]()
    private var nextMaterialSortSlot: UInt32 = 1
    private var nextMeshSortSlot: UInt32 = 0
    private struct LightCandidate {
        var light: RenderLight
        var priority: Float
        var traversalIndex: Int
        /// Priority the ranking actually sorts on: ``priority``, boosted while the light already holds
        /// a budget slot. See ``SceneRenderCollector/lightSelectionTakeoverRatio``.
        var rankingPriority: Float
    }
    private var collectedLightCandidates: [LightCandidate] = []
    /// Lights that held a budget slot on the previous selecting frame, by stable node identity.
    /// Selection hysteresis reads this; it is replaced wholesale every selection, so a light that left
    /// the scene leaves the set the same frame (the policy can never keep a light alive by itself).
    private var previouslyKeptLightIDs: Set<ObjectIdentifier> = []

    /// How decisively a newcomer must outrank an established light to take its budget slot.
    ///
    /// Selection is otherwise a per-frame argmax over `power · range² / distance²`, so sub-pixel camera
    /// motion re-ranks near-equal lights every frame and pools of light pop in and out; and a burst of
    /// transient lights (muzzle flashes, explosions) evicts established room lighting for its duration.
    /// Boosting an incumbent's ranking priority by this ratio gives both properties at once: small
    /// oscillations cannot flip the kept set, and a light that appeared this frame must be twice as
    /// important as an incumbent to displace it — so bursts compete with each other for the remaining
    /// budget before they compete with the established set.
    ///
    /// `2` matches ``MetalShadowSlotAssigner/takeoverRatio``, which applies the same policy to shadow
    /// slices; the two stability mechanisms deliberately share a constant.
    public static let lightSelectionTakeoverRatio: Float = 2

    /// Geometry/membership/view compatibility only. Light values, particle batches, texture
    /// residency and frozen material values have separate per-frame capture authority. In-place
    /// material cull policy is compared per unique material because it affects cached ordering.
    private struct CollectCacheKey: Equatable {
        let contentRevision: UInt64
        let geometryRevision: UInt64
        let renderTransformRevision: UInt64
        let viewMatrix: simd_float4x4
        let projectionMatrix: simd_float4x4
        let collectsSceneItems: Bool
        let useSpatialIndex: Bool
        let cullsLightsOutsideFrustum: Bool
        let maxLights: Int
        let renderItemSortMode: RenderItemSortMode
        let defaultAmbientLight: Vector3
        let environment: SceneEnvironment
        let clipPlane: ClipPlane?
        let clipCapMaterial: ClipCapMaterial
    }
    /// Per-entry collect output that only scene *content* can change, held across frames so a frame
    /// that merely moved the camera or a few objects neither rebuilds nor re-sorts it.
    ///
    /// The render-state sort key is built from render layer, cull mode, material kind, material slot,
    /// mesh slot, and the collected-order tiebreak — **no transform-derived term**. So while content is
    /// unchanged the relative order of any visible subset is fixed, and ``order`` (entry indices in that
    /// order) lets the collector emit an already-sorted ``SceneRenderSubmission/renderItems`` without a
    /// per-frame sort. The tiebreak stays faithful because the collected-order index is monotonic in
    /// entry order among visible entries, so ordering by entry index is the same stable order the sort
    /// produced.
    ///
    /// Only the persistent-index path builds this. Level-of-detail entries opt the whole scene out:
    /// their resolved mesh — and therefore their mesh slot and sort key — is a per-frame,
    /// camera-relative choice, which is exactly the content-stability this cache rests on.
    private struct IndexEmissionCache {
        /// One prebuilt item per ``SceneRenderIndex`` entry, in entry order, transform fields current.
        var items: [RenderItem]
        /// Entry indices in render-state sort order (stable by entry index within equal keys).
        var order: [Int]
        /// Whether each entry contributes to `shadowItems` (caster with a shadow-casting material).
        var castsShadowItem: [Bool]
        /// Whether each entry contributes to `sceneItems` when the caller asks for the pre-cull set.
        var contributesToPathTracing: [Bool]
        /// Whether each entry only casts shadows (``MeshComponent/isShadowOnly``): never in
        /// `renderItems` or `sceneItems`.
        var isShadowOnly: [Bool]
        /// Content-stable collect outputs, reproduced by assignment instead of per-entry work.
        var activeMeshIDs: Set<UUID>
        var activeMeshResourceKeys: Set<RenderMeshResourceKey>
        var materials: [any Material]
        var materialBindings: [(slot: UInt32, material: any Material)]
        /// Number of entries sharing each dense mesh slot. Generation replacement may preserve a
        /// slot only when all members move together, without splitting or merging the partition.
        var meshReferenceCounts: [Int]
        var sceneVertexCount: Int
        var sceneTriangleCount: Int
        /// Per entry, how an instance-set cluster chooses its mesh and visibility by camera distance
        /// (`nil` for every other entry). Resolved at emission against `items`, which keep the base mesh.
        var distance: [EntryDistance?] = []
    }

    /// An instance-set cluster's levels of detail and distances, prepared once per content change.
    private struct EntryDistance {
        struct Level {
            let minDistance: Float
            let mesh: Mesh
            let meshIdentitySlot: UInt32
            let sortKey: RenderItemSortKey
        }
        /// Coarser than the entry's base item, in ascending `minDistance`.
        let levels: [Level]
        let drawDistance: Float
        /// Never beyond `drawDistance`.
        let shadowDistance: Float
        /// Nearer than this a cluster is neither drawn nor casts.
        let minimumDistance: Float

        @MainActor
        init(set: InstanceSetComponent, levels: [Level]) {
            self.levels = levels.sorted { $0.minDistance < $1.minDistance }
            drawDistance = set.drawDistance ?? .infinity
            shadowDistance = min(set.shadowDistance ?? .infinity, drawDistance)
            minimumDistance = set.minimumDrawDistance ?? 0
        }

        /// `base` drawn at `distance`: the coarsest level whose minimum distance it reaches.
        func item(_ base: RenderItem, at distance: Float) -> RenderItem {
            guard let level = levels.last(where: { $0.minDistance <= distance }) else { return base }
            var item = base
            item.mesh = level.mesh
            item.meshIdentitySlot = level.meshIdentitySlot
            item.renderSortKey = level.sortKey
            return item
        }
    }

    /// Camera distance to the nearest point of a cluster's bounds (0 inside them or without bounds),
    /// what instance-set levels of detail and distances are measured against.
    static func nearestDistance(to bounds: AxisAlignedBoundingBox?, from point: Vector3) -> Float {
        guard let bounds else { return 0 }
        let dx = max(bounds.min.x - point.x, 0, point.x - bounds.max.x)
        let dy = max(bounds.min.y - point.y, 0, point.y - bounds.max.y)
        let dz = max(bounds.min.z - point.z, 0, point.z - bounds.max.z)
        return (dx * dx + dy * dy + dz * dz).squareRoot()
    }

    /// When `false`, the persistent-index path rebuilds and re-sorts per-entry items every frame — the
    /// pre-optimization behavior. Kept as a switch so an equivalence test can compare both paths in one
    /// process, and as a safety valve if a cache-staleness issue is ever suspected in the field.
    /// Default `true`.
    var usesIndexEmissionCache = true

    /// Internal work accounting, reset for every collect including whole-collect cache hits.
    private(set) var emissionItemsRebuilt = 0
    private(set) var emissionSortCount = 0

    private struct MeshGenerationReplacement {
        let newKey: RenderMeshResourceKey
        let slot: Int
        var changedCount: Int
    }
    private var meshGenerationReplacements: [RenderMeshResourceKey: MeshGenerationReplacement] = [:]
    private var replacementMeshKeys: Set<RenderMeshResourceKey> = []

    private var indexEmissionCache: IndexEmissionCache?
    /// Scene + revisions + sort mode captured by the cache. Geometry-only drift can update a stable
    /// slot partition in place; content, policy, sort or partition changes re-derive it.
    private var indexEmissionCacheKey: (content: UInt64, geometry: UInt64, sortMode: RenderItemSortMode)?
    private weak var indexEmissionCacheScene: Scene?
    /// Scratch reused across frames: per-entry position among visible entries in entry order, or `-1`
    /// when culled. Kept as a member so the emission pass allocates nothing per frame.
    private var visibleEntrySequence: [Int] = []
    /// Scratch: each entry's camera distance this emission, for entries that choose by distance.
    private var entryCameraDistances: [Float] = []
    /// Diagnostic: whether the most recent ``collect`` emitted from the cache instead of rebuilding
    /// and sorting per-entry items. Test seam only; not read on the render path.
    public private(set) var lastCollectUsedEmissionCache = false

    private var lastCollectKey: CollectCacheKey?
    /// The scene the cache key was built from, held **weakly**: a freed scene's reused heap address
    /// must not masquerade as "same scene". A fresh `Scene` allocated where a just-collected one was
    /// freed can carry identical revisions/camera/environment (e.g. two structurally identical test
    /// scenes differing only in a light's intensity), so an `ObjectIdentifier` in the key would false
    /// hit; requiring `lastCollectedScene === scene` closes that (the weak ref nils on dealloc). Same
    /// guard the renderer's cache-prune uses.
    private weak var lastCollectedScene: Scene?
    /// Whether the most recent collect reused mesh membership/culling/order. Dynamic light,
    /// particle and material state still refreshes; this is not complete-frame equality.
    public private(set) var lastCollectWasCacheHit = false
    /// Drops the collect cache so the next ``collect`` rebuilds unconditionally. Called on reset paths.
    public func invalidateCollectCache() {
        lastCollectKey = nil
        lastCollectedScene = nil
        indexEmissionCache = nil
        indexEmissionCacheKey = nil
        indexEmissionCacheScene = nil
        lightSources.removeAll(keepingCapacity: true)
        particleSources.removeAll(keepingCapacity: true)
        collectedMaterialCullModes.removeAll(keepingCapacity: true)
    }

    /// Creates a scene render collector.
    public init(
        maxLights: Int = 8,
        defaultAmbientLight: Vector3 = Vector3(0.08, 0.08, 0.08),
        renderItemSortMode: RenderItemSortMode = .byRenderState
    ) {
        self.maxLights = max(0, maxLights)
        self.defaultAmbientLight = defaultAmbientLight
        self.renderItemSortMode = renderItemSortMode
        self.reusableSubmission = SceneRenderSubmission()
        self.traversalStack = []
    }

    /// Collects `scene` as seen through `camera` into a reusable submission. See
    /// ``SceneRenderSubmission`` for the buffer-reuse/copy-on-write contract. Every call captures
    /// current lights, particles and material residency, even when mesh geometry is cached.
    public func collect(scene: Scene, camera: CameraComponent) -> SceneRenderSubmission {
        emissionItemsRebuilt = 0
        emissionSortCount = 0
        // Reuse mesh work independently of dynamic authoring values.
        let cacheKey = CollectCacheKey(
            contentRevision: scene.revisions.contentRevision,
            geometryRevision: scene.revisions.geometryRevision,
            renderTransformRevision: scene.revisions.renderTransformRevision,
            viewMatrix: camera.viewMatrix.simdMatrix,
            projectionMatrix: camera.projectionMatrix.simdMatrix,
            collectsSceneItems: collectsSceneItems,
            useSpatialIndex: useSpatialIndex,
            cullsLightsOutsideFrustum: cullsLightsOutsideFrustum,
            maxLights: maxLights,
            renderItemSortMode: renderItemSortMode,
            defaultAmbientLight: defaultAmbientLight,
            environment: scene.environment,
            clipPlane: scene.clipPlane,
            clipCapMaterial: scene.clipCapMaterial
        )
        let materialPolicyUnchanged = collectedMaterials.count == collectedMaterialCullModes.count
            && zip(collectedMaterials, collectedMaterialCullModes).allSatisfy { pair in pair.0.cullMode == pair.1 }
        if lastCollectedScene === scene, let lastCollectKey, lastCollectKey == cacheKey,
           materialPolicyUnchanged {
            lastCollectWasCacheHit = true
            refreshDynamicCapture(scene: scene, camera: camera)
            return reusableSubmission
        }
        if !materialPolicyUnchanged { indexEmissionCacheKey = nil }
        lastCollectKey = cacheKey
        lastCollectedScene = scene
        lastCollectWasCacheHit = false
        reusableSubmission.geometryIdentity = CollectedGeometryIdentity()
        lastCollectUsedEmissionCache = false

        let frustum = Frustum(viewProjectionMatrix: camera.projectionMatrix * camera.viewMatrix)
        let cameraPosition = camera.node?.worldPosition ?? Vector3(0, 0, 0)
        reusableSubmission.reset(
            environment: scene.environment,
            ambientLight: scene.environment.ambientLight.resolved(rendererDefault: defaultAmbientLight),
            clipPlane: scene.clipPlane,
            clipCapMaterial: scene.clipCapMaterial
        )
        traversalStack.removeAll(keepingCapacity: true)
        traversalStack.append(scene.root)
        collectedMaterialIDs.removeAll(keepingCapacity: true)
        collectedMaterials.removeAll(keepingCapacity: true)
        materialSortSlots.removeAll(keepingCapacity: true)
        meshSortSlots.removeAll(keepingCapacity: true)
        nextMaterialSortSlot = 1
        nextMeshSortSlot = 0
        lightSources.removeAll(keepingCapacity: true)
        particleSources.removeAll(keepingCapacity: true)
        meshCollectionIndex = 0

        if useSpatialIndex {
            // Persistent-index path: reuse the same per-item logic over the cached nodes (same DFS
            // order as the walk below), so the submission is identical bar `visitedNodeCount`.
            sceneRenderIndex.resetUpdateStats()
            sceneRenderIndex.rebuildIfNeeded(
                scene: scene,
                contentRevision: scene.revisions.contentRevision,
                geometryRevision: scene.revisions.geometryRevision,
                renderTransformRevision: scene.revisions.renderTransformRevision)
            reusableSubmission.indexEntriesUpdated = sceneRenderIndex.updateStats.entriesUpdated
            reusableSubmission.indexRebuildCount = sceneRenderIndex.updateStats.rebuildCount
            reusableSubmission.indexRefitCount = sceneRenderIndex.updateStats.refitCount
            let itemsStart = CFAbsoluteTimeGetCurrent()
            if prepareIndexEmissionCache(scene: scene) {
                emitFromIndexEmissionCache(frustum: frustum, cameraPosition: cameraPosition, submission: &reusableSubmission)
                lastCollectUsedEmissionCache = true
            } else {
                for entry in sceneRenderIndex.entries {
                    collectMesh(from: entry, frustum: frustum, cameraPosition: cameraPosition, submission: &reusableSubmission)
                }
            }
            reusableSubmission.collectItemsSeconds = CFAbsoluteTimeGetCurrent() - itemsStart
            lightSources = sceneRenderIndex.lightComponents
            particleSources.append(contentsOf: sceneRenderIndex.particleSources.map(\.component))
            reusableSubmission.visitedNodeCount = sceneRenderIndex.entries.count
                + sceneRenderIndex.lightComponents.count
                + sceneRenderIndex.particleSources.count
        } else {
            while let node = traversalStack.popLast() {
                reusableSubmission.visitedNodeCount += 1
                guard node.isVisible else {
                    continue
                }

                if let instanceSet = node.getComponent(InstanceSetComponent.self) {
                    collectInstanceSet(instanceSet, node: node, frustum: frustum, cameraPosition: cameraPosition,
                                       submission: &reusableSubmission)
                }
                if let meshComponent = node.getComponent(MeshComponent.self) {
                    collectMesh(from: meshComponent, node: node, frustum: frustum, cameraPosition: cameraPosition, submission: &reusableSubmission)
                }

                if let lightComponent = node.getComponent(LightComponent.self) {
                    lightSources.append((node, lightComponent))
                }

                for component in node.components {
                    if let source = component as? ParticleSource {
                        particleSources.append(source)
                    }
                }

                traversalStack.append(contentsOf: node.children)
            }
        }

        collectedMaterialCullModes = collectedMaterials.map(\.cullMode)
        if !lastCollectUsedEmissionCache {
            reusableSubmission.materialBindings = collectedMaterials.map { material in
                (materialSortKey(for: material).identity.flatMap { materialSortSlots[$0] } ?? 0, material)
            }
        }
        refreshDynamicCapture(scene: scene, camera: camera)

        let sortStart = CFAbsoluteTimeGetCurrent()
        // The emission cache already walked the entries in sort order, so its output is sorted by
        // construction — for the visible set and, for the batching reason documented there, the shadow
        // caster set too. Re-sorting either would be pure cost.
        if !lastCollectUsedEmissionCache {
            sortRenderItems(&reusableSubmission.renderItems)
            sortRenderItems(&reusableSubmission.shadowItems)
        }
        reusableSubmission.collectSortSeconds = CFAbsoluteTimeGetCurrent() - sortStart
        return reusableSubmission
    }

    /// Dynamic values are captured from cached visible membership without walking mesh entries.
    private func refreshDynamicCapture(scene: Scene, camera: CameraComponent) {
        reusableSubmission.lights.removeAll(keepingCapacity: true)
        reusableSubmission.particleBatches.removeAll(keepingCapacity: true)
        reusableSubmission.ambientLight = scene.environment.ambientLight.resolved(rendererDefault: defaultAmbientLight)
        reusableSubmission.lightSelectionChangeCount = 0
        collectedLightCandidates.removeAll(keepingCapacity: true)
        let frustum = Frustum(viewProjectionMatrix: camera.projectionMatrix * camera.viewMatrix)
        let cameraPosition = camera.node?.worldPosition ?? .zero
        let sceneShadowTechnique = scene.renderSettings.shadow.technique
        for source in lightSources {
            collectLight(from: source.component, node: source.node, frustum: frustum,
                         cameraPosition: cameraPosition, sceneShadowTechnique: sceneShadowTechnique,
                         submission: &reusableSubmission)
        }
        selectCollectedLights(into: &reusableSubmission)
        // The materials' textures first: particle sources add theirs to the set.
        let materials = collectedMaterials
        reusableSubmission.activeTextureReferences = activeTextureMemo.references(for: materials) {
            var references = Set<TextureReference>()
            for material in materials {
                Self.collectTextureReferences(from: material, into: &references)
            }
            Self.expandAnimatedFrames(in: &references)
            return references
        }
        for source in particleSources { collectParticleSource(source, submission: &reusableSubmission) }
        if !reusableSubmission.particleBatches.isEmpty {
            // A particle texture may be animated too.
            Self.expandAnimatedFrames(in: &reusableSubmission.activeTextureReferences)
        }
        reusableSubmission.ambientLight = Vector3(
            min(reusableSubmission.ambientLight.x, 1),
            min(reusableSubmission.ambientLight.y, 1),
            min(reusableSubmission.ambientLight.z, 1))
    }

    // MARK: - Index emission cache

    /// Brings the emission cache up to date for this frame, or reports that this scene cannot use it.
    ///
    /// Returns `true` when ``emitFromIndexEmissionCache(frustum:submission:)`` may run: either the
    /// cached entries can be refreshed without changing their dense slot partition, or the cache was
    /// re-derived after content/policy/sort changes or a geometry split/merge. Refresh walks changed
    /// entries; rebuilding captures all entries and may sort them.
    /// Returns `false` for scenes the cache cannot represent — currently any scene using
    /// level-of-detail, whose resolved mesh is a per-frame camera-relative choice.
    private func prepareIndexEmissionCache(scene: Scene) -> Bool {
        guard usesIndexEmissionCache else { return false }
        let content = scene.revisions.contentRevision
        let geometry = scene.revisions.geometryRevision
        if indexEmissionCacheScene === scene,
           let key = indexEmissionCacheKey,
           key.content == content,
           key.sortMode == renderItemSortMode,
           indexEmissionCache != nil {
            if key.geometry == geometry {
                refreshChangedEmissionItems()
                return true
            }
            if refreshChangedEmissionGeometry() {
                indexEmissionCacheKey = (content: content, geometry: geometry, sortMode: renderItemSortMode)
                return true
            }
        }
        return rebuildIndexEmissionCache(scene: scene, content: content, geometry: geometry)
    }

    /// Re-derives every entry's cached item, sort slots, and emission order. O(entries log entries),
    /// paid when content/policy changes or geometry splits/merges the dense mesh-slot partition.
    private func rebuildIndexEmissionCache(scene: Scene, content: UInt64, geometry: UInt64) -> Bool {
        let entries = sceneRenderIndex.entries
        // Level-of-detail resolves the mesh per frame against the camera, which moves the mesh slot and
        // therefore the sort key. Such a scene keeps the per-frame build-and-sort path.
        if entries.contains(where: { $0.hasLevelsOfDetail }) {
            indexEmissionCache = nil
            indexEmissionCacheKey = nil
            indexEmissionCacheScene = nil
            return false
        }

        emissionItemsRebuilt = entries.count
        // Slots are assigned in entry order, exactly as the per-frame path assigns them, so the keys
        // (and therefore the emitted order) are identical to what the sort produced.
        materialSortSlots.removeAll(keepingCapacity: true)
        meshSortSlots.removeAll(keepingCapacity: true)
        nextMaterialSortSlot = 1
        nextMeshSortSlot = 0
        collectedMaterialIDs.removeAll(keepingCapacity: true)
        collectedMaterials.removeAll(keepingCapacity: true)

        var cache = IndexEmissionCache(
            items: [],
            order: [],
            castsShadowItem: [],
            contributesToPathTracing: [],
            isShadowOnly: [],
            activeMeshIDs: [],
            activeMeshResourceKeys: [],
            materials: [],
            materialBindings: [],
            meshReferenceCounts: [],
            sceneVertexCount: 0,
            sceneTriangleCount: 0
        )
        cache.items.reserveCapacity(entries.count)
        cache.castsShadowItem.reserveCapacity(entries.count)
        cache.contributesToPathTracing.reserveCapacity(entries.count)
        cache.isShadowOnly.reserveCapacity(entries.count)
        var sortKeys: [RenderItemSortKey] = []
        sortKeys.reserveCapacity(entries.count)

        for (entryIndex, entry) in entries.enumerated() {
            let mesh = entry.mesh
            let material = entry.material
            cache.activeMeshIDs.insert(mesh.id)
            cache.activeMeshResourceKeys.insert(RenderMeshResourceKey(meshID: mesh.id, contentVersion: mesh.contentVersion))
            noteMaterial(material)
            let copies = entry.instances == nil ? 1 : entry.instanceRange.count
            cache.sceneVertexCount += mesh.vertices.count * copies
            cache.sceneTriangleCount += triangleCount(for: mesh) * copies

            let materialKey = materialSortKey(for: material)
            let materialIdentitySlot = materialSortSlot(for: materialKey.identity)
            var item = RenderItem(
                node: entry.node,
                mesh: mesh,
                material: material,
                worldMatrix: entry.worldMatrix,
                normalMatrix: entry.normalMatrix,
                worldBounds: entry.worldBounds,
                traversalIndex: entryIndex,
                renderLayer: entry.renderLayer,
                ignoresClipPlane: entry.ignoresClipPlane,
                depthBias: entry.depthBias
            )
            item.lightingChannels = entry.lightingChannels
            item.isHiddenFromCamera = entry.isShadowOnly
            item.castsRasterShadows = entry.castsShadows && materialCanCastShadows(material)
            item.instances = entry.instances
            item.instanceRange = entry.instanceRange
            item.instanceCluster = entry.instanceCluster
            item.visibilitySalt = entry.instances == nil ? 0 : UInt64(entry.instanceCluster + 1)
            item.materialIdentitySlot = materialIdentitySlot
            item.meshIdentitySlot = meshSortSlot(for: RenderMeshResourceKey(meshID: mesh.id, contentVersion: mesh.contentVersion))
            item.isInstanceBatchEligible = true
            let meshSlot = Int(item.meshIdentitySlot)
            if meshSlot >= cache.meshReferenceCounts.count {
                cache.meshReferenceCounts.append(contentsOf: repeatElement(0, count: meshSlot - cache.meshReferenceCounts.count + 1))
            }
            cache.meshReferenceCounts[meshSlot] += 1
            let key = makeRenderSortKey(
                mesh: mesh,
                materialKindRank: materialKey.kindRank,
                materialIdentitySlot: materialIdentitySlot,
                cullMode: material?.cullMode ?? .back,
                renderLayer: entry.renderLayer,
                traversalIndex: entryIndex
            )
            item.renderSortKey = key
            sortKeys.append(key)
            cache.items.append(item)
            cache.castsShadowItem.append(item.castsRasterShadows)
            // A shadow-only mesh stays in the traced scene, hidden from camera rays only: light must
            // still meet it, or a room under a shadow-only slab opens to the sky in the path tracer.
            cache.contributesToPathTracing.append(entry.contributesToPathTracing)
            cache.isShadowOnly.append(entry.isShadowOnly)

            // An instance-set cluster that chooses by distance: its coarser meshes get their slots and
            // keys now. The entry keeps its place in the emission order (the base mesh's key); a cluster
            // drawing a coarser level sits with the rest of its set, which is what batching needs.
            if let set = entry.instanceSet, set.usesDistance {
                if cache.distance.count < entryIndex { cache.distance += Array(repeating: nil, count: entryIndex - cache.distance.count) }
                let levels = set.levelsOfDetail.map { level -> EntryDistance.Level in
                    let resourceKey = RenderMeshResourceKey(meshID: level.mesh.id, contentVersion: level.mesh.contentVersion)
                    cache.activeMeshIDs.insert(level.mesh.id)
                    cache.activeMeshResourceKeys.insert(resourceKey)
                    return EntryDistance.Level(
                        minDistance: level.minDistance, mesh: level.mesh, meshIdentitySlot: meshSortSlot(for: resourceKey),
                        sortKey: makeRenderSortKey(
                            mesh: level.mesh, materialKindRank: materialKey.kindRank,
                            materialIdentitySlot: materialIdentitySlot, cullMode: material?.cullMode ?? .back,
                            renderLayer: entry.renderLayer, traversalIndex: entryIndex))
                }
                cache.distance.append(EntryDistance(set: set, levels: levels))
            }
        }
        if !cache.distance.isEmpty, cache.distance.count < entries.count {
            cache.distance += Array(repeating: nil, count: entries.count - cache.distance.count)
        }

        cache.materials = collectedMaterials
        cache.materialBindings = collectedMaterials.map { material in
            (materialSortKey(for: material).identity.flatMap { materialSortSlots[$0] } ?? 0, material)
        }
        switch renderItemSortMode {
        case .sceneTraversal:
            cache.order = Array(entries.indices)
        case .byRenderState:
            // Keys embed the entry index as their low-order tiebreak, so this is already the stable
            // order the per-frame sort produced.
            emissionSortCount += 1
            cache.order = entries.indices.sorted { sortKeys[$0] < sortKeys[$1] }
        }

        indexEmissionCache = cache
        indexEmissionCacheKey = (content: content, geometry: geometry, sortMode: renderItemSortMode)
        indexEmissionCacheScene = scene
        return true
    }

    /// Refreshes a geometry delta only when the dense first-seen slot partition is unchanged.
    /// A complete generation replacement within each existing group preserves every item's sort
    /// key. Splits, merges or replacements with an already-present key use the full rebuild path.
    /// Validation finishes before any item/residency mutation; previous submissions stay immutable
    /// through normal array/set COW. The update loop follows changed entries; retaining prior
    /// submissions can additionally require copying shared collection storage.
    private func refreshChangedEmissionGeometry() -> Bool {
        let entries = sceneRenderIndex.entries
        let changed = sceneRenderIndex.changedEntryIndices
        guard var cache = indexEmissionCache, cache.items.count == entries.count else { return false }
        indexEmissionCache = nil
        defer { indexEmissionCache = cache }
        meshGenerationReplacements.removeAll(keepingCapacity: true)
        replacementMeshKeys.removeAll(keepingCapacity: true)

        for entryIndex in changed {
            guard entryIndex < cache.items.count else { return false }
            let old = cache.items[entryIndex]
            let mesh = entries[entryIndex].mesh
            let oldKey = RenderMeshResourceKey(meshID: old.mesh.id, contentVersion: old.mesh.contentVersion)
            let newKey = RenderMeshResourceKey(meshID: mesh.id, contentVersion: mesh.contentVersion)
            guard oldKey != newKey else { continue }
            guard old.mesh.id == mesh.id else { return false }
            if var replacement = meshGenerationReplacements[oldKey] {
                guard replacement.newKey == newKey else { return false }
                replacement.changedCount += 1
                meshGenerationReplacements[oldKey] = replacement
            } else {
                guard !cache.activeMeshResourceKeys.contains(newKey),
                      replacementMeshKeys.insert(newKey).inserted else { return false }
                meshGenerationReplacements[oldKey] = MeshGenerationReplacement(
                    newKey: newKey, slot: Int(old.meshIdentitySlot), changedCount: 1)
            }
        }
        for replacement in meshGenerationReplacements.values {
            guard replacement.slot < cache.meshReferenceCounts.count,
                  replacement.changedCount == cache.meshReferenceCounts[replacement.slot] else { return false }
        }
        for entryIndex in changed {
            let entry = entries[entryIndex]
            let oldMesh = cache.items[entryIndex].mesh
            cache.sceneVertexCount += entry.mesh.vertices.count - oldMesh.vertices.count
            cache.sceneTriangleCount += triangleCount(for: entry.mesh) - triangleCount(for: oldMesh)
            cache.items[entryIndex].mesh = entry.mesh
            cache.items[entryIndex].worldMatrix = entry.worldMatrix
            cache.items[entryIndex].normalMatrix = entry.normalMatrix
            cache.items[entryIndex].worldBounds = entry.worldBounds
            cache.items[entryIndex].instances = entry.instances
        }
        // Hash iteration changes only set membership, never render or slot order.
        for (oldKey, replacement) in meshGenerationReplacements {
            cache.activeMeshResourceKeys.remove(oldKey)
            cache.activeMeshResourceKeys.insert(replacement.newKey)
        }
        return true
    }

    /// Refreshes only the cached items the index reported as moved or re-meshed this frame.
    private func refreshChangedEmissionItems() {
        let changed = sceneRenderIndex.changedEntryIndices
        guard !changed.isEmpty, var cache = indexEmissionCache else { return }
        // Drop the property's reference first so `cache` owns its storage uniquely and the writes
        // below mutate in place instead of copying the whole item array.
        indexEmissionCache = nil
        let entries = sceneRenderIndex.entries
        for entryIndex in changed where entryIndex < entries.count && entryIndex < cache.items.count {
            let entry = entries[entryIndex]
            cache.items[entryIndex].worldMatrix = entry.worldMatrix
            cache.items[entryIndex].normalMatrix = entry.normalMatrix
            cache.items[entryIndex].worldBounds = entry.worldBounds
            cache.items[entryIndex].instances = entry.instances
        }
        indexEmissionCache = cache
    }

    /// Emits the frame's items from the cache: one cheap culling pass in entry order (which also
    /// numbers the survivors exactly as the build-and-sort path numbered them), then one pass in
    /// cached sort order that appends the visible items already ordered.
    private func emitFromIndexEmissionCache(frustum: Frustum, cameraPosition: Vector3,
                                            submission: inout SceneRenderSubmission) {
        guard let cache = indexEmissionCache else { return }
        let count = cache.items.count
        let usesDistance = !cache.distance.isEmpty

        if visibleEntrySequence.count != count {
            visibleEntrySequence = Array(repeating: -1, count: count)
        }
        if usesDistance, entryCameraDistances.count != count {
            entryCameraDistances = Array(repeating: 0, count: count)
        }
        var visibleCount = 0
        for entryIndex in 0..<count {
            // A shadow-only entry never draws in the view; it is not culled either, so it does not
            // count as culled.
            if cache.isShadowOnly[entryIndex] {
                visibleEntrySequence[entryIndex] = -1
                if usesDistance, cache.distance[entryIndex] != nil {
                    entryCameraDistances[entryIndex] = Self.nearestDistance(
                        to: cache.items[entryIndex].worldBounds, from: cameraPosition)
                }
                continue
            }
            if usesDistance, let lod = cache.distance[entryIndex] {
                let distance = Self.nearestDistance(to: cache.items[entryIndex].worldBounds, from: cameraPosition)
                entryCameraDistances[entryIndex] = distance
                if distance > lod.drawDistance || distance < lod.minimumDistance {
                    visibleEntrySequence[entryIndex] = -1
                    submission.culledMeshCount += 1
                    continue
                }
            }
            if let bounds = cache.items[entryIndex].worldBounds, !frustum.intersects(bounds) {
                visibleEntrySequence[entryIndex] = -1
                submission.culledMeshCount += 1
                continue
            }
            visibleEntrySequence[entryIndex] = visibleCount
            visibleCount += 1
        }

        // Pre-cull sets keep entry order, matching the per-frame path's append order exactly.
        if collectsSceneItems {
            submission.sceneItems.reserveCapacity(count)
            for entryIndex in 0..<count where cache.contributesToPathTracing[entryIndex] {
                var item = cache.items[entryIndex]
                if usesDistance, let lod = cache.distance[entryIndex] {
                    let distance = entryCameraDistances[entryIndex]
                    item.castsRasterShadows = item.castsRasterShadows
                        && distance <= lod.shadowDistance && distance >= lod.minimumDistance
                }
                appendSceneItems(item, to: &submission.sceneItems)
            }
        }
        // Shadow casters are emitted in render-state order, not entry order. The shadow passes write
        // depth only, so their output does not depend on draw order — but their *batching* does: the
        // instance-run planner can only merge adjacent compatible draws, and entry order interleaves
        // meshes and materials arbitrarily. Emitting in the same cached order the visible set uses
        // makes same-mesh, same-material casters contiguous for free.
        for entryIndex in cache.order where cache.castsShadowItem[entryIndex] {
            if usesDistance, let lod = cache.distance[entryIndex] {
                let distance = entryCameraDistances[entryIndex]
                guard distance <= lod.shadowDistance, distance >= lod.minimumDistance else { continue }
                submission.shadowItems.append(lod.item(cache.items[entryIndex], at: distance))
            } else {
                submission.shadowItems.append(cache.items[entryIndex])
            }
        }

        submission.renderItems.reserveCapacity(visibleCount)
        for entryIndex in cache.order {
            let sequence = visibleEntrySequence[entryIndex]
            guard sequence >= 0 else { continue }
            var item = cache.items[entryIndex]
            if usesDistance, let lod = cache.distance[entryIndex] {
                item = lod.item(item, at: entryCameraDistances[entryIndex])
            }
            // The cached key carries the entry index as its tiebreak (which is what fixed this
            // emission order); the emitted item must carry the visible-order tiebreak the
            // build-and-sort path stamped, so downstream parity holds field for field.
            item.traversalIndex = sequence
            item.renderSortKey = item.renderSortKey.withTraversalIndex(sequence)
            submission.renderItems.append(item)
        }

        submission.activeMeshIDs = cache.activeMeshIDs
        submission.activeMeshResourceKeys = cache.activeMeshResourceKeys
        submission.sceneVertexCount = cache.sceneVertexCount
        submission.sceneTriangleCount = cache.sceneTriangleCount
        collectedMaterials = cache.materials
        submission.materialBindings = cache.materialBindings
    }

    /// Live path (graph walk): reads geometry data from the component/node getters.
    private func collectMesh(
        from meshComponent: MeshComponent,
        node: Node,
        frustum: Frustum,
        cameraPosition: Vector3,
        submission: inout SceneRenderSubmission
    ) {
        let worldBounds = meshComponent.worldBounds
        let mesh = meshComponent.levelsOfDetail.isEmpty
            ? meshComponent.mesh
            : meshComponent.resolvedMesh(forCameraDistance: cameraDistance(to: worldBounds, from: cameraPosition))
        collectMeshItem(
            node: node,
            mesh: mesh,
            material: meshComponent.material,
            worldMatrix: node.worldMatrix,
            normalMatrix: node.worldNormalMatrix,
            worldBounds: worldBounds,
            castsShadows: meshComponent.castsShadows,
            contributesToPathTracing: meshComponent.contributesToPathTracing,
            renderLayer: meshComponent.renderLayer,
            ignoresClipPlane: meshComponent.ignoresClipPlane,
            depthBias: meshComponent.depthBias,
            lightingChannels: meshComponent.lightingChannels,
            isShadowOnly: meshComponent.isShadowOnly,
            frustum: frustum,
            submission: &submission
        )
    }

    /// What camera distance decides for one instance-set cluster.
    private struct InstanceDistance {
        var mesh: Mesh?
        var isDrawn = true
        var castsShadows = true
        static let unlimited = InstanceDistance()

        private init() {}

        @MainActor
        init(set: InstanceSetComponent, bounds: AxisAlignedBoundingBox?, cameraPosition: Vector3) {
            let distance = SceneRenderCollector.nearestDistance(to: bounds, from: cameraPosition)
            let drawDistance = set.drawDistance ?? .infinity
            let nearEnough = distance >= (set.minimumDrawDistance ?? 0)
            mesh = set.resolvedMesh(forCameraDistance: distance)
            isDrawn = nearEnough && distance <= drawDistance
            castsShadows = nearEnough && distance <= min(set.shadowDistance ?? .infinity, drawDistance)
        }
    }

    /// Camera distance to a renderable, measured to its world-bounds center (0 when it has no bounds, so
    /// boundless meshes always resolve to LOD0).
    private func cameraDistance(to worldBounds: AxisAlignedBoundingBox?, from cameraPosition: Vector3) -> Float {
        guard let center = worldBounds?.center else { return 0 }
        return (center - cameraPosition).length()
    }

    /// Index path: reads geometry data from the cached ``SceneRenderIndex/Entry`` snapshot, avoiding
    /// the per-mesh live `MeshComponent.worldBounds` / `node.worldMatrix` getters (weak-ref load + ARC
    /// churn that dominated `collect` on large scenes). The snapshot is kept correct by
    /// transform/geometry revision invalidation: moved or deformed renderables refresh their entry.
    private func collectMesh(
        from entry: SceneRenderIndex.Entry,
        frustum: Frustum,
        cameraPosition: Vector3,
        submission: inout SceneRenderSubmission
    ) {
        // LOD is a per-frame, camera-relative choice, so it is resolved live off the entry's (live)
        // mesh component rather than cached in the index snapshot.
        var mesh = entry.hasLevelsOfDetail
            ? entry.meshComponent?.resolvedMesh(
                forCameraDistance: cameraDistance(to: entry.worldBounds, from: cameraPosition)) ?? entry.mesh
            : entry.mesh
        // An instance-set cluster that chooses by distance (see `InstanceSetComponent.levelsOfDetail`).
        var distance = InstanceDistance.unlimited
        if let set = entry.instanceSet, set.usesDistance {
            distance = InstanceDistance(set: set, bounds: entry.worldBounds, cameraPosition: cameraPosition)
            mesh = distance.mesh ?? entry.mesh
        }
        collectMeshItem(
            node: entry.node,
            mesh: mesh,
            material: entry.material,
            worldMatrix: entry.worldMatrix,
            normalMatrix: entry.normalMatrix,
            worldBounds: entry.worldBounds,
            castsShadows: entry.castsShadows && distance.castsShadows,
            isWithinDrawDistance: distance.isDrawn,
            sceneMesh: entry.instanceSet == nil ? nil : entry.mesh,
            contributesToPathTracing: entry.contributesToPathTracing,
            renderLayer: entry.renderLayer,
            // Read live off the (live) mesh component, like LOD above: an opt-out toggle then repaints
            // without a `SceneRenderIndex` rebuild (it bumps content revision, but even a stale index
            // reflects the current flag because the entry holds the live component).
            ignoresClipPlane: entry.ignoresClipPlane,
            depthBias: entry.depthBias,
            lightingChannels: entry.lightingChannels,
            isShadowOnly: entry.isShadowOnly,
            instances: entry.instances,
            instanceCluster: entry.instanceCluster,
            frustum: frustum,
            submission: &submission
        )
    }

    /// Live path (graph walk) for an instance set: one item per cluster, like the index path.
    private func collectInstanceSet(
        _ instanceSet: InstanceSetComponent,
        node: Node,
        frustum: Frustum,
        cameraPosition: Vector3,
        submission: inout SceneRenderSubmission
    ) {
        guard !instanceSet.transforms.isEmpty else { return }
        let block = instanceSet.block(worldMatrix: node.worldMatrix, transformVersion: node.worldTransformVersion)
        for cluster in block.clusterRanges.indices {
            let distance = instanceSet.usesDistance
                ? InstanceDistance(set: instanceSet, bounds: block.clusterWorldBounds[cluster], cameraPosition: cameraPosition)
                : InstanceDistance.unlimited
            collectMeshItem(
                node: node,
                mesh: distance.mesh ?? instanceSet.mesh,
                material: instanceSet.material,
                worldMatrix: node.worldMatrix,
                normalMatrix: node.worldNormalMatrix,
                worldBounds: block.clusterWorldBounds[cluster],
                castsShadows: instanceSet.castsShadows && distance.castsShadows,
                isWithinDrawDistance: distance.isDrawn,
                sceneMesh: instanceSet.mesh,
                contributesToPathTracing: instanceSet.contributesToPathTracing,
                renderLayer: instanceSet.renderLayer,
                ignoresClipPlane: instanceSet.ignoresClipPlane,
                depthBias: instanceSet.depthBias,
                isShadowOnly: instanceSet.isShadowOnly,
                instances: block,
                instanceCluster: cluster,
                frustum: frustum,
                submission: &submission
            )
        }
    }

    /// Ray tracing and the path tracer key their geometry on per-item transforms, so an
    /// instance-set cluster reaches them as one item per instance.
    private func appendSceneItems(_ item: RenderItem, to items: inout [RenderItem]) {
        if item.instances == nil {
            items.append(item)
        } else {
            items.append(contentsOf: item.expandedInstances())
        }
    }

    /// Shared per-mesh collection: appends to `sceneItems` (and `shadowItems` for casters), then to
    /// `renderItems` when inside the frustum. Geometry inputs come from either the live getters or the
    /// cached index snapshot.
    private func collectMeshItem(
        node: Node,
        mesh: Mesh,
        material: (any Material)?,
        worldMatrix: Matrix4x4,
        normalMatrix: simd_float3x3,
        worldBounds: AxisAlignedBoundingBox?,
        castsShadows: Bool,
        isWithinDrawDistance: Bool = true,
        sceneMesh: Mesh? = nil,
        contributesToPathTracing: Bool,
        renderLayer: MeshRenderLayer,
        ignoresClipPlane: Bool,
        depthBias: MeshDepthBias,
        lightingChannels: LightingChannels = .all,
        isShadowOnly: Bool = false,
        instances: RenderInstanceBlock? = nil,
        instanceCluster: Int = 0,
        frustum: Frustum,
        submission: inout SceneRenderSubmission
    ) {
        submission.activeMeshIDs.insert(mesh.id)
        submission.activeMeshResourceKeys?.insert(RenderMeshResourceKey(meshID: mesh.id, contentVersion: mesh.contentVersion))
        noteMaterial(material)
        let instanceRange = instances?.clusterRanges[instanceCluster] ?? 0..<1
        submission.sceneVertexCount += mesh.vertices.count * instanceRange.count
        submission.sceneTriangleCount += triangleCount(for: mesh) * instanceRange.count

        let traversalIndex = meshCollectionIndex
        meshCollectionIndex += 1
        let materialKey = materialSortKey(for: material)
        let materialIdentitySlot = materialSortSlot(for: materialKey.identity)
        var renderItem = RenderItem(
            node: node,
            mesh: mesh,
            material: material,
            worldMatrix: worldMatrix,
            normalMatrix: normalMatrix,
            worldBounds: worldBounds,
            traversalIndex: traversalIndex,
            renderLayer: renderLayer,
            ignoresClipPlane: ignoresClipPlane,
            depthBias: depthBias
        )
        renderItem.lightingChannels = lightingChannels
        renderItem.isHiddenFromCamera = isShadowOnly
        renderItem.castsRasterShadows = castsShadows && materialCanCastShadows(material)
        renderItem.instances = instances
        renderItem.instanceRange = instanceRange
        renderItem.instanceCluster = instanceCluster
        renderItem.visibilitySalt = instances == nil ? 0 : UInt64(instanceCluster + 1)
        renderItem.materialIdentitySlot = materialIdentitySlot
        renderItem.meshIdentitySlot = meshSortSlot(for: RenderMeshResourceKey(meshID: mesh.id, contentVersion: mesh.contentVersion))
        renderItem.isInstanceBatchEligible = true
        renderItem.renderSortKey = makeRenderSortKey(
            mesh: mesh,
            materialKindRank: materialKey.kindRank,
            materialIdentitySlot: materialIdentitySlot,
            cullMode: material?.cullMode ?? .back,
            renderLayer: renderLayer,
            traversalIndex: renderItem.traversalIndex
        )
        // `sceneItems` (full pre-cull set) is only consumed by the RT/preview snapshot; skip it on the
        // realtime raster path (saves ~all-mesh RenderItem allocs + ARC every frame).
        if collectsSceneItems && contributesToPathTracing {
            // Ray tracing and the path tracer see the full-detail mesh of a set drawing a coarser level.
            if let sceneMesh, sceneMesh.id != mesh.id || sceneMesh.contentVersion != mesh.contentVersion {
                var full = renderItem
                full.mesh = sceneMesh
                full.meshIdentitySlot = meshSortSlot(for: RenderMeshResourceKey(meshID: sceneMesh.id, contentVersion: sceneMesh.contentVersion))
                submission.activeMeshIDs.insert(sceneMesh.id)
                appendSceneItems(full, to: &submission.sceneItems)
            } else {
                appendSceneItems(renderItem, to: &submission.sceneItems)
            }
        }
        // Only shadow casters go in shadowItems — receivers (ground planes, floor slabs) and
        // portal backdrop masks are excluded so they don't stretch the directional shadow fit /
        // depth range. They still draw via the forward pass.
        if renderItem.castsRasterShadows {
            submission.shadowItems.append(renderItem)
        }
        // A shadow-only mesh never draws in the view.
        // atomic-feature: renderer.shadow_only_meshes
        if isShadowOnly { return }

        if !isWithinDrawDistance {
            submission.culledMeshCount += 1
            return
        }
        if let worldBounds, !frustum.intersects(worldBounds) {
            submission.culledMeshCount += 1
            return
        }

        var visibleRenderItem = renderItem
        visibleRenderItem.traversalIndex = submission.renderItems.count
        visibleRenderItem.renderSortKey = makeRenderSortKey(
            mesh: mesh,
            materialKindRank: materialKey.kindRank,
            materialIdentitySlot: materialIdentitySlot,
            cullMode: material?.cullMode ?? .back,
            renderLayer: renderLayer,
            traversalIndex: visibleRenderItem.traversalIndex
        )
        submission.renderItems.append(visibleRenderItem)
    }

    /// Captures one particle source's current billboards into the submission, registering its texture
    /// so the resource cache keeps it resident. Particle batches bypass mesh frustum culling: they are
    /// few and cheap, and a source's bounds are not tracked in this first slice.
    private func collectParticleSource(_ source: ParticleSource, submission: inout SceneRenderSubmission) {
        guard let batch = source.captureParticleBatch(), !batch.instances.isEmpty else { return }
        if let texture = batch.texture {
            submission.activeTextureReferences.insert(texture)
        }
        submission.particleBatches.append(batch)
    }

    /// Records a material once per unique instance (by reference identity) for end-of-collect
    /// texture-reference gathering, so repeated/shared materials don't re-collect their textures.
    private func noteMaterial(_ material: (any Material)?) {
        guard let material else { return }
        let id = ObjectIdentifier(material as AnyObject)
        if collectedMaterialIDs.insert(id).inserted {
            collectedMaterials.append(material)
        }
    }

    /// Inserts every texture `material` can bind into `references`: the set that keeps the renderer's
    /// texture cache resident. Shared with ``ResourcePreparationRequest`` so off-frame preparation
    /// covers exactly what a frame binds.
    static func collectTextureReferences(from material: (any Material)?, into references: inout Set<TextureReference>) {
        switch material {
        case let material as TextureMaterial:
            Self.collectTextureMaterialReferences(from: material, into: &references)
        case let material as PortalBackdropMaterial:
            for layer in material.layers {
                if let texture = layer.texture {
                    references.insert(texture)
                }
            }
        case let material as ShaderMaterial:
            for texture in material.textures {
                references.insert(texture)
            }
            references.formUnion(material.inputs.textures.values)
            // The bake the material draws instead, and the path tracer's own stand-in.
            if let baked = material.baked {
                Self.collectTextureMaterialReferences(from: baked, into: &references)
            }
            if let nonRasterFallback = material.nonRasterFallback {
                Self.collectTextureMaterialReferences(from: nonRasterFallback, into: &references)
            }
        default:
            return
        }
    }

    /// Adds every frame of any animated reference already in `references`, so the texture cache retains
    /// the whole frame set while the animation runs.
    static func expandAnimatedFrames(in references: inout Set<TextureReference>) {
        let animated = references.filter { $0.animatedTextureAsset != nil }
        guard !animated.isEmpty else { return }
        for reference in animated {
            references.formUnion(reference.residentFrames)
        }
    }

    private static func collectTextureMaterialReferences(from material: TextureMaterial, into references: inout Set<TextureReference>) {
        if let diffuseTexture = material.diffuseTexture {
            references.insert(diffuseTexture)
        }
        if let specularTexture = material.specularTexture {
            references.insert(specularTexture)
        }
        if let normalTexture = material.normalTexture {
            references.insert(normalTexture)
        }
        if let roughnessTexture = material.roughnessTexture {
            references.insert(roughnessTexture)
        }
        if let metallicTexture = material.metallicTexture {
            references.insert(metallicTexture)
        }
        if let ambientOcclusionTexture = material.ambientOcclusionTexture {
            references.insert(ambientOcclusionTexture)
        }
        if let occlusionRoughnessMetallicTexture = material.occlusionRoughnessMetallicTexture {
            references.insert(occlusionRoughnessMetallicTexture)
        }
        if let emissionTexture = material.emissionTexture {
            references.insert(emissionTexture)
        }
        if let lightmapTexture = material.lightmapTexture {
            references.insert(lightmapTexture)
            for layerTexture in material.lightmapLayerTextures {
                references.insert(layerTexture)
            }
        }
        if let displacementTexture = material.displacementTexture {
            references.insert(displacementTexture)
        }
        if material.surface.subsurface > 0, let subsurfaceTexture = material.subsurfaceTexture {
            references.insert(subsurfaceTexture)
        }
        // Alpha-tested and blended coverage: the depth, shadow and velocity passes resolve it too, so
        // leaving it out made the end-of-frame prune evict it and every frame reload it.
        if let opacityTexture = material.opacityTexture {
            references.insert(opacityTexture)
        }
    }

    private func materialCanCastShadows(_ material: (any Material)?) -> Bool {
        guard !(material is PortalBackdropMaterial) else { return false }
        return true
    }

    private func collectLight(
        from lightComponent: LightComponent,
        node: Node,
        frustum: Frustum,
        cameraPosition: Vector3,
        sceneShadowTechnique: LightShadowTechnique,
        submission: inout SceneRenderSubmission
    ) {
        switch lightComponent.type {
        case .ambient:
            submission.ambientLight = submission.ambientLight + lightComponent.color * lightComponent.rendererIntensity
        case .point, .directional, .spot, .area:
            let position = node.worldPosition
            // Frustum-cull finite (point/spot/area) lights by their influence range: a light whose
            // range box does not intersect the camera frustum cannot affect any visible pixel, so
            // skip it. This also drops its downstream shadow-map render. Directional lights are
            // never culled. An area rect's half-diagonal widens its box so a rect poking into the
            // frustum with its center outside is kept.
            if cullsLightsOutsideFrustum, lightComponent.type != .directional {
                var r = max(lightComponent.range, 0)
                if lightComponent.type == .area {
                    let halfDiagonal = 0.5 * Vector3(lightComponent.areaWidth, lightComponent.areaHeight, 0).length()
                    r += halfDiagonal
                }
                let bounds = AxisAlignedBoundingBox(
                    min: position - Vector3(r, r, r),
                    max: position + Vector3(r, r, r)
                )
                guard frustum.intersects(bounds) else { return }
            }
            var light = RenderLight(
                type: lightComponent.type,
                position: position,
                direction: node.forward,
                color: lightComponent.color,
                intensity: lightComponent.rendererIntensity,
                range: lightComponent.range,
                distanceFalloff: lightComponent.distanceFalloff,
                sourceRadius: lightComponent.sourceRadius,
                castsShadows: lightComponent.castsShadows,
                // `.inherit` resolves to the scene-wide technique here, so no renderer consumer
                // ever sees it.
                shadowTechnique: lightComponent.shadowTechnique.resolved(sceneWide: sceneShadowTechnique),
                angularRadius: lightComponent.angularRadius,
                participatesInVolumetrics: lightComponent.participatesInVolumetrics,
                volumetricMultiplier: lightComponent.rendererVolumetricMultiplier,
                innerConeAngle: lightComponent.innerConeAngle,
                outerConeAngle: lightComponent.outerConeAngle,
                areaWidth: lightComponent.areaWidth,
                areaHeight: lightComponent.areaHeight,
                areaTangent: node.right,
                isTwoSided: lightComponent.isTwoSided,
                nodeID: ObjectIdentifier(node)
            )
            light.lightingChannels = lightComponent.lightingChannels
            if lightComponent.type == .point, let shade = lightComponent.shade {
                light.shade = shade
                light.shadeAxis = node.up
            }
            let priority = lightPriority(light, cameraPosition: cameraPosition)
            collectedLightCandidates.append(LightCandidate(
                light: light,
                priority: priority,
                traversalIndex: collectedLightCandidates.count,
                rankingPriority: priority
            ))
        }
    }

    private func selectCollectedLights(into submission: inout SceneRenderSubmission) {
        submission.droppedLightCount = max(0, collectedLightCandidates.count - maxLights)
        guard maxLights > 0 else {
            previouslyKeptLightIDs.removeAll(keepingCapacity: true)
            return
        }
        if collectedLightCandidates.count <= maxLights {
            for candidate in collectedLightCandidates {
                submission.lights.append(candidate.light)
            }
            recordKeptLights(submission.lights, changeCount: &submission.lightSelectionChangeCount)
            return
        }

        // `nonisolated` comparator: a closure defined here would inherit this method's @MainActor
        // isolation, and `Array.sort(by:)` (nonisolated, generic) would then run a Swift-concurrency
        // executor check on *every* comparison — which dominated the sort over many lights. A reference
        // to a nonisolated static function carries no isolation, so there is no per-comparison check.
        // Incumbency boost, applied only when the scene is actually over budget — under budget every
        // light is kept and the ranking is unobservable.
        for index in collectedLightCandidates.indices {
            guard let nodeID = collectedLightCandidates[index].light.nodeID,
                  previouslyKeptLightIDs.contains(nodeID) else { continue }
            collectedLightCandidates[index].rankingPriority *= Self.lightSelectionTakeoverRatio
        }
        collectedLightCandidates.sort(by: Self.lightCandidateHasHigherPriority)
        for candidate in collectedLightCandidates.prefix(maxLights) {
            submission.lights.append(candidate.light)
        }
        recordKeptLights(submission.lights, changeCount: &submission.lightSelectionChangeCount)
    }

    /// Replaces the incumbent set with this frame's kept lights and reports how many slots changed
    /// hands. Rebuilding the set from scratch is what keeps hysteresis from leaking: a light that is no
    /// longer submitted is simply absent here, so it can never retain incumbency.
    private func recordKeptLights(_ lights: [RenderLight], changeCount: inout Int) {
        var keptIDs = Set<ObjectIdentifier>()
        keptIDs.reserveCapacity(lights.count)
        for light in lights {
            guard let nodeID = light.nodeID else { continue }
            keptIDs.insert(nodeID)
        }
        changeCount = keptIDs.symmetricDifference(previouslyKeptLightIDs).count
        previouslyKeptLightIDs = keptIDs
    }

    /// Ordering for light selection: higher ranking priority first, then earlier traversal index.
    /// `nonisolated` so the sort comparator triggers no per-comparison actor-isolation check (see
    /// `selectCollectedLights`).
    private nonisolated static func lightCandidateHasHigherPriority(_ lhs: LightCandidate, _ rhs: LightCandidate) -> Bool {
        if lhs.rankingPriority != rhs.rankingPriority {
            return lhs.rankingPriority > rhs.rankingPriority
        }
        return lhs.traversalIndex < rhs.traversalIndex
    }

    private func lightPriority(_ light: RenderLight, cameraPosition: Vector3) -> Float {
        let channelPower = max(0.001, max(light.color.x, max(light.color.y, light.color.z)))
        let power = max(0, light.intensity) * channelPower * (light.castsShadows ? 1.25 : 1)
        guard light.type != .directional else {
            return 1_000_000 + power
        }

        let toLight = light.position - cameraPosition
        let distanceSquared = max(0.01, toLight.x * toLight.x + toLight.y * toLight.y + toLight.z * toLight.z)
        let range = max(0.001, light.range)
        return power * range * range / distanceSquared
    }

    private func triangleCount(for mesh: Mesh) -> Int {
        if mesh.indices.isEmpty {
            return mesh.vertices.count / 3
        }
        return mesh.indices.count / 3
    }

    private func sortRenderItems(_ renderItems: inout [RenderItem]) {
        switch renderItemSortMode {
        case .sceneTraversal:
            return
        case .byRenderState:
            renderItems.sort { lhs, rhs in
                lhs.renderSortKey < rhs.renderSortKey
            }
        }
    }

    private func cullRank(for mode: MaterialCullMode) -> Int {
        switch mode {
        case .back:
            return 0
        case .front:
            return 1
        case .none:
            return 2
        }
    }

    private func makeRenderSortKey(
        mesh: Mesh,
        materialKindRank: Int,
        materialIdentitySlot: UInt32,
        cullMode: MaterialCullMode,
        renderLayer: MeshRenderLayer,
        traversalIndex: Int
    ) -> RenderItemSortKey {
        return RenderItemSortKey.packed(
            renderLayerRank: renderLayer.rawValue,
            cullRank: cullRank(for: cullMode),
            materialKindRank: materialKindRank,
            materialSlot: materialIdentitySlot,
            meshSlot: meshSortSlot(for: RenderMeshResourceKey(meshID: mesh.id, contentVersion: mesh.contentVersion)),
            traversalIndex: traversalIndex
        )
    }

    /// Dense slot for a material instance (0 = no material), so identical materials share a slot and
    /// batch together in the packed sort key. Assigned first-seen within the current collect.
    private func materialSortSlot(for identity: ObjectIdentifier?) -> UInt32 {
        guard let identity else { return 0 }
        if let slot = materialSortSlots[identity] { return slot }
        let slot = nextMaterialSortSlot
        nextMaterialSortSlot &+= 1
        materialSortSlots[identity] = slot
        return slot
    }

    private func meshSortSlot(for id: RenderMeshResourceKey) -> UInt32 {
        if let slot = meshSortSlots[id] { return slot }
        let slot = nextMeshSortSlot
        nextMeshSortSlot &+= 1
        meshSortSlots[id] = slot
        return slot
    }

    private func materialSortKey(for material: (any Material)?) -> (kindRank: Int, identity: ObjectIdentifier?) {
        switch material {
        case nil:
            return (0, nil)
        case let material as BasicMaterial:
            return (1, ObjectIdentifier(material))
        case let material as TextureMaterial:
            return (2, ObjectIdentifier(material))
        case let material as GridMaterial:
            return (3, ObjectIdentifier(material))
        case let material as PortalBackdropMaterial:
            return (4, ObjectIdentifier(material))
        case let material as ShaderMaterial:
            return (5, ObjectIdentifier(material))
        case .some:
            return (6, nil)
        }
    }
}
