import Foundation
import simd

/// One render-frame-local revision choice for every stable dynamic texture identity.
///
/// A ``DynamicTextureAsset`` may publish from any thread while the main actor is walking materials.
/// Reusing the first pinned reference prevents two materials, a particle batch, and the preflight
/// residency set from observing different revisions of the same logical texture in one frame.
struct DynamicTextureFramePinRegistry {
    private var pinnedReferences: [TextureReference: TextureReference] = [:]

    mutating func pin(_ reference: TextureReference) -> TextureReference {
        if let pinned = pinnedReferences[reference] {
            return pinned
        }
        let pinned = reference.pinDynamicTextureForRenderFrame()
        pinnedReferences[reference] = pinned
        return pinned
    }

    mutating func pin(_ reference: TextureReference?) -> TextureReference? {
        reference.map { pin($0) }
    }

    /// Makes an already pinned reference (from a cached capture) this frame's choice for its texture.
    /// Returns `false` when the frame already chose a different revision or frame for it, in which case
    /// the caller must not use its capture.
    mutating func adopt(_ pinned: TextureReference) -> Bool {
        if let existing = pinnedReferences[pinned] {
            return existing.frameStamp == pinned.frameStamp
        }
        pinnedReferences[pinned] = pinned
        return true
    }

    var references: Set<TextureReference> {
        Set(pinnedReferences.values)
    }

    /// The pinned references, without building a set.
    var pinnedValues: Dictionary<TextureReference, TextureReference>.Values {
        pinnedReferences.values
    }
}

/// Renderer-owned captures of the materials of recent live frames, reused while a material is
/// unchanged.
///
/// Capturing a material walks every field and texture reference; a town of a thousand materials paid
/// that, plus comparing every capture with the previous frame's, on every frame although nothing
/// changed. An entry is reused when the slot holds the same material object at the same
/// ``BasicMaterial/captureRevision`` (bumped by every stored-property change) and each of its
/// frame-varying textures (dynamic, animated) still shows the revision or frame it was pinned at.
/// Only exact built-in ``BasicMaterial``, ``GridMaterial`` and ``TextureMaterial`` instances are
/// kept, and ``ShaderMaterial``s (final) whose ``ShaderMaterial/baked`` stand-in is one: a subclass
/// may override a stored property with a computed one the revision cannot see. Portal materials are
/// captured every frame as before.
///
/// Every stored entry takes a new ``generation`` as its epoch. An entry older than a capture was
/// served or stored by that capture at the same slot, which lets the next frame skip comparing it.
@MainActor
final class RasterMaterialCaptureCache {
    /// What a capture was taken at: the material's own ``BasicMaterial/captureRevision`` (or its
    /// grid, texture or shader namesake), and for a shader material drawn by its ``ShaderMaterial/baked``
    /// stand-in, the stand-in's too — the capture is the stand-in's, which changes without the shader
    /// material's revision moving.
    struct Revision: Equatable {
        let material: UInt64
        let baked: UInt64?
    }

    private struct Entry {
        let material: AnyObject
        let revision: Revision
        let projection: RasterMaterialProjection
        /// Pinned frame-varying textures of the capture.
        let variants: [TextureReference]
        let epoch: UInt64
    }

    /// A reusable capture.
    struct Hit {
        let projection: RasterMaterialProjection
        let variants: [TextureReference]
        let epoch: UInt64
    }

    private var entries: [Entry?] = []
    private(set) var generation: UInt64 = 0

    init() {}

    /// The reusable capture of `material` in `slot`, or `nil` when it must be captured.
    func lookup(slot: UInt32, material: any Material) -> Hit? {
        let index = Int(slot)
        guard index > 0, index < entries.count, let entry = entries[index],
              entry.material === material as AnyObject,
              Self.captureRevision(of: material) == entry.revision,
              entry.variants.allSatisfy(\.isCurrentFramePin)
        else { return nil }
        return Hit(projection: entry.projection, variants: entry.variants, epoch: entry.epoch)
    }

    /// Records a fresh capture of `material` in `slot`, keeping it only when it can be reused.
    func store(slot: UInt32, material: any Material, projection: RasterMaterialProjection) {
        let index = Int(slot)
        guard index > 0 else { return }
        guard let revision = Self.captureRevision(of: material),
              let variants = projection.snapshot.cacheableFrameVaryingReferences
        else {
            if index < entries.count { entries[index] = nil }
            return
        }
        if index >= entries.count {
            entries.append(contentsOf: repeatElement(nil, count: index - entries.count + 1))
        }
        generation &+= 1
        entries[index] = Entry(material: material as AnyObject, revision: revision, projection: projection,
                               variants: variants, epoch: generation)
    }

    /// Drops entries at slots `count` and above, so materials that left the scene are not retained.
    func trim(toSlotCount count: Int) {
        guard entries.count > count else { return }
        entries.removeSubrange(max(count, 0)...)
    }

    /// The revision of an exact built-in material, or `nil` for anything the cache must not keep.
    static func captureRevision(of material: any Material) -> Revision? {
        switch material {
        case let material as TextureMaterial where type(of: material) == TextureMaterial.self:
            return Revision(material: material.captureRevision, baked: nil)
        case let material as BasicMaterial where type(of: material) == BasicMaterial.self:
            return Revision(material: material.captureRevision, baked: nil)
        case let material as GridMaterial where type(of: material) == GridMaterial.self:
            return Revision(material: material.captureRevision, baked: nil)
        case let material as ShaderMaterial:
            guard let baked = material.baked else {
                return Revision(material: material.captureRevision, baked: nil)
            }
            guard type(of: baked) == TextureMaterial.self else { return nil }
            return Revision(material: material.captureRevision, baked: baked.captureRevision)
        default:
            return nil
        }
    }
}

/// Reuses one ``RasterMaterialSnapshot`` per collector-assigned material slot while a frame snapshot
/// is being captured.
///
/// The collector assigns a dense slot per unique material *object*, so two items sharing a slot share
/// a material and therefore an identical snapshot — the T1 fixture is 10,000 items over 16 materials,
/// and capturing the value enum (with its texture pins) per item instead of per material dominated the
/// snapshot build. Pinning stays identical because ``DynamicTextureFramePinRegistry`` already returns
/// the same pinned reference for a repeated texture.
///
/// Slot `0` is never memoized: for a collector item it means "no material", but a manually assembled
/// item carries `0` whatever its material, so sharing there would hand one item another's surface.
struct RasterMaterialSnapshotMemo {
    private var projections: [RasterMaterialProjection?] = []
    /// Cross-frame captures consulted before capturing (live frames only).
    private let cache: RasterMaterialCaptureCache?

    init(cache: RasterMaterialCaptureCache? = nil) {
        self.cache = cache
    }

    /// The previous frame's captures for this frame's binding order, and the cache generation they
    /// were taken at.
    struct Alignment {
        let captures: [RasterMaterialSnapshot]
        let generation: UInt64
    }

    /// Seed the memo once per unique authoring material, retaining values for reuse validation.
    @MainActor
    mutating func capture(
        bindings: [(slot: UInt32, material: any Material)],
        pinningWith texturePins: inout DynamicTextureFramePinRegistry
    ) -> [RasterMaterialSnapshot] {
        capture(bindings: bindings, alignedWith: nil, pinningWith: &texturePins).snapshots
    }

    /// Captures `bindings`, consulting the cross-frame cache.
    ///
    /// With `previous` (same slot order), a cache entry no newer than the previous capture equals the
    /// previous capture at that position, so only newer entries and fresh captures are compared, and
    /// the previous array is returned unchanged (not copied) when they all match.
    @MainActor
    mutating func capture(
        bindings: [(slot: UInt32, material: any Material)],
        alignedWith previous: Alignment?,
        pinningWith texturePins: inout DynamicTextureFramePinRegistry
    ) -> (snapshots: [RasterMaterialSnapshot], matchesPrevious: Bool, capturedCount: Int) {
        let aligned = previous.flatMap { $0.captures.count == bindings.count ? $0 : nil }
        var snapshots = aligned?.captures ?? []
        if aligned == nil { snapshots.reserveCapacity(bindings.count) }
        var matchesPrevious = aligned != nil
        var capturedCount = 0
        for (index, binding) in bindings.enumerated() {
            var projection: RasterMaterialProjection
            var provenEqual = false
            if let hit = reuse(binding.material, slot: binding.slot, pinningWith: &texturePins) {
                projection = hit.projection
                provenEqual = aligned.map { hit.epoch <= $0.generation } ?? false
            } else {
                projection = fresh(binding.material, slot: binding.slot, pinningWith: &texturePins)
                capturedCount += 1
            }
            if aligned == nil {
                snapshots.append(projection.snapshot)
            } else if !provenEqual, snapshots[index] != projection.snapshot {
                snapshots[index] = projection.snapshot
                matchesPrevious = false
            }
            let slot = Int(binding.slot)
            guard slot > 0 else { continue }
            if slot >= projections.count {
                projections.append(contentsOf: repeatElement(nil, count: slot - projections.count + 1))
            }
            projections[slot] = projection
        }
        return (snapshots, matchesPrevious, capturedCount)
    }

    @MainActor
    mutating func projection(
        for item: RenderItem,
        pinningWith texturePins: inout DynamicTextureFramePinRegistry
    ) -> RasterMaterialProjection {
        let slot = Int(item.materialIdentitySlot)
        guard slot > 0 else {
            return RasterMaterialProjection(
                RasterMaterialSnapshot(material: item.material, pinningWith: &texturePins))
        }
        if slot < projections.count, let cached = projections[slot] {
            return cached
        }
        let projection: RasterMaterialProjection
        if let material = item.material {
            projection = reuse(material, slot: item.materialIdentitySlot, pinningWith: &texturePins)?.projection
                ?? fresh(material, slot: item.materialIdentitySlot, pinningWith: &texturePins)
        } else {
            projection = RasterMaterialProjection(RasterMaterialSnapshot(material: nil, pinningWith: &texturePins))
        }
        if slot >= projections.count {
            projections.append(contentsOf: repeatElement(nil, count: slot - projections.count + 1))
        }
        projections[slot] = projection
        return projection
    }

    /// The cache's capture when it still holds and its frame-varying textures become this frame's
    /// choice; `nil` otherwise.
    @MainActor
    private func reuse(
        _ material: any Material,
        slot: UInt32,
        pinningWith texturePins: inout DynamicTextureFramePinRegistry
    ) -> RasterMaterialCaptureCache.Hit? {
        guard let hit = cache?.lookup(slot: slot, material: material) else { return nil }
        for variant in hit.variants where !texturePins.adopt(variant) { return nil }
        return hit
    }

    /// A fresh capture, which the cache then records.
    @MainActor
    private func fresh(
        _ material: any Material,
        slot: UInt32,
        pinningWith texturePins: inout DynamicTextureFramePinRegistry
    ) -> RasterMaterialProjection {
        let projection = RasterMaterialProjection(RasterMaterialSnapshot(material: material, pinningWith: &texturePins))
        cache?.store(slot: slot, material: material, projection: projection)
        return projection
    }
}

/// A captured material plus the scalars every hot render item derives from it.
///
/// Those scalars are pure functions of the snapshot, so deriving them per item re-walked the
/// multi-payload material enum five times for each of (at T1 scale) 10,000 items that share 16
/// materials. Deriving them once per material and carrying them alongside the snapshot makes the
/// per-item projection a struct copy.
struct RasterMaterialProjection {
    /// The capture, shared by every item that draws it.
    let box: RasterMaterialBox
    var snapshot: RasterMaterialSnapshot { box.value }
    let cullMode: MaterialCullMode
    let transmission: Float
    let opacityThreshold: Float
    let kind: RasterMaterialKind
    let depthPolicyHash: Int
    let reducesResolution: Bool
    let isAdditive: Bool

    init(_ snapshot: RasterMaterialSnapshot) {
        self.box = RasterMaterialBox(snapshot)
        self.cullMode = snapshot.cullMode
        self.transmission = snapshot.rasterTransmission
        self.opacityThreshold = snapshot.rasterOpacityThreshold
        self.kind = snapshot.kind
        self.depthPolicyHash = snapshot.rasterDepthPolicyHash
        self.reducesResolution = snapshot.reducesRasterResolution
        self.isAdditive = snapshot.rasterBlendsAdditively
    }
}

/// One immutable material capture, shared by reference among the items that draw it.
///
/// Besides the capture it carries the bindings raster backends prepared from it, so that frames which
/// reuse the capture skip the preparation (``preparedBinding(for:at:)``). Those are the one mutable part,
/// behind a lock, and each is its owner's alone: renderers that share a capture never replay each
/// other's.
final class RasterMaterialBox: @unchecked Sendable {
    /// A binding one owner prepared, and the owner's resource generation it was prepared at.
    private struct PreparedBinding {
        let owner: MaterialBindingOwner
        let generation: UInt64
        let value: AnyObject
    }

    /// How many owners' bindings a capture keeps at once: a live view and an output or two. Past that the
    /// oldest goes, and its owner prepares once more.
    private static let maximumBindingOwners = 4

    let value: RasterMaterialSnapshot
    /// The registered shader a shader material draws with; `nil` for every other material. Read by the
    /// draw loop to pick a pipeline without copying the material out of the box.
    let shaderID: String?
    /// How a texture material samples its maps; `nil` for every other material.
    let textureFiltering: MaterialTextureFiltering?
    /// What injected reflections see of the material: `x` the roughness of its smoothest lobe, `y` its
    /// metallic (``RenderFrameSnapshot/reflectionSurface(of:)``).
    let reflectionSurface: SIMD2<Float>
    private let bindingLock = NSLock()
    /// The bindings prepared from this capture, the most recently stored last.
    private var bindings: [PreparedBinding] = []

    init(_ value: RasterMaterialSnapshot) {
        self.value = value
        reflectionSurface = RenderFrameSnapshot.reflectionSurface(of: value)
        switch value {
        case .shader(let material):
            shaderID = material.shaderID
            textureFiltering = nil
        case .texture(let material):
            shaderID = nil
            textureFiltering = material.textureFiltering
        case .basic, .grid, .portalBackdrop, .fallback:
            shaderID = nil
            textureFiltering = nil
        }
    }

    /// The binding `owner` prepared from this capture at its resource `generation`, or `nil` when it
    /// prepared none or prepared it at another generation. Another owner's binding is never returned.
    func preparedBinding(for owner: MaterialBindingOwner, at generation: UInt64) -> AnyObject? {
        bindingLock.lock()
        defer { bindingLock.unlock() }
        guard let binding = bindings.last(where: { $0.owner == owner }), binding.generation == generation else {
            return nil
        }
        return binding.value
    }

    /// Keeps `owner`'s binding prepared from this capture at its resource `generation`, in place of the
    /// one it kept before.
    func storePreparedBinding(_ value: AnyObject, for owner: MaterialBindingOwner, generation: UInt64) {
        bindingLock.lock()
        defer { bindingLock.unlock() }
        bindings.removeAll { $0.owner == owner }
        if bindings.count == Self.maximumBindingOwners {
            bindings.removeFirst()
        }
        bindings.append(PreparedBinding(owner: owner, generation: generation, value: value))
    }
}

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

/// Coarse discriminator of a ``RasterMaterialSnapshot`` case, precomputed so hot per-frame passes
/// can branch on the material family without walking the multi-payload snapshot enum (and its
/// texture-reference arrays) each frame.
public enum RasterMaterialKind: UInt8, Sendable, Equatable {
    case basic, grid, texture, portalBackdrop, shader, fallback
}

/// Hot, contiguous per-object render data read by every per-frame raster pass.
///
/// This is a plain-old-data value: it holds no `String`, class reference, or array, so a
/// ``RasterRenderItemStore`` of these copies and iterates without ARC traffic. The heavy material
/// snapshot and diagnostic name live in the parallel ``RasterRenderItemCold`` array, reached by
/// ``coldIndex`` only where a pass genuinely needs them (material binding during draw encoding).
///
/// The derived material-policy fields (``cullMode``, ``rasterTransmission``, ``materialKind``,
/// ``depthPolicyHash``, ``castsShadow``, ``reducesResolution``) are snapshot-time projections of the
/// cold material, so the hot passes never touch the cold enum: policy hashing, transparent/shadow
/// classification, and the layer split all read this struct alone.
public struct RasterRenderItemHot: Sendable {
    /// Stable renderer object identity used by overlays, outlines, and visibility systems.
    public let objectID: RendererObjectID
    let visibilityObjectID: UInt64
    /// Immutable position in the owning frame snapshot's draw-uniform array. Every raster pass uses
    /// this same index as `baseInstance`, so a single upload can be reused for the whole frame. An
    /// instance-set cluster occupies ``instanceCount`` consecutive records from here, so this is the
    /// running sum of the preceding items' instance counts.
    let instanceBufferIndex: Int
    /// Mesh copies this item draws: 1, or an instance-set cluster's size. The cluster's transforms
    /// live in the cold record's ``RasterRenderItemCold/instances``.
    let instanceCount: Int
    /// The instance block's generation (0 for an ordinary item); stands in for the per-instance
    /// matrices in content signatures.
    let instanceGeneration: UInt64
    /// GPU resource cache key for the mesh used by this item.
    public let mesh: RenderMeshResourceKey
    /// The mesh whose place in the surface atlas the item reads instead of its own (``Mesh/lightmapSource``).
    let lightmapSource: RenderMeshResourceKey?
    /// Dense per-collect identity of ``mesh`` (see ``RenderItem/meshIdentitySlot``). A raster pass
    /// resolves each mesh's GPU buffers once per frame into an array indexed by this slot, so the
    /// draw loop indexes an array instead of locking the resource cache and hashing ``mesh`` per draw.
    let meshSlot: UInt32
    /// Whether this mesh uses an index buffer or sequential vertex triples.
    let geometryKind: RasterGeometryKind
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
    /// Rasterizer depth offset for the camera's depth passes (see ``MeshComponent/depthBias``).
    public let depthBias: MeshDepthBias
    /// The lights this item receives (see ``MeshComponent/lightingChannels``).
    public let lightingChannels: LightingChannels
    /// Cull mode the raster pipeline should use for this item's material.
    public let cullMode: MaterialCullMode
    /// Transmission value used by realtime transparent sorting and raster shading.
    public let rasterTransmission: Float
    /// Coarse material family used by depth-policy and portal checks without touching the cold enum.
    public let materialKind: RasterMaterialKind
    /// Dense material identity assigned by the collector for this frame (0 means no material).
    let materialIdentitySlot: UInt32
    /// Whether the collector supplied a complete compatibility key and the material is safe for
    /// automatic opaque batching. Transparent and reduced-resolution items are always ineligible.
    let isInstanceBatchEligible: Bool
    /// Precomputed depth-policy hash (see ``RasterMaterialSnapshot/rasterDepthPolicyHash``), folded
    /// into the Hi-Z visibility signature so it changes exactly when the depth policy does.
    let depthPolicyHash: Int
    /// Whether this item can cast an opaque shadow: not transmissive and not a portal backdrop.
    /// A cutout caster is included here — it casts through the alpha-tested shadow pipelines.
    let castsShadow: Bool
    /// Whether this item alpha-tests (``RasterMaterialSnapshot/rasterOpacityThreshold`` > 0). Selects
    /// the cutout pipeline variant in the depth, shadow and velocity passes, which is why it is hot:
    /// those passes bucket items without touching the cold material.
    let isAlphaCutout: Bool
    /// Whether this item is a shader shell flagged for reduced-resolution transparent rendering.
    let reducesResolution: Bool
    /// Whether this item's stock material blends additively (``SurfaceBlendMode/additive``). Selects
    /// the additive twin of the transparent pipeline, and with weighted OIT moves the item out of the
    /// OIT pass into its own draw into the scene colour.
    let isAdditive: Bool
    /// Index of this item's ``RasterRenderItemCold`` sibling in the owning store. Travels with the
    /// hot value when passes reshuffle items into draw buckets, so cold material data stays reachable.
    let coldIndex: Int

    /// Projects a live ``RenderItem`` (plus its already-captured material snapshot) into hot data.
    @MainActor
    init(item: RenderItem, material: RasterMaterialSnapshot, coldIndex: Int) {
        self.init(item: item, material: RasterMaterialProjection(material), coldIndex: coldIndex,
                  instanceBufferIndex: coldIndex)
    }

    /// Projects a live ``RenderItem`` into hot data using a material whose derived scalars were
    /// computed once for every item sharing it.
    @MainActor
    init(item: RenderItem, material: RasterMaterialProjection, coldIndex: Int, instanceBufferIndex: Int) {
        // One binding: `item.mesh` was read seven times here, and each read is a formal access to a
        // struct holding COW buffers.
        let mesh = item.mesh
        let isNonIndexed = mesh.indices.isEmpty
        let vertexCount = mesh.vertices.count
        self.objectID = RendererObjectID(node: item.node)
        // The items of one instance set share the node, but each needs its own occlusion history:
        // node identities stay far below bit 40, and salts below 2^24.
        self.visibilityObjectID = item.node.visibilityID ^ (item.visibilitySalt << 40)
        self.instanceBufferIndex = instanceBufferIndex
        self.instanceCount = item.instanceCount
        self.instanceGeneration = item.instances?.generation ?? 0
        self.mesh = RenderMeshResourceKey(meshID: mesh.id, contentVersion: mesh.contentVersion)
        self.lightmapSource = mesh.lightmapSource.map {
            RenderMeshResourceKey(meshID: $0.meshID, contentVersion: $0.contentVersion)
        }
        self.meshSlot = item.meshIdentitySlot
        self.geometryKind = isNonIndexed ? .nonIndexed : .indexed
        self.vertexCount = vertexCount
        self.triangleCount = isNonIndexed ? vertexCount / 3 : mesh.indices.count / 3
        self.localBounds = mesh.bounds
        self.worldBounds = item.worldBounds
        self.worldMatrix = item.worldMatrix
        self.normalMatrix = item.normalMatrix
        self.traversalIndex = item.traversalIndex
        self.renderLayer = item.renderLayer
        self.ignoresClipPlane = item.ignoresClipPlane
        self.depthBias = item.depthBias
        self.lightingChannels = item.lightingChannels
        let transmission = material.transmission
        let kind = material.kind
        self.cullMode = material.cullMode
        self.rasterTransmission = transmission
        self.materialKind = kind
        self.materialIdentitySlot = item.materialIdentitySlot
        self.isInstanceBatchEligible = item.isInstanceBatchEligible
            && transmission <= 0.001
            && !material.reducesResolution
        self.depthPolicyHash = material.depthPolicyHash
        self.castsShadow = transmission <= 0.001 && kind != .portalBackdrop
        self.isAlphaCutout = material.opacityThreshold > 0
        self.reducesResolution = material.reducesResolution
        self.isAdditive = material.isAdditive
        self.coldIndex = coldIndex
    }
}

extension RasterRenderItemHot {
    /// The one object identity every direct item shares: direct items take no part in selection
    /// outlines until they carry identities of their own.
    private final class DirectItemIdentity: Sendable {
        static let shared = DirectItemIdentity()
    }

    /// Projects item `index` of a direct frame into hot data, with the frame's dense `meshSlot` for its mesh.
    init(direct item: DirectRenderItem, material: RasterMaterialProjection, meshSlot: UInt32, index: Int) {
        let transmission = material.transmission
        let kind = material.kind

        self.objectID = RendererObjectID(rawValue: ObjectIdentifier(DirectItemIdentity.shared))
        // The top bit keeps the host's identities apart from node visibility identities.
        self.visibilityObjectID = item.id | (1 << 63)
        self.instanceBufferIndex = index
        self.instanceCount = 1
        self.instanceGeneration = 0
        self.mesh = item.mesh.key
        self.lightmapSource = nil
        self.meshSlot = meshSlot
        self.geometryKind = item.mesh.isIndexed ? .indexed : .nonIndexed
        self.vertexCount = item.mesh.vertexCount
        self.triangleCount = item.mesh.triangleCount
        self.localBounds = item.mesh.bounds
        self.worldBounds = item.mesh.bounds?.transformed(by: item.worldMatrix)
        self.worldMatrix = item.worldMatrix
        self.normalMatrix = item.worldMatrix.normalMatrix
        self.traversalIndex = index
        self.renderLayer = .main
        self.ignoresClipPlane = false
        self.depthBias = .none
        self.lightingChannels = .all
        self.cullMode = material.cullMode
        self.rasterTransmission = transmission
        self.materialKind = kind
        self.materialIdentitySlot = 0
        self.isInstanceBatchEligible = false
        self.depthPolicyHash = material.depthPolicyHash
        self.castsShadow = transmission <= 0.001 && kind != .portalBackdrop
        self.isAlphaCutout = material.opacityThreshold > 0
        self.reducesResolution = material.reducesResolution
        self.isAdditive = material.isAdditive
        self.coldIndex = index
    }
}

extension RasterRenderItemHot {
    /// World and normal matrices of copy `index`, read from the item's cold record when the pass has
    /// the cold array; a pass without it (an empty array) can only see ordinary items.
    func copyTransform(_ index: Int, cold: [RasterRenderItemCold]) -> (world: Matrix4x4, normal: simd_float3x3) {
        guard cold.indices.contains(coldIndex) else { return (worldMatrix, normalMatrix) }
        return cold[coldIndex].instanceTransform(index, hot: self)
    }
}

/// Cold per-object render data reached by index from ``RasterRenderItemHot/coldIndex`` only where a
/// pass genuinely needs it: material binding during draw encoding, and diagnostics/overlays.
///
/// Kept out of the hot array so per-frame classification and sorting never copy the material enum or
/// the node name.
public struct RasterRenderItemCold: Sendable {
    /// Node name captured for diagnostics and debug overlays.
    public let nodeName: String
    /// Value-type material snapshot consumed by the raster path when binding a draw.
    public var material: RasterMaterialSnapshot { materialBox.value }
    /// The capture behind ``material``, shared by every item of the frame that draws it, so building
    /// a store retains one reference per item instead of copying the material.
    let materialBox: RasterMaterialBox
    /// For an instance-set cluster: the set's world-space instances (shared, immutable).
    let instances: RenderInstanceBlock?
    /// The cluster's range in ``instances``.
    let instanceRange: Range<Int>

    /// Creates cold data directly from value payloads.
    public init(nodeName: String, material: RasterMaterialSnapshot) {
        self.init(nodeName: nodeName, materialBox: RasterMaterialBox(material), instances: nil,
                  instanceRange: 0..<1)
    }

    init(nodeName: String, materialBox: RasterMaterialBox, instances: RenderInstanceBlock?,
         instanceRange: Range<Int>) {
        self.nodeName = nodeName
        self.materialBox = materialBox
        self.instances = instances
        self.instanceRange = instanceRange
    }

    /// World and normal matrices of every copy the item draws.
    func copyTransforms(hot: RasterRenderItemHot) -> [(world: Matrix4x4, normal: simd_float3x3)] {
        (0..<hot.instanceCount).map { instanceTransform($0, hot: hot) }
    }

    /// World and normal matrices of copy `index` (0-based within this item) of an item whose hot
    /// record is `hot`: the item's own for an ordinary mesh, the instance's for a set cluster.
    func instanceTransform(_ index: Int, hot: RasterRenderItemHot) -> (world: Matrix4x4, normal: simd_float3x3) {
        guard let instances else { return (hot.worldMatrix, hot.normalMatrix) }
        let instance = instanceRange.lowerBound + index
        return (instances.worldMatrices[instance], instances.normalMatrices[instance])
    }
}

/// Lightweight, `Sendable` per-object input for live raster rendering.
///
/// This is the value-façade over a hot/cold item pair (see ``RasterRenderItemHot`` and
/// ``RasterRenderItemCold``), preserving the flat per-item read surface for diagnostics, tests, and
/// non-hot passes. Per-frame hot loops read ``RasterRenderItemStore/hot`` directly instead of
/// materializing this façade, so they stay ARC-free.
///
/// It intentionally does not retain live ``Node``, ``Mesh``, or ``Material`` objects and does not
/// copy mesh vertices/indices every frame.
public struct RasterRenderItemSnapshot: Sendable {
    /// Hot per-item data.
    public let hot: RasterRenderItemHot
    /// Cold per-item data.
    public let cold: RasterRenderItemCold

    /// Stable renderer object identity used by overlays, outlines, and visibility systems.
    public var objectID: RendererObjectID { hot.objectID }
    var visibilityObjectID: UInt64 { hot.visibilityObjectID }
    /// Node name captured for diagnostics and debug overlays.
    public var nodeName: String { cold.nodeName }
    /// GPU resource cache key for the mesh used by this item.
    public var mesh: RenderMeshResourceKey { hot.mesh }
    /// Number of mesh vertices at snapshot time.
    public var vertexCount: Int { hot.vertexCount }
    /// Number of mesh triangles at snapshot time.
    public var triangleCount: Int { hot.triangleCount }
    /// Local-space mesh bounds when available.
    public var localBounds: AxisAlignedBoundingBox? { hot.localBounds }
    /// World-space mesh bounds when available.
    public var worldBounds: AxisAlignedBoundingBox? { hot.worldBounds }
    /// Object-to-world transform matrix.
    public var worldMatrix: Matrix4x4 { hot.worldMatrix }
    /// Normal transform matrix derived from ``worldMatrix``.
    public var normalMatrix: simd_float3x3 { hot.normalMatrix }
    /// Stable traversal order for deterministic sorting and tie-breaking.
    public var traversalIndex: Int { hot.traversalIndex }
    /// Render layer this item belongs to.
    public var renderLayer: MeshRenderLayer { hot.renderLayer }
    /// Whether this item opts out of the scene clip plane (see ``MeshComponent/ignoresClipPlane``).
    public var ignoresClipPlane: Bool { hot.ignoresClipPlane }
    /// Rasterizer depth offset for the camera's depth passes (see ``MeshComponent/depthBias``).
    public var depthBias: MeshDepthBias { hot.depthBias }
    /// Value-type material snapshot consumed by the raster path.
    public var material: RasterMaterialSnapshot { cold.material }
    /// World and normal matrices of every copy the item draws (an instance-set cluster draws several).
    var copyTransforms: [(world: Matrix4x4, normal: simd_float3x3)] { cold.copyTransforms(hot: hot) }

    /// Pairs an already-captured hot/cold item.
    init(hot: RasterRenderItemHot, cold: RasterRenderItemCold) {
        self.hot = hot
        self.cold = cold
    }

    /// Captures one live ``RenderItem`` into a worker-safe value.
    @MainActor
    public init(item: RenderItem) {
        var texturePins = DynamicTextureFramePinRegistry()
        let material = RasterMaterialSnapshot(material: item.material, pinningWith: &texturePins)
        self.hot = RasterRenderItemHot(item: item, material: material, coldIndex: 0)
        self.cold = RasterRenderItemCold(nodeName: item.node.name, material: material)
    }
}

/// Structure-of-arrays storage for one frame's raster render items.
///
/// The ``hot`` array is contiguous plain-old data that every per-frame pass traverses without ARC
/// traffic; the parallel ``cold`` array (same count and order) carries the material snapshot and
/// node name, reached by ``RasterRenderItemHot/coldIndex`` only where a pass binds a material or
/// reports diagnostics. Conforms to `RandomAccessCollection` over the façade element so incidental
/// call sites (tests, selection overlays) keep the flat per-item read surface.
public struct RasterRenderItemStore: Sendable, RandomAccessCollection {
    /// Contiguous hot per-item data.
    public let hot: [RasterRenderItemHot]
    /// Parallel cold per-item data, 1:1 with ``hot`` by index.
    public let cold: [RasterRenderItemCold]
    /// Draw-uniform records the store needs: the sum of its items' instance counts.
    let instanceRecordCount: Int

    /// Creates an empty store.
    public init() {
        self.hot = []
        self.cold = []
        self.instanceRecordCount = 0
    }

    /// Creates a store from parallel hot/cold arrays. The arrays must have equal counts and matching
    /// order; ``RasterRenderItemHot/coldIndex`` of each hot item must equal its position.
    public init(hot: [RasterRenderItemHot], cold: [RasterRenderItemCold]) {
        precondition(hot.count == cold.count, "hot/cold render item arrays must be parallel")
        self.hot = hot
        self.cold = cold
        self.instanceRecordCount = hot.reduce(0) { $0 + $1.instanceCount }
    }

    /// Captures live render items into parallel hot/cold storage.
    @MainActor
    init(items: [RenderItem]) {
        var texturePins = DynamicTextureFramePinRegistry()
        self.init(items: items, pinningWith: &texturePins)
    }

    /// Captures live render items while sharing one dynamic-texture revision registry with the rest
    /// of the owning frame snapshot.
    @MainActor
    init(items: [RenderItem], pinningWith texturePins: inout DynamicTextureFramePinRegistry) {
        var memo = RasterMaterialSnapshotMemo()
        self.init(items: items, pinningWith: &texturePins, reusingMaterialsWith: &memo)
    }

    /// Captures live render items while sharing both the frame's dynamic-texture registry and its
    /// per-material snapshot memo, so a material shared by many items is captured once per frame.
    ///
    /// `forShadows` marks the shadow-caster store: an instance-set cluster whose material cannot cast
    /// (transmissive) stays one non-casting item there instead of one item per instance, since no
    /// shadow pass draws it.
    @MainActor
    init(
        items: [RenderItem],
        pinningWith texturePins: inout DynamicTextureFramePinRegistry,
        reusingMaterialsWith memo: inout RasterMaterialSnapshotMemo,
        forShadows: Bool = false
    ) {
        var hot: [RasterRenderItemHot] = []
        var cold: [RasterRenderItemCold] = []
        hot.reserveCapacity(items.count)
        cold.reserveCapacity(items.count)
        var records = 0
        func append(_ item: RenderItem, _ material: RasterMaterialProjection) {
            hot.append(RasterRenderItemHot(item: item, material: material, coldIndex: hot.count,
                                           instanceBufferIndex: records))
            cold.append(RasterRenderItemCold(nodeName: item.node.name, materialBox: material.box,
                                             instances: item.instances, instanceRange: item.instanceRange))
            records += item.instanceCount
        }
        for item in items {
            let material = memo.projection(for: item, pinningWith: &texturePins)
            // A cluster whose material the instanced path cannot batch (transmissive, blended, reduced
            // resolution) draws per instance through the scalar path, sorted with the other
            // transparent items.
            if item.instances != nil, material.transmission > 0.001 || material.reducesResolution,
               !forShadows || material.transmission <= 0.001 {
                item.forEachExpandedInstance { append($0, material) }
            } else {
                append(item, material)
            }
        }
        self.hot = hot
        self.cold = cold
        self.instanceRecordCount = records
    }

    public var startIndex: Int { hot.startIndex }
    public var endIndex: Int { hot.endIndex }
    public func index(after i: Int) -> Int { hot.index(after: i) }
    public func index(before i: Int) -> Int { hot.index(before: i) }

    /// Materializes the façade for one item. Hot passes read ``hot`` directly instead.
    public subscript(position: Int) -> RasterRenderItemSnapshot {
        RasterRenderItemSnapshot(hot: hot[position], cold: cold[position])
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
            return material.surface.rasterRoutingTransmission
        case .grid(let material):
            return material.surface.rasterRoutingTransmission
        case .texture(let material):
            return material.surface.rasterRoutingTransmission
        case .shader(let material):
            return material.rasterTransmission
        case .portalBackdrop, .fallback:
            return 0
        }
    }

    /// Alpha-cutout threshold used by the raster passes; `0` means the material does not alpha-test.
    ///
    /// A cutout material is *opaque* for queueing purposes — it keeps depth writes, shadow casting
    /// and instance batching — so this is a separate signal from ``rasterTransmission`` rather than a
    /// transmission value.
    /// Whether the material adds to what is behind it (``SurfaceBlendMode/additive``); stock
    /// materials only.
    public var rasterBlendsAdditively: Bool {
        switch self {
        case .basic(let material): return material.surface.blendMode == .additive
        case .grid(let material): return material.surface.blendMode == .additive
        case .texture(let material): return material.surface.blendMode == .additive
        case .shader, .portalBackdrop, .fallback: return false
        }
    }

    public var rasterOpacityThreshold: Float {
        switch self {
        case .basic(let material):
            return material.surface.opacityThreshold
        case .grid(let material):
            return material.surface.opacityThreshold
        case .texture(let material):
            return material.surface.opacityThreshold
        case .shader:
            // A registered shader material's fragment is host code the engine cannot alpha-test, so
            // the channel is deliberately inert here rather than cutting shadows and depth out of a
            // surface the colour pass still draws solid. Hosts mask inside their own fragment.
            return 0
        case .portalBackdrop, .fallback:
            return 0
        }
    }

    /// Coarse material family, precomputed into ``RasterRenderItemHot/materialKind`` so hot passes
    /// branch on it without re-walking this enum's payloads.
    public var kind: RasterMaterialKind {
        switch self {
        case .basic: return .basic
        case .grid: return .grid
        case .texture: return .texture
        case .portalBackdrop: return .portalBackdrop
        case .shader: return .shader
        case .fallback: return .fallback
        }
    }

    /// For a capture that stays valid until its material changes or one of these textures moves on,
    /// its pinned frame-varying textures (none for basic and grid surfaces); `nil` for portal
    /// backdrops, shader materials and fallbacks, which are recaptured every frame.
    var cacheableFrameVaryingReferences: [TextureReference]? {
        switch self {
        case .basic, .grid: return []
        case .texture(let material):
            let references = material.frameVaryingReferences
            return references.allSatisfy { $0.frameStamp != nil } ? references : nil
        case .shader(let material):
            let references = material.textures.filter { !$0.isFrameInvariant }
            return references.allSatisfy { $0.frameStamp != nil } ? references : nil
        case .portalBackdrop, .fallback: return nil
        }
    }

    /// Whether this is a shader shell flagged for reduced-resolution transparent rendering.
    var reducesRasterResolution: Bool {
        guard case .shader(let material) = self else { return false }
        return material.reducedResolution?.reducesResolution == true
    }

    /// Stable hash of the fields that decide this material's depth-write / opacity policy, folded
    /// into the Hi-Z visibility signature. The value distinguishes the material families and, for a
    /// registered shader, the policy-relevant shader state, so the signature changes exactly when the
    /// depth policy does.
    var rasterDepthPolicyHash: Int {
        switch self {
        case .basic(let material):
            var hasher = Hasher()
            hasher.combine(0)
            hasher.combine(material.surface.opacityThreshold)
            return hasher.finalize()
        case .grid:
            return 1
        case .texture(let material):
            var hasher = Hasher()
            hasher.combine(2)
            hasher.combine(material.surface.opacityThreshold)
            if material.surface.opacityThreshold > 0 {
                // Match alpha-cutout source precedence. Content identity includes pinned dynamic
                // pixels and animation selection; allocation-stable TextureReference alone does not.
                let source = material.opacityTexture ?? material.diffuseTexture
                hasher.combine(source?.contentKey)
                hasher.combine(material.opacityTexture != nil)
                hasher.combine(material.uvTransform.offset.x)
                hasher.combine(material.uvTransform.offset.y)
                hasher.combine(material.uvTransform.scale.x)
                hasher.combine(material.uvTransform.scale.y)
            }
            return hasher.finalize()
        case .portalBackdrop:
            return 3
        case .shader(let material):
            var hasher = Hasher()
            hasher.combine(5)
            hasher.combine(material.shaderID)
            hasher.combine(material.rasterBlendMode.rawValue)
            hasher.combine(material.rasterTransmission.bitPattern)
            hasher.combine(material.fallback.lightingEnabled)
            hasher.combine(material.fallback.isEmissive)
            return hasher.finalize()
        case .fallback:
            return 4
        }
    }

    /// Captures supported runtime material types into raster-safe value data.
    public init(material: (any Material)?) {
        var texturePins = DynamicTextureFramePinRegistry()
        self.init(material: material, pinningWith: &texturePins)
    }

    /// Captures supported runtime material types using the owning frame's first-observation wins
    /// dynamic-texture registry.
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
            if let baked = material.baked {
                self = .texture(RenderTextureMaterialSnapshot(
                    material: baked,
                    pinningWith: &texturePins))
            } else {
                self = .shader(RasterShaderMaterialSnapshot(
                    material: material,
                    pinningWith: &texturePins))
            }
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
        var texturePins = DynamicTextureFramePinRegistry()
        self.init(material: material, pinningWith: &texturePins)
    }

    init(
        material: ShaderMaterial,
        pinningWith texturePins: inout DynamicTextureFramePinRegistry
    ) {
        self.shaderID = material.shaderID
        self.parameters = material.parameters
        self.textures = material.textures.prefix(ShaderMaterial.maximumTextureCount).map {
            texturePins.pin($0)
        }
        self.fallback = RenderBasicMaterialSnapshot(shaderFallback: material)
        self.rasterBlendMode = material.rasterBlendMode
        self.cullMode = material.cullMode
        self.reducedResolution = material.reducedResolution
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
        var texturePins = DynamicTextureFramePinRegistry()
        self.shaderID = shaderID
        self.parameters = parameters
        self.textures = textures.prefix(ShaderMaterial.maximumTextureCount).map {
            texturePins.pin($0)
        }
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
    /// Where layer scroll animation reads its time (mirrors ``PortalBackdropMaterial/timeSource``).
    public let timeSource: MaterialAnimationTimeSource
    /// Host-supplied phase in seconds used when ``timeSource`` is `.manual` (mirrors
    /// ``PortalBackdropMaterial/animationPhase``).
    public let animationPhase: Float

    /// Captures a live portal backdrop material.
    public init(material: PortalBackdropMaterial) {
        var texturePins = DynamicTextureFramePinRegistry()
        self.init(material: material, pinningWith: &texturePins)
    }

    init(
        material: PortalBackdropMaterial,
        pinningWith texturePins: inout DynamicTextureFramePinRegistry
    ) {
        self.layers = Self.pinDynamicTextures(in: material.layers, pinningWith: &texturePins)
        self.projection = material.projection
        self.depthBehavior = material.depthBehavior
        self.fallbackColor = material.fallbackColor
        self.colorEncoding = material.colorEncoding
        self.cullMode = material.cullMode
        self.timeSource = material.timeSource
        self.animationPhase = material.animationPhase
    }

    /// Creates a portal backdrop snapshot directly from value data.
    public init(
        layers: [PortalBackdropLayer] = [],
        projection: PortalBackdropProjection = .cameraDirection,
        depthBehavior: PortalBackdropDepthBehavior = .portal,
        fallbackColor: Vector3 = Vector3(0.07, 0.08, 0.11),
        colorEncoding: ColorEncoding = .sRGB,
        cullMode: MaterialCullMode = .none,
        timeSource: MaterialAnimationTimeSource = .renderer,
        animationPhase: Float = 0
    ) {
        var texturePins = DynamicTextureFramePinRegistry()
        self.layers = Self.pinDynamicTextures(in: layers, pinningWith: &texturePins)
        self.projection = projection
        self.depthBehavior = depthBehavior
        self.fallbackColor = fallbackColor
        self.colorEncoding = colorEncoding
        self.cullMode = cullMode
        self.timeSource = timeSource
        self.animationPhase = animationPhase
    }

    private static func pinDynamicTextures(
        in layers: [PortalBackdropLayer],
        pinningWith texturePins: inout DynamicTextureFramePinRegistry
    ) -> [PortalBackdropLayer] {
        layers.prefix(PortalBackdropMaterial.maximumLayerCount).map { layer in
            var pinned = layer
            pinned.texture = texturePins.pin(layer.texture)
            return pinned
        }
    }

    /// Cache-key projection that preserves material equality while dropping frame-owned pinned
    /// dynamic-texture revisions (mirrors `RenderTextureMaterialSnapshot.unpinnedIdentity`).
    /// Dynamic revisions travel separately in `TextureReferenceContentKey`.
    var unpinnedIdentity: RasterPortalBackdropMaterialSnapshot {
        RasterPortalBackdropMaterialSnapshot(unpinnedIdentityOf: self)
    }

    private init(unpinnedIdentityOf snapshot: RasterPortalBackdropMaterialSnapshot) {
        self.layers = snapshot.layers.map { layer in
            var unpinned = layer
            unpinned.texture = layer.texture?.unpinnedIdentity
            return unpinned
        }
        self.projection = snapshot.projection
        self.depthBehavior = snapshot.depthBehavior
        self.fallbackColor = snapshot.fallbackColor
        self.colorEncoding = snapshot.colorEncoding
        self.cullMode = snapshot.cullMode
        self.timeSource = snapshot.timeSource
        self.animationPhase = snapshot.animationPhase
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
    /// Optional object highlight settings for hover feedback.
    public var objectHighlights: RendererObjectHighlightSettings?
    /// Whether the raster path should force wireframe rendering.
    public var isWireframeModeEnabled: Bool
    /// Probe-volume settings captured for this frame. Off by default.
    public var probeVolume = RendererProbeVolumeSettings()
    /// The baked lightmap of walls, floors and ceilings (``RendererLightmapSettings``).
    public var lightmap = RendererLightmapSettings()
    /// Internal per-frame A/B capture for automatic opaque mesh instancing. Kept out of the public
    /// renderer contract; tests and emergency fallback toggle it on `MetalRenderer` before capture.
    var usesInstancedMeshDrawing = true
    /// The surface channel group host surfaces write instead of their lighting this frame, if any.
    var surfaceChannelView: SurfaceChannelView?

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
    /// Semantic colour format for the target.
    public var colorFormat: RendererColorFormat
    /// Backend-neutral depth/stencil format for the target, when present.
    public var depthStencilFormat: RendererDepthStencilFormat?

    /// Creates a render target snapshot from value-only target metadata.
    public init(
        width: Int = 1,
        height: Int = 1,
        sampleCount: Int = 1,
        colorFormat: RendererColorFormat = .automatic,
        depthStencilFormat: RendererDepthStencilFormat? = nil
    ) {
        self.width = max(1, width)
        self.height = max(1, height)
        self.sampleCount = max(1, sampleCount)
        self.colorFormat = colorFormat
        self.depthStencilFormat = depthStencilFormat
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
    /// Visible main-pass items to render, in hot/cold structure-of-arrays storage.
    public let visibleItems: RasterRenderItemStore
    /// Items that may cast shadows for this frame, in hot/cold structure-of-arrays storage.
    public let shadowItems: RasterRenderItemStore
    /// Texture references captured at the same main-actor instant as the material parameters above.
    /// Dynamic references retain an immutable COW revision snapshot for worker-side preflight; their
    /// stable hash identity remains unchanged so the renderer continues reusing one GPU allocation.
    let activeTextureReferences: Set<TextureReference>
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
    /// Geometry snapshot for the hybrid RT-on-raster consumers — the SSR ray-traced miss
    /// fallback's shared acceleration structure + material triangles, and the ray-traced shadow
    /// mask's TLAS — captured here (main actor — geometry snapshotting walks live objects) so the
    /// render worker can prepare the GPU resources without touching isolated state. `nil` unless
    /// requested at capture (a consumer enabled on a ray-tracing device); requires the collector
    /// to have built `sceneItems` this frame.
    public let rayTracedSceneSnapshot: SceneRenderSnapshot?

    private let geometryIdentity: CollectedGeometryIdentity?
    private let materialCaptures: [RasterMaterialSnapshot]
    private let materialContentKeys: Set<TextureReferenceContentKey>
    /// Binding slot order and the capture cache state the captures were taken at, so the next live
    /// frame can prove its materials unchanged without capturing or comparing them.
    private let materialSlots: [UInt32]
    private let materialCacheState: (cache: ObjectIdentifier, generation: UInt64)?
    /// Test seam: materials captured this frame (the rest were served by the capture cache).
    let capturedMaterialCount: Int
    /// Test seam: static mesh stores were retained while dynamic frame values were recaptured.
    let reusedItemStores: Bool

    /// Captures one render submission into a worker-safe frame snapshot. Materials, particles and
    /// optional hybrid RT geometry share one immutable revision of each dynamic texture.
    /// Live authoring edits after this capture do not change the submitted frame.
    /// `capturesRayTracedSceneSnapshot` additionally captures ``rayTracedSceneSnapshot`` for
    /// frames with an active hybrid RT-on-raster consumer (SSR fallback / ray-traced shadows).
    @MainActor
    public init(
        submission: SceneRenderSubmission,
        camera: CameraComponent,
        volumetric: RendererVolumetricSettings = RendererVolumetricSettings(),
        settings: RenderFrameSettingsSnapshot? = nil,
        target: RenderFrameTargetSnapshot = RenderFrameTargetSnapshot(),
        time: Float = 0,
        capturesRayTracedSceneSnapshot: Bool = false
    ) {
        self.init(submission: submission, camera: camera, volumetric: volumetric, settings: settings,
                  target: target, time: time, capturesRayTracedSceneSnapshot: capturesRayTracedSceneSnapshot,
                  reusingGeometryFrom: nil)
    }

    @MainActor
    private init(
        submission: SceneRenderSubmission,
        camera: CameraComponent,
        volumetric: RendererVolumetricSettings = RendererVolumetricSettings(),
        settings: RenderFrameSettingsSnapshot? = nil,
        target: RenderFrameTargetSnapshot = RenderFrameTargetSnapshot(),
        time: Float = 0,
        capturesRayTracedSceneSnapshot: Bool,
        reusingGeometryFrom previous: RenderFrameSnapshot?,
        materialCache: RasterMaterialCaptureCache? = nil
    ) {
        self.camera = RenderCameraSnapshot(camera: camera)
        self.settings = settings ?? RenderFrameSettingsSnapshot(volumetric: volumetric)
        self.target = target
        self.time = time.isFinite ? max(0, time) : 0
        var texturePins = DynamicTextureFramePinRegistry()
        // One memo across both stores: shadow casters are a subset of the same scene and reuse the
        // same materials, so a caster costs no extra material capture.
        var materialMemo = RasterMaterialSnapshotMemo(cache: materialCache)
        self.geometryIdentity = submission.geometryIdentity
        let bindings = submission.materialBindings ?? []
        self.materialSlots = bindings.map(\.slot)
        // Same slot order as the previous capture: a cache hit no newer than that capture is exactly
        // its capture at that position, so only newer entries and fresh captures are compared.
        var aligned: RasterMaterialSnapshotMemo.Alignment?
        if let materialCache, let previous, submission.materialBindings != nil,
           let state = previous.materialCacheState, state.cache == ObjectIdentifier(materialCache),
           previous.materialSlots == materialSlots {
            aligned = RasterMaterialSnapshotMemo.Alignment(captures: previous.materialCaptures,
                                                           generation: state.generation)
        }
        let capture = materialMemo.capture(bindings: bindings, alignedWith: aligned, pinningWith: &texturePins)
        materialCache?.trim(toSlotCount: Int(materialSlots.max() ?? 0) + 1)
        self.materialCaptures = capture.snapshots
        self.capturedMaterialCount = capture.capturedCount
        // Frame-invariant references' content keys are their identities, which the captures already
        // compare; only frame-varying ones (dynamic revisions, animated frames) add information.
        self.materialContentKeys = Set(texturePins.pinnedValues.lazy.filter { !$0.isFrameInvariant }.map(\.contentKey))
        let capturesMatch = aligned != nil ? capture.matchesPrevious : previous?.materialCaptures == materialCaptures
        let materialsUnchanged = capturesMatch && previous?.materialContentKeys == materialContentKeys
        self.materialCacheState = materialCache.map { (ObjectIdentifier($0), $0.generation) }
        let canReuse = geometryIdentity != nil
            && previous?.geometryIdentity === geometryIdentity
            && submission.materialBindings != nil
            && materialsUnchanged
        if canReuse, let previous {
            self.visibleItems = previous.visibleItems
            self.shadowItems = previous.shadowItems
            self.reusedItemStores = true
        } else {
            self.visibleItems = RasterRenderItemStore(
                items: submission.renderItems, pinningWith: &texturePins, reusingMaterialsWith: &materialMemo)
            self.shadowItems = RasterRenderItemStore(
                items: submission.shadowItems, pinningWith: &texturePins, reusingMaterialsWith: &materialMemo,
                forShadows: true)
            self.reusedItemStores = false
        }
        if capturesRayTracedSceneSnapshot {
            if canReuse, let traced = previous?.rayTracedSceneSnapshot {
                self.rayTracedSceneSnapshot = SceneRenderSnapshot(
                    reusingGeometryFrom: traced, submission: submission, camera: self.camera,
                    volumetric: self.settings.volumetric)
            } else {
                self.rayTracedSceneSnapshot = SceneRenderSnapshot(
                    submission: submission, camera: self.camera, volumetric: self.settings.volumetric,
                    capturesViewDependentSets: false, pinningWith: &texturePins)
            }
        } else {
            self.rayTracedSceneSnapshot = nil
        }
        self.particleBatches = submission.particleBatches.map { batch in
            var pinned = batch
            pinned.texture = texturePins.pin(batch.texture)
            return pinned
        }
        // Collect any residency-only references after material and particle capture. References used
        // for binding therefore choose the revision, and the preflight set derives from that exact
        // frame-local choice rather than independently re-snapshotting the live asset.
        //
        // Frame-invariant references pin to themselves, so the submission's set is shared as is and
        // only frame-varying references (and pinned ones the submission lacks) are added; the result
        // equals pinning every reference.
        var activeTextureReferences = submission.activeTextureReferences
        for reference in submission.activeTextureReferences where !reference.isFrameInvariant {
            activeTextureReferences.update(with: texturePins.pin(reference))
        }
        for reference in texturePins.pinnedValues
        where !reference.isFrameInvariant || !activeTextureReferences.contains(reference) {
            activeTextureReferences.update(with: reference)
        }
        self.activeTextureReferences = activeTextureReferences
        self.lights = submission.lights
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

    /// Reuses only geometry-compatible item stores. The retained collection identity must match,
    /// proving unchanged mesh membership, transforms and view even after interleaved collection.
    /// A collector cache hit alone is insufficient. Current unique materials and texture
    /// content keys decide store compatibility here; lights, particles, camera and RT scalars always
    /// recapture. No live authoring reference crosses the snapshot boundary (`materialCache` stays
    /// with the renderer on the main actor).
    @MainActor
    init(
        reusingItemStoresFrom previous: RenderFrameSnapshot,
        submission: SceneRenderSubmission,
        camera: CameraComponent,
        settings: RenderFrameSettingsSnapshot,
        target: RenderFrameTargetSnapshot,
        time: Float,
        materialCache: RasterMaterialCaptureCache? = nil
    ) {
        self.init(submission: submission, camera: camera, settings: settings, target: target, time: time,
                  capturesRayTracedSceneSnapshot: previous.rayTracedSceneSnapshot != nil,
                  reusingGeometryFrom: previous, materialCache: materialCache)
    }

    /// A live frame without a reusable predecessor that still reads and seeds the renderer's material
    /// capture cache.
    @MainActor
    init(
        submission: SceneRenderSubmission,
        camera: CameraComponent,
        settings: RenderFrameSettingsSnapshot,
        target: RenderFrameTargetSnapshot,
        time: Float,
        capturesRayTracedSceneSnapshot: Bool,
        materialCache: RasterMaterialCaptureCache
    ) {
        self.init(submission: submission, camera: camera, settings: settings, target: target, time: time,
                  capturesRayTracedSceneSnapshot: capturesRayTracedSceneSnapshot,
                  reusingGeometryFrom: nil, materialCache: materialCache)
    }

    /// Captures a direct frame: its items become the visible store, those that cast shadows the shadow store.
    /// Nothing is collected and no live object is read.
    ///
    /// - Parameters:
    ///   - frame: The frame. Its materials must hold no texture references.
    ///   - camera: The frame's camera, its aspect matched to `target`.
    ///   - ambientLight: The ambient fill, resolved from the frame's environment.
    init(
        direct frame: DirectRenderFrame,
        camera: RenderCameraSnapshot,
        ambientLight: Vector3,
        settings: RenderFrameSettingsSnapshot,
        target: RenderFrameTargetSnapshot
    ) {
        var meshSlots: [RenderMeshResourceKey: UInt32] = [:]
        var visibleHot: [RasterRenderItemHot] = []
        var visibleCold: [RasterRenderItemCold] = []
        var shadowHot: [RasterRenderItemHot] = []
        var shadowCold: [RasterRenderItemCold] = []
        var triangles = 0
        var vertices = 0
        for item in frame.items {
            let slot = meshSlots[item.mesh.key] ?? UInt32(meshSlots.count)
            meshSlots[item.mesh.key] = slot
            let material = RasterMaterialProjection(item.material)
            let cold = RasterRenderItemCold(nodeName: item.name, materialBox: material.box, instances: nil,
                                            instanceRange: 0..<1)
            visibleHot.append(RasterRenderItemHot(direct: item, material: material, meshSlot: slot,
                                                  index: visibleHot.count))
            visibleCold.append(cold)
            if item.castsShadows {
                shadowHot.append(RasterRenderItemHot(direct: item, material: material, meshSlot: slot,
                                                     index: shadowHot.count))
                shadowCold.append(cold)
            }
            triangles += item.mesh.triangleCount
            vertices += item.mesh.vertexCount
        }

        self.camera = camera
        self.settings = settings
        self.target = target
        self.time = frame.time.isFinite ? max(0, frame.time) : 0
        self.visibleItems = RasterRenderItemStore(hot: visibleHot, cold: visibleCold)
        self.shadowItems = RasterRenderItemStore(hot: shadowHot, cold: shadowCold)
        self.activeTextureReferences = []
        self.lights = frame.lights
        self.particleBatches = []
        self.environment = frame.environment
        self.ambientLight = ambientLight
        self.clipPlane = nil
        self.clipCapMaterial = .default
        self.volumetric = settings.volumetric
        self.visitedNodeCount = 0
        self.culledMeshCount = 0
        self.sceneVertexCount = vertices
        self.sceneTriangleCount = triangles
        self.rayTracedSceneSnapshot = nil
        self.geometryIdentity = nil
        self.materialCaptures = []
        self.materialContentKeys = []
        self.materialSlots = []
        self.materialCacheState = nil
        self.capturedMaterialCount = frame.items.count
        self.reusedItemStores = false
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
