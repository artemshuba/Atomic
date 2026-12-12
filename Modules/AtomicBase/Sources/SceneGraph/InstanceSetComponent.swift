// atomic-feature: geometry.instance_sets

import Foundation
import simd

/// Draws one mesh with one material at many placements — trees, rocks, lamp posts, a town's props —
/// as one node instead of one node per copy.
///
/// The placements are transforms relative to the owning node. The renderer groups them into
/// spatially coherent clusters of at most ``clusterCapacity`` and treats each cluster like one
/// object: it is frustum-culled as a whole, occlusion-tested as a whole, sorted as a whole and
/// drawn as one instanced draw per pass. A scene of thousands of props therefore costs the
/// per-object passes (collection, snapshot, Hi-Z, motion, shadow and forward planning) per
/// cluster, not per copy.
///
/// Contract:
/// - Raster: every pass that draws meshes draws every instance, with the same pipelines and
///   per-vertex math as a ``MeshComponent`` at the instance's world transform.
/// - Materials the instanced raster path cannot batch (transmissive, alpha-blended, reduced
///   resolution) are drawn per instance through the scalar path, back to front with other
///   transparent items.
/// - Ray tracing and the path tracer see one item per instance.
/// - Instances are not individually selectable or pickable; the set's node is not selectable.
/// - Moving the node moves every instance and reports rigid motion for motion vectors.
///   Assigning ``transforms`` is a content change (the scene re-indexes, like adding a node) and
///   produces no motion vectors for the changed instances in that frame.
@MainActor
public final class InstanceSetComponent: Component {
    /// Most instances in one cluster. Small enough that a cluster's bounds stay tight for culling,
    /// large enough that a town's props become a few hundred clusters.
    public static let clusterCapacity = 64

    /// Purely declarative: it carries data the renderer reads, and never behaves per step.
    public var wantsFixedUpdate: Bool { false }

    /// Node this component is attached to.
    public weak var node: Node?

    /// Geometry every instance draws.
    public var mesh: Mesh {
        didSet {
            invalidate()
            Node.bumpContentRevision(for: node)
        }
    }

    /// Surface material every instance draws with, or `nil` for the renderer default.
    public var material: (any Material)? {
        didSet { Node.bumpContentRevision(for: node) }
    }

    /// Instance transforms relative to the owning node. Assigning re-clusters the set and counts
    /// as a content change.
    public var transforms: [Matrix4x4] {
        didSet {
            invalidate()
            Node.bumpContentRevision(for: node)
        }
    }

    /// Whether the instances cast raster shadows, including ray-traced ones. Other rays still see them.
    public var castsShadows: Bool {
        didSet { Node.bumpContentRevision(for: node) }
    }

    /// Whether the instances are part of the ray-traced and path-traced scene.
    public var contributesToPathTracing: Bool {
        didSet { Node.bumpContentRevision(for: node) }
    }

    /// Draw-order bucket, as for ``MeshComponent/renderLayer``.
    public var renderLayer: MeshRenderLayer {
        didSet { Node.bumpContentRevision(for: node) }
    }

    /// Whether the instances ignore the scene clip plane, as for ``MeshComponent/ignoresClipPlane``.
    public var ignoresClipPlane: Bool = false {
        didSet { Node.bumpContentRevision(for: node) }
    }

    /// Whether the instances only cast shadows, as for ``MeshComponent/isShadowOnly``.
    public var isShadowOnly: Bool = false {
        didSet { Node.bumpContentRevision(for: node) }
    }

    /// Rasterizer depth offset for every instance, as for ``MeshComponent/depthBias``.
    public var depthBias: MeshDepthBias = .none {
        didSet { Node.bumpContentRevision(for: node) }
    }

    /// Coarser meshes for distant clusters, as ``MeshComponent/levelsOfDetail``: each cluster draws
    /// the level whose ``MeshLODLevel/minDistance`` is the largest not above the camera's distance to
    /// the nearest point of the cluster's bounds (so its nearest instance decides), or ``mesh`` when
    /// nearer than every level. Every raster pass draws the level the visible pass chose, shadows
    /// included; ray tracing and the path tracer always see ``mesh``. Empty (default): ``mesh``
    /// everywhere. The levels share ``material``.
    public var levelsOfDetail: [MeshLODLevel] = [] {
        didSet { Node.bumpContentRevision(for: node) }
    }

    /// Camera distance beyond which a cluster is not drawn, measured like ``levelsOfDetail`` (to the
    /// nearest point of the cluster's bounds), or `nil` (default) to draw at any distance. For props
    /// too small to see from afar: a set's clusters vanish once their nearest instance is this far.
    /// The raster passes only; ray tracing and the path tracer keep every instance.
    public var drawDistance: Float? {
        didSet { Node.bumpContentRevision(for: node) }
    }

    /// Camera distance beyond which a cluster casts no shadow, measured as for ``drawDistance``, or
    /// `nil` (default) to cast as far as it is drawn. A cluster never casts beyond ``drawDistance``.
    public var shadowDistance: Float? {
        didSet { Node.bumpContentRevision(for: node) }
    }

    /// Camera distance nearer than which a cluster is not drawn and casts no shadow, measured as for
    /// ``drawDistance``, or `nil` (default) to draw from any distance. With ``drawDistance`` it gives a
    /// set a band of distances: a far stand-in (an ``Impostor``) drawn from where the model's own sets
    /// stop. Clusters switch as a whole, so overlap the two by a little rather than leave a gap.
    public var minimumDrawDistance: Float? {
        didSet { Node.bumpContentRevision(for: node) }
    }

    /// Whether clusters choose their mesh or visibility by camera distance.
    var usesDistance: Bool {
        !levelsOfDetail.isEmpty || drawDistance != nil || shadowDistance != nil || minimumDrawDistance != nil
    }

    /// The mesh a cluster at `distance` draws (see ``levelsOfDetail``).
    func resolvedMesh(forCameraDistance distance: Float) -> Mesh {
        var chosen = mesh
        var bestDistance = -Float.greatestFiniteMagnitude
        for level in levelsOfDetail where level.minDistance <= distance && level.minDistance > bestDistance {
            chosen = level.mesh
            bestDistance = level.minDistance
        }
        return chosen
    }

    /// Creates a set drawing `mesh` at every transform in `transforms` (relative to the node).
    public init(
        mesh: Mesh,
        material: (any Material)? = nil,
        transforms: [Matrix4x4],
        castsShadows: Bool = true,
        contributesToPathTracing: Bool = true,
        renderLayer: MeshRenderLayer = .main
    ) {
        self.mesh = mesh
        self.material = material
        self.transforms = transforms
        self.castsShadows = castsShadows
        self.contributesToPathTracing = contributesToPathTracing
        self.renderLayer = renderLayer
    }

    /// Number of instances.
    public var instanceCount: Int { transforms.count }

    // MARK: - Clusters

    /// One cluster: a contiguous range of ``layout`` order and its node-space bounds.
    struct Cluster {
        let range: Range<Int>
        let localBounds: AxisAlignedBoundingBox?
    }

    /// Instances in cluster order (a spatial sort of ``transforms``) and the clusters over it.
    struct Layout {
        /// `order[i]` is the index in ``transforms`` of the i-th instance in cluster order.
        let order: [Int]
        let clusters: [Cluster]
    }

    private var cachedLayout: Layout?
    private var cachedBlock: RenderInstanceBlock?
    private var cachedBlockTransformVersion: UInt64?
    private static var nextGeneration: UInt64 = 0

    private func invalidate() {
        cachedLayout = nil
        cachedBlock = nil
        cachedBlockTransformVersion = nil
    }

    /// The clusters, computed once per ``transforms``/``mesh`` assignment.
    ///
    /// Instances are ordered along a Morton curve over their translations quantized to a 1024³ grid
    /// of the set's extent (ties keep transform order), then cut into runs of ``clusterCapacity``. The
    /// order is deterministic: the same transforms always produce the same clusters.
    var layout: Layout {
        if let cachedLayout { return cachedLayout }
        let count = transforms.count
        var origins = [SIMD3<Float>](repeating: .zero, count: count)
        var low = SIMD3<Float>(repeating: .infinity), high = SIMD3<Float>(repeating: -.infinity)
        for index in 0..<count {
            let matrix = transforms[index].simdMatrix
            let origin = SIMD3<Float>(matrix.columns.3.x, matrix.columns.3.y, matrix.columns.3.z)
            origins[index] = origin
            low = simd_min(low, origin)
            high = simd_max(high, origin)
        }
        let span = simd_max(high - low, SIMD3<Float>(repeating: 1e-6))
        var keys = [(code: UInt32, index: Int)]()
        keys.reserveCapacity(count)
        for index in 0..<count {
            let cell = simd_clamp((origins[index] - low) / span * 1023, SIMD3<Float>(repeating: 0),
                                  SIMD3<Float>(repeating: 1023))
            let code = Self.morton(UInt32(cell.x), UInt32(cell.z), UInt32(cell.y))
            keys.append((code, index))
        }
        keys.sort { $0.code != $1.code ? $0.code < $1.code : $0.index < $1.index }
        let order = keys.map(\.index)
        var clusters = [Cluster]()
        var start = 0
        while start < count {
            let end = min(start + Self.clusterCapacity, count)
            var bounds: AxisAlignedBoundingBox?
            if let local = mesh.bounds {
                for position in start..<end {
                    let instanceBounds = local.transformed(by: transforms[order[position]])
                    bounds = bounds.map { $0.union(instanceBounds) } ?? instanceBounds
                }
            }
            clusters.append(Cluster(range: start..<end, localBounds: bounds))
            start = end
        }
        let layout = Layout(order: order, clusters: clusters)
        cachedLayout = layout
        return layout
    }

    /// World-space instances for the node's current transform, rebuilt only when the node moved or
    /// the set changed.
    func block(worldMatrix: Matrix4x4, transformVersion: UInt64) -> RenderInstanceBlock {
        if let cachedBlock, cachedBlockTransformVersion == transformVersion { return cachedBlock }
        let layout = layout
        var worldMatrices = [Matrix4x4]()
        var normalMatrices = [simd_float3x3]()
        worldMatrices.reserveCapacity(layout.order.count)
        normalMatrices.reserveCapacity(layout.order.count)
        for index in layout.order {
            let world = worldMatrix * transforms[index]
            worldMatrices.append(world)
            normalMatrices.append(world.normalMatrix)
        }
        let clusterBounds = layout.clusters.map { $0.localBounds?.transformed(by: worldMatrix) }
        Self.nextGeneration &+= 1
        let block = RenderInstanceBlock(generation: Self.nextGeneration, worldMatrices: worldMatrices,
                                        normalMatrices: normalMatrices, clusterRanges: layout.clusters.map(\.range),
                                        clusterWorldBounds: clusterBounds)
        cachedBlock = block
        cachedBlockTransformVersion = transformVersion
        return block
    }

    /// Interleaves the low ten bits of three coordinates.
    private static func morton(_ x: UInt32, _ y: UInt32, _ z: UInt32) -> UInt32 {
        func spread(_ value: UInt32) -> UInt32 {
            var v = value & 0x3FF
            v = (v | (v << 16)) & 0x0300_00FF
            v = (v | (v << 8)) & 0x0300_F00F
            v = (v | (v << 4)) & 0x030C_30C3
            v = (v | (v << 2)) & 0x0924_9249
            return v
        }
        return spread(x) | (spread(y) << 1) | (spread(z) << 2)
    }
}

/// An instance set's instances in world space for one node transform, in cluster order. Immutable
/// and shared by every frame snapshot that captured it, so the render worker reads it without
/// touching live scene state.
final class RenderInstanceBlock: @unchecked Sendable {
    /// Changes whenever the instances' world transforms change (set edit or node move); folded into
    /// content signatures in place of per-instance matrices.
    let generation: UInt64
    let worldMatrices: [Matrix4x4]
    let normalMatrices: [simd_float3x3]
    let clusterRanges: [Range<Int>]
    let clusterWorldBounds: [AxisAlignedBoundingBox?]

    init(generation: UInt64, worldMatrices: [Matrix4x4], normalMatrices: [simd_float3x3],
         clusterRanges: [Range<Int>], clusterWorldBounds: [AxisAlignedBoundingBox?]) {
        self.generation = generation
        self.worldMatrices = worldMatrices
        self.normalMatrices = normalMatrices
        self.clusterRanges = clusterRanges
        self.clusterWorldBounds = clusterWorldBounds
    }

    private let cacheLock = NSLock()
    private var derived: [ObjectIdentifier: Any] = [:]
    private var instanceBounds: [AxisAlignedBoundingBox?]?

    /// Each instance's world bounds for the set's mesh bounds `local` (fixed for a block: a mesh
    /// change builds a new block), computed once.
    func instanceWorldBounds(local: AxisAlignedBoundingBox?) -> [AxisAlignedBoundingBox?] {
        cacheLock.lock()
        defer { cacheLock.unlock() }
        if let instanceBounds { return instanceBounds }
        let bounds = worldMatrices.map { matrix in local.map { $0.transformed(by: matrix) } }
        instanceBounds = bounds
        return bounds
    }

    /// A backend's per-instance records derived from these immutable transforms (draw uniforms, for
    /// instance), built once by `make` and shared by every pass and frame that draws this block.
    func derivedRecords<Record>(_ type: Record.Type, make: () -> [Record]) -> [Record] {
        cacheLock.lock()
        defer { cacheLock.unlock() }
        if let cached = derived[ObjectIdentifier(type)] as? [Record] { return cached }
        let records = make()
        derived[ObjectIdentifier(type)] = records
        return records
    }
}
