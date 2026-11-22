// atomic-feature: geometry.raster_instancing

import Foundation

/// Whether a raster mesh is encoded with or without an index buffer.
///
/// The mesh resource key normally implies this value, but keeping it in the batch key makes the
/// indexed/non-indexed draw contract explicit and protects manually assembled snapshots that reuse a
/// mesh identity incorrectly.
enum RasterGeometryKind: UInt8, Sendable, Equatable {
    case nonIndexed
    case indexed
}

/// How one item interacts with an active scene clip plane.
enum RasterInstanceClipPolicy: UInt8, Sendable, Equatable {
    case participates
    case exempt
}

/// All state that must be identical before adjacent raster items can share one instanced draw.
///
/// This deliberately uses direct equality instead of hashing: the planner is a stable, single pass
/// over the already ordered input and never depends on dictionary or set iteration order.
struct RasterInstanceBatchKey: Sendable, Equatable {
    let mesh: RenderMeshResourceKey
    let materialIdentitySlot: UInt32
    let materialKind: RasterMaterialKind
    let renderLayer: MeshRenderLayer
    let cullMode: MaterialCullMode
    let clipPolicy: RasterInstanceClipPolicy
    let geometryKind: RasterGeometryKind
    /// One draw carries one rasterizer depth offset, so only equally biased items share it.
    let depthBias: MeshDepthBias
    /// One draw binds one material payload, which carries the item's lighting channels.
    let lightingChannels: LightingChannels

    init(item: RasterRenderItemHot) {
        self.mesh = item.mesh
        self.materialIdentitySlot = item.materialIdentitySlot
        self.materialKind = item.materialKind
        self.renderLayer = item.renderLayer
        self.cullMode = item.cullMode
        self.clipPolicy = item.ignoresClipPlane ? .exempt : .participates
        self.geometryKind = item.geometryKind
        self.depthBias = item.depthBias
        self.lightingChannels = item.lightingChannels
    }
}

/// Encoding choice for one ordered run in a raster instance plan.
enum RasterInstanceRunMode: UInt8, Sendable, Equatable {
    /// One ordinary draw. Ineligible items and otherwise-compatible singletons use this fallback.
    case scalar
    /// One draw whose `instanceCount` is the run's count.
    case instanced
}

/// One contiguous, non-excluded range of the planner input.
///
/// `firstInstance` is the first item's immutable snapshot-level draw-uniform index. Culled or
/// pass-filtered holes split ranges but never compact later offsets, allowing every pass to reuse one
/// immutable uniform upload for the whole frame. `instanceCount` counts draw records, not items: an
/// instance-set cluster contributes its whole instance count.
struct RasterInstanceBatchRun: Sendable, Equatable {
    let itemRange: Range<Int>
    let firstInstance: Int
    let instanceCount: Int
    let key: RasterInstanceBatchKey
    let mode: RasterInstanceRunMode
}

/// Deterministic result of planning an already ordered raster item array.
struct RasterInstanceBatchPlan: Sendable, Equatable {
    let runs: [RasterInstanceBatchRun]
    /// Total number of non-excluded records referenced by this plan.
    let instanceCount: Int
    /// Number of emitted records that must use scalar draws.
    let fallbackCount: Int
}

/// Builds maximal compatible runs without reordering raster items.
enum RasterInstanceBatchPlanner {
    /// Plans `items` in their existing order.
    ///
    /// Membership lookup in `excludedObjectIDs` is the only set operation; the set itself is never
    /// iterated. An excluded item emits no record and is always a hard run boundary. Eligible runs of
    /// two or more items become instanced draws; singletons and explicitly ineligible items remain
    /// scalar draws. Every scalar item is its own run so no fallback can accidentally become batched.
    static func makePlan(
        items: [RasterRenderItemHot],
        excludedObjectIDs: Set<UInt64>? = nil
    ) -> RasterInstanceBatchPlan {
        var runs: [RasterInstanceBatchRun] = []
        let counts = fillRuns(
            items: items,
            excludedObjectIDs: excludedObjectIDs,
            into: &runs
        )
        return RasterInstanceBatchPlan(
            runs: runs,
            instanceCount: counts.instanceCount,
            fallbackCount: counts.fallbackCount
        )
    }

    /// Allocation-conscious runtime form of ``makePlan(items:excludedObjectIDs:)``.
    ///
    /// The caller owns `runs` across passes and frames. Existing elements are discarded while its
    /// capacity is retained; after warmup, an unchanged maximum run count requires no new array
    /// storage. The returned counts describe the newly filled runs exactly.
    ///
    /// `includedItems`, when given, is indexed like `items`: a `false` entry excludes that item exactly
    /// as an excluded object ID does (a pass-local filter such as per-cascade caster culling, without
    /// building a set).
    @discardableResult
    static func fillRuns<Items: RandomAccessCollection>(
        items: Items,
        excludedObjectIDs: Set<UInt64>? = nil,
        includedItems: [Bool]? = nil,
        into runs: inout [RasterInstanceBatchRun]
    ) -> (instanceCount: Int, fallbackCount: Int)
    where Items.Element == RasterRenderItemHot, Items.Index == Int {
        runs.removeAll(keepingCapacity: true)
        runs.reserveCapacity(items.count)

        var pendingStart: Int?
        var pendingFirstInstance = 0
        var pendingNextInstance = 0
        var pendingKey: RasterInstanceBatchKey?
        var emittedInstanceCount = 0
        var fallbackCount = 0

        func flushPending(at endIndex: Int) {
            guard let startIndex = pendingStart, let key = pendingKey else { return }
            let count = pendingNextInstance - pendingFirstInstance
            let mode: RasterInstanceRunMode = count > 1 ? .instanced : .scalar
            if mode == .scalar {
                fallbackCount += count
            }
            runs.append(RasterInstanceBatchRun(
                itemRange: startIndex..<endIndex,
                firstInstance: pendingFirstInstance,
                instanceCount: count,
                key: key,
                mode: mode
            ))
            pendingStart = nil
            pendingKey = nil
        }

        for index in items.indices {
            let item = items[index]
            if let includedItems, !includedItems[index] {
                flushPending(at: index)
                continue
            }
            if excludedObjectIDs?.contains(item.visibilityObjectID) == true {
                flushPending(at: index)
                continue
            }

            let key = RasterInstanceBatchKey(item: item)
            guard item.isInstanceBatchEligible else {
                flushPending(at: index)
                runs.append(RasterInstanceBatchRun(
                    itemRange: index..<(index + 1),
                    firstInstance: item.instanceBufferIndex,
                    instanceCount: item.instanceCount,
                    key: key,
                    mode: .scalar
                ))
                emittedInstanceCount += item.instanceCount
                fallbackCount += item.instanceCount
                continue
            }

            if let currentKey = pendingKey,
               currentKey == key,
               item.instanceBufferIndex == pendingNextInstance {
                pendingNextInstance = item.instanceBufferIndex + item.instanceCount
                emittedInstanceCount += item.instanceCount
                continue
            }

            flushPending(at: index)
            pendingStart = index
            pendingFirstInstance = item.instanceBufferIndex
            pendingNextInstance = item.instanceBufferIndex + item.instanceCount
            pendingKey = key
            emittedInstanceCount += item.instanceCount
        }

        flushPending(at: items.endIndex)
        return (instanceCount: emittedInstanceCount, fallbackCount: fallbackCount)
    }
}
