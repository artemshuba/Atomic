import Foundation

/// Backend-neutral render-graph planning.
///
/// A frame is described as resources plus passes that declare which resources they read and write.
/// `compile()` turns that declaration into an execution plan: dead passes are culled, the rest are
/// ordered so every read happens after the write it depends on, and each resource's lifetime (first
/// use … last use, in execution order) is computed for later transient-memory aliasing.
///
/// This layer is pure scheduling logic with no GPU dependency, so it is unit-tested without Metal.
/// The Metal backend will realize the plan (allocate transient textures, encode each pass); for now
/// a pass carries a plain `execute` closure and `execute()` runs them in compiled order.
///
/// Internal engine utility — not part of the public API.
final class RenderGraph {
    /// Opaque handle to a resource declared on the graph.
    struct ResourceHandle: Hashable {
        let index: Int
    }

    enum RenderGraphError: Error, Equatable {
        /// The declared read/write dependencies contain a cycle, so no valid order exists.
        case cycleDetected
    }

    private struct ResourceNode {
        let name: String
        /// Imported resources are externally owned and externally visible (e.g. the drawable or a
        /// persistent target). A pass that writes one is a graph output and is never culled.
        let isImported: Bool
    }

    private struct PassNode {
        let name: String
        let reads: [ResourceHandle]
        let writes: [ResourceHandle]
        let execute: () -> Void
    }

    private var resources: [ResourceNode] = []
    private var passes: [PassNode] = []

    init() {}

    /// Declares an externally-owned resource (drawable, persistent target, imported texture). Passes
    /// that write it are treated as graph outputs and are never culled.
    func importResource(_ name: String) -> ResourceHandle {
        resources.append(ResourceNode(name: name, isImported: true))
        return ResourceHandle(index: resources.count - 1)
    }

    /// Declares a graph-owned transient resource, alive only for the span of passes that use it.
    func declareTransient(_ name: String) -> ResourceHandle {
        resources.append(ResourceNode(name: name, isImported: false))
        return ResourceHandle(index: resources.count - 1)
    }

    /// Adds a pass that reads `reads`, writes `writes`, and runs `execute` when the plan executes.
    func addPass(
        _ name: String,
        reads: [ResourceHandle] = [],
        writes: [ResourceHandle] = [],
        execute: @escaping () -> Void = {}
    ) {
        passes.append(PassNode(name: name, reads: reads, writes: writes, execute: execute))
    }

    /// The result of compiling the graph.
    struct CompiledPlan: Equatable {
        /// Pass indices (into the original add order) in valid execution order.
        let order: [Int]
        /// Pass indices culled because they contribute to no graph output.
        let culled: [Int]
        /// Per-resource lifetime as `[firstUse, lastUse]` positions within `order`. Absent for
        /// resources that no surviving pass uses.
        let lifetimes: [ResourceHandle: ClosedRange<Int>]
    }

    /// Compiles the declared passes into an ordered, culled plan with resource lifetimes.
    ///
    /// - Throws: `RenderGraphError.cycleDetected` if the dependencies cannot be ordered.
    func compile() throws -> CompiledPlan {
        var writers = [[Int]](repeating: [], count: resources.count)
        var readers = [[Int]](repeating: [], count: resources.count)
        for (passIndex, pass) in passes.enumerated() {
            for handle in pass.writes { writers[handle.index].append(passIndex) }
            for handle in pass.reads { readers[handle.index].append(passIndex) }
        }

        let live = liveSet(writers: writers)
        let order = try topologicallyOrdered(live: live, writers: writers, readers: readers)

        var positionByPass = [Int: Int]()
        for (position, passIndex) in order.enumerated() {
            positionByPass[passIndex] = position
        }

        var lifetimes = [ResourceHandle: ClosedRange<Int>]()
        for resourceIndex in resources.indices {
            let positions = (writers[resourceIndex] + readers[resourceIndex]).compactMap { positionByPass[$0] }
            if let lower = positions.min(), let upper = positions.max() {
                lifetimes[ResourceHandle(index: resourceIndex)] = lower...upper
            }
        }

        let culled = passes.indices.filter { !live.contains($0) }
        return CompiledPlan(order: order, culled: culled, lifetimes: lifetimes)
    }

    /// Compiles the graph and runs each surviving pass's `execute` closure in order.
    func execute() throws {
        let plan = try compile()
        for passIndex in plan.order {
            passes[passIndex].execute()
        }
    }

    // MARK: - Compilation steps

    /// Passes that contribute to a graph output: seeded by any pass writing an imported resource,
    /// then pulling in (transitively) the writers of every resource a live pass reads.
    private func liveSet(writers: [[Int]]) -> Set<Int> {
        var live = Set<Int>()
        var stack: [Int] = []
        for (passIndex, pass) in passes.enumerated()
        where pass.writes.contains(where: { resources[$0.index].isImported }) {
            if live.insert(passIndex).inserted {
                stack.append(passIndex)
            }
        }
        while let passIndex = stack.popLast() {
            for handle in passes[passIndex].reads {
                for writer in writers[handle.index] where live.insert(writer).inserted {
                    stack.append(writer)
                }
            }
        }
        return live
    }

    /// Kahn topological sort over the live passes (edge writer → reader), with original add order as
    /// a stable tiebreak so independent passes keep a deterministic order.
    private func topologicallyOrdered(
        live: Set<Int>,
        writers: [[Int]],
        readers: [[Int]]
    ) throws -> [Int] {
        let livePasses = passes.indices.filter { live.contains($0) }
        var adjacency = [Int: [Int]]()
        var inDegree = [Int: Int]()
        for passIndex in livePasses { inDegree[passIndex] = 0 }

        var seenEdges = Set<[Int]>()
        for resourceIndex in resources.indices {
            for writer in writers[resourceIndex] where live.contains(writer) {
                for reader in readers[resourceIndex] where live.contains(reader) && reader != writer {
                    guard seenEdges.insert([writer, reader]).inserted else { continue }
                    adjacency[writer, default: []].append(reader)
                    inDegree[reader, default: 0] += 1
                }
            }
        }

        var ready = livePasses.filter { inDegree[$0] == 0 }.sorted()
        var order: [Int] = []
        order.reserveCapacity(livePasses.count)
        while !ready.isEmpty {
            let passIndex = ready.removeFirst()
            order.append(passIndex)
            for next in adjacency[passIndex] ?? [] {
                inDegree[next]! -= 1
                if inDegree[next]! == 0 {
                    let insertion = ready.firstIndex { $0 > next } ?? ready.endIndex
                    ready.insert(next, at: insertion)
                }
            }
        }

        guard order.count == livePasses.count else {
            throw RenderGraphError.cycleDetected
        }
        return order
    }
}
