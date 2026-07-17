// atomic-feature: renderer.render_graph

import Foundation

/// Backend-neutral render-graph planning.
///
/// A frame is described as resources plus passes that declare which resources they read and write.
/// `compile()` turns that declaration into an execution plan: dead passes are culled, the rest are
/// ordered so every read happens after the write it depends on, and each resource's lifetime (first
/// use … last use, in execution order) is computed for later transient-memory aliasing. When several
/// passes write one resource, their add order defines the write sequence and read-modify-write
/// passes are legal — see ``addPass``.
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

    /// Backend-neutral description of a transient texture, used to decide which transients can share
    /// physical memory (a slot). `format`/`usage` are opaque backend tokens (e.g. the Metal backend
    /// passes `MTLPixelFormat.rawValue` / `MTLTextureUsage.rawValue`); the planner only compares them
    /// for equality, so it stays GPU-free.
    struct RenderGraphTextureDescriptor: Hashable {
        var width: Int
        var height: Int
        var format: UInt
        var usage: UInt

        init(width: Int, height: Int, format: UInt, usage: UInt = 0) {
            self.width = width
            self.height = height
            self.format = format
            self.usage = usage
        }
    }

    private struct ResourceNode {
        let name: String
        /// Imported resources are externally owned and externally visible (e.g. the drawable or a
        /// persistent target). A pass that writes one is a graph output and is never culled.
        let isImported: Bool
        /// Set for transients eligible for memory aliasing; `nil` for imported or abstract resources.
        let descriptor: RenderGraphTextureDescriptor?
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
        resources.append(ResourceNode(name: name, isImported: true, descriptor: nil))
        return ResourceHandle(index: resources.count - 1)
    }

    /// Declares a graph-owned transient resource, alive only for the span of passes that use it.
    /// Pass a `descriptor` to make it eligible for memory aliasing (sharing a physical texture with
    /// other non-overlapping transients of the same descriptor); omit it for an abstract dependency.
    func declareTransient(
        _ name: String,
        descriptor: RenderGraphTextureDescriptor? = nil
    ) -> ResourceHandle {
        resources.append(ResourceNode(name: name, isImported: false, descriptor: descriptor))
        return ResourceHandle(index: resources.count - 1)
    }

    /// Adds a pass that reads `reads`, writes `writes`, and runs `execute` when the plan executes.
    ///
    /// A resource may have several writers; their **add order is the write sequence** — each later
    /// writer modifies or replaces the earlier writers' result. Within that rule a pass may declare
    /// the same resource in both `reads` and `writes` (read-modify-write): it reads the version left
    /// by the previous writer in add order. A pass that only reads a resource observes its final
    /// version and is ordered after all of its writers, regardless of add order.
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
        /// Physical slot index for each aliasable transient (a `declareTransient` with a descriptor
        /// that a surviving pass uses). Transients mapped to the same slot share one physical texture.
        let transientSlots: [ResourceHandle: Int]
        /// Descriptor of each physical slot; `slotDescriptors.count` textures must be allocated to
        /// realize the plan.
        let slotDescriptors: [RenderGraphTextureDescriptor]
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

        let (transientSlots, slotDescriptors) = planTransientSlots(lifetimes: lifetimes)
        let culled = passes.indices.filter { !live.contains($0) }
        return CompiledPlan(
            order: order,
            culled: culled,
            lifetimes: lifetimes,
            transientSlots: transientSlots,
            slotDescriptors: slotDescriptors
        )
    }

    /// Greedy transient-memory aliasing: assign each used, descriptor-bearing transient to a physical
    /// slot, reusing a slot whose previous occupant has the same descriptor and a lifetime that ends
    /// before this one begins. Fewer slots → less GPU memory for the frame's intermediates.
    private func planTransientSlots(
        lifetimes: [ResourceHandle: ClosedRange<Int>]
    ) -> (slots: [ResourceHandle: Int], descriptors: [RenderGraphTextureDescriptor]) {
        struct SlotState {
            let descriptor: RenderGraphTextureDescriptor
            var lastUpperBound: Int
        }

        let candidates = resources.indices.compactMap { index -> (ResourceHandle, RenderGraphTextureDescriptor, ClosedRange<Int>)? in
            let node = resources[index]
            let handle = ResourceHandle(index: index)
            guard !node.isImported, let descriptor = node.descriptor, let lifetime = lifetimes[handle] else {
                return nil
            }
            return (handle, descriptor, lifetime)
        }.sorted { $0.2.lowerBound < $1.2.lowerBound }

        var slots: [SlotState] = []
        var assignment: [ResourceHandle: Int] = [:]
        for (handle, descriptor, lifetime) in candidates {
            if let reused = slots.firstIndex(where: { $0.descriptor == descriptor && $0.lastUpperBound < lifetime.lowerBound }) {
                slots[reused].lastUpperBound = lifetime.upperBound
                assignment[handle] = reused
            } else {
                assignment[handle] = slots.count
                slots.append(SlotState(descriptor: descriptor, lastUpperBound: lifetime.upperBound))
            }
        }

        return (assignment, slots.map(\.descriptor))
    }

    /// Compiles the graph and runs each surviving pass's `execute` closure in order.
    func execute() throws {
        try execute(compile())
    }

    /// Runs a previously `compile()`d plan's surviving passes in order. Use this when the caller needs
    /// to realise the plan between compilation and execution — e.g. allocate the transient textures
    /// described by `slotDescriptors` and bind them before the pass closures run.
    ///
    /// `boundary`, when supplied, is invoked at every pass boundary in execution order — once before
    /// the first pass, then between each pass, then after the last pass — with the name of the pass
    /// that *just finished* (`nil` for the leading boundary) and the name of the pass *about to run*
    /// (`nil` for the trailing boundary). A backend uses this to bracket per-pass GPU work (e.g. stamp
    /// a timestamp counter between passes) without every pass closure needing to know about timing. The
    /// hook stays backend-neutral: the graph only reports pass names and order, it does not sample
    /// anything itself. Passing `nil` (the default) is byte-identical to the plain execution loop.
    func execute(_ plan: CompiledPlan, boundary: ((_ finished: String?, _ next: String?) -> Void)? = nil) {
        guard let boundary else {
            for passIndex in plan.order {
                passes[passIndex].execute()
            }
            return
        }
        var finished: String? = nil
        for passIndex in plan.order {
            let name = passes[passIndex].name
            boundary(finished, name)
            passes[passIndex].execute()
            finished = name
        }
        boundary(finished, nil)
    }

    /// Builds a pure, closure-free ``RenderGraphInspectionSnapshot`` from `plan` for read-only
    /// diagnostics. Captures names, declaration/execution order, cull disposition, per-pass
    /// reads/writes, resource ownership/descriptor/lifetime/alias-slot, and dependency edges — never
    /// the `execute` closures or any backend handle. Side-effect free; call right after ``compile()``.
    func makeInspectionSnapshot(plan: CompiledPlan) -> RenderGraphInspectionSnapshot {
        var executionIndexByPass: [Int: Int] = [:]
        for (position, passIndex) in plan.order.enumerated() {
            executionIndexByPass[passIndex] = position
        }

        let passSnapshots = passes.enumerated().map { index, pass -> RenderGraphInspectionSnapshot.Pass in
            let executionIndex = executionIndexByPass[index]
            return RenderGraphInspectionSnapshot.Pass(
                name: pass.name,
                declarationIndex: index,
                executionIndex: executionIndex,
                disposition: executionIndex != nil ? .scheduled : .culled,
                reads: pass.reads.map { resources[$0.index].name },
                writes: pass.writes.map { resources[$0.index].name },
                cullReason: executionIndex != nil ? nil : "noLiveConsumer"
            )
        }

        let resourceSnapshots = resources.enumerated().map { index, node -> RenderGraphInspectionSnapshot.Resource in
            let handle = ResourceHandle(index: index)
            let lifetime = plan.lifetimes[handle]
            return RenderGraphInspectionSnapshot.Resource(
                name: node.name,
                ownership: node.isImported ? "imported" : "transient",
                descriptor: node.descriptor.map {
                    RenderGraphInspectionSnapshot.Descriptor(width: $0.width, height: $0.height, format: $0.format, usage: $0.usage)
                },
                firstExecutionIndex: lifetime?.lowerBound,
                lastExecutionIndex: lifetime?.upperBound,
                aliasSlot: plan.transientSlots[handle]
            )
        }

        // Re-derive edges among scheduled passes the same way `topologicallyOrdered` does: writer
        // chains in add order (writeWrite), and writer→pure-reader (writeRead).
        let live = Set(plan.order)
        var edges: [RenderGraphInspectionSnapshot.Edge] = []
        for resourceIndex in resources.indices {
            let resourceName = resources[resourceIndex].name
            var writersHere: [Int] = []
            var readersHere: [Int] = []
            for (passIndex, pass) in passes.enumerated() where live.contains(passIndex) {
                if pass.writes.contains(where: { $0.index == resourceIndex }) { writersHere.append(passIndex) }
                if pass.reads.contains(where: { $0.index == resourceIndex }) { readersHere.append(passIndex) }
            }
            for (earlier, later) in zip(writersHere, writersHere.dropFirst()) {
                edges.append(.init(from: passes[earlier].name, to: passes[later].name, resource: resourceName, hazard: .writeWrite))
            }
            let writerSet = Set(writersHere)
            for reader in readersHere where !writerSet.contains(reader) {
                for writer in writersHere {
                    edges.append(.init(from: passes[writer].name, to: passes[reader].name, resource: resourceName, hazard: .writeRead))
                }
            }
        }

        return RenderGraphInspectionSnapshot(
            passes: passSnapshots,
            resources: resourceSnapshots,
            edges: edges,
            transientSlotCount: plan.slotDescriptors.count
        )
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

    /// Kahn topological sort over the live passes, with original add order as a stable tiebreak so
    /// independent passes keep a deterministic order.
    ///
    /// Edges implement the write-sequence semantics documented on ``addPass``: a resource's live
    /// writers are chained in add order (each later writer modifies or replaces the earlier result),
    /// a read-modify-write pass reads the version produced by its chain predecessor (already ordered
    /// by the chain itself), and a pure reader observes the final version, so it runs after every
    /// writer. Treating every writer/reader pair as an edge instead would make any two
    /// read-modify-write passes on the same resource a false cycle.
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
        func addEdge(from: Int, to: Int) {
            guard from != to, seenEdges.insert([from, to]).inserted else { return }
            adjacency[from, default: []].append(to)
            inDegree[to, default: 0] += 1
        }
        for resourceIndex in resources.indices {
            // `writers` was filled by enumerating passes, so it is already in add order.
            let liveWriters = writers[resourceIndex].filter { live.contains($0) }
            for (earlier, later) in zip(liveWriters, liveWriters.dropFirst()) {
                addEdge(from: earlier, to: later)
            }
            let writerSet = Set(liveWriters)
            for reader in readers[resourceIndex] where live.contains(reader) && !writerSet.contains(reader) {
                for writer in liveWriters {
                    addEdge(from: writer, to: reader)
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
