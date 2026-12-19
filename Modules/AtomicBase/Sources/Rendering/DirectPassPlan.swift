/// A ``DirectPassGraph`` made ready to encode at one size: the order of the passes that count, and which
/// texture holds each version.
///
/// The ordering and the sharing of textures are ``RenderGraph``'s. Each version is a resource of its own
/// there, with one writer, so that a read can only mean the version it names.
struct DirectPassPlan {
    /// A pass to encode.
    enum Step: Equatable {
        /// The stock passes.
        case stock
        /// The host's pass at this index.
        case host(Int)
    }

    let steps: [Step]
    /// Indices of the host's passes that are left out.
    let unusedPasses: [Int]
    /// The texture that holds each resource drawn between passes, as an index into ``slotDescriptors``.
    let slots: [DirectPassResource: Int]
    let slotDescriptors: [RenderGraph.RenderGraphTextureDescriptor]

    /// Plans `graph` for an output of this size.
    ///
    /// - Parameters:
    ///   - formatToken: The backend's own value for a format. Textures of unequal values never share memory.
    ///   - usageToken: The backend's own value for a texture that is drawn into and then read.
    init(graph: DirectPassGraph, width: Int, height: Int, usageToken: UInt,
         formatToken: (DirectPassFormat) -> UInt) throws(DirectPassError) {
        try graph.validate()

        let compiler = RenderGraph()
        var handles: [DirectPassResource: RenderGraph.ResourceHandle] = [.output: compiler.importResource("output")]
        func handle(_ resource: DirectPassResource) -> RenderGraph.ResourceHandle {
            if let handle = handles[resource] { return handle }

            let scale = graph.scale(of: resource) ?? 1
            let handle = compiler.declareTransient("\(resource)", descriptor: RenderGraph.RenderGraphTextureDescriptor(
                width: max(1, Int((Float(width) * scale).rounded())),
                height: max(1, Int((Float(height) * scale).rounded())),
                format: formatToken(graph.format(of: resource)), usage: usageToken))
            handles[resource] = handle
            return handle
        }

        // Where no pass of the host makes the output, the stock ones draw into it.
        let hostMakesOutput = graph.passes.contains { $0.writes.contains(.output) }
        compiler.addPass(DirectPassOrder.stockPassName, writes: [handle(hostMakesOutput ? .sceneColor : .output)])
        for pass in graph.passes {
            compiler.addPass(pass.name, reads: pass.reads.map(handle), writes: pass.writes.map(handle))
        }

        let compiled: RenderGraph.CompiledPlan
        do {
            compiled = try compiler.compile()
        } catch {
            // Not reached: the graph was checked for cycles, the compiler's only error.
            throw .cycle(passes: graph.passes.map(\.name))
        }
        steps = compiled.order.map { $0 == 0 ? .stock : .host($0 - 1) }
        unusedPasses = compiled.culled.filter { $0 > 0 }.map { $0 - 1 }
        slots = handles.compactMapValues { compiled.transientSlots[$0] }
        slotDescriptors = compiled.slotDescriptors
    }
}
