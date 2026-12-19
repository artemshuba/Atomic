import Metal

/// The host's passes of one generation, with the textures they draw into.
///
/// The textures belong to this generation alone: another view, or another still, of the same graph has its
/// own, however alike. Frames of one view share them, as they run in order on one queue.
final class DirectHostPasses {
    private let graph: DirectPassGraph
    private let outputFormat: MTLPixelFormat
    private let pool: MetalTransientTexturePool
    private var current: (width: Int, height: Int, plan: DirectPassPlan)?

    init(graph: DirectPassGraph, outputFormat: MTLPixelFormat, device: MTLDevice) throws(DirectPassError) {
        try graph.check()
        self.graph = graph
        self.outputFormat = outputFormat
        self.pool = MetalTransientTexturePool(device: device)
    }

    /// The plan for an output of this size.
    func plan(width: Int, height: Int) throws(DirectPassError) -> DirectPassPlan {
        if let current, current.width == width, current.height == height { return current.plan }

        let plan = try DirectPassPlan(graph: graph, width: width, height: height, outputFormat: outputFormat)
        current = (width, height, plan)
        return plan
    }

    /// The textures of `plan` and its output, by what they hold; nil when Metal could not allocate them.
    func textures(for plan: DirectPassPlan, output: MTLTexture) -> [DirectPassResource: any MTLTexture]? {
        guard let slots = pool.textures(for: plan.slotDescriptors) else { return nil }

        var textures = plan.slots.mapValues { slots[$0] }
        textures[.output] = output
        return textures
    }

    /// Encodes the pass at `index`. False when Metal gave no encoder; throws what the pass throws.
    func encode(passAt index: Int, frame: DirectRenderFrame, textures: [DirectPassResource: any MTLTexture],
                commandBuffer: MTLCommandBuffer) throws -> Bool {
        let pass = graph.passes[index]
        let targets = pass.writes.compactMap { textures[$0] }
        guard targets.count == pass.writes.count, let size = targets.first else { return false }

        let descriptor = MTLRenderPassDescriptor()
        for (attachment, target) in targets.enumerated() {
            descriptor.colorAttachments[attachment].texture = target
            descriptor.colorAttachments[attachment].loadAction = .clear
            // Metal's own default is opaque black.
            descriptor.colorAttachments[attachment].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
            descriptor.colorAttachments[attachment].storeAction = .store
        }
        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: descriptor) else { return false }

        encoder.label = "Direct Pass \(pass.name)"
        // Also when the pass throws: an encoder must be ended before its command buffer goes.
        defer { encoder.endEncoding() }
        try pass.encode(DirectPassContext(encoder: encoder, frame: frame, width: size.width, height: size.height,
                                          pass: pass, textures: textures))
        return true
    }
}
