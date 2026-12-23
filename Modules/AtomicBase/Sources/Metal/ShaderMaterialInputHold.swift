import Metal

/// Keeps the textures of ``ShaderMaterialInputBlock``s alive until the GPU has finished with them.
///
/// Neither a texture handle nor `useResources` retains a texture. One freed too early would leave its heap range
/// to the next upload, and the GPU would sample that instead, with nothing for validation to report.
///
/// Written while one encoder records and emptied when its command buffer completes, which commit orders after it.
final class ShaderMaterialInputHold: @unchecked Sendable {
    private var blocks: [ShaderMaterialInputBlock] = []

    /// - Parameter commandBuffer: the buffer the draws go into, not committed yet.
    init(until commandBuffer: MTLCommandBuffer) {
        commandBuffer.addCompletedHandler { [self] _ in blocks.removeAll() }
    }

    func add(_ block: ShaderMaterialInputBlock) {
        blocks.append(block)
    }
}
