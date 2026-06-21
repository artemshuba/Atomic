import Metal

/// Realizes a render graph's transient slots as physical `MTLTexture`s.
///
/// Given the slot descriptors from `RenderGraph.CompiledPlan`, it returns one texture per slot,
/// reusing the previous frame's textures when the slot layout is unchanged so a steady-state frame
/// allocates nothing. When the layout changes it reuses any old texture with a matching descriptor
/// and only creates the shortfall.
///
/// Internal engine utility. The neutral `format`/`usage` tokens in the descriptor are interpreted
/// here as `MTLPixelFormat` / `MTLTextureUsage` raw values.
final class MetalTransientTexturePool {
    private let device: MTLDevice
    private var slotDescriptors: [RenderGraph.RenderGraphTextureDescriptor] = []
    private var slotTextures: [MTLTexture] = []

    init(device: MTLDevice) {
        self.device = device
    }

    /// Textures for each slot (index-aligned with `descriptors`), or `nil` if any allocation failed.
    /// Identical `descriptors` on a later call return the same texture instances.
    func textures(for descriptors: [RenderGraph.RenderGraphTextureDescriptor]) -> [MTLTexture]? {
        if descriptors == slotDescriptors {
            return slotTextures
        }

        // Bucket the existing textures by descriptor so a changed layout can still reuse matches.
        var reusable: [RenderGraph.RenderGraphTextureDescriptor: [MTLTexture]] = [:]
        for (descriptor, texture) in zip(slotDescriptors, slotTextures) {
            reusable[descriptor, default: []].append(texture)
        }

        var result: [MTLTexture] = []
        result.reserveCapacity(descriptors.count)
        for descriptor in descriptors {
            if var bucket = reusable[descriptor], let reused = bucket.popLast() {
                reusable[descriptor] = bucket
                result.append(reused)
            } else if let created = makeTexture(descriptor) {
                result.append(created)
            } else {
                return nil
            }
        }

        slotDescriptors = descriptors
        slotTextures = result
        return result
    }

    /// Drops all cached textures (e.g. on device loss or teardown).
    func reset() {
        slotDescriptors.removeAll()
        slotTextures.removeAll()
    }

    private func makeTexture(_ descriptor: RenderGraph.RenderGraphTextureDescriptor) -> MTLTexture? {
        let metalDescriptor = MTLTextureDescriptor()
        metalDescriptor.pixelFormat = MTLPixelFormat(rawValue: descriptor.format) ?? .rgba8Unorm
        metalDescriptor.width = max(1, descriptor.width)
        metalDescriptor.height = max(1, descriptor.height)
        metalDescriptor.usage = MTLTextureUsage(rawValue: descriptor.usage)
        metalDescriptor.storageMode = .private
        return device.makeTexture(descriptor: metalDescriptor)
    }
}
