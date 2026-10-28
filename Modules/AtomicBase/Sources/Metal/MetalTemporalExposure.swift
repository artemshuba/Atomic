import Foundation
import Metal

/// Immutable exposure hints for MetalFX. A changed EV allocates a new 1×1 R16Float texture so an
/// earlier command's hint cannot be overwritten; Metal command buffers retain their bound resources.
/// Unchanged exposure reuses the same texture with no per-frame allocation or CPU upload.
final class MetalTemporalExposure {
    private let device: MTLDevice
    private var value: Float16?
    private var cached: MTLTexture?

    init(device: MTLDevice) { self.device = device }

    func reset() { value = nil; cached = nil }

    func texture(exposureEV: Float) -> MTLTexture? {
        let finiteEV = exposureEV.isFinite ? exposureEV : 0
        var next = Float16(exp2(min(max(finiteEV, -10), 10)))
        if next == value, let cached { return cached }
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r16Float,
            width: 1, height: 1, mipmapped: false)
        descriptor.storageMode = .shared
        descriptor.usage = .shaderRead
        guard let texture = device.makeTexture(descriptor: descriptor) else { return nil }
        texture.label = "PT MetalFX exposure hint"
        texture.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0,
                        withBytes: &next, bytesPerRow: MemoryLayout<Float16>.stride)
        value = next
        cached = texture
        return texture
    }
}
