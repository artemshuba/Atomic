import Metal

/// The room grid of ``RendererInteriorDaylightSettings`` as the forward pass reads it (fragment `texture(41)`): one
/// RGBA16F texel per cell, rgb = the light the room bounces, a = its sky share, negative outside every room.
///
/// Made again only when the grid changes. A new grid gets a new texture, so frames still in flight keep reading
/// the one they were encoded with. Render-worker owned.
final class MetalRoomLightGridTexture {
    private let device: MTLDevice
    private var grid: RendererRoomLightGrid?
    /// The texture for ``grid``; nil when there is none or it could not be made.
    private(set) var texture: MTLTexture?

    init(device: MTLDevice) {
        self.device = device
    }

    /// Brings the texture up to `grid`; nil (or an invalid grid) drops it.
    func update(to grid: RendererRoomLightGrid?) {
        guard grid != self.grid else { return }

        self.grid = grid
        texture = grid.flatMap { $0.isValid ? makeTexture(for: $0) : nil }
    }

    private func makeTexture(for grid: RendererRoomLightGrid) -> MTLTexture? {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba16Float, width: grid.columns, height: grid.rows, mipmapped: false)
        descriptor.usage = .shaderRead
        descriptor.storageMode = .shared
        guard let texture = device.makeTexture(descriptor: descriptor) else { return nil }

        texture.label = "Interior daylight room grid"
        let texels = grid.cells.map { SIMD4<Float16>($0.packed) }
        texels.withUnsafeBytes { bytes in
            guard let base = bytes.baseAddress else { return }
            texture.replace(region: MTLRegionMake2D(0, 0, grid.columns, grid.rows), mipmapLevel: 0,
                            withBytes: base, bytesPerRow: grid.columns * MemoryLayout<SIMD4<Float16>>.stride)
        }
        return texture
    }
}
