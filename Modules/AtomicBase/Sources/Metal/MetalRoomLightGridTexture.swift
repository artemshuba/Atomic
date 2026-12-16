import Metal
import QuartzCore
import simd

/// The room grid of ``RendererInteriorDaylightSettings`` as the forward pass reads it (fragment `texture(41)`): one
/// RGBA16F texel per cell, rgb = the light the room bounces, a = its sky share as ``RendererRoomLightGrid/Cell/packed``
/// has it.
///
/// Made again only when the grid changes. A new grid gets a new texture, so frames still in flight keep reading
/// the one they were encoded with. A live frame eases from the old light to the new: the texture then holds the old
/// cells in as many rows again below the new ones. Render-worker owned.
final class MetalRoomLightGridTexture {
    /// Seconds the rooms take to change from one light to another: as long as a traced sky takes to come in.
    static let easeDuration = MetalSurfaceShadowCache.Transition.fadeInDuration

    private let device: MTLDevice
    private(set) var grid: RendererRoomLightGrid?
    /// The texture for ``grid``; nil when there is none or it could not be made.
    private(set) var texture: MTLTexture?
    /// The cells the rooms ease from and when they began to; nil once the new light is whole.
    private var easing: (from: [SIMD4<Float16>], start: CFTimeInterval)?
    private var texels: [SIMD4<Float16>] = []

    init(device: MTLDevice) {
        self.device = device
    }

    /// Brings the texture up to `grid`; nil (or an invalid grid) drops it. With `eases`, light that changed in the
    /// same rooms comes in over ``easeDuration``; returns the share the old light still has at `now`, 0...1.
    @discardableResult
    func update(to grid: RendererRoomLightGrid?, eases: Bool = false, at now: CFTimeInterval = 0) -> Float {
        if grid != self.grid {
            let old = eases ? easedTexels(at: now, for: grid) : nil
            self.grid = grid
            texels = grid.flatMap { $0.isValid ? $0.cells.map { SIMD4<Float16>($0.packed) } : nil } ?? []
            easing = old.map { (keepingPlaces(of: $0), now) }
            texture = grid.flatMap { texels.isEmpty ? nil : makeTexture(columns: $0.columns, rows: $0.rows) }
        } else {
            // An equal grid may lie in another array: with it kept, the next frame's comparison sees one storage
            // instead of going through every cell.
            self.grid = grid
        }
        guard eases else {
            easing = nil
            return 0
        }

        let share = oldShare(at: now)
        if share <= 0 { easing = nil }
        return share
    }

    /// The old light's eased share at `now`.
    private func oldShare(at now: CFTimeInterval) -> Float {
        guard let easing else { return 0 }

        let left = 1 - min(max(Float((now - easing.start) / Self.easeDuration), 0), 1)
        return left * left * (3 - 2 * left)
    }

    /// The cells as they look at `now`, if `next` covers the same ground; nil when its cells lie elsewhere.
    private func easedTexels(at now: CFTimeInterval, for next: RendererRoomLightGrid?) -> [SIMD4<Float16>]? {
        guard let grid, let next, !texels.isEmpty, grid.origin == next.origin, grid.cellSize == next.cellSize,
              grid.columns == next.columns, grid.rows == next.rows else { return nil }
        let share = Float16(oldShare(at: now))
        guard share > 0, let easing else { return texels }

        return zip(texels, easing.from).map { $0 + ($1 - $0) * share }
    }

    /// `old` where a cell is in a room, in a wall or outside as it is now; the new cell elsewhere: the marks in the sky
    /// share's channel must not blend into one another.
    private func keepingPlaces(of old: [SIMD4<Float16>]) -> [SIMD4<Float16>] {
        func place(_ texel: SIMD4<Float16>) -> Int { texel.w >= 2 ? 2 : texel.w >= 0 ? 1 : texel.w > -2 ? 0 : -1 }
        return zip(old, texels).map { place($0) == place($1) ? $0 : $1 }
    }

    private func makeTexture(columns: Int, rows: Int) -> MTLTexture? {
        let cells = texels + (easing?.from ?? [])
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba16Float, width: columns, height: cells.count / columns, mipmapped: false)
        descriptor.usage = .shaderRead
        descriptor.storageMode = .shared
        guard let texture = device.makeTexture(descriptor: descriptor) else { return nil }

        texture.label = "Interior daylight room grid"
        cells.withUnsafeBytes { bytes in
            guard let base = bytes.baseAddress else { return }
            texture.replace(region: MTLRegionMake2D(0, 0, columns, cells.count / columns), mipmapLevel: 0,
                            withBytes: base, bytesPerRow: columns * MemoryLayout<SIMD4<Float16>>.stride)
        }
        return texture
    }
}
