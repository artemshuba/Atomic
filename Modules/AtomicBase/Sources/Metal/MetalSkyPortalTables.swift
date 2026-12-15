import Metal

/// The openings a sky ray aims at, as `rt_sky_bake` reads them: the portals, the rooms' lists of them one after
/// another, and for each cell of the room grid where its room's list lies.
///
/// Made anew when the sky changes, so a frame in flight keeps reading the tables it was encoded with.
struct MetalSkyPortalTables {
    /// `GPURTSkyPortal` per opening.
    let portals: MTLBuffer
    /// `uint` portal indices, the rooms' lists in turn.
    let indices: MTLBuffer
    /// Per cell, x = where its list starts in ``indices``, y = its length.
    let ranges: MTLTexture

    /// The tables of `sky`, whose texture has one texel without a grid; nil when Metal could not make them.
    init?(sky: SurfaceSky, device: MTLDevice) {
        var lists = [UInt32]()
        var rangesByRoom: [Int?: SIMD2<UInt32>] = [:]
        func range(ofRoom room: Int?) -> SIMD2<UInt32> {
            if let range = rangesByRoom[room] { return range }

            let list = sky.portalIndices(ofRoom: room)
            let range = SIMD2(UInt32(lists.count), UInt32(list.count))
            lists += list.map(UInt32.init)
            rangesByRoom[room] = range
            return range
        }
        let grid = sky.rooms.flatMap { $0.isValid ? $0 : nil }
        let texels = grid?.cells.map { $0.skyShare == nil ? .zero : range(ofRoom: $0.room) } ?? [SIMD2<UInt32>.zero]

        // A buffer holds at least one element: the kernel's arguments must be bound even when it reads none.
        let openings = sky.portals.isEmpty ? [GPURTSkyPortal()] : sky.portals.map(GPURTSkyPortal.init)
        guard let portals = Self.makeBuffer(openings, device: device),
              let indices = Self.makeBuffer(lists.isEmpty ? [0] : lists, device: device),
              let ranges = Self.makeTexture(texels, columns: grid?.columns ?? 1, rows: grid?.rows ?? 1, device: device)
        else { return nil }

        portals.label = "Sky portals"
        indices.label = "Sky portal lists"
        ranges.label = "Sky portal lists by cell"
        self.portals = portals
        self.indices = indices
        self.ranges = ranges
    }

    private static func makeBuffer<Element: BitwiseCopyable>(_ elements: [Element], device: MTLDevice) -> MTLBuffer? {
        elements.withUnsafeBytes { bytes in
            bytes.baseAddress.flatMap {
                device.makeBuffer(bytes: $0, length: bytes.count, options: .storageModeShared)
            }
        }
    }

    private static func makeTexture(_ texels: [SIMD2<UInt32>], columns: Int, rows: Int,
                                    device: MTLDevice) -> MTLTexture? {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rg32Uint, width: columns,
                                                                  height: rows, mipmapped: false)
        descriptor.usage = .shaderRead
        descriptor.storageMode = .shared
        guard let texture = device.makeTexture(descriptor: descriptor) else { return nil }

        texels.withUnsafeBytes { bytes in
            guard let base = bytes.baseAddress else { return }
            texture.replace(region: MTLRegionMake2D(0, 0, columns, rows), mipmapLevel: 0, withBytes: base,
                            bytesPerRow: columns * MemoryLayout<SIMD2<UInt32>>.stride)
        }
        return texture
    }
}
