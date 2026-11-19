import Foundation

/// A tiling texture for one terrain layer: RGBA8 pixels in sRGB, with a box-filtered mip pyramid built
/// once so a page far from the camera reads an average instead of aliasing.
public struct TerrainLayerImage: Sendable {
    public struct Level: Sendable {
        public let width: Int
        public let height: Int
        /// Linear-light RGB, three floats per texel.
        let linear: [Float]
    }

    public let levels: [Level]

    /// - Parameter pixels: `width × height` RGBA8 texels, sRGB-encoded; alpha is ignored.
    public init(width: Int, height: Int, pixels: [UInt8]) {
        precondition(width > 0 && height > 0 && pixels.count == width * height * 4, "RGBA8 pixels")
        var linear = [Float](repeating: 0, count: width * height * 3)
        for index in 0..<(width * height) {
            for channel in 0..<3 { linear[index * 3 + channel] = srgbToLinear[Int(pixels[index * 4 + channel])] }
        }
        var levels = [Level(width: width, height: height, linear: linear)]
        while let last = levels.last, last.width > 1 || last.height > 1 {
            let w = max(1, last.width / 2), h = max(1, last.height / 2)
            var next = [Float](repeating: 0, count: w * h * 3)
            for y in 0..<h {
                for x in 0..<w {
                    for channel in 0..<3 {
                        var sum: Float = 0
                        for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                            let sx = min(x * 2 + dx, last.width - 1), sy = min(y * 2 + dy, last.height - 1)
                            sum += last.linear[(sy * last.width + sx) * 3 + channel]
                        }
                        next[(y * w + x) * 3 + channel] = sum / 4
                    }
                }
            }
            levels.append(Level(width: w, height: h, linear: next))
        }
        self.levels = levels
    }

    /// Linear RGB at a texture coordinate that repeats every unit, read bilinearly from `level`.
    func sample(u: Double, v: Double, level: Int) -> SIMD3<Float> {
        let image = levels[min(max(level, 0), levels.count - 1)]
        let x = (u - floor(u)) * Double(image.width) - 0.5, y = (v - floor(v)) * Double(image.height) - 0.5
        let x0 = Int(floor(x)), y0 = Int(floor(y))
        let fx = Float(x - Double(x0)), fy = Float(y - Double(y0))
        func texel(_ tx: Int, _ ty: Int) -> SIMD3<Float> {
            let wx = (tx % image.width + image.width) % image.width, wy = (ty % image.height + image.height) % image.height
            let base = (wy * image.width + wx) * 3
            return SIMD3(image.linear[base], image.linear[base + 1], image.linear[base + 2])
        }
        let top = texel(x0, y0) + (texel(x0 + 1, y0) - texel(x0, y0)) * fx
        let bottom = texel(x0, y0 + 1) + (texel(x0 + 1, y0 + 1) - texel(x0, y0 + 1)) * fx
        return top + (bottom - top) * fy
    }
}

/// One material layer of a terrain: a tiling texture and how many metres one repeat covers.
public struct TerrainLayer: Sendable {
    public var name: String
    public var image: TerrainLayerImage
    public var tileSize: Double

    public init(name: String, image: TerrainLayerImage, tileSize: Double) {
        precondition(tileSize > 0, "a positive tile size")
        self.name = name
        self.image = image
        self.tileSize = tileSize
    }
}

/// Layer weights over the ground plane, in cover order: layer 0 is the base and always covers
/// everything; every later layer covers what is below it by its weight (0…1). Normalised weights fit
/// this model too (weight of layer i over the sum of layers 0…i).
///
/// - Important: Implementations must be pure and thread-safe: pages are built concurrently.
public protocol TerrainWeightSource: Sendable {
    var layerCount: Int { get }
    /// Writes `layerCount` weights for a world position into `weights`.
    func weights(atX x: Double, z: Double, into weights: inout [Float])
}

/// Weights on a regular grid (one byte per sample and layer, 0…255), read bilinearly; positions
/// outside clamp to the edge.
public struct GriddedTerrainWeights: TerrainWeightSource {
    public let width: Int
    public let depth: Int
    public let spacing: Double
    public let origin: SIMD2<Double>
    /// Per layer, `width × depth` weights row by row (z).
    public let layers: [[UInt8]]

    public init(width: Int, depth: Int, spacing: Double, origin: SIMD2<Double> = .zero, layers: [[UInt8]]) {
        precondition(width > 1 && depth > 1 && spacing > 0, "a grid of at least 2 × 2 samples")
        precondition(layers.allSatisfy { $0.count == width * depth }, "one weight per sample and layer")
        self.width = width
        self.depth = depth
        self.spacing = spacing
        self.origin = origin
        self.layers = layers
    }

    public var layerCount: Int { layers.count }

    public func weights(atX x: Double, z: Double, into weights: inout [Float]) {
        let u = min(max((x - origin.x) / spacing, 0), Double(width - 1))
        let v = min(max((z - origin.y) / spacing, 0), Double(depth - 1))
        let x0 = min(Int(u), width - 2), z0 = min(Int(v), depth - 2)
        let fx = Float(u - Double(x0)), fz = Float(v - Double(z0))
        let i00 = z0 * width + x0, i10 = i00 + 1, i01 = i00 + width, i11 = i01 + 1
        if weights.count != layers.count { weights = [Float](repeating: 0, count: layers.count) }
        for (index, layer) in layers.enumerated() {
            let a = Float(layer[i00]), b = Float(layer[i10]), c = Float(layer[i01]), d = Float(layer[i11])
            let top = a + (b - a) * fx, bottom = c + (d - c) * fx
            weights[index] = (top + (bottom - top) * fz) / 255
        }
    }
}

/// What a terrain looks like: its layers and their weights.
public struct TerrainSurface: Sendable {
    public var layers: [TerrainLayer]
    public var weights: any TerrainWeightSource

    public init(layers: [TerrainLayer], weights: any TerrainWeightSource) {
        precondition(!layers.isEmpty && layers.count == weights.layerCount, "one weight per layer")
        self.layers = layers
        self.weights = weights
    }
}

/// The baked shading of one tile: an albedo page (sRGB) and a normal page, `resolution²` RGBA8 texels
/// each.
///
/// Texels are edge-aligned like the height grid: texel 0 and texel `resolution − 1` sit on the tile's
/// borders, so neighbouring tiles at one level bake the same values along their shared edge. Map a
/// tile position `t` in 0…1 to `(t × (resolution − 1) + 0.5) / resolution` to sample texel centres.
///
/// The normal page stores the surface normal in the tile's texture frame — red along +X, green along
/// +Z, blue up — as `n × 0.5 + 0.5`, for a mesh whose vertex normals point straight up.
public struct TerrainShadingPage: Sendable {
    public let resolution: Int
    /// sRGB RGBA8, `nil` without a surface.
    public let albedo: [UInt8]?
    /// Linear RGBA8.
    public let normal: [UInt8]

    public var byteSize: Int { (albedo?.count ?? 0) + normal.count }

    /// Bakes one tile's pages from the heights and, when given, the surface.
    ///
    /// - Performance: `resolution²` × (4 height samples + the covering layers' samples).
    public static func build(_ address: TerrainTileAddress, extent: TerrainExtent, resolution: Int,
                             heights: any TerrainHeightSource, surface: TerrainSurface?) -> TerrainShadingPage {
        precondition(resolution >= 2, "a page needs at least two texels per side")
        let region = address.region(in: extent)
        let spacing = region.size / Double(resolution - 1)
        var normal = [UInt8](repeating: 255, count: resolution * resolution * 4)
        var albedo = surface.map { _ in [UInt8](repeating: 255, count: resolution * resolution * 4) }
        var weights = [Float](repeating: 0, count: surface?.layers.count ?? 0)
        // Mip level per layer: one page texel against the layer's texel size on the ground.
        let levels = surface?.layers.map { layer -> Int in
            let texelsPerMetre = Double(layer.image.levels[0].width) / layer.tileSize
            return max(0, Int(log2(max(spacing * texelsPerMetre, 1)).rounded(.down)))
        } ?? []
        for j in 0..<resolution {
            for i in 0..<resolution {
                let x = region.origin.x + Double(i) * spacing, z = region.origin.y + Double(j) * spacing
                let dx = (heights.height(atX: x + spacing, z: z) - heights.height(atX: x - spacing, z: z)) / Float(2 * spacing)
                let dz = (heights.height(atX: x, z: z + spacing) - heights.height(atX: x, z: z - spacing)) / Float(2 * spacing)
                let n = SIMD3<Float>(-dx, 1, -dz) / (dx * dx + 1 + dz * dz).squareRoot()
                let base = (j * resolution + i) * 4
                normal[base] = encode(n.x)
                normal[base + 1] = encode(n.z)
                normal[base + 2] = encode(n.y)
                guard let surface else { continue }
                surface.weights.weights(atX: x, z: z, into: &weights)
                var color = surface.layers[0].image.sample(u: x / surface.layers[0].tileSize,
                                                           v: z / surface.layers[0].tileSize, level: levels[0])
                for index in 1..<surface.layers.count where weights[index] > 0.002 {
                    let layer = surface.layers[index]
                    let sample = layer.image.sample(u: x / layer.tileSize, v: z / layer.tileSize, level: levels[index])
                    color += (sample - color) * min(weights[index], 1)
                }
                albedo![base] = linearToSRGB(color.x)
                albedo![base + 1] = linearToSRGB(color.y)
                albedo![base + 2] = linearToSRGB(color.z)
            }
        }
        return TerrainShadingPage(resolution: resolution, albedo: albedo, normal: normal)
    }

    @inline(__always)
    private static func encode(_ value: Float) -> UInt8 {
        UInt8(clamping: Int(((value * 0.5 + 0.5) * 255).rounded()))
    }
}

let srgbToLinear: [Float] = (0..<256).map { value in
    let c = Float(value) / 255
    return c <= 0.04045 ? c / 12.92 : pow((c + 0.055) / 1.055, 2.4)
}

@inline(__always)
func linearToSRGB(_ value: Float) -> UInt8 {
    let c = min(max(value, 0), 1)
    let encoded = c <= 0.0031308 ? c * 12.92 : 1.055 * pow(c, 1 / 2.4) - 0.055
    return UInt8(clamping: Int((encoded * 255).rounded()))
}
