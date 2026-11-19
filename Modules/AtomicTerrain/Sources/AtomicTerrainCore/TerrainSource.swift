import Foundation

/// The square region of the ground plane a terrain covers, in world metres on X and Z.
///
/// Coordinates are `Double`, so a terrain can sit far from the world origin; rendering places tiles
/// relative to a host origin.
public struct TerrainExtent: Sendable, Equatable {
    /// The minimum corner (x, z).
    public var origin: SIMD2<Double>
    /// Side length.
    public var size: Double

    public init(origin: SIMD2<Double>, size: Double) {
        precondition(size > 0, "a terrain needs a positive size")
        self.origin = origin
        self.size = size
    }
}

/// A deterministic height function over the ground plane: the single authority that rendering,
/// collision and tools read through pages.
///
/// - Important: Implementations must be pure and thread-safe: pages are built concurrently.
public protocol TerrainHeightSource: Sendable {
    /// Height (Y, metres) at a world position on the ground plane.
    func height(atX x: Double, z: Double) -> Float
}

/// A height field sampled on a regular grid, read bilinearly; positions outside clamp to the edge.
public struct HeightmapTerrainSource: TerrainHeightSource {
    public let width: Int
    public let depth: Int
    /// Metres between neighbouring samples.
    public let spacing: Double
    /// World position (x, z) of sample (0, 0).
    public let origin: SIMD2<Double>
    /// Heights row by row: row = z, column = x.
    public let heights: [Float]

    public init(width: Int, depth: Int, spacing: Double, origin: SIMD2<Double> = .zero, heights: [Float]) {
        precondition(width > 1 && depth > 1 && heights.count == width * depth, "one height per grid sample")
        precondition(spacing > 0, "a positive sample spacing")
        self.width = width
        self.depth = depth
        self.spacing = spacing
        self.origin = origin
        self.heights = heights
    }

    /// The extent the grid covers.
    public var extent: TerrainExtent {
        TerrainExtent(origin: origin, size: Double(max(width, depth) - 1) * spacing)
    }

    public func height(atX x: Double, z: Double) -> Float {
        let u = min(max((x - origin.x) / spacing, 0), Double(width - 1))
        let v = min(max((z - origin.y) / spacing, 0), Double(depth - 1))
        let x0 = min(Int(u), width - 2), z0 = min(Int(v), depth - 2)
        let fx = Float(u - Double(x0)), fz = Float(v - Double(z0))
        let a = heights[z0 * width + x0], b = heights[z0 * width + x0 + 1]
        let c = heights[(z0 + 1) * width + x0], d = heights[(z0 + 1) * width + x0 + 1]
        return (a + (b - a) * fx) + ((c + (d - c) * fx) - (a + (b - a) * fx)) * fz
    }
}

/// Seeded value-noise hills: a procedural source for tests and placeholder ground.
public struct ProceduralTerrainSource: TerrainHeightSource {
    public var seed: UInt32
    /// Peak-to-peak height of the first octave, metres.
    public var amplitude: Float
    /// Size of the first octave's features, metres.
    public var wavelength: Double
    public var octaves: Int

    public init(seed: UInt32, amplitude: Float = 40, wavelength: Double = 400, octaves: Int = 5) {
        self.seed = seed
        self.amplitude = amplitude
        self.wavelength = wavelength
        self.octaves = max(1, octaves)
    }

    public func height(atX x: Double, z: Double) -> Float {
        var total: Float = 0
        var amplitude = self.amplitude
        var frequency = 1 / wavelength
        for octave in 0..<octaves {
            total += amplitude * Self.noise(x * frequency, z * frequency, seed &+ UInt32(octave) &* 977)
            amplitude *= 0.5
            frequency *= 2
        }
        return total
    }

    /// Smooth value noise in -0.5…0.5.
    private static func noise(_ x: Double, _ z: Double, _ seed: UInt32) -> Float {
        let x0 = floor(x), z0 = floor(z)
        let fx = Float(x - x0), fz = Float(z - z0)
        let sx = fx * fx * (3 - 2 * fx), sz = fz * fz * (3 - 2 * fz)
        let ix = Int32(truncatingIfNeeded: Int(x0)), iz = Int32(truncatingIfNeeded: Int(z0))
        func lattice(_ dx: Int32, _ dz: Int32) -> Float {
            var h = UInt32(bitPattern: ix &+ dx) &* 0x8DA6_B343 ^ UInt32(bitPattern: iz &+ dz) &* 0xD816_3841 ^ seed &* 0xCB1A_B31F
            h ^= h >> 13
            h = h &* 0x5BD1_E995
            h ^= h >> 15
            return Float(h & 0xFFFF) / 65535 - 0.5
        }
        let a = lattice(0, 0), b = lattice(1, 0), c = lattice(0, 1), d = lattice(1, 1)
        return (a + (b - a) * sx) + ((c + (d - c) * sx) - (a + (b - a) * sx)) * sz
    }
}
