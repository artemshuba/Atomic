import Foundation

/// Deterministic seeded PRNG (SplitMix64) used to make starfield generation reproducible.
private struct SplitMix64: RandomNumberGenerator {
    private var state: UInt64
    init(seed: UInt64) { state = seed }
    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}

/// Generates a deterministic **3D, world-anchored** star field as a billboard batch.
/// Unlike the 2D sky-dome stars in ``ProceduralSky``, these hold real world positions across a
/// distance range, so they **parallax** correctly as the camera translates between bodies. Magnitude
/// maps to size and brightness. The result is a generic ``RendererOverlayBillboardBatch`` — add it to
/// ``RendererViewportOverlaySettings/billboardBatches`` (or a renderer's `viewportOverlays`).
///
/// - Note: stars are placed in `minDistance...maxDistance`; ensure the camera far plane covers
///   `maxDistance` (depth-tested, so nearer geometry such as a planet occludes stars behind it).
public struct ProceduralStarfield: Sendable, Equatable {
    /// Reproducibility seed: the same seed + parameters always yields the same stars.
    public var seed: UInt64
    /// Number of stars.
    public var count: Int
    /// Nearest star distance (world units). Clamped `> 0`.
    public var minDistance: Float
    /// Farthest star distance (world units). Clamped `>= minDistance`.
    public var maxDistance: Float
    /// Screen size (pixels) of the faintest star.
    public var minSizePixels: Float
    /// Screen size (pixels) of the brightest star.
    public var maxSizePixels: Float

    /// Creates starfield generation parameters.
    public init(
        seed: UInt64 = 1,
        count: Int = 2000,
        minDistance: Float = 500,
        maxDistance: Float = 2000,
        minSizePixels: Float = 1,
        maxSizePixels: Float = 4
    ) {
        self.seed = seed
        self.count = max(0, count)
        self.minDistance = max(0.0001, minDistance)
        self.maxDistance = max(self.minDistance, maxDistance)
        self.minSizePixels = max(0.5, minSizePixels)
        self.maxSizePixels = max(self.minSizePixels, maxSizePixels)
    }

    /// Builds a deterministic, world-anchored, additively-blended billboard batch of stars.
    public func makeBillboardBatch() -> RendererOverlayBillboardBatch {
        var rng = SplitMix64(seed: seed)
        var instances: [RendererOverlayBillboard] = []
        instances.reserveCapacity(count)

        for index in 0..<count {
            // Uniform direction on the unit sphere.
            let z = Float.random(in: -1...1, using: &rng)
            let theta = Float.random(in: 0..<(2 * .pi), using: &rng)
            let ringRadius = (max(0, 1 - z * z)).squareRoot()
            let direction = Vector3(ringRadius * cos(theta), z, ringRadius * sin(theta))

            // Varied distance → different per-star parallax under camera translation.
            let distance = Float.random(in: minDistance...maxDistance, using: &rng)

            // Magnitude: skew so most stars are faint, a few bright (brightness in (0, 1]).
            let brightness = pow(Float.random(in: 0...1, using: &rng), 2.5)
            let size = minSizePixels + brightness * (maxSizePixels - minSizePixels)
            let alpha = 0.35 + 0.65 * brightness

            // Subtle blue-white ↔ warm tint variation around white.
            let tintT = Float.random(in: 0...1, using: &rng)
            let color = Vector3(0.85 + 0.15 * tintT, 0.9, 1.0 - 0.12 * tintT)

            instances.append(RendererOverlayBillboard(
                id: UInt64(index),
                worldPosition: direction * distance,
                color: color,
                alpha: alpha,
                sizeInPixels: size))
        }

        return RendererOverlayBillboardBatch(
            instances: instances,
            depthMode: .depthTested,
            blendMode: .additive,
            shape: .softCircle,
            revision: 1)
    }
}
