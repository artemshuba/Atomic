// atomic-feature: environment.surface_fire
import simd

/// A deterministic grass-fire model on a horizontal grid. Rows follow world +Z, columns +X.
/// Heat and moisture are relative game units. This model is for interactive scenes.
public struct SurfaceFire: Sendable {
    /// Duration of one tick in seconds. Accumulate elapsed time in the host.
    public static let step: Float = 1 / 20
    /// Cell edge in metres.
    public static let spacing: Float = 0.5

    /// A patch of ground. Non-combustible cells start with zero fuel.
    public struct Cell: Sendable, Equatable {
        /// Initial burn duration in seconds.
        public let fuel: Float
        /// Relative moisture from zero (dry) to one (saturated).
        public let moisture: Float
        /// Unconsumed fuel in seconds.
        public fileprivate(set) var remaining: Float
        /// Accumulated heat relative to this cell's ignition threshold, in [0, 1].
        public fileprivate(set) var heat: Float = 0
        /// Whether the cell emits heat and consumes fuel.
        public fileprivate(set) var burning = false

        /// Creates unlit ground. Invalid fuel becomes bare ground and invalid moisture becomes saturated.
        public init(fuel: Float = 2.4, moisture: Float = 0) {
            self.fuel = fuel.isFinite ? max(0, fuel) : 0
            remaining = self.fuel
            self.moisture = moisture.isFinite ? min(1, max(0, moisture)) : 1
        }
    }

    /// A live ignition source, separate from decorative sparks.
    public struct Ember: Sendable, Equatable {
        /// World XZ position in metres.
        public fileprivate(set) var position: SIMD2<Float>
        /// Fraction of flight elapsed.
        public var progress: Float { Float(age) / Float(duration) }
        fileprivate var age = 0
        fileprivate let duration: Int
    }

    /// Grid dimensions in cells.
    public let width: Int
    /// Number of rows along +Z.
    public let height: Int
    /// Minimum XZ corner in metres.
    public let origin: SIMD2<Float>
    /// Row-major simulation state. Read in place to avoid copying the grid on the next step.
    public private(set) var cells: [Cell]
    /// Airborne embers. At most 48 are simulated at once.
    public private(set) var embers: [Ember] = []
    private var incoming: [Float]
    private var seed: UInt64 = 37

    /// Creates a finite grid. Returns nil for invalid dimensions, a nonfinite origin or a mismatched cell count.
    public init?(width: Int, height: Int, origin: SIMD2<Float> = .zero, cells: [Cell]) {
        guard width > 0, height > 0, origin.x.isFinite, origin.y.isFinite,
              width <= Int.max / height, cells.count == width * height else { return nil }
        self.width = width
        self.height = height
        self.origin = origin
        self.cells = cells
        incoming = .init(repeating: 0, count: cells.count)
        embers.reserveCapacity(48)
    }

    /// Row-major index of a world XZ position. The upper and right edges are outside.
    public func index(at position: SIMD2<Float>) -> Int? {
        let p = (position - origin) / Self.spacing
        guard p.x >= 0, p.y >= 0, p.x < Float(width), p.y < Float(height) else { return nil }
        return Int(p.y) * width + Int(p.x)
    }

    /// World XZ centre of a valid cell index.
    public func center(of index: Int) -> SIMD2<Float> {
        origin + (SIMD2(Float(index % width), Float(index / width)) + 0.5) * Self.spacing
    }

    /// Starts a fire on unburnt fuel. Returns false outside the grid or on wet, spent or burning cells.
    @discardableResult
    public mutating func ignite(at position: SIMD2<Float>) -> Bool {
        guard let i = index(at: position), cells[i].remaining > 0, cells[i].moisture < 1,
              !cells[i].burning else { return false }
        cells[i].burning = true
        cells[i].heat = 1
        return true
    }

    /// Transfers heat, consumes fuel and advances embers by one fixed tick.
    /// - Performance: linear in the grid area. Reuses one heat buffer across ticks.
    public mutating func advance(wind: WindField) {
        advance(velocityAt: wind.velocity(at:))
    }

    /// Advances one tick using a local horizontal velocity in m/s at each
    /// burning cell and flying ember. Positions are world XZ in metres.
    /// Nonfinite samples are treated as calm.
    public mutating func advance(velocityAt: (SIMD2<Float>) -> SIMD2<Float>) {
        func sample(_ p: SIMD2<Float>) -> SIMD2<Float> {
            let v = velocityAt(p)
            return v.x.isFinite && v.y.isFinite ? v : .zero
        }
        // Only cells burning at the start of this tick can warm their neighbours.
        for i in cells.indices where cells[i].burning {
            let x = i % width, z = i / width
            let point = center(of: i)
            let flow = sample(point)
            let energy = min(Self.step, cells[i].remaining) * (1 - 0.65 * cells[i].moisture)
            for dz in -1...1 where z + dz >= 0 && z + dz < height {
                for dx in -1...1 where x + dx >= 0 && x + dx < width {
                    let j = i + dz * width + dx
                    guard j != i, !cells[j].burning, cells[j].remaining > 0 else { continue }
                    let offset = SIMD2(Float(dx), Float(dz))
                    let bias = simd_dot(flow, simd_normalize(offset))
                    let gain = min(5, max(0.1, 1 + 0.32 * bias))
                    incoming[j] += energy * gain / simd_length_squared(offset)
                }
            }
            if simd_length_squared(flow) > 81, embers.count < 48 {
                seed = seed &* 6364136223846793005 &+ 1
                if seed >> 56 == 0 {
                    embers.append(Ember(position: point, duration: 16 + Int((seed >> 40) % 12)))
                }
            }
            cells[i].remaining = max(0, cells[i].remaining - Self.step)
            if cells[i].remaining < 0.00001 {
                cells[i].remaining = 0
                cells[i].burning = false
            }
        }
        for i in cells.indices where !cells[i].burning {
            let heat = cells[i].heat * 0.975 + incoming[i] / (0.72 + 2.2 * cells[i].moisture)
            incoming[i] = 0
            cells[i].heat = heat < 0.001 ? 0 : min(1, heat)
            if heat >= 1, cells[i].remaining > 0, cells[i].moisture < 1 { cells[i].burning = true }
        }
        for i in embers.indices.reversed() {
            let p = embers[i].position
            embers[i].position += sample(p) * (Self.step * 0.53)
            embers[i].age += 1
            guard let j = index(at: embers[i].position) else {
                embers.remove(at: i)
                continue
            }
            if embers[i].age >= embers[i].duration {
                let landing = embers.remove(at: i)
                if cells[j].moisture < 0.38 { ignite(at: landing.position) }
            }
        }
    }
}
