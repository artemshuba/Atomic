import simd

/// A light, flat thing in the wind, such as a leaf or a sheet of paper. Metres, seconds and radians.
public struct WindBody: Sendable {
    /// How a body answers the wind. Invalid values fall back to a dry leaf.
    public struct Kind: Sendable {
        /// Speed at which the body sinks through still air with its flat side down.
        public let fallSpeed: Float
        /// Half its width. Walls stop its rim, and a tilted body stands on it.
        public let radius: Float
        /// Steady wind that starts to push the body along the ground. It trembles from half of it, and small swirls
        /// at the ground can move it a little earlier.
        public let slideSpeed: Float
        /// Wind that lifts the body off the ground. Infinity keeps it down.
        public let liftSpeed: Float

        public init(fallSpeed: Float = 1.3, radius: Float = 0.06, slideSpeed: Float = 2, liftSpeed: Float = 3) {
            func valid(_ value: Float, or usual: Float) -> Float { value.isFinite && value > 0 ? value : usual }
            self.fallSpeed = valid(fallSpeed, or: 1.3)
            self.radius = valid(radius, or: 0.06)
            self.slideSpeed = valid(slideSpeed, or: 2)
            self.liftSpeed = liftSpeed > 0 ? liftSpeed : 3
        }
    }

    public let kind: Kind
    /// The centre of the body.
    public internal(set) var position: SIMD3<Float>
    /// Turns the body from its rest pose, in which local Y is the normal of its flat side.
    public internal(set) var orientation: simd_quatf
    public internal(set) var velocity: SIMD3<Float>
    /// Angular velocity in world axes.
    public internal(set) var spin: SIMD3<Float>
    /// Whether the body touches the ground. It can still slide.
    public internal(set) var isGrounded: Bool

    /// Seconds without any motion.
    var stillness: Float = 0
    /// Where the body is in its own cycle of trembling and eddies, so that neighbours never move together.
    var phase: Float = 0

    /// - Parameter isGrounded: `true` for a body that already lies at `position`.
    public init(_ kind: Kind = Kind(), at position: SIMD3<Float>, velocity: SIMD3<Float> = .zero,
                orientation: simd_quatf = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1), isGrounded: Bool = false) {
        self.kind = kind
        self.position = position
        self.velocity = velocity
        self.orientation = orientation
        self.isGrounded = isGrounded
        spin = .zero
    }
}
