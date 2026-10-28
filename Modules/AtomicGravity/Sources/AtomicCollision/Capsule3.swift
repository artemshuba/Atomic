import AtomicBase

/// A finite capsule axis and nonnegative radius in one caller-defined coordinate space.
///
/// Endpoint order is preserved as authored. A zero-length axis is a sphere and a zero radius is a
/// valid segment/point query primitive. The type describes geometry at one instant; it carries no
/// velocity and makes no continuous-collision-detection guarantee.
public struct Capsule3: Sendable, Equatable {
    /// First authored axis endpoint. Query code does not require it to be lexicographically lower.
    public let start: Vector3
    /// Second authored axis endpoint. It may equal ``start``.
    public let end: Vector3
    /// Nonnegative surface radius around the axis.
    public let radius: Float

    /// Creates a capsule, or returns `nil` for a negative/nonfinite radius or nonfinite endpoint.
    public init?(start: Vector3, end: Vector3, radius: Float) {
        guard radius.isFinite, radius >= 0,
              start.x.isFinite, start.y.isFinite, start.z.isFinite,
              end.x.isFinite, end.y.isFinite, end.z.isFinite else {
            return nil
        }
        self.start = start
        self.end = end
        self.radius = radius
    }
}
