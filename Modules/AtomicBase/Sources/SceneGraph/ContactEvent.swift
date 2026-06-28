import Foundation

/// A contact reported by a simulation system during a fixed step.
///
/// Producers publish these to ``Scene/contactEvents`` so systems in a later phase can react without
/// depending on the producer. The node references are weak: events are frame-scoped and must not keep
/// scene nodes alive beyond the step they were reported in.
@MainActor
public struct ContactEvent {
    /// The primary participant's node, commonly the one the contact normal points toward.
    public weak var nodeA: Node?
    /// The other participant's node, or `nil` for static geometry without a node.
    public weak var nodeB: Node?
    /// Approximate world-space contact point.
    public var point: Vector3
    /// Contact normal, pointing toward ``nodeA`` by convention.
    public var normal: Vector3
    /// Penetration depth resolved at the contact.
    public var penetration: Float
    /// Magnitude of the normal impulse applied at the contact this step.
    public var impulse: Float

    /// Creates a frame-scoped contact event.
    ///
    /// - Parameters:
    ///   - nodeA: Primary participant's node, commonly the one the contact normal points toward.
    ///   - nodeB: Other participant's node, or `nil` for static geometry without a node.
    ///   - point: Approximate world-space contact point.
    ///   - normal: Contact normal, pointing toward `nodeA` by convention.
    ///   - penetration: Penetration depth resolved at the contact.
    ///   - impulse: Magnitude of the normal impulse applied at the contact this step.
    public init(
        nodeA: Node?,
        nodeB: Node?,
        point: Vector3,
        normal: Vector3,
        penetration: Float,
        impulse: Float
    ) {
        self.nodeA = nodeA
        self.nodeB = nodeB
        self.point = point
        self.normal = normal
        self.penetration = penetration
        self.impulse = impulse
    }
}
