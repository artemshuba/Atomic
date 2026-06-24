import Foundation

/// A contact reported by a simulation system during a fixed step.
///
/// Producers (e.g. a rigid-body system) publish these to ``Scene/contactEvents`` so that other
/// systems — collision sound, gameplay, destructibility — can react in a later phase without
/// depending on the producer. The references are weak: events are frame-scoped and must not keep a
/// node alive past the step it was reported in.
@MainActor
public struct ContactEvent {
    /// The primary body's node (the one the contact normal points toward).
    public weak var nodeA: Node?
    /// The other participant's node, or `nil` for static geometry without a node.
    public weak var nodeB: Node?
    /// Approximate world-space contact point.
    public var point: Vector3
    /// Contact normal, pointing toward ``nodeA``.
    public var normal: Vector3
    /// Penetration depth resolved at the contact.
    public var penetration: Float
    /// Magnitude of the normal impulse applied at the contact this step (impact strength).
    public var impulse: Float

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
