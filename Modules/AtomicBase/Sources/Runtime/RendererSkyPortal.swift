import Foundation

/// An opening the sky shines through — a window or a doorway to the outside — that the path tracer
/// aims part of its environment samples at (``RendererPathTracerSettings/skyPortals``).
///
/// A room lit only through its windows sees the sky in a small part of its hemisphere, so samples
/// spread over the whole hemisphere rarely find it and the image stays noisy. Portals send half of the
/// environment samples through the openings instead; the other half keeps covering the open sky, and
/// both are weighted against each other, so the result is unchanged — only less noisy. A portal is a
/// rectangle; which way it faces does not matter.
public struct RendererSkyPortal: Equatable, Sendable {
    /// Centre of the opening, world space.
    public var center: Vector3
    /// The opening's plane normal, world space.
    public var normal: Vector3
    /// The axis its width runs along, world space, perpendicular to ``normal``.
    public var widthAxis: Vector3
    /// Width along ``widthAxis``, metres.
    public var width: Float
    /// Height along `cross(normal, widthAxis)`, metres.
    public var height: Float

    /// Creates a portal.
    public init(center: Vector3, normal: Vector3, widthAxis: Vector3, width: Float, height: Float) {
        self.center = center
        self.normal = normal
        self.widthAxis = widthAxis
        self.width = width
        self.height = height
    }
}
