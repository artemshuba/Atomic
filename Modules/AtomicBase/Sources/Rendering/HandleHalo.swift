import Foundation

/// A soft dark rim drawn under every dot and ring of a ``HandleSet``, so a light handle still reads over a light
/// surface (a white cabinet front, a pale wall). It fades out over ``width`` pixels past the marker's edge.
public struct HandleHalo: Sendable, Equatable {
    /// Linear RGB of the rim.
    public var color: Vector3
    /// The rim's opacity at the marker's edge, `0...1`; it halves halfway out.
    public var alpha: Float
    /// How far past the marker's edge the rim reaches, pixels.
    public var width: Float

    /// Creates a halo.
    public init(color: Vector3 = Vector3(0, 0, 0), alpha: Float = 0.4, width: Float = 2.5) {
        self.color = color
        self.alpha = min(max(alpha, 0), 1)
        self.width = max(0, width)
    }
}
