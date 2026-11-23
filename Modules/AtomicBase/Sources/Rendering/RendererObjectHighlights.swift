/// A wash of colour over the visible pixels of chosen objects, for feedback such as a hover.
///
/// It is editor chrome: it blends over the finished image, after lighting, post processing and tone
/// mapping, so it looks the same on every material, and it leaves the scene, its materials and everything
/// cached from them (shadows, sky occlusion, probes, temporal history) alone. Stills don't draw it.
public struct RendererObjectHighlightSettings: Sendable, Equatable {
    /// The objects highlighted this frame.
    public var targetIDs: Set<RendererObjectID>
    /// Linear RGB colour of the wash.
    public var color: Vector3
    /// How far a pixel goes to ``color``, in `[0, 1]`. Blended in sRGB-encoded values, so a dark and a light
    /// surface change by as much to the eye.
    public var opacity: Float

    public init(targetIDs: Set<RendererObjectID> = [], color: Vector3 = Vector3(1, 1, 1), opacity: Float = 0.15) {
        self.targetIDs = targetIDs
        self.color = color
        self.opacity = max(0, min(opacity, 1))
    }

    /// Whether there is anything to draw.
    var isVisible: Bool {
        opacity > 0 && !targetIDs.isEmpty
    }
}
