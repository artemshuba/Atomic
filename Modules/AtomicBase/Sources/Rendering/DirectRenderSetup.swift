/// How direct frames are drawn, the same for a view and for a still: the samples per pixel and the host's passes.
public struct DirectRenderSetup: Sendable {
    /// Samples per pixel of the stock passes, lowered to what the device supports.
    public var sampleCount: Int
    /// The host's own passes.
    public var passes: DirectPassGraph

    /// Creates a setup.
    public init(sampleCount: Int = 4, passes: DirectPassGraph = DirectPassGraph()) {
        self.sampleCount = sampleCount
        self.passes = passes
    }
}
