import Foundation

/// Completed GPU light-list diagnostics for one raster command submission. This is separate from
/// CPU tile counters and from lagged GPU duration; samples carry no GPU resources or scene objects.
public struct RenderLightTilingSample: Sendable, Equatable {
    /// Renderer frame index, matching the submitted frame's ``RendererStats/frameIndex``.
    public let frameIndex: UInt64
    /// Number of GPU-binned grids observed (normally full resolution and optionally a reduced grid).
    public let gpuGridCount: Int
    /// Total tiles in those grids. One tile belongs to exactly one observed grid.
    public let gpuTileCount: Int
    /// Intersections omitted from the GPU tile lists, summed over observed tiles. One light omitted
    /// from three tiles counts three times. Nil means failed/unavailable GPU output or no GPU grids;
    /// it never means successful zero loss. CPU-binned grids are excluded from this quantity.
    public let gpuOverflowCount: Int?

    init(frameIndex: UInt64, gpuGridCount: Int, gpuTileCount: Int, gpuOverflowCount: Int?) {
        self.frameIndex = frameIndex
        self.gpuGridCount = gpuGridCount
        self.gpuTileCount = gpuTileCount
        self.gpuOverflowCount = gpuOverflowCount
    }
}
