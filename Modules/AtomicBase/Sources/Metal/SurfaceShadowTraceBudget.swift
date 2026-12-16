import Foundation

/// How many atlas texels of one kind a live frame traces: as many as leave the frame within the display's
/// interval. It starts at a share any supported GPU can take, grows while the GPU has room, and gives way, down to
/// where it started, when it has none.
///
/// The measure is the GPU's time for the whole frame, not the trace's own: the GPU lowers its clock under a
/// light load and runs the trace beside the frame before, so a trace's milliseconds say little of what it adds.
/// Nor does a smaller trace cost less below the start: a texel's rays are traced in turn, and a few texels take as
/// long as thousands (2.5 ms for 93 or for 1489 of the sky's on an M4 Pro). Where even the start does not fit, the
/// trace waits for the camera to rest (``yieldsToCamera``).
struct SurfaceShadowTraceBudget {
    /// Shares of the display's interval: below the first the budget grows, above the second it shrinks.
    static let roomyShare = 0.85
    static let crowdedShare = 0.97
    static let growth = 1.5
    static let shrinkage = 0.6
    /// The most a frame may trace, as a multiple of the start.
    static let maximumScale = 16.0
    /// The most a new layer starts with, as a multiple of the start: its light may cost more than the last.
    static let newLayerMaximumScale = 4.0
    /// Frames after which a budget that once crowded the display may be tried again: what else the GPU had to do
    /// may be over.
    static let crowdingMemory = 120

    /// Texels of the first frame, and the least of any.
    let initialTexels: Int
    /// Texels the next frame may trace.
    private(set) var texels: Int
    /// Whether even the least of traces makes a frame late. The host then traces none while the camera moves, when a
    /// late frame shows; the shadow maps stand in.
    private(set) var yieldsToCamera: Bool
    /// The budget that last crowded the display, and the frames measured since.
    private var crowding: (texels: Int, frames: Int)?

    /// - Parameter yieldsToCamera: what is taken for true until a frame is measured.
    init(initialTexels: Int, yieldsToCamera: Bool = false) {
        self.initialTexels = max(1, initialTexels)
        self.yieldsToCamera = yieldsToCamera
        texels = self.initialTexels
    }

    /// Takes in a finished frame that traced `tracedTexels`, the whole budget it ran at. The GPU took
    /// `frameMilliseconds` for all of it, without what it spent beside the frame before. Frames that ran at an
    /// earlier budget than the current one say nothing new: several are in flight when it changes.
    mutating func record(tracedTexels: Int, frameMilliseconds: Double, displayMilliseconds: Double) {
        guard tracedTexels == texels, displayMilliseconds > 0 else { return }

        if let last = crowding {
            crowding = last.frames < Self.crowdingMemory ? (last.texels, last.frames + 1) : nil
        }
        let share = frameMilliseconds / displayMilliseconds
        yieldsToCamera = share > Self.crowdedShare && texels <= initialTexels
        if share < Self.roomyShare {
            let grown = min(scaled(by: Self.growth), Int(Double(initialTexels) * Self.maximumScale))
            if grown < crowding?.texels ?? .max { texels = grown }
        } else if share > Self.crowdedShare, texels > initialTexels {
            crowding = (texels, 0)
            texels = max(scaled(by: Self.shrinkage), initialTexels)
        }
    }

    /// Holds a new layer's first frames back.
    mutating func beginLayer() {
        texels = min(texels, Int(Double(initialTexels) * Self.newLayerMaximumScale))
        crowding = nil
    }

    private func scaled(by factor: Double) -> Int {
        Int((Double(texels) * factor).rounded(.up))
    }
}
