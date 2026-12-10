import simd

/// How the live path tracer fits a frame budget (``RendererPathTracerSettings/frameBudgetMilliseconds``):
/// a moving camera's frames at a resolution whose whole frame fits it, a resting camera's samples cut into
/// slices of the image, one slice per frame.
///
/// Decisions only; the pass encodes them. The costs come from ``MetalPathTracerFrameCost``.
struct MetalPathTracerFrameSlicing {
    /// Side of the square tiles a sliced sample shares out, pixels. A multiple of every trace threadgroup's
    /// height, so a threadgroup lies in one tile and leaves or traces as a whole.
    static let tileSide = 32
    /// Most slices one sample is cut into: past this a tile waits too long between refreshes.
    static let maximumSliceCount = 16
    /// Frames the camera must rest before the image returns to full resolution, so the frames of a drag
    /// that pauses for a moment are not traced at full cost.
    static let restingFrameCount = 4
    /// Smallest long side of a moving frame, pixels.
    static let minimumMovingDimension = 240
    /// Moving resolutions step by this many pixels on the long side, so small swings in the measured cost do
    /// not change the size, which reallocates the pass's textures.
    static let movingDimensionStep = 60

    private var lastViewProjection: simd_float4x4?
    private var framesSinceCameraMoved = Int.max

    /// The slice the next frame traces, and how many make up the sample in progress.
    private(set) var nextSlice = 0
    private(set) var sliceCount = 1
    /// The accumulated sample count the slices in progress belong to.
    private var slicedSampleIndex: UInt32?

    /// Whether the camera moved within the last ``restingFrameCount`` frames, given this frame's view.
    var isCameraMoving: Bool {
        framesSinceCameraMoved < Self.restingFrameCount
    }

    /// Whether the sample in progress is cut into slices.
    var isSlicing: Bool {
        sliceCount > 1
    }

    /// Notes this frame's camera.
    mutating func noteCamera(viewProjection: simd_float4x4) {
        if let lastViewProjection, lastViewProjection == viewProjection {
            framesSinceCameraMoved = framesSinceCameraMoved == Int.max ? Int.max : framesSinceCameraMoved + 1
        } else {
            framesSinceCameraMoved = lastViewProjection == nil ? Int.max : 0
        }
        lastViewProjection = viewProjection
    }

    /// The long side a moving frame is traced at: the largest step whose whole frame fits `budget`.
    ///
    /// - Parameters:
    ///   - fullDimension: The long side of a resting frame.
    ///   - fullPixels: The pixels of a resting frame.
    ///   - budget: GPU milliseconds one frame may take.
    ///   - millisecondsPerPixel: The measured cost, or nil before any frame completed.
    static func movingDimension(fullDimension: Int, fullPixels: Int, budget: Double,
                                millisecondsPerPixel: Double?) -> Int {
        guard fullDimension > minimumMovingDimension, fullPixels > 0 else { return fullDimension }

        // Before any measurement, half the resolution: a quarter of the cost.
        let pixelShare = millisecondsPerPixel.map { budget / ($0 * Double(fullPixels)) } ?? 0.25
        guard pixelShare < 1 else { return fullDimension }

        let dimension = Double(fullDimension) * pixelShare.squareRoot()
        let stepped = Int(dimension) / movingDimensionStep * movingDimensionStep
        return min(fullDimension, max(minimumMovingDimension, stepped))
    }

    /// How many slices a sample of `pixels` pixels takes so each frame fits `budget`.
    static func sliceCount(pixels: Int, budget: Double, millisecondsPerPixel: Double?) -> Int {
        guard let millisecondsPerPixel, pixels > 0 else { return 1 }

        let frames = (millisecondsPerPixel * Double(pixels) / budget).rounded(.up)
        return min(max(Int(frames), 1), maximumSliceCount)
    }

    /// Starts the sample `sampleIndex` cut into `count` slices, unless that sample is already in progress and
    /// the accumulation did not start over (`restarts`). Returns whether a new sample starts, for which the
    /// pass prepares the accumulation it writes.
    mutating func beginSample(_ sampleIndex: UInt32, restarts: Bool, sliceCount count: Int) -> Bool {
        if nextSlice != 0, slicedSampleIndex == sampleIndex, !restarts {
            return false
        }

        nextSlice = 0
        sliceCount = max(1, count)
        slicedSampleIndex = sampleIndex
        return true
    }

    /// Gives up slicing the sample that is starting (its accumulation could not be prepared).
    mutating func traceWholeSample() {
        sliceCount = 1
    }

    /// Moves on after a frame traced the next slice. Returns whether that slice finished the sample.
    mutating func finishSlice() -> Bool {
        nextSlice += 1
        guard nextSlice >= sliceCount else { return false }

        nextSlice = 0
        slicedSampleIndex = nil
        return true
    }

    /// Forgets the camera and any sample in progress.
    mutating func reset() {
        self = MetalPathTracerFrameSlicing()
    }
}
