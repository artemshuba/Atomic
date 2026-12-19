/// Why a due frame of a direct view was not submitted yet.
public enum DirectFramePostponement: String, Sendable {
    /// The view's frames in flight, or all the device's, are still with the GPU.
    case busy
    /// The surface changed while the frame was being made, or its drawable has another size.
    case surfaceChanged
    /// Metal gave no command buffer or encoder.
    case unavailable
}
