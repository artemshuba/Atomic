/// What became of encoding a direct frame. Only a frame that was encoded may be committed.
enum DirectEncodeResult {
    case encoded
    /// Metal gave no encoder or texture.
    case unavailable
    /// A pass of the host's failed.
    case failed(RenderFailure)
}
