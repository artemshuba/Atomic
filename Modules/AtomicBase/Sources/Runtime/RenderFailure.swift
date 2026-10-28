/// A renderer failure with a stable stage and a copied diagnostic cause, safe to pass between actors.
/// Metal failures preserve the underlying NSError domain/code when provided by the driver.
public struct RenderFailure: Error, Equatable, Sendable {
    /// Operation that failed, such as `live raster`, `path tracer image`, or `raster readback`.
    public let stage: String
    /// Human-readable cause; not a stable identifier for programmatic matching.
    public let message: String
    /// Underlying error domain, or nil for renderer preparation/encoding/cancellation failures.
    public let domain: String?
    /// Underlying error code, meaningful only together with `domain`.
    public let code: Int?

    /// Captures an immutable diagnostic without retaining driver or command-buffer objects.
    public init(stage: String, message: String, domain: String? = nil, code: Int? = nil) {
        self.stage = stage
        self.message = message
        self.domain = domain
        self.code = code
    }
}
