/// A pass of the host's own in the frames of a direct view or still: what it reads, what it draws into, and
/// how it draws.
///
/// The engine makes the encoder, with one colour attachment per write, in the order of ``writes``, each
/// cleared to transparent black. It orders the pass by its reads and writes, and leaves it out when nothing
/// that reaches the output needs it.
public struct DirectFramePass: Sendable {
    /// Draws the pass. It is called on the thread that encodes the frame, for several views at once when they
    /// share the graph, and must not wait for the main thread. What it throws fails the frame before
    /// anything is submitted.
    public typealias Encode = @Sendable (borrowing DirectPassContext) throws -> Void

    /// What errors, GPU captures and ``DirectPassOrder`` call it.
    public var name: String
    /// The resources it samples.
    public var reads: [DirectPassResource]
    /// The resources it draws into, as colour attachments 0, 1 and so on.
    public var writes: [DirectPassResource]
    /// Draws it.
    public var encode: Encode

    /// Creates a pass.
    public init(_ name: String, reads: [DirectPassResource] = [], writes: [DirectPassResource],
                encode: @escaping Encode) {
        self.name = name
        self.reads = reads
        self.writes = writes
        self.encode = encode
    }
}
