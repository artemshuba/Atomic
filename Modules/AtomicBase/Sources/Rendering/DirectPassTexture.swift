import Synchronization

/// A texture that host passes of a ``DirectPassGraph`` hand on to each other within a frame.
///
/// Passes do not name the texture but a version of it, ``version(_:)``: each version is written once, by one
/// pass, and a read names the very version it means. A pass that changes a picture reads one version and
/// writes the next.
public struct DirectPassTexture: Hashable, Sendable {
    /// What reports call it.
    public let name: String

    /// Unique in the process, so that a texture of another graph is never taken for one of this.
    let id: UInt64

    private static let lastID = Atomic<UInt64>(0)

    init(name: String) {
        self.name = name
        self.id = Self.lastID.add(1, ordering: .relaxed).newValue
    }

    /// The texture's content after `number` writes, counted from 1.
    public func version(_ number: Int) -> DirectPassResource {
        DirectPassResource(content: .texture(self, version: number))
    }
}
