import Synchronization

/// Who prepared a material binding: the resource owner of one renderer. A capture shared by several
/// renderers keeps their bindings apart by owner, since their texture generations count independently.
/// Tokens are never reused while the process runs, so a binding cannot pass for that of a later owner.
struct MaterialBindingOwner: Hashable, Sendable {
    /// The last token handed out.
    private static let lastToken = Atomic<UInt64>(0)

    private let token: UInt64

    private init(token: UInt64) {
        self.token = token
    }

    /// An owner unlike every other.
    static func make() -> MaterialBindingOwner {
        MaterialBindingOwner(token: lastToken.wrappingAdd(1, ordering: .relaxed).newValue)
    }
}
