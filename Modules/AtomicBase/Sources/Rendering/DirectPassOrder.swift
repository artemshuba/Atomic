/// How a ``DirectPassGraph`` runs, for tests and diagnostics.
public struct DirectPassOrder: Equatable, Sendable {
    /// The passes of a frame in the order they are encoded. The stock ones go by ``stockPassName``.
    public let passes: [String]
    /// The host's passes left out, because nothing that reaches the output reads what they write.
    public let unusedPasses: [String]
    /// The textures a view allocates between passes. Versions whose uses do not overlap share one.
    public let textureCount: Int

    /// What the stock passes are called here and in errors.
    public static let stockPassName = "stock geometry"
}
