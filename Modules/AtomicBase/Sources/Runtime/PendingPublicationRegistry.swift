import Foundation

/// Newest-request-wins publication identities for work that finishes later than it starts.
///
/// A producer calls ``begin(_:)`` before it starts work for a key and keeps the returned token. When
/// the work finishes it may publish into its cache only while ``isCurrent(_:token:)`` holds: a newer
/// ``begin(_:)`` for the same key, a ``withdraw(_:token:)`` (cancellation) or ``removeAll()`` (the
/// cache was cleared) all supersede the token, so a late result can never overwrite newer state or
/// refill a cleared cache (the ABA case). ``end(_:token:)`` forgets the token once its work is over,
/// without touching a newer one.
///
/// Used by ``AssetRegistry`` for loaded assets and by the Metal resource cache for off-frame resource
/// preparation.
///
/// - Important: Not thread-safe; the owner serializes access (actor isolation or its own lock).
struct PendingPublicationRegistry<Key: Hashable> {
    private var tokens: [Key: UUID] = [:]

    init() {}

    /// Number of keys with a pending publication.
    var count: Int { tokens.count }

    /// Starts a publication for `key`, superseding any pending one, and returns its token.
    mutating func begin(_ key: Key) -> UUID {
        let token = UUID()
        tokens[key] = token
        return token
    }

    /// Whether `token` is still the newest pending publication for `key`.
    func isCurrent(_ key: Key, token: UUID) -> Bool {
        tokens[key] == token
    }

    /// Whether any publication is pending for `key`.
    func isPending(_ key: Key) -> Bool {
        tokens[key] != nil
    }

    /// Ends `token`'s publication for `key` (published, failed or abandoned). A newer token is kept.
    mutating func end(_ key: Key, token: UUID) {
        if tokens[key] == token { tokens[key] = nil }
    }

    /// Withdraws a cancelled publication. Same effect as ``end(_:token:)``; named for call-site intent.
    mutating func withdraw(_ key: Key, token: UUID) {
        end(key, token: token)
    }

    /// Supersedes every pending publication (the owning cache was cleared).
    mutating func removeAll() {
        tokens.removeAll()
    }
}
