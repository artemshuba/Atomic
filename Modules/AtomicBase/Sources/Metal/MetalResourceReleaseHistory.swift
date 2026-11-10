// atomic-feature: runtime.world_streaming

/// Bounded memory of the identities a renderer cache released, so that loading one of them again can
/// be reported as a re-decode (``RendererStats/textureRedecodeCount``,
/// ``RendererStats/meshBufferReuploadCount``). These counters are the world-streaming referee's
/// evidence that residency still equals scene membership:
///  a cell that leaves the scene is released at once and decoded again when it returns.
///
/// The history keeps two generations of at most `capacity` keys. Filling the current generation
/// demotes it and drops the older one, so memory stays below `2 × capacity` identities however long
/// a host streams, and at least the `capacity` most recent releases are remembered. A resource
/// released longer ago than that reloads without being counted. Keys are identities only, never
/// pixel or vertex bytes.
///
/// - Important: Not thread-safe; the owning cache mutates it under its own lock.
struct MetalResourceReleaseHistory<Key: Hashable> {
    /// Releases remembered per generation.
    let capacity: Int
    private var current: Set<Key> = []
    private var previous: Set<Key> = []

    init(capacity: Int) {
        self.capacity = max(1, capacity)
    }

    /// Distinct identities currently remembered (at most `2 × capacity`).
    var count: Int {
        current.count + previous.subtracting(current).count
    }

    /// Remembers that the cache dropped `key`.
    mutating func recordRelease(_ key: Key) {
        guard current.insert(key).inserted, current.count >= capacity else { return }
        previous = current
        current = []
    }

    /// Returns whether `key` was released earlier and forgets it, so one release is counted at most
    /// once however often the resource is looked up afterwards.
    mutating func consumeRelease(of key: Key) -> Bool {
        let wasCurrent = current.remove(key) != nil
        let wasPrevious = previous.remove(key) != nil
        return wasCurrent || wasPrevious
    }

    mutating func removeAll() {
        current = []
        previous = []
    }
}
