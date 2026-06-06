import Foundation

struct MeshBufferCacheIndex {
    private var entries: [UUID: Int] = [:]

    var count: Int {
        entries.count
    }

    var memoryByteCount: Int {
        entries.values.reduce(0, +)
    }

    func contains(_ id: UUID) -> Bool {
        entries[id] != nil
    }

    mutating func insert(_ id: UUID, memoryByteCount: Int) {
        precondition(memoryByteCount >= 0)
        entries[id] = memoryByteCount
    }

    mutating func removeAll() {
        entries.removeAll()
    }

    mutating func prune(retaining activeIDs: Set<UUID>) -> Set<UUID> {
        let staleIDs = Set(entries.keys).subtracting(activeIDs)
        for id in staleIDs {
            entries.removeValue(forKey: id)
        }
        return staleIDs
    }
}
