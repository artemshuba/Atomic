import XCTest
@testable import AtomicFoundation

final class MeshBufferCacheIndexTests: XCTestCase {
    func testInsertTracksCountAndMemory() {
        let firstID = UUID()
        let secondID = UUID()
        var index = MeshBufferCacheIndex()

        index.insert(firstID, memoryByteCount: 64)
        index.insert(secondID, memoryByteCount: 128)

        XCTAssertTrue(index.contains(firstID))
        XCTAssertTrue(index.contains(secondID))
        XCTAssertEqual(index.count, 2)
        XCTAssertEqual(index.memoryByteCount, 192)
    }

    func testInsertExistingMeshUpdatesMemoryWithoutIncreasingCount() {
        let id = UUID()
        var index = MeshBufferCacheIndex()

        index.insert(id, memoryByteCount: 64)
        index.insert(id, memoryByteCount: 256)

        XCTAssertEqual(index.count, 1)
        XCTAssertEqual(index.memoryByteCount, 256)
    }

    func testPruneRemovesStaleEntriesAndReportsRemovedIDs() {
        let activeID = UUID()
        let staleID = UUID()
        var index = MeshBufferCacheIndex()
        index.insert(activeID, memoryByteCount: 64)
        index.insert(staleID, memoryByteCount: 128)

        let removedIDs = index.prune(retaining: [activeID])

        XCTAssertEqual(removedIDs, [staleID])
        XCTAssertTrue(index.contains(activeID))
        XCTAssertFalse(index.contains(staleID))
        XCTAssertEqual(index.count, 1)
        XCTAssertEqual(index.memoryByteCount, 64)
    }

    func testRemoveAllClearsEntriesAndMemory() {
        var index = MeshBufferCacheIndex()
        index.insert(UUID(), memoryByteCount: 64)
        index.insert(UUID(), memoryByteCount: 128)

        index.removeAll()

        XCTAssertEqual(index.count, 0)
        XCTAssertEqual(index.memoryByteCount, 0)
    }
}
