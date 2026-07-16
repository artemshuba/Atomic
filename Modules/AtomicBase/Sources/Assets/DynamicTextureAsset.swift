import Foundation

/// Integer pixel region used by ``DynamicTextureAsset`` updates.
public struct TextureAssetRegion: Sendable, Equatable {
    public var x: Int
    public var y: Int
    public var width: Int
    public var height: Int

    public init(x: Int, y: Int, width: Int, height: Int) {
        self.x = x
        self.y = y
        self.width = width
        self.height = height
    }
}

/// Persistent renderer-neutral texture storage for frequently changing CPU-generated pixels.
///
/// Unlike a revision-bumped ``TextureAsset``, a dynamic asset keeps one stable ``TextureReference`` and
/// records bounded region/slice changes. Metal reuses the existing allocation, uploads only those changes,
/// and regenerates mipmaps only for touched array slices. The full CPU shadow copy is retained so a newly
/// created renderer—or one that falls behind the bounded change log—can recover without missing updates.
public final class DynamicTextureAsset: @unchecked Sendable {
    public let id: UUID
    public let width: Int
    public let height: Int
    public let arrayLength: Int
    public let pixelFormat: TextureAssetPixelFormat
    public let mipmapped: Bool

    private struct Change {
        let revision: UInt64
        let region: TextureAssetRegion
        let slice: Int
        let bytes: [UInt8]
        let bytesPerRow: Int
    }

    private struct State {
        var revision: UInt64 = 0
        var bytes: [UInt8]
        var changes: [Change] = []
        var retainedChangeByteCount: Int = 0
    }

    private let lock = NSLock()
    private var state: State
    private static let maximumRetainedChanges = 64

    public init(
        id: UUID = UUID(),
        width: Int,
        height: Int,
        arrayLength: Int = 1,
        pixelFormat: TextureAssetPixelFormat = .rgba8Unorm,
        mipmapped: Bool = true,
        initialBytes: [UInt8]
    ) {
        self.id = id
        self.width = max(1, width)
        self.height = max(1, height)
        self.arrayLength = max(1, arrayLength)
        self.pixelFormat = pixelFormat
        self.mipmapped = mipmapped

        let required = self.width * self.height * self.arrayLength * pixelFormat.bytesPerPixel
        var storage = [UInt8](repeating: 0, count: required)
        storage.replaceSubrange(0..<min(required, initialBytes.count),
                                with: initialBytes.prefix(required))
        state = State(bytes: storage)
    }

    public var revision: UInt64 {
        lock.withLock { state.revision }
    }

    public var bytesPerRow: Int { width * pixelFormat.bytesPerPixel }
    public var bytesPerSlice: Int { bytesPerRow * height }
    public var byteCount: Int { bytesPerSlice * arrayLength }

    /// Replaces one complete array slice (or the sole image for a 2D texture).
    @discardableResult
    public func replaceSlice(_ bytes: [UInt8], slice: Int = 0) -> Bool {
        replace(
            region: TextureAssetRegion(x: 0, y: 0, width: width, height: height),
            slice: slice,
            bytes: bytes,
            bytesPerRow: bytesPerRow
        )
    }

    /// Replaces a pixel region and appends one monotonic change record for renderer caches.
    @discardableResult
    public func replace(
        region: TextureAssetRegion,
        slice: Int = 0,
        bytes: [UInt8],
        bytesPerRow sourceBytesPerRow: Int
    ) -> Bool {
        let pixelBytes = pixelFormat.bytesPerPixel
        let tightRow = region.width * pixelBytes
        guard slice >= 0, slice < arrayLength,
              region.x >= 0, region.y >= 0,
              region.width > 0, region.height > 0,
              region.x + region.width <= width,
              region.y + region.height <= height,
              sourceBytesPerRow >= tightRow,
              bytes.count >= sourceBytesPerRow * region.height else {
            return false
        }

        // Never retain caller padding or unrelated trailing storage in the change history. Besides
        // making upload rows deterministic, this prevents a small region update backed by a large
        // staging allocation from pinning that whole allocation until history eviction.
        let retainedBytes: [UInt8]
        if sourceBytesPerRow == tightRow, bytes.count == tightRow * region.height {
            retainedBytes = bytes
        } else {
            var compact = [UInt8]()
            compact.reserveCapacity(tightRow * region.height)
            for row in 0..<region.height {
                let sourceStart = row * sourceBytesPerRow
                compact.append(contentsOf: bytes[sourceStart..<(sourceStart + tightRow)])
            }
            retainedBytes = compact
        }

        lock.withLock {
            let sliceStart = slice * bytesPerSlice
            for row in 0..<region.height {
                let sourceStart = row * tightRow
                let destinationStart = sliceStart
                    + (region.y + row) * bytesPerRow
                    + region.x * pixelBytes
                state.bytes.replaceSubrange(destinationStart..<(destinationStart + tightRow),
                                             with: retainedBytes[sourceStart..<(sourceStart + tightRow)])
            }
            state.revision &+= 1
            state.changes.append(Change(
                revision: state.revision,
                region: region,
                slice: slice,
                bytes: retainedBytes,
                bytesPerRow: tightRow
            ))
            state.retainedChangeByteCount += retainedBytes.count

            // Retaining more update payload than the complete CPU shadow is never a memory win: a
            // renderer behind the retained interval can already recover exactly from `fullSnapshot`.
            // Keep the count cap for streams of tiny updates, and a byte cap for full-slice producers.
            while state.changes.count > 1,
                  state.changes.count > Self.maximumRetainedChanges
                    || state.retainedChangeByteCount > byteCount {
                let evicted = state.changes.removeFirst()
                state.retainedChangeByteCount -= evicted.bytes.count
            }
        }
        return true
    }

    var retainedChangeCount: Int {
        lock.withLock { state.changes.count }
    }

    var retainedChangeByteCount: Int {
        lock.withLock { state.retainedChangeByteCount }
    }

    /// Immutable first-slice snapshot for renderer paths that only understand ordinary 2D textures.
    public func makeTextureAssetSnapshot(slice: Int = 0) -> TextureAsset? {
        makeTextureAssetSnapshot(from: fullSnapshot(), slice: slice)
    }

    struct FullSnapshot: Sendable {
        let revision: UInt64
        let bytes: [UInt8]
    }

    struct Upload: Sendable {
        let region: TextureAssetRegion
        let slice: Int
        let bytes: [UInt8]
        let bytesPerRow: Int
    }

    struct UploadBatch: Sendable {
        let revision: UInt64
        let fullBytes: [UInt8]?
        let updates: [Upload]
        var uploadedByteCount: Int {
            fullBytes?.count ?? updates.reduce(0) { $0 + $1.bytes.count }
        }
    }

    func fullSnapshot() -> FullSnapshot {
        lock.withLock { FullSnapshot(revision: state.revision, bytes: state.bytes) }
    }

    /// Projects an exact retained revision into the ordinary 2D texture representation used by
    /// non-raster snapshot consumers such as the path-tracer atlas.
    func makeTextureAssetSnapshot(from snapshot: FullSnapshot, slice: Int = 0) -> TextureAsset? {
        guard slice >= 0, slice < arrayLength else { return nil }
        let start = slice * bytesPerSlice
        guard snapshot.bytes.count >= start + bytesPerSlice else { return nil }
        return TextureAsset(
            id: id,
            revision: snapshot.revision,
            width: width,
            height: height,
            pixelFormat: pixelFormat,
            bytes: Array(snapshot.bytes[start..<(start + bytesPerSlice)]),
            bytesPerRow: bytesPerRow
        )
    }

    func uploadBatch(after appliedRevision: UInt64) -> UploadBatch {
        uploadBatch(after: appliedRevision, through: fullSnapshot())
    }

    /// Returns the exact updates needed to materialize a previously captured frame snapshot.
    ///
    /// The producer may already have advanced beyond `snapshot.revision` by the time a render worker
    /// preflights the frame. When the bounded change log still spans the requested interval, only those
    /// changes are returned. Otherwise the immutable COW bytes retained by the frame are used as a full
    /// fallback. In particular, this never substitutes the asset's newer live revision for the captured
    /// one, so material parameters and pixels remain from one frame generation.
    func uploadBatch(after appliedRevision: UInt64, through snapshot: FullSnapshot) -> UploadBatch {
        lock.withLock {
            let targetRevision = snapshot.revision
            guard appliedRevision != targetRevision else {
                return UploadBatch(revision: targetRevision, fullBytes: nil, updates: [])
            }

            // A renderer can be asked for an older captured frame after its stable allocation has already
            // advanced (for example an offscreen request racing a live frame). The retained bytes make that
            // rollback deterministic without allocating a second GPU texture.
            guard appliedRevision < targetRevision, targetRevision <= state.revision else {
                return UploadBatch(revision: targetRevision, fullBytes: snapshot.bytes, updates: [])
            }

            let changes = state.changes.filter {
                $0.revision > appliedRevision && $0.revision <= targetRevision
            }
            var expectedRevision = appliedRevision
            for change in changes {
                expectedRevision &+= 1
                guard change.revision == expectedRevision else {
                    return UploadBatch(
                        revision: targetRevision,
                        fullBytes: snapshot.bytes,
                        updates: [])
                }
            }
            guard expectedRevision == targetRevision else {
                return UploadBatch(revision: targetRevision, fullBytes: snapshot.bytes, updates: [])
            }

            let updates = changes.lazy
                .map { Upload(region: $0.region, slice: $0.slice,
                              bytes: $0.bytes, bytesPerRow: $0.bytesPerRow) }
            return UploadBatch(revision: targetRevision, fullBytes: nil, updates: Array(updates))
        }
    }
}

private extension NSLock {
    func withLock<T>(_ body: () throws -> T) rethrows -> T {
        lock()
        defer { unlock() }
        return try body()
    }
}
