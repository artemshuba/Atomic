import Foundation

/// The bytes of a ``TextureAsset``, shared by its copies. A host that keeps them elsewhere (a file) gives a reader
/// (``TextureAsset/makeReloadable(_:)``), and the renderer lets them go once it has them on the GPU: a bake's maps
/// stayed in memory beside their textures, about 2 GB for a furnished flat. Read again, they stay until
/// the next upload lets them go.
final class TextureAssetBytes: @unchecked Sendable {
    private let lock = NSLock()
    private var resident: [UInt8]?
    private var reader: (@Sendable () -> [UInt8]?)?

    init(_ bytes: [UInt8]) {
        resident = bytes
    }

    /// The bytes, read back first when they were let go; empty when they cannot be.
    var bytes: [UInt8] {
        lock.lock()
        defer { lock.unlock() }
        if let resident { return resident }

        // Read under the lock: two loaders asking at once read the file once.
        let read = reader?() ?? []
        resident = read
        return read
    }

    var isResident: Bool {
        lock.lock()
        defer { lock.unlock() }
        return resident != nil
    }

    func setReader(_ read: @escaping @Sendable () -> [UInt8]?) {
        lock.lock()
        defer { lock.unlock() }
        reader = read
    }

    func releaseIfReloadable() {
        lock.lock()
        defer { lock.unlock() }
        if reader != nil { resident = nil }
    }
}
