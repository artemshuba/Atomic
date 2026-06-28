import Foundation

/// One importable item inside an asset package (e.g. a lump inside a Quake `.pak`). The editor builds a
/// file tree from `path` and lets the user choose which entries to import; the plug-in does the actual
/// extraction. Intentionally data-only (no previews) so the editor renders a consistent selection UI.
public struct AtomicPackageEntry: Sendable, Hashable, Identifiable {
    public var id: String { path }
    /// Package-relative path with `/` separators, e.g. `"maps/e1m1.bsp"`.
    public let path: String
    /// Uncompressed size in bytes, or `nil` if unknown.
    public let byteSize: Int64?

    public init(path: String, byteSize: Int64? = nil) {
        self.path = path
        self.byteSize = byteSize
    }
}

/// A plug-in capability for importing the *contents* of a package/container file (`.pak`, `.wad`, …)
/// rather than copying the package itself into the project.
///
/// Only the plug-in understands the package format, so it lists the entries (``inspect(packageAt:)``) and
/// extracts the chosen ones (``importEntries(_:from:into:)``). The editor owns the host UX: it shows a
/// modal file tree of the entries and routes the selection back here.
@MainActor
public protocol AtomicAssetPackageImporter: AnyObject {
    /// Lowercased package extensions this importer handles, without a leading dot, e.g. `["pak", "wad"]`.
    var supportedExtensions: Set<String> { get }

    /// Lists the importable entries inside the package at `url`.
    func inspect(packageAt url: URL) async throws -> [AtomicPackageEntry]

    /// Extracts `entries` from the package at `url` into `destinationDirectory` (already created by the
    /// editor), preserving each entry's relative `path`.
    func importEntries(_ entries: [AtomicPackageEntry], from url: URL, into destinationDirectory: URL) async throws
}
