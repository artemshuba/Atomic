import Foundation

/// The `.aasset` package: one authored asset as one filesystem item, whose *kind* is data rather
/// than a file extension.
///
/// ```
/// Tent.aasset/
///   asset.json      { "version": 1, "type": "recipe", "name": "Tent" }
///   recipe.ascene   the kind's payload
///   Meshes/*.amesh  geometry the payload references, relative to the package
/// ```
///
/// Two problems this solves, in order of importance:
///
/// 1. **Generated content stays with the asset it belongs to.** A procedural asset's meshes used to
///    live in a sibling `Generated/` tree, so renaming, moving or deleting the asset orphaned them.
///    Inside the package those operations are atomic because there is only one item to move.
/// 2. **New kinds cost no new extension.** ``Manifest/type`` is an open string, the way
///    ``ProceduralMeshSource/type`` is: a reader dispatches on it and refuses what it does not know,
///    rather than every asset shape minting a top-level format.
///
/// Deliberately *not* applied to `.amaterial` / `.amesh`: a package earns its keep when an asset owns
/// several files, and wrapping a single-file asset would add ceremony for nothing. The format leaves
/// room for them to move later.
public enum AtomicAssetPackage {
    /// Directory extension of an asset package, without the dot.
    public static let fileExtension = "aasset"
    /// Manifest file name inside the package.
    public static let manifestName = "asset.json"

    /// Kinds this build understands. Open by construction — an unknown kind is reported, not crashed on.
    public enum Kind: String, Sendable {
        /// A procedural asset recipe; payload is `recipe.ascene`.
        case recipe
    }

    /// The `asset.json` manifest.
    public struct Manifest: Codable, Equatable, Sendable {
        public static let currentVersion = 1

        /// Bumped on breaking manifest changes; readers refuse newer versions.
        public var version: Int
        /// What this asset is. Open string so a newer editor's type round-trips through an older
        /// reader as an explicit refusal rather than a misparse.
        ///
        /// Named `type` to match every other on-disk discriminator in Atomic's formats (a scene
        /// background, a light, a material, a procedural mesh source all key on `type`); the Swift
        /// spelling of such a discriminator is `Kind`, which is why the enum below is ``Kind``.
        public var type: String
        /// Display name, independent of the folder name so renaming the package does not rewrite it.
        public var name: String

        public init(version: Int = Manifest.currentVersion, kind: Kind, name: String) {
            self.version = version
            self.type = kind.rawValue
            self.name = name
        }

        /// The declared kind, or `nil` when this build does not implement it.
        public var kind: Kind? { Kind(rawValue: type) }
    }

    /// Why a package could not be read.
    public enum Error: Swift.Error, Equatable, Sendable {
        /// The manifest is missing or unreadable.
        case unreadableManifest(URL)
        /// The manifest declares a newer format than this build understands.
        case unsupportedVersion(Int)
        /// The manifest declares a kind this build does not implement.
        case unsupportedKind(String)
        /// The manifest's kind does not match what the caller asked for.
        case kindMismatch(expected: String, found: String)
        /// The kind's payload file is missing from the package.
        case missingPayload(URL)
    }

    /// Whether `url` names an asset package (by extension — the file need not exist).
    public static func isPackage(_ url: URL) -> Bool {
        url.pathExtension.lowercased() == fileExtension
    }

    /// Reads and validates a package's manifest.
    public static func readManifest(at packageURL: URL) throws -> Manifest {
        let manifestURL = packageURL.appendingPathComponent(manifestName)
        guard let data = try? Data(contentsOf: manifestURL) else {
            throw Error.unreadableManifest(manifestURL)
        }
        let manifest: Manifest
        do {
            manifest = try JSONDecoder().decode(Manifest.self, from: data)
        } catch {
            throw Error.unreadableManifest(manifestURL)
        }
        guard manifest.version <= Manifest.currentVersion else {
            throw Error.unsupportedVersion(manifest.version)
        }
        guard manifest.kind != nil else {
            throw Error.unsupportedKind(manifest.type)
        }
        return manifest
    }

    /// Payload file name for a kind.
    public static func payloadName(for kind: Kind) -> String {
        switch kind {
        // `.ascene`, not `.json`: a recipe payload *is* a scene node tree (plus a parameter
        // block the scene loader ignores), so naming it one lets the editor open an asset for
        // editing through the ordinary scene-open path instead of a parallel one.
        case .recipe: return "recipe.ascene"
        }
    }

    /// Resolves `url` — a `.aasset` package — to the payload document to read for `kind`.
    ///
    /// A non-package URL is returned unchanged so callers that already hold a payload path (the
    /// editor resolves references to it once) need no special case.
    public static func payloadURL(for kind: Kind, at url: URL) throws -> URL {
        guard isPackage(url) else { return url }

        let manifest = try readManifest(at: url)
        guard manifest.type == kind.rawValue else {
            throw Error.kindMismatch(expected: kind.rawValue, found: manifest.type)
        }
        let payloadURL = url.appendingPathComponent(payloadName(for: kind))
        guard FileManager.default.fileExists(atPath: payloadURL.path) else {
            throw Error.missingPayload(payloadURL)
        }
        return payloadURL
    }
}
