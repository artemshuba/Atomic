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
        /// World-space distance between minor grid lines while this asset is open for editing, in
        /// meters. Stored per asset because scale is per asset: a building wants a 1 m grid and a
        /// door handle wants 0.05 m, and opening an asset should land the author in its own frame
        /// rather than whatever the last one used. Nil uses the editor default.
        public var gridSpacing: Float?
        /// Optional size budget in meters (width, height, depth). Purely advisory: exceeding it is
        /// reported, never corrected — silently shrinking an author's geometry to fit would be worse
        /// than the mismatch it hides.
        public var maximumSize: [Float]?

        public init(
            version: Int = Manifest.currentVersion,
            kind: Kind,
            name: String,
            gridSpacing: Float? = nil,
            maximumSize: [Float]? = nil
        ) {
            self.version = version
            self.type = kind.rawValue
            self.name = name
            self.gridSpacing = gridSpacing
            self.maximumSize = maximumSize
        }

        /// The size budget as a vector, when three finite positive components were declared.
        public var maximumSizeVector: Vector3? {
            guard let maximumSize, maximumSize.count == 3,
                  maximumSize.allSatisfy({ $0.isFinite && $0 > 0 }) else { return nil }
            return Vector3(maximumSize[0], maximumSize[1], maximumSize[2])
        }

        /// Why `bounds` falls outside the declared limit, empty when it fits or none is declared.
        /// Each entry reads as a phrase ("below the ground"), not just an axis name.
        ///
        /// Positional, not just dimensional: the limit is drawn as the viewport grid, centred on the
        /// origin and standing on y = 0, so an object that is small enough but sits beyond the grid
        /// edge is outside the limit and has to report as such. Comparing sizes alone would call
        /// that a fit, which contradicts what the author is looking at.
        public func exceededAxes(for bounds: AxisAlignedBoundingBox) -> [String] {
            guard let limit = maximumSizeVector else { return [] }
            // A small tolerance: geometry authored exactly to the limit must not read as violating it
            // because of float accumulation through transforms.
            let tolerance: Float = 0.0005
            // Each breach names its own direction. "height" alone read as "too tall" even when the
            // real cause was geometry sunk below the floor, which is a different mistake with a
            // different fix.
            var reasons: [String] = []
            if bounds.min.x < -limit.x / 2 - tolerance || bounds.max.x > limit.x / 2 + tolerance {
                reasons.append("past the width")
            }
            if bounds.min.y < -tolerance {
                reasons.append("below the ground")
            }
            if bounds.max.y > limit.y + tolerance {
                reasons.append("over the height")
            }
            if bounds.min.z < -limit.z / 2 - tolerance || bounds.max.z > limit.z / 2 + tolerance {
                reasons.append("past the depth")
            }
            return reasons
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

    /// Reads and validates a package's manifest. Within a contained load, the manifest itself
    /// must resolve inside the active root before any bytes are read; symlink escapes throw.
    public static func readManifest(at packageURL: URL) throws -> Manifest {
        let manifestURL = try SceneAssetReferenceContainment.resolveURL(
            reference: manifestName, baseURL: packageURL, path: "package.manifest")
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
    /// editor resolves references to it once) need no special case. For a package inside a contained
    /// load, both manifest and payload are checked before reading and return canonical destinations.
    public static func payloadURL(for kind: Kind, at url: URL) throws -> URL {
        guard isPackage(url) else { return url }

        let manifest = try readManifest(at: url)
        guard manifest.type == kind.rawValue else {
            throw Error.kindMismatch(expected: kind.rawValue, found: manifest.type)
        }
        let payloadURL = try SceneAssetReferenceContainment.resolveURL(
            reference: payloadName(for: kind), baseURL: url, path: "package.payload")
        guard FileManager.default.fileExists(atPath: payloadURL.path) else {
            throw Error.missingPayload(payloadURL)
        }
        return payloadURL
    }
}
