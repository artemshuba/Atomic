import Darwin
import Foundation

/// Task-scoped policy shared by native scene, recipe and material dependency resolvers.
/// A nil nested request inherits its parent; explicit roots may only narrow it.
enum SceneAssetReferenceContainment {
    @TaskLocal static var rootURL: URL?

    static func effectiveRoot(_ requested: URL?) throws -> URL? {
        let inherited = try rootURL.map(canonicalURL)
        guard let requested else { return inherited }
        let candidate = try canonicalURL(requested)
        if let inherited, !contains(candidate.path, in: inherited.path) {
            throw AtomicSceneAssetLoaderError.referenceOutsideContainmentRoot(
                path: "referenceContainmentRootURL", reference: requested.path)
        }
        return candidate
    }

    /// Resolve raw path components before constructing a URL: URL initialization can erase `..`
    /// before an earlier symbolic link has been followed. Returned contained URLs have no aliases.
    static func resolveURL(reference: String, baseURL: URL, path: String) throws -> URL {
        guard let root = rootURL else {
            // The API accepts a directory even when its URL was created without a directory hint.
            let directory = URL(fileURLWithPath: baseURL.path, isDirectory: true)
            return URL(fileURLWithPath: reference, relativeTo: directory).standardizedFileURL
        }
        guard baseURL.isFileURL, root.isFileURL else {
            throw AtomicSceneAssetLoaderError.referenceOutsideContainmentRoot(path: path, reference: reference)
        }
        let absolutePath = reference.hasPrefix("/") ? reference : baseURL.path + "/" + reference
        let resolved = try canonicalPath(absolutePath)
        let rootPath = try canonicalPath(root.path)
        guard contains(resolved, in: rootPath) else {
            throw AtomicSceneAssetLoaderError.referenceOutsideContainmentRoot(path: path, reference: reference)
        }
        return URL(fileURLWithPath: resolved)
    }

    private static func canonicalURL(_ url: URL) throws -> URL {
        guard url.isFileURL else {
            throw AtomicSceneAssetLoaderError.referenceOutsideContainmentRoot(
                path: "referenceContainmentRootURL", reference: url.absoluteString)
        }
        return URL(fileURLWithPath: try canonicalPath(url.path), isDirectory: true)
    }

    private static func contains(_ path: String, in root: String) -> Bool {
        root == "/" || path == root || path.hasPrefix(root + "/")
    }

    /// Follow even dangling symlinks; Foundation may leave those unresolved. Missing normal
    /// components stay lexical for deferred texture loads. The host owns tree stability across I/O.
    private static func canonicalPath(_ path: String) throws -> String {
        guard !path.utf8.contains(0) else {
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(EINVAL))
        }
        var pending = path.split(separator: "/").map(String.init)
        var components: [String] = []
        var cursor = 0
        var links = 0
        while cursor < pending.count {
            let component = pending[cursor]
            cursor += 1
            if component == "." { continue }
            if component == ".." {
                if !components.isEmpty { components.removeLast() }
                continue
            }
            let candidate = "/" + (components + [component]).joined(separator: "/")
            var info = stat()
            if lstat(candidate, &info) == 0 {
                if info.st_mode & S_IFMT == S_IFLNK {
                    links += 1
                    guard links <= 40 else {
                        throw NSError(domain: NSPOSIXErrorDomain, code: Int(ELOOP),
                                      userInfo: [NSFilePathErrorKey: candidate])
                    }
                    let target = try FileManager.default.destinationOfSymbolicLink(atPath: candidate)
                    if target.hasPrefix("/") { components.removeAll(keepingCapacity: true) }
                    pending.insert(contentsOf: target.split(separator: "/").map(String.init), at: cursor)
                    continue
                }
            } else {
                let failure = errno
                guard failure == ENOENT else {
                    throw NSError(domain: NSPOSIXErrorDomain, code: Int(failure),
                                  userInfo: [NSFilePathErrorKey: candidate])
                }
            }
            components.append(component)
        }
        return "/" + components.joined(separator: "/")
    }
}
