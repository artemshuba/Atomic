import AtomicBase
import CoreGraphics
import CryptoKit
import Foundation
import ImageIO
import Synchronization
import UniformTypeIdentifiers

/// The file-backed textures of a ``StreamGrid``: one albedo (sRGB) and one roughness (linear) PNG per
/// cell, generated once into a directory named by ``StreamGridConfiguration/assetKey``.
///
/// A directory whose manifest matches the configuration is reused as-is; anything else is replaced
/// by a fresh set written to a sibling and moved into place, so concurrent preparers never observe a
/// half-written set. The bytes are a pure function of the configuration.
package struct StreamGridAssets: Sendable {
    package let configuration: StreamGridConfiguration
    package let directory: URL
    /// SHA-256 of the manifest (configuration plus every file's SHA-256): the content identity.
    package let contentSHA256: String

    private struct Manifest: Codable, Equatable {
        var configuration: StreamGridConfiguration
        var files: [String: String]
    }

    /// The shared per-user cache location for a configuration's texture set.
    package static func defaultDirectory(for configuration: StreamGridConfiguration) -> URL {
        FileManager.default.temporaryDirectory
            .appendingPathComponent("atomic-stream-grid", isDirectory: true)
            .appendingPathComponent(configuration.assetKey, isDirectory: true)
    }

    /// Reuses or generates the texture set. Generation is parallel and runs on the caller's thread;
    /// call it off the main actor for the full configuration (512 textures).
    package static func prepare(
        configuration: StreamGridConfiguration,
        directory: URL? = nil
    ) throws -> StreamGridAssets {
        let directory = directory ?? defaultDirectory(for: configuration)
        let manifestURL = directory.appendingPathComponent("manifest.json")
        if let data = try? Data(contentsOf: manifestURL),
           let manifest = try? JSONDecoder().decode(Manifest.self, from: data),
           manifest.configuration == configuration,
           manifest.files.keys.allSatisfy({ FileManager.default.fileExists(atPath: directory.appendingPathComponent($0).path) }) {
            return StreamGridAssets(configuration: configuration, directory: directory,
                                    contentSHA256: Self.sha256(data))
        }

        let fileManager = FileManager.default
        let staging = directory.deletingLastPathComponent()
            .appendingPathComponent(".\(configuration.assetKey)-\(UUID().uuidString)", isDirectory: true)
        try fileManager.createDirectory(at: staging, withIntermediateDirectories: true)
        defer { try? fileManager.removeItem(at: staging) }

        let names = (0..<configuration.rows).flatMap { row in
            (0..<configuration.columns).flatMap { column in
                Self.fileNames(for: StreamGridCellID(column: column, row: row))
            }
        }
        let hashes = Mutex([String?](repeating: nil, count: names.count))
        DispatchQueue.concurrentPerform(iterations: names.count) { index in
            let name = names[index]
            guard let data = try? Self.encodePNG(Self.pixels(named: name, configuration: configuration),
                                                 size: configuration.textureSize),
                  (try? data.write(to: staging.appendingPathComponent(name))) != nil else { return }
            let hash = Self.sha256(data)
            hashes.withLock { $0[index] = hash }
        }
        var files: [String: String] = [:]
        for (name, hash) in zip(names, hashes.withLock { $0 }) {
            guard let hash else { throw CocoaError(.fileWriteUnknown) }
            files[name] = hash
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let manifestData = try encoder.encode(Manifest(configuration: configuration, files: files))
        try manifestData.write(to: staging.appendingPathComponent("manifest.json"))

        if fileManager.fileExists(atPath: directory.path) {
            try? fileManager.removeItem(at: directory)
        }
        do {
            try fileManager.moveItem(at: staging, to: directory)
        } catch {
            // A concurrent preparer won the move; use its set if it matches.
            guard let data = try? Data(contentsOf: manifestURL),
                  let manifest = try? JSONDecoder().decode(Manifest.self, from: data),
                  manifest.configuration == configuration else { throw error }
            return StreamGridAssets(configuration: configuration, directory: directory,
                                    contentSHA256: Self.sha256(data))
        }
        return StreamGridAssets(configuration: configuration, directory: directory,
                                contentSHA256: Self.sha256(manifestData))
    }

    /// The cell's texture references in material-slot order: albedo (sRGB), roughness (linear).
    package func textures(for id: StreamGridCellID) -> [TextureReference] {
        let names = Self.fileNames(for: id)
        return [.file(directory.appendingPathComponent(names[0])),
                .file(directory.appendingPathComponent(names[1]), colorEncoding: .linear)]
    }

    private static func fileNames(for id: StreamGridCellID) -> [String] {
        ["albedo-\(id.column)-\(id.row).png", "roughness-\(id.column)-\(id.row).png"]
    }

    /// Deterministic RGBA8 content: a per-cell hue with a tile pattern and hashed grain, so every
    /// cell's texture is visibly and byte-wise its own.
    private static func pixels(named name: String, configuration: StreamGridConfiguration) -> [UInt8] {
        let parts = name.dropLast(4).split(separator: "-")
        let column = Int(parts[1]) ?? 0, row = Int(parts[2]) ?? 0
        let isAlbedo = parts[0] == "albedo"
        let size = configuration.textureSize
        let cellIndex = UInt64(row * configuration.columns + column)
        let hue = (Double(cellIndex) * 0.618_033_988_75).truncatingRemainder(dividingBy: 1)
        let base = Self.rgb(hue: hue, saturation: 0.45, value: 0.78)
        var pixels = [UInt8](repeating: 255, count: size * size * 4)
        let tiles = 8
        for y in 0..<size {
            for x in 0..<size {
                var hash = (UInt64(x) &* 0x9E37_79B1) ^ (UInt64(y) &* 0x85EB_CA77) ^ (cellIndex &* 0xC2B2_AE3D)
                hash ^= hash >> 15
                hash &*= 0x2C1B_3C6D
                hash ^= hash >> 12
                let grain = Double(hash & 0xFF) / 255.0 - 0.5
                let tile = (x * tiles / size + y * tiles / size) % 2 == 0
                let mortar = (x * tiles) % size < max(1, size / 64) || (y * tiles) % size < max(1, size / 64)
                let offset = (y * size + x) * 4
                if isAlbedo {
                    let shade = (mortar ? 0.45 : tile ? 1.0 : 0.82) + grain * 0.12
                    pixels[offset] = Self.byte(base.0 * shade)
                    pixels[offset + 1] = Self.byte(base.1 * shade)
                    pixels[offset + 2] = Self.byte(base.2 * shade)
                } else {
                    let value = Self.byte((mortar ? 0.95 : tile ? 0.55 : 0.75) + grain * 0.2)
                    pixels[offset] = value
                    pixels[offset + 1] = value
                    pixels[offset + 2] = value
                }
            }
        }
        return pixels
    }

    private static func rgb(hue: Double, saturation: Double, value: Double) -> (Double, Double, Double) {
        let h = hue * 6, i = Int(h) % 6, f = h - Double(Int(h))
        let p = value * (1 - saturation), q = value * (1 - saturation * f), t = value * (1 - saturation * (1 - f))
        switch i {
        case 0: return (value, t, p)
        case 1: return (q, value, p)
        case 2: return (p, value, t)
        case 3: return (p, q, value)
        case 4: return (t, p, value)
        default: return (value, p, q)
        }
    }

    private static func byte(_ value: Double) -> UInt8 {
        UInt8(max(0, min(255, (value * 255).rounded())))
    }

    private static func encodePNG(_ pixels: [UInt8], size: Int) throws -> Data {
        guard let provider = CGDataProvider(data: Data(pixels) as CFData),
              let image = CGImage(width: size, height: size, bitsPerComponent: 8, bitsPerPixel: 32,
                bytesPerRow: size * 4, space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent) else {
            throw CocoaError(.coderInvalidValue)
        }
        let data = NSMutableData()
        guard let destination = CGImageDestinationCreateWithData(data, UTType.png.identifier as CFString, 1, nil) else {
            throw CocoaError(.fileWriteUnknown)
        }
        CGImageDestinationAddImage(destination, image, nil)
        guard CGImageDestinationFinalize(destination) else { throw CocoaError(.fileWriteUnknown) }
        return data as Data
    }

    private static func sha256(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }
}
