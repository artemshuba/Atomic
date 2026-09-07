import AtomicBase
import CryptoKit
import Foundation

enum PlanetaryProfile: String, Codable, CaseIterable, Sendable {
    case minimum
    case hostExtended = "host-extended"

    var subdivisions: Int { self == .minimum ? 64 : 128 }
}

/// Immutable host-side source pixels. Generation and hashing run before capture, away from the main
/// actor; scene lifecycle cycles reuse this bank while testing fresh scene/GPU residency each time.
struct PlanetaryAssets: Sendable {
    let albedo: TextureAsset
    let surface: TextureAsset
    let emission: TextureAsset
    let backdrop: TextureAsset
    let hashes: [String: String]

    static func prepare(for profile: PlanetaryProfile) async -> PlanetaryAssets? {
        guard profile == .hostExtended else { return nil }
        return await Task.detached(priority: .userInitiated) { generate() }.value
    }

    /// A reduced dimension is available only to internal tests; production capture always uses the
    /// registered dimensions. Each texture's dimensions, encoding and content hash are in the record.
    static func generate(testWidth: Int? = nil) -> PlanetaryAssets {
        func texture(kind: Int, width: Int, height: Int, half: Bool) -> TextureAsset {
            let stride = half ? 8 : 4
            var bytes = [UInt8](repeating: 0, count: width * height * stride)
            let longitude = (0..<width).map { x in sin(Double(x) / Double(width) * .pi * 6) }
            let latitude = (0..<height).map { y in cos(Double(y) / Double(height) * .pi * 5) }
            bytes.withUnsafeMutableBufferPointer { pixels in
                for y in 0..<height {
                    for x in 0..<width {
                        // Frozen integer seed and normalized map coordinates keep map registration
                        // consistent across the differently sized albedo and packed/emission maps.
                        let u = x * 4096 / width, v = y * 2048 / height
                        var hash = (UInt32(u) &* 73856093) ^ (UInt32(v) &* 19349663) ^ 0x72619A41
                        hash = (hash ^ (hash >> 13)) &* 1274126177
                        let grain = Float(hash & 255) / 255
                        let land = longitude[x] + latitude[y] > 0.25
                        let ice = y < height / 14 || y > height * 13 / 14
                        let color: SIMD4<Float>
                        switch kind {
                        case 0:
                            color = ice ? SIMD4(0.8, 0.87, 0.9, 1) : land
                                ? SIMD4(0.16 + grain * 0.12, 0.3 + grain * 0.13, 0.12, 1)
                                : SIMD4(0.03, 0.11 + grain * 0.025, 0.27, 1)
                        case 1:
                            color = SIMD4(0.5 + (grain - 0.5) * 0.05, 0.5, land ? 0 : 1, grain * 0.3)
                        case 2:
                            let city: Float = land && hash % 97 == 0 ? 1 : 0
                            color = SIMD4(city, city * 0.7, city * 0.35, 1)
                        default:
                            let band = Float(max(0, 1 - abs(Double(y) / Double(height) - 0.5) * 8))
                            let star: Float = hash % 8191 == 0 ? 3 : 0
                            color = SIMD4(0.008 + band * 0.03 + star, 0.009 + band * 0.035 + star,
                                          0.018 + band * 0.06 + star, 1)
                        }
                        let offset = (y * width + x) * stride
                        for channel in 0..<4 {
                            if half {
                                // All supported Apple-silicon reference hosts are little endian.
                                let bits = Float16(color[channel]).bitPattern
                                pixels[offset + channel * 2] = UInt8(truncatingIfNeeded: bits)
                                pixels[offset + channel * 2 + 1] = UInt8(truncatingIfNeeded: bits >> 8)
                            } else {
                                pixels[offset + channel] = UInt8(clamping: Int((color[channel] * 255).rounded()))
                            }
                        }
                    }
                }
            }
            return TextureAsset(width: width, height: height, pixelFormat: half ? .rgba16Float : .rgba8Unorm, bytes: bytes)
        }
        let colorWidth = testWidth ?? 5400, dataWidth = testWidth ?? 4096
        let albedo = texture(kind: 0, width: colorWidth, height: colorWidth / 2, half: false)
        let surface = texture(kind: 1, width: dataWidth, height: dataWidth / 2, half: true)
        let emission = texture(kind: 2, width: dataWidth, height: dataWidth / 2, half: false)
        let backdrop = texture(kind: 3, width: dataWidth, height: dataWidth / 2, half: true)
        let hashes = Dictionary(uniqueKeysWithValues: [("albedo", albedo), ("surface", surface),
            ("emission", emission), ("backdrop", backdrop)].map { name, asset in
                (name, SHA256.hash(data: Data(asset.bytes)).map { String(format: "%02x", $0) }.joined())
            })
        return PlanetaryAssets(albedo: albedo, surface: surface, emission: emission, backdrop: backdrop, hashes: hashes)
    }
}
