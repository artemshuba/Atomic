import CoreGraphics
import Foundation
import ImageIO

/// The linear mean colour of file-backed base-colour maps, for tracers that sample no maps.
///
/// Light probes, the reflections' ray-traced fallback and the path tracer before its atlas is resident
/// shade a mapped surface with one colour. A material whose ``TextureMaterial/meanDiffuseColor`` is
/// unknown would otherwise stand in as its colour factor alone (usually white), which turns a dark wood
/// floor into a white reflector and lets bounced light build up in a room. The cache reads a small
/// thumbnail of the image once per file and encoding and keeps the alpha-weighted mean in linear space.
///
/// Only `.file` references are read; generated, dynamic, animated and external sources return `nil`
/// (their callers keep the colour factor).
///
/// - Performance: the first request for a file decodes a thumbnail at most ``thumbnailSize`` pixels
///   across (ImageIO scales JPEG while decoding; PNG decodes in full once). Later requests are a locked
///   dictionary lookup. Thread-safe.
final class TextureMeanColorCache: @unchecked Sendable {
    /// Largest thumbnail edge read for a mean, in pixels: enough to average a tiling texture's detail.
    static let thumbnailSize = 64

    /// The process-wide cache shared by every renderer.
    static let shared = TextureMeanColorCache()

    private struct Key: Hashable {
        let url: URL
        let colorEncoding: ColorEncoding
    }

    private let lock = NSLock()
    /// The mean per file, or `nil` once a file failed to decode, so it is not read again.
    private var means: [Key: SIMD3<Float>?] = [:]

    /// The linear mean of `reference`'s image, or `nil` when it is not a readable file.
    func mean(of reference: TextureReference) -> SIMD3<Float>? {
        guard case .file(let url) = reference.source else { return nil }

        let key = Key(url: url, colorEncoding: reference.colorEncoding)
        if let known = lock.withLock({ means[key] }) {
            return known
        }

        let computed = Self.readMean(url: url, colorEncoding: reference.colorEncoding)
        lock.withLock { means[key] = computed }
        return computed
    }

    /// Decodes a thumbnail of the image and averages its colour in linear space, weighted by alpha.
    static func readMean(url: URL, colorEncoding: ColorEncoding) -> SIMD3<Float>? {
        guard let pixels = thumbnailPixels(url: url) else { return nil }

        var sum = SIMD3<Double>(repeating: 0)
        var weight = 0.0
        for pixel in stride(from: 0, to: pixels.count, by: 4) {
            let alpha = Double(pixels[pixel + 3]) / 255
            guard alpha > 0 else { continue }

            // The context holds premultiplied bytes: undo it before decoding the transfer curve.
            let encoded = SIMD3<Double>(Double(pixels[pixel]), Double(pixels[pixel + 1]),
                                        Double(pixels[pixel + 2])) / (255 * alpha)
            let linear = colorEncoding == .sRGB ? srgbToLinear(encoded) : encoded
            sum += linear * alpha
            weight += alpha
        }
        guard weight > 0 else { return nil }

        let mean = sum / weight
        return SIMD3<Float>(Float(mean.x), Float(mean.y), Float(mean.z))
    }

    /// The image scaled down to at most ``thumbnailSize`` pixels across, as premultiplied RGBA8 bytes
    /// in the sRGB colour space.
    private static func thumbnailPixels(url: URL) -> [UInt8]? {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil) else { return nil }

        let options: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceThumbnailMaxPixelSize: thumbnailSize,
            kCGImageSourceCreateThumbnailWithTransform: false,
            kCGImageSourceShouldCacheImmediately: true,
        ]
        guard let image = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary),
              image.width > 0, image.height > 0,
              let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) else {
            return nil
        }

        let width = image.width
        let height = image.height
        var pixels = [UInt8](repeating: 0, count: width * height * 4)
        let drawn = pixels.withUnsafeMutableBytes { bytes -> Bool in
            guard let context = CGContext(
                data: bytes.baseAddress,
                width: width,
                height: height,
                bitsPerComponent: 8,
                bytesPerRow: width * 4,
                space: colorSpace,
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
            ) else {
                return false
            }
            context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
            return true
        }
        return drawn ? pixels : nil
    }

    private static func srgbToLinear(_ value: SIMD3<Double>) -> SIMD3<Double> {
        func channel(_ c: Double) -> Double {
            c <= 0.04045 ? c / 12.92 : pow((c + 0.055) / 1.055, 2.4)
        }
        return SIMD3<Double>(channel(value.x), channel(value.y), channel(value.z))
    }
}
