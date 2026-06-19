import CoreGraphics
import Foundation
import ImageIO
import Metal

@MainActor
struct MetalRealisticPreviewTextureAtlasFrame {
    var texture: MTLTexture
    var regionsBuffer: MTLBuffer
    var regionCount: Int
}

@MainActor
final class MetalRealisticPreviewTextureAtlas {
    private struct SourceImage {
        var sourceIndex: Int
        var width: Int
        var height: Int
        var pixels: [Float16]
    }

    private struct Placement {
        var sourceIndex: Int
        var x: Int
        var y: Int
        var width: Int
        var height: Int
    }

    private static let borderPixels = 1
    private static let maxAtlasDimension = 16_384

    private let device: MTLDevice
    private var referencesKey: [TextureReference]?
    private var texture: MTLTexture?
    private var regionsBuffer: MTLBuffer?
    private var regionCount = 0
    private(set) var rebuildCount = 0

    init(device: MTLDevice) {
        self.device = device
    }

    var memoryByteCount: Int {
        (texture?.allocatedSize ?? 0) + (regionsBuffer?.length ?? 0)
    }

    func reset() {
        referencesKey = nil
        texture = nil
        regionsBuffer = nil
        regionCount = 0
        rebuildCount = 0
    }

    func frame(for references: [TextureReference]) -> MetalRealisticPreviewTextureAtlasFrame? {
        if referencesKey != references || texture == nil || regionsBuffer == nil {
            rebuild(for: references)
        }

        guard let texture, let regionsBuffer else { return nil }
        return MetalRealisticPreviewTextureAtlasFrame(
            texture: texture,
            regionsBuffer: regionsBuffer,
            regionCount: regionCount
        )
    }

    private func rebuild(for references: [TextureReference]) {
        rebuildCount += 1
        referencesKey = references
        regionCount = references.count

        let images = references.enumerated().compactMap { index, reference in
            Self.loadImage(reference: reference, sourceIndex: index)
        }
        guard !images.isEmpty,
              let packedAtlas = makeAtlasTexture(images: images, referenceCount: references.count) else {
            makeFallbackAtlas(referenceCount: references.count)
            return
        }

        texture = packedAtlas.texture
        regionsBuffer = makeRegionsBuffer(regions: packedAtlas.regions)
    }

    private func makeFallbackAtlas(referenceCount: Int) {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba16Float,
            width: 1,
            height: 1,
            mipmapped: false
        )
        descriptor.usage = [MTLTextureUsage.shaderRead]
        descriptor.storageMode = MTLStorageMode.shared
        guard let fallback = device.makeTexture(descriptor: descriptor) else {
            texture = nil
            regionsBuffer = nil
            return
        }

        let pixel: [Float16] = [1, 1, 1, 1]
        pixel.withUnsafeBytes { raw in
            fallback.replace(
                region: MTLRegionMake2D(0, 0, 1, 1),
                mipmapLevel: 0,
                withBytes: raw.baseAddress!,
                bytesPerRow: 4 * MemoryLayout<Float16>.stride
            )
        }
        texture = fallback
        regionsBuffer = makeRegionsBuffer(
            regions: Array(repeating: Self.invalidRegion, count: max(referenceCount, 1))
        )
    }

    private func makeAtlasTexture(
        images: [SourceImage],
        referenceCount: Int
    ) -> (texture: MTLTexture, regions: [GPURealisticPreviewTextureRegion])? {
        guard let layout = Self.pack(images: images, maxDimension: Self.maxAtlasDimension) else {
            return nil
        }

        let width = layout.width
        let height = layout.height
        var atlasPixels = [Float16](repeating: 1, count: width * height * 4)
        var regions = Array(repeating: Self.invalidRegion, count: max(referenceCount, 1))
        let imagesByIndex = Dictionary(uniqueKeysWithValues: images.map { ($0.sourceIndex, $0) })

        for placement in layout.placements {
            guard let image = imagesByIndex[placement.sourceIndex] else { continue }
            Self.copy(image: image, into: &atlasPixels, atlasWidth: width, placement: placement)
            let originAndScale = SIMD4<Float>(
                Float(placement.x) / Float(width),
                Float(placement.y) / Float(height),
                Float(placement.width) / Float(width),
                Float(placement.height) / Float(height)
            )
            let texelSizeAndFlags = SIMD4<Float>(
                1 / Float(max(placement.width, 1)),
                1 / Float(max(placement.height, 1)),
                1,
                0
            )
            regions[placement.sourceIndex] = GPURealisticPreviewTextureRegion(
                originAndScale: originAndScale,
                texelSizeAndFlags: texelSizeAndFlags
            )
        }

        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba16Float,
            width: width,
            height: height,
            mipmapped: false
        )
        descriptor.usage = [MTLTextureUsage.shaderRead]
        descriptor.storageMode = MTLStorageMode.shared
        guard let texture = device.makeTexture(descriptor: descriptor) else { return nil }
        atlasPixels.withUnsafeBytes { raw in
            texture.replace(
                region: MTLRegionMake2D(0, 0, width, height),
                mipmapLevel: 0,
                withBytes: raw.baseAddress!,
                bytesPerRow: width * 4 * MemoryLayout<Float16>.stride
            )
        }
        return (texture, regions)
    }

    private func makeRegionsBuffer(regions: [GPURealisticPreviewTextureRegion]) -> MTLBuffer? {
        regions.withUnsafeBytes { bytes in
            guard let baseAddress = bytes.baseAddress else { return nil }
            return device.makeBuffer(bytes: baseAddress, length: bytes.count, options: .storageModeShared)
        }
    }

    private static var invalidRegion: GPURealisticPreviewTextureRegion {
        GPURealisticPreviewTextureRegion(
            originAndScale: SIMD4<Float>(0, 0, 0, 0),
            texelSizeAndFlags: SIMD4<Float>(0, 0, 0, 0)
        )
    }

    private static func loadImage(reference: TextureReference, sourceIndex: Int) -> SourceImage? {
        guard let source = CGImageSourceCreateWithURL(reference.url as CFURL, nil),
              let cgImage = CGImageSourceCreateImageAtIndex(source, 0, nil),
              cgImage.width > 0,
              cgImage.height > 0,
              let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) else {
            return nil
        }

        let width = cgImage.width
        let height = cgImage.height
        let bytesPerRow = width * 4
        var sourcePixels = [UInt8](repeating: 0, count: width * height * 4)
        let bitmapInfo = CGImageAlphaInfo.premultipliedLast.rawValue
            | CGImageByteOrderInfo.order32Big.rawValue

        let drew = sourcePixels.withUnsafeMutableBytes { rawBuffer -> Bool in
            guard let context = CGContext(
                data: rawBuffer.baseAddress,
                width: width,
                height: height,
                bitsPerComponent: 8,
                bytesPerRow: bytesPerRow,
                space: colorSpace,
                bitmapInfo: bitmapInfo
            ) else {
                return false
            }
            context.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))
            return true
        }
        guard drew else { return nil }

        var pixels = [Float16](repeating: 0, count: width * height * 4)
        for pixelIndex in 0..<(width * height) {
            let byteIndex = pixelIndex * 4
            let encoded = Vector3(
                Float(sourcePixels[byteIndex]) / 255,
                Float(sourcePixels[byteIndex + 1]) / 255,
                Float(sourcePixels[byteIndex + 2]) / 255
            )
            let linear = reference.colorEncoding.decodeToLinear(encoded)
            let outputIndex = pixelIndex * 4
            pixels[outputIndex] = Float16(clampedFinite(linear.x))
            pixels[outputIndex + 1] = Float16(clampedFinite(linear.y))
            pixels[outputIndex + 2] = Float16(clampedFinite(linear.z))
            pixels[outputIndex + 3] = Float16(Float(sourcePixels[byteIndex + 3]) / 255)
        }

        return SourceImage(sourceIndex: sourceIndex, width: width, height: height, pixels: pixels)
    }

    private static func pack(
        images: [SourceImage],
        maxDimension: Int
    ) -> (width: Int, height: Int, placements: [Placement])? {
        let border = borderPixels
        let sortedImages = images.sorted {
            if $0.height == $1.height { return $0.width > $1.width }
            return $0.height > $1.height
        }
        let widestTile = sortedImages.reduce(1) { max($0, $1.width + border * 2) }
        let totalArea = sortedImages.reduce(0) {
            $0 + ($1.width + border * 2) * ($1.height + border * 2)
        }
        var atlasWidth = nextPowerOfTwo(max(widestTile, Int(sqrt(Double(max(totalArea, 1))))))
        atlasWidth = min(max(atlasWidth, 1), maxDimension)

        while atlasWidth <= maxDimension {
            if let layout = pack(sortedImages: sortedImages, atlasWidth: atlasWidth, maxDimension: maxDimension) {
                return layout
            }
            if atlasWidth == maxDimension {
                break
            }
            atlasWidth = min(atlasWidth * 2, maxDimension)
        }
        return nil
    }

    private static func pack(
        sortedImages: [SourceImage],
        atlasWidth: Int,
        maxDimension: Int
    ) -> (width: Int, height: Int, placements: [Placement])? {
        let border = borderPixels
        var x = 0
        var y = 0
        var rowHeight = 0
        var placements: [Placement] = []
        placements.reserveCapacity(sortedImages.count)

        for image in sortedImages {
            let tileWidth = image.width + border * 2
            let tileHeight = image.height + border * 2
            guard tileWidth <= atlasWidth, tileHeight <= maxDimension else { return nil }
            if x + tileWidth > atlasWidth {
                y += rowHeight
                x = 0
                rowHeight = 0
            }
            guard y + tileHeight <= maxDimension else { return nil }

            placements.append(Placement(
                sourceIndex: image.sourceIndex,
                x: x + border,
                y: y + border,
                width: image.width,
                height: image.height
            ))
            x += tileWidth
            rowHeight = max(rowHeight, tileHeight)
        }

        let atlasHeight = min(maxDimension, nextPowerOfTwo(max(1, y + rowHeight)))
        return (atlasWidth, atlasHeight, placements)
    }

    private static func copy(
        image: SourceImage,
        into atlasPixels: inout [Float16],
        atlasWidth: Int,
        placement: Placement
    ) {
        for localY in -borderPixels...(image.height) {
            for localX in -borderPixels...(image.width) {
                let sourceX = min(image.width - 1, max(0, localX))
                let sourceY = min(image.height - 1, max(0, localY))
                let sourceIndex = (sourceY * image.width + sourceX) * 4
                let atlasX = placement.x + localX
                let atlasY = placement.y + localY
                let atlasIndex = (atlasY * atlasWidth + atlasX) * 4
                atlasPixels[atlasIndex] = image.pixels[sourceIndex]
                atlasPixels[atlasIndex + 1] = image.pixels[sourceIndex + 1]
                atlasPixels[atlasIndex + 2] = image.pixels[sourceIndex + 2]
                atlasPixels[atlasIndex + 3] = image.pixels[sourceIndex + 3]
            }
        }
    }

    private static func nextPowerOfTwo(_ value: Int) -> Int {
        var result = 1
        while result < value {
            result <<= 1
        }
        return result
    }

    private static func clampedFinite(_ value: Float) -> Float {
        guard value.isFinite else { return 1 }
        return min(max(value, 0), 65504)
    }
}
