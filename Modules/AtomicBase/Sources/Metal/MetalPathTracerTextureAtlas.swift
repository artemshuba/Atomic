import CoreGraphics
import Foundation
import ImageIO
import Metal

struct MetalPathTracerTextureAtlasFrame {
    var texture: MTLTexture
    var regionsBuffer: MTLBuffer
    var regionCount: Int
    var contentRevision: UInt64
}

// Access is serialized on the renderer's frame thread; the internal background build only reads value-typed
// references and re-applies its result via `DispatchQueue.main.async`, so no field is mutated concurrently.
final class MetalPathTracerTextureAtlas: @unchecked Sendable {
    private struct SourceImage: Sendable {
        var sourceIndex: Int
        var width: Int
        var height: Int
        var pixels: [Float16]
    }

    private struct Placement: Sendable {
        var sourceIndex: Int
        var x: Int
        var y: Int
        var width: Int
        var height: Int
    }

    private struct PackedAtlas: Sendable {
        var width: Int
        var height: Int
        var pixels: [Float16]
        var regions: [GPUPathTracerTextureRegion]
    }

    private nonisolated static let borderPixels = 1
    private nonisolated static let maxAtlasDimension = 16_384

    private let device: MTLDevice
    private let buildQueue = DispatchQueue(label: "Atomic.MetalPathTracerTextureAtlas", qos: .userInitiated)
    private var requestedReferencesKey: [TextureReference] = []
    private var pendingReferencesKey: [TextureReference]?
    private var buildGeneration: UInt64 = 0
    private var referencesKey: [TextureReference]?
    private var texture: MTLTexture?
    private var regionsBuffer: MTLBuffer?
    private var regions: [GPUPathTracerTextureRegion] = []
    private var regionCount = 0
    private var contentRevision: UInt64 = 0
    private var fallbackTexture: MTLTexture?
    private var fallbackRegionsBuffer: MTLBuffer?
    private var fallbackRegionCount = -1
    private var partialRegionsKey: [TextureReference]?
    private var partialRegionsBuffer: MTLBuffer?
    private(set) var rebuildCount = 0

    init(device: MTLDevice) {
        self.device = device
    }

    var memoryByteCount: Int {
        (texture?.allocatedSize ?? 0)
            + (regionsBuffer?.length ?? 0)
            + (partialRegionsBuffer?.length ?? 0)
    }

    var hasPendingBuild: Bool {
        pendingReferencesKey == requestedReferencesKey
    }

    var hasScheduledBuild: Bool {
        pendingReferencesKey != nil
    }

    func isReady(for references: [TextureReference]) -> Bool {
        referencesKey == references && texture != nil && regionsBuffer != nil
    }

    func reset() {
        buildGeneration &+= 1
        requestedReferencesKey = []
        pendingReferencesKey = nil
        referencesKey = nil
        texture = nil
        regionsBuffer = nil
        regions = []
        regionCount = 0
        contentRevision = 0
        fallbackTexture = nil
        fallbackRegionsBuffer = nil
        fallbackRegionCount = -1
        partialRegionsKey = nil
        partialRegionsBuffer = nil
        rebuildCount = 0
    }

    func frame(
        for references: [TextureReference],
        allowsSynchronousBuild: Bool = false
    ) -> MetalPathTracerTextureAtlasFrame? {
        requestedReferencesKey = references
        if referencesKey == references,
           let texture,
           let regionsBuffer {
            return MetalPathTracerTextureAtlasFrame(
                texture: texture,
                regionsBuffer: regionsBuffer,
                regionCount: regionCount,
                contentRevision: contentRevision
            )
        }

        if references.isEmpty {
            if pendingReferencesKey != nil {
                buildGeneration &+= 1
                pendingReferencesKey = nil
            }
            partialRegionsKey = nil
            partialRegionsBuffer = nil
            return fallbackFrame(referenceCount: 0)
        }

        if allowsSynchronousBuild {
            buildSynchronously(for: references)
            if referencesKey == references,
               let texture,
               let regionsBuffer {
                return MetalPathTracerTextureAtlasFrame(
                    texture: texture,
                    regionsBuffer: regionsBuffer,
                    regionCount: regionCount,
                    contentRevision: contentRevision
                )
            }
            return fallbackFrame(referenceCount: references.count)
        }

        scheduleBuildIfNeeded(for: references)
        if let reusableFrame = partiallyReusableFrame(for: references) {
            return reusableFrame
        }
        return fallbackFrame(referenceCount: references.count)
    }

    private func partiallyReusableFrame(for references: [TextureReference]) -> MetalPathTracerTextureAtlasFrame? {
        guard let referencesKey,
              let texture,
              !regions.isEmpty else {
            return nil
        }

        if partialRegionsKey == references,
           let partialRegionsBuffer {
            return MetalPathTracerTextureAtlasFrame(
                texture: texture,
                regionsBuffer: partialRegionsBuffer,
                regionCount: references.count,
                contentRevision: contentRevision
            )
        }

        var regionsByReference: [TextureReference: GPUPathTracerTextureRegion] = [:]
        regionsByReference.reserveCapacity(min(referencesKey.count, regions.count))
        for (index, reference) in referencesKey.enumerated() where regions.indices.contains(index) {
            let region = regions[index]
            guard Self.isValid(region) else { continue }
            regionsByReference[reference] = region
        }

        var partialRegions = Array(repeating: Self.invalidRegion, count: max(references.count, 1))
        var didReuseRegion = false
        for (index, reference) in references.enumerated() {
            guard let region = regionsByReference[reference] else { continue }
            partialRegions[index] = region
            didReuseRegion = true
        }
        guard didReuseRegion else {
            partialRegionsKey = nil
            partialRegionsBuffer = nil
            return nil
        }
        guard let partialBuffer = makeRegionsBuffer(regions: partialRegions) else {
            return nil
        }

        partialRegionsKey = references
        partialRegionsBuffer = partialBuffer
        return MetalPathTracerTextureAtlasFrame(
            texture: texture,
            regionsBuffer: partialBuffer,
            regionCount: references.count,
            contentRevision: contentRevision
        )
    }

    private func buildSynchronously(for references: [TextureReference]) {
        buildGeneration &+= 1
        pendingReferencesKey = nil
        rebuildCount += 1
        let atlas = Self.makePackedAtlas(references: references)
        guard let atlas,
              let texture = makeAtlasTexture(atlas),
              let regionsBuffer = makeRegionsBuffer(regions: atlas.regions) else {
            installFallbackAtlas(for: references)
            return
        }
        referencesKey = references
        regionCount = references.count
        contentRevision &+= 1
        self.texture = texture
        self.regionsBuffer = regionsBuffer
        self.regions = atlas.regions
        partialRegionsKey = nil
        partialRegionsBuffer = nil
    }

    private func scheduleBuildIfNeeded(for references: [TextureReference]) {
        guard pendingReferencesKey != references else { return }
        buildGeneration &+= 1
        let generation = buildGeneration
        pendingReferencesKey = references
        rebuildCount += 1
        let buildQueue = buildQueue
        buildQueue.async { [references, generation, weak self] in
            let atlas = MetalPathTracerTextureAtlas.makePackedAtlas(references: references)
            DispatchQueue.main.async {
                self?.completeBuild(atlas, references: references, generation: generation)
            }
        }
    }

    private func completeBuild(
        _ atlas: PackedAtlas?,
        references: [TextureReference],
        generation: UInt64
    ) {
        guard generation == buildGeneration,
              pendingReferencesKey == references else {
            return
        }
        pendingReferencesKey = nil
        guard requestedReferencesKey == references else {
            return
        }

        guard let atlas,
              let texture = makeAtlasTexture(atlas),
              let regionsBuffer = makeRegionsBuffer(regions: atlas.regions) else {
            installFallbackAtlas(for: references)
            return
        }

        referencesKey = references
        regionCount = references.count
        contentRevision &+= 1
        self.texture = texture
        self.regionsBuffer = regionsBuffer
        self.regions = atlas.regions
        partialRegionsKey = nil
        partialRegionsBuffer = nil
    }

    private func fallbackFrame(referenceCount: Int) -> MetalPathTracerTextureAtlasFrame? {
        if fallbackTexture == nil {
            fallbackTexture = makeFallbackTexture()
        }
        let resolvedRegionCount = max(referenceCount, 1)
        if fallbackRegionsBuffer == nil || fallbackRegionCount != resolvedRegionCount {
            fallbackRegionsBuffer = makeRegionsBuffer(
                regions: Array(repeating: Self.invalidRegion, count: resolvedRegionCount)
            )
            fallbackRegionCount = resolvedRegionCount
        }
        guard let fallbackTexture, let fallbackRegionsBuffer else { return nil }
        return MetalPathTracerTextureAtlasFrame(
            texture: fallbackTexture,
            regionsBuffer: fallbackRegionsBuffer,
            regionCount: referenceCount,
            contentRevision: 0
        )
    }

    private func installFallbackAtlas(for references: [TextureReference]) {
        referencesKey = references
        regionCount = references.count
        contentRevision &+= 1
        guard let fallback = fallbackFrame(referenceCount: references.count) else {
            texture = nil
            regionsBuffer = nil
            regions = []
            return
        }
        texture = fallback.texture
        regionsBuffer = fallback.regionsBuffer
        regions = Array(repeating: Self.invalidRegion, count: max(references.count, 1))
        partialRegionsKey = nil
        partialRegionsBuffer = nil
    }

    private func makeFallbackTexture() -> MTLTexture? {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba16Float,
            width: 1,
            height: 1,
            mipmapped: false
        )
        descriptor.usage = [MTLTextureUsage.shaderRead]
        descriptor.storageMode = MTLStorageMode.shared
        guard let fallback = device.makeTexture(descriptor: descriptor) else {
            return nil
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
        return fallback
    }

    private nonisolated static func makePackedAtlas(references: [TextureReference]) -> PackedAtlas? {
        let images = references.enumerated().compactMap { index, reference in
            Self.loadImage(reference: reference, sourceIndex: index)
        }
        guard !images.isEmpty else { return nil }
        return makePackedAtlas(images: images, referenceCount: references.count)
    }

    private nonisolated static func makePackedAtlas(
        images: [SourceImage],
        referenceCount: Int
    ) -> PackedAtlas? {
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
            regions[placement.sourceIndex] = GPUPathTracerTextureRegion(
                originAndScale: originAndScale,
                texelSizeAndFlags: texelSizeAndFlags
            )
        }

        return PackedAtlas(width: width, height: height, pixels: atlasPixels, regions: regions)
    }

    private func makeAtlasTexture(_ atlas: PackedAtlas) -> MTLTexture? {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba16Float,
            width: atlas.width,
            height: atlas.height,
            mipmapped: false
        )
        descriptor.usage = [MTLTextureUsage.shaderRead]
        descriptor.storageMode = MTLStorageMode.shared
        guard let texture = device.makeTexture(descriptor: descriptor) else { return nil }
        atlas.pixels.withUnsafeBytes { raw in
            texture.replace(
                region: MTLRegionMake2D(0, 0, atlas.width, atlas.height),
                mipmapLevel: 0,
                withBytes: raw.baseAddress!,
                bytesPerRow: atlas.width * 4 * MemoryLayout<Float16>.stride
            )
        }
        return texture
    }

    private func makeRegionsBuffer(regions: [GPUPathTracerTextureRegion]) -> MTLBuffer? {
        regions.withUnsafeBytes { bytes in
            guard let baseAddress = bytes.baseAddress else { return nil }
            return device.makeBuffer(bytes: baseAddress, length: bytes.count, options: .storageModeShared)
        }
    }

    private nonisolated static var invalidRegion: GPUPathTracerTextureRegion {
        GPUPathTracerTextureRegion(
            originAndScale: SIMD4<Float>(0, 0, 0, 0),
            texelSizeAndFlags: SIMD4<Float>(0, 0, 0, 0)
        )
    }

    private nonisolated static func isValid(_ region: GPUPathTracerTextureRegion) -> Bool {
        region.originAndScale.z > 0 && region.originAndScale.w > 0
    }

    private nonisolated static func loadImage(reference: TextureReference, sourceIndex: Int) -> SourceImage? {
        switch reference.source {
        case .file(let url):
            return loadImage(url: url, colorEncoding: reference.colorEncoding, sourceIndex: sourceIndex)
        case .generated(let asset):
            return loadImage(asset: asset, colorEncoding: reference.colorEncoding, sourceIndex: sourceIndex)
        case .dynamic(let asset):
            guard let snapshot = asset.makeTextureAssetSnapshot() else { return nil }
            return loadImage(asset: snapshot, colorEncoding: reference.colorEncoding, sourceIndex: sourceIndex)
        }
    }

    private nonisolated static func loadImage(
        url: URL,
        colorEncoding: ColorEncoding,
        sourceIndex: Int
    ) -> SourceImage? {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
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

        return makeSourceImage(
            sourcePixels: sourcePixels,
            width: width,
            height: height,
            colorEncoding: colorEncoding,
            sourceIndex: sourceIndex
        )
    }

    private nonisolated static func loadImage(
        asset: TextureAsset,
        colorEncoding: ColorEncoding,
        sourceIndex: Int
    ) -> SourceImage? {
        guard asset.pixelFormat == .rgba8Unorm,
              let sourcePixels = asset.makeTightlyPackedBytes() else {
            return nil
        }
        return makeSourceImage(
            sourcePixels: sourcePixels,
            width: asset.width,
            height: asset.height,
            colorEncoding: colorEncoding,
            sourceIndex: sourceIndex
        )
    }

    private nonisolated static func makeSourceImage(
        sourcePixels: [UInt8],
        width: Int,
        height: Int,
        colorEncoding: ColorEncoding,
        sourceIndex: Int
    ) -> SourceImage? {
        guard width > 0, height > 0, sourcePixels.count >= width * height * 4 else {
            return nil
        }
        var pixels = [Float16](repeating: 0, count: width * height * 4)
        for pixelIndex in 0..<(width * height) {
            let byteIndex = pixelIndex * 4
            let encoded = Vector3(
                Float(sourcePixels[byteIndex]) / 255,
                Float(sourcePixels[byteIndex + 1]) / 255,
                Float(sourcePixels[byteIndex + 2]) / 255
            )
            let linear = colorEncoding.decodeToLinear(encoded)
            let outputIndex = pixelIndex * 4
            pixels[outputIndex] = Float16(clampedFinite(linear.x))
            pixels[outputIndex + 1] = Float16(clampedFinite(linear.y))
            pixels[outputIndex + 2] = Float16(clampedFinite(linear.z))
            pixels[outputIndex + 3] = Float16(Float(sourcePixels[byteIndex + 3]) / 255)
        }

        return SourceImage(sourceIndex: sourceIndex, width: width, height: height, pixels: pixels)
    }

    private nonisolated static func pack(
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

    private nonisolated static func pack(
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

    private nonisolated static func copy(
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

    private nonisolated static func nextPowerOfTwo(_ value: Int) -> Int {
        var result = 1
        while result < value {
            result <<= 1
        }
        return result
    }

    private nonisolated static func clampedFinite(_ value: Float) -> Float {
        guard value.isFinite else { return 1 }
        return min(max(value, 0), 65504)
    }
}
