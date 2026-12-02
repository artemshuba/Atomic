//
//  TextureLoader.swift
//  AtomicBase
//
//  Created by Artem Shuba on 25/11/2025.
//

import CoreGraphics
import Foundation
import ImageIO
import MetalKit

/// Errors produced while decoding or creating Metal textures.
public enum TextureLoaderError: Error {
    case decodeFailed(URL)
    /// Metal allocation, transfer, or required software color conversion failed.
    case textureCreationFailed
    /// A file could not be interpreted as a 6-face cubemap (native cube container or 1:6 vertical strip).
    case notACubemap(URL)
    /// `loadCubemap(fromFaces:)` was given other than 6 same-size, same-format faces.
    case invalidCubemapFaces
}

/// Utility for loading file-backed and generated textures into Metal textures.
/// Loading throws ``TextureLoaderError/textureCreationFailed`` if required software sRGB
/// conversion fails; a gamma-encoded texture is never returned as a successful conversion.
public class TextureLoader {
    private let device: MTLDevice
    private let textureLoader: MTKTextureLoader
    private let commandQueue: MTLCommandQueue?
    /// Where textures made from in-memory assets are placed; `nil` gives each its own allocation.
    private let heapArena: MetalResourceHeapArena?

    /// Creates a texture loader for a Metal device.
    public init(device: MTLDevice) {
        self.device = device
        self.textureLoader = MTKTextureLoader(device: device)
        self.commandQueue = device.makeCommandQueue()
        self.heapArena = nil
    }

    /// A loader that places textures made from in-memory assets in `heapArena`.
    init(device: MTLDevice, heapArena: MetalResourceHeapArena) {
        self.device = device
        self.textureLoader = MTKTextureLoader(device: device)
        self.commandQueue = device.makeCommandQueue()
        self.heapArena = heapArena
    }

    /// Internal queue injection lets tests exercise failure of a required software conversion.
    init(device: MTLDevice, conversionQueue: MTLCommandQueue?) {
        self.device = device
        self.textureLoader = MTKTextureLoader(device: device)
        self.commandQueue = conversionQueue
        self.heapArena = nil
    }

    /// Loads an equirectangular HDR (e.g. a `.hdr`/Radiance or OpenEXR file) into a linear
    /// `rgba16Float` texture, preserving values above 1. `MTKTextureLoader` can't decode
    /// these, so this goes through ImageIO + an extended-linear float context. Used as an
    /// optional environment/skybox source; the procedural sky is the default.
    public func loadEquirectangularEnvironment(from url: URL) throws -> MTLTexture {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let image = CGImageSourceCreateImageAtIndex(source, 0, nil),
              image.width > 0, image.height > 0,
              let colorSpace = CGColorSpace(name: CGColorSpace.extendedLinearSRGB) else {
            throw TextureLoaderError.decodeFailed(url)
        }

        let width = image.width
        let height = image.height
        let componentCount = width * height * 4
        let bytesPerRow = width * 4 * MemoryLayout<Float>.size
        // Extended-linear + 32-bit float keeps the HDR range; standard linearSRGB would
        // clamp highlights to 1.
        let bitmapInfo = CGImageAlphaInfo.premultipliedLast.rawValue
            | CGBitmapInfo.floatComponents.rawValue
            | CGImageByteOrderInfo.order32Little.rawValue

        var floatPixels = [Float](repeating: 0, count: componentCount)
        let drew = floatPixels.withUnsafeMutableBytes { raw -> Bool in
            guard let context = CGContext(data: raw.baseAddress, width: width, height: height,
                                          bitsPerComponent: 32, bytesPerRow: bytesPerRow,
                                          space: colorSpace, bitmapInfo: bitmapInfo) else {
                return false
            }
            context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
            return true
        }
        guard drew else { throw TextureLoaderError.decodeFailed(url) }

        // Radiance can encode inf/NaN; clamp to a finite range and pack to half precision.
        let maxValue: Float = 65504 // Half.greatestFiniteMagnitude
        var halfPixels = [Half](repeating: 0, count: componentCount)
        for i in 0..<componentCount {
            let v = floatPixels[i]
            halfPixels[i] = Half(v.isFinite ? min(max(v, 0), maxValue) : maxValue)
        }

        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba16Float, width: width, height: height, mipmapped: false)
        descriptor.usage = [.shaderRead]
        descriptor.storageMode = .shared
        guard let texture = device.makeTexture(descriptor: descriptor) else {
            throw TextureLoaderError.textureCreationFailed
        }
        halfPixels.withUnsafeBytes { raw in
            texture.replace(region: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0,
                            withBytes: raw.baseAddress!,
                            bytesPerRow: width * 4 * MemoryLayout<Half>.size)
        }
        return texture
    }
    
    /// Loads a **native Metal cubemap** into a `.typeCube` texture, suitable for
    /// ``MetalRenderer/setEnvironmentCubemap(_:sourceURL:)``. Accepts either a native cube container that
    /// already carries six faces (e.g. a cube KTX/KTX2), or a single image laid out as a **1:6 vertical
    /// strip** of the six faces (+X, −X, +Y, −Y, +Z, −Z, top→bottom), which `MTKTextureLoader` assembles.
    /// Throws ``TextureLoaderError/notACubemap`` if the file is neither.
    public func loadCubemap(from url: URL, colorEncoding: ColorEncoding = .sRGB) throws -> MTLTexture {
        let baseOptions: [MTKTextureLoader.Option: Any] = [
            .SRGB: colorEncoding == .sRGB,
            .textureUsage: NSNumber(value: MTLTextureUsage.shaderRead.rawValue)
        ]
        // A native cube container (cube KTX/KTX2) already declares six faces → a plain load returns a cube.
        if let texture = try? textureLoader.newTexture(URL: url, options: baseOptions),
           texture.textureType == .typeCube {
            return try decodedToLinear(texture, colorEncoding: colorEncoding)
        }
        // Otherwise interpret a 1:6 vertical strip image as the six cube faces.
        var cubeOptions = baseOptions
        cubeOptions[.cubeLayout] = MTKTextureLoader.CubeLayout.vertical
        guard let texture = try? textureLoader.newTexture(URL: url, options: cubeOptions),
              texture.textureType == .typeCube else {
            throw TextureLoaderError.notACubemap(url)
        }
        return try decodedToLinear(texture, colorEncoding: colorEncoding)
    }

    /// Assembles a `.typeCube` texture from **six separate face images** (order: +X, −X, +Y, −Y, +Z, −Z),
    /// which must be square and share size + pixel format. Suitable for
    /// ``MetalRenderer/setEnvironmentCubemap(_:sourceURL:)``.
    public func loadCubemap(fromFaces urls: [URL], colorEncoding: ColorEncoding = .sRGB) throws -> MTLTexture {
        guard urls.count == 6 else { throw TextureLoaderError.invalidCubemapFaces }
        let faces = try urls.map { try loadTexture(from: $0, colorEncoding: colorEncoding) }
        let size = faces[0].width
        guard faces.allSatisfy({ $0.width == size && $0.height == size && $0.pixelFormat == faces[0].pixelFormat }) else {
            throw TextureLoaderError.invalidCubemapFaces
        }
        let descriptor = MTLTextureDescriptor.textureCubeDescriptor(
            pixelFormat: faces[0].pixelFormat, size: size, mipmapped: false)
        descriptor.usage = [.shaderRead]
        guard let cube = device.makeTexture(descriptor: descriptor),
              let commandBuffer = commandQueue?.makeCommandBuffer(),
              let blit = commandBuffer.makeBlitCommandEncoder() else {
            throw TextureLoaderError.textureCreationFailed
        }
        for (face, texture) in faces.enumerated() {
            blit.copy(
                from: texture, sourceSlice: 0, sourceLevel: 0,
                sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                sourceSize: MTLSize(width: size, height: size, depth: 1),
                to: cube, destinationSlice: face, destinationLevel: 0,
                destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0))
        }
        blit.endEncoding()
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        return cube
    }

    /// Loads an image file into a Metal texture.
    public func loadTexture(from url: URL, colorEncoding: ColorEncoding = .sRGB) throws -> MTLTexture {
        let options: [MTKTextureLoader.Option: Any] = [
            .generateMipmaps: true,
            .SRGB: colorEncoding == .sRGB
        ]
        return try decodedToLinear(try textureLoader.newTexture(URL: url, options: options),
                               colorEncoding: colorEncoding)
    }

    /// Loads a static (file-backed or generated) reference for off-frame preparation into CPU-visible
    /// staging storage. Decode, sRGB handling and mip generation are exactly those of
    /// ``loadTexture(_:)``; only the storage differs, so a blit copy of every slice and level into a
    /// private texture is pixel-identical to the frame-path load. Other sources load as usual.
    func loadStagingTexture(_ reference: TextureReference) throws -> MTLTexture {
        guard case .file(let url) = reference.source else { return try loadTexture(reference) }
        let options: [MTKTextureLoader.Option: Any] = [
            .generateMipmaps: true,
            .SRGB: reference.colorEncoding == .sRGB,
            .textureStorageMode: NSNumber(value: MTLStorageMode.shared.rawValue)
        ]
        return try decodedToLinear(try textureLoader.newTexture(URL: url, options: options),
                                   colorEncoding: reference.colorEncoding)
    }

    /// Loads the texture described by a ``TextureReference``.
    public func loadTexture(_ reference: TextureReference) throws -> MTLTexture {
        switch reference.source {
        case .file(let url):
            return try loadTexture(from: url, colorEncoding: reference.colorEncoding)
        case .generated(let asset):
            guard let texture = createTexture(from: asset, colorEncoding: reference.colorEncoding) else {
                throw TextureLoaderError.textureCreationFailed
            }
            // On the GPU now: a host that can read the bytes back gets their memory back.
            asset.releaseBytesIfReloadable()
            return texture
        case .dynamic(let asset):
            guard let resource = createTexture(
                from: asset,
                snapshot: reference.dynamicFrameSnapshot,
                colorEncoding: reference.colorEncoding
            ) else {
                throw TextureLoaderError.textureCreationFailed
            }
            return resource.texture
        case .animated:
            // Loads the selected frame; the cache stores it under that frame's own reference, so the
            // whole frame set becomes resident as it is first shown and never reloads.
            return try loadTexture(reference.resolvedFrame)
        case .external(let texture):
            // Nothing to load: the host's GPU texture is the texture. A non-Metal handle cannot be
            // sampled by this backend and is reported like any other unloadable source.
            guard let handle = texture as? ExternalTextureHandle else {
                throw TextureLoaderError.textureCreationFailed
            }
            return handle.texture
        }
    }
    
    /// Loads image data into a Metal texture.
    public func loadTexture(from data: Data, name: String? = nil, colorEncoding: ColorEncoding = .sRGB) throws -> MTLTexture {
        let options: [MTKTextureLoader.Option: Any] = [
            .generateMipmaps: true,
            .SRGB: colorEncoding == .sRGB
        ]
        return try decodedToLinear(try textureLoader.newTexture(data: data, options: options),
                               colorEncoding: colorEncoding)
    }

    /// Metal applies the sRGB transfer decode only for `_srgb` pixel formats. `MTKTextureLoader`
    /// honours the `.SRGB` option by *choosing* such a format, but 16-bit sources have no sRGB
    /// counterpart, so it returns gamma-encoded values in a format the sampler reads literally and
    /// shading uses encoded color — visibly brighter and flatter than the same file in the path
    /// tracer, whose atlas decodes explicitly. Those textures are decoded once here, at load, so
    /// both renderers sample the same linear RGB.
    ///
    /// Alpha is data and is never decoded, and `.linear` references (roughness, metalness, packed
    /// ORM, normal maps) are returned untouched. Floating-point results are also left alone: an HDR
    /// source is scene-linear by convention and decoding would clamp its range to one. Decoding an
    /// 8-bit format in place trades sRGB's perceptual spacing for linear steps, but it only happens
    /// when the decoder declined an available `_srgb` format; 16-bit results keep ample precision.
    private func decodedToLinear(_ texture: MTLTexture, colorEncoding: ColorEncoding) throws -> MTLTexture {
        guard colorEncoding == .sRGB,
              !Self.decodesSRGBInHardware(texture.pixelFormat),
              let layout = Self.softwareDecodedLayout(for: texture.pixelFormat),
              let sliceCount = Self.sliceCount(of: texture),
              texture.depth == 1 else {
            return texture
        }
        guard let decoded = decodedCopy(of: texture, layout: layout, sliceCount: sliceCount) else {
            throw TextureLoaderError.textureCreationFailed
        }
        return decoded
    }

    /// Pixel formats whose sampler performs the sRGB transfer decode in hardware. Compressed sRGB
    /// formats belong here too: they are already decoded on sampling and cannot be rewritten on the CPU.
    private static func decodesSRGBInHardware(_ format: MTLPixelFormat) -> Bool {
        switch format {
        case .r8Unorm_srgb, .rg8Unorm_srgb, .rgba8Unorm_srgb, .bgra8Unorm_srgb,
             .bgr10_xr_srgb, .bgra10_xr_srgb,
             .bc1_rgba_srgb, .bc2_rgba_srgb, .bc3_rgba_srgb, .bc7_rgbaUnorm_srgb,
             .astc_4x4_srgb, .astc_5x4_srgb, .astc_5x5_srgb, .astc_6x5_srgb, .astc_6x6_srgb,
             .astc_8x5_srgb, .astc_8x6_srgb, .astc_8x8_srgb, .astc_10x5_srgb, .astc_10x6_srgb,
             .astc_10x8_srgb, .astc_10x10_srgb, .astc_12x10_srgb, .astc_12x12_srgb,
             .etc2_rgb8_srgb, .etc2_rgb8a1_srgb, .eac_rgba8_srgb:
            return true
        default:
            return false
        }
    }

    /// Channel layout of an uncompressed unorm format this loader can rewrite. The trailing channel of
    /// a two- or four-channel format is alpha and is excluded from the decode.
    private struct DecodedLayout {
        let bytesPerChannel: Int
        let channels: Int
        var colorChannels: Int { channels == 1 ? 1 : channels - 1 }
        var bytesPerPixel: Int { bytesPerChannel * channels }
    }

    private static func softwareDecodedLayout(for format: MTLPixelFormat) -> DecodedLayout? {
        switch format {
        case .r8Unorm: return DecodedLayout(bytesPerChannel: 1, channels: 1)
        case .rg8Unorm: return DecodedLayout(bytesPerChannel: 1, channels: 2)
        // Byte order does not matter: every channel but the trailing alpha is color either way.
        case .rgba8Unorm, .bgra8Unorm: return DecodedLayout(bytesPerChannel: 1, channels: 4)
        case .r16Unorm: return DecodedLayout(bytesPerChannel: 2, channels: 1)
        case .rg16Unorm: return DecodedLayout(bytesPerChannel: 2, channels: 2)
        case .rgba16Unorm: return DecodedLayout(bytesPerChannel: 2, channels: 4)
        default: return nil
        }
    }

    private static func sliceCount(of texture: MTLTexture) -> Int? {
        switch texture.textureType {
        case .type2D: return 1
        case .type2DArray: return texture.arrayLength
        case .typeCube: return 6
        case .typeCubeArray: return 6 * texture.arrayLength
        default: return nil
        }
    }

    /// Reads every slice's base level back, decodes its color channels, and uploads them into a new
    /// texture of the same shape, storage and usage.
    private func decodedCopy(of texture: MTLTexture, layout: DecodedLayout, sliceCount: Int) -> MTLTexture? {
        let bytesPerRow = texture.width * layout.bytesPerPixel
        let bytesPerSlice = bytesPerRow * texture.height
        // Cube faces and array slices share one staging buffer; each starts at an aligned offset so a
        // narrow format or an odd size cannot produce a misaligned buffer copy.
        let sliceStride = (bytesPerSlice + 255) & ~255
        guard bytesPerSlice > 0,
              let queue = commandQueue,
              let staging = device.makeBuffer(length: sliceStride * sliceCount, options: .storageModeShared),
              let commandBuffer = queue.makeCommandBuffer(),
              let blit = commandBuffer.makeBlitCommandEncoder() else {
            return nil
        }
        for slice in 0..<sliceCount {
            blit.copy(from: texture, sourceSlice: slice, sourceLevel: 0,
                      sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                      sourceSize: MTLSize(width: texture.width, height: texture.height, depth: 1),
                      to: staging, destinationOffset: sliceStride * slice,
                      destinationBytesPerRow: bytesPerRow, destinationBytesPerImage: bytesPerSlice)
        }
        blit.endEncoding()
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        guard commandBuffer.error == nil else { return nil }

        decodeColorChannels(in: staging, sliceCount: sliceCount, sliceStride: sliceStride,
                            pixelsPerSlice: texture.width * texture.height, layout: layout)

        let descriptor = MTLTextureDescriptor()
        descriptor.textureType = texture.textureType
        descriptor.pixelFormat = texture.pixelFormat
        descriptor.width = texture.width
        descriptor.height = texture.height
        descriptor.arrayLength = texture.arrayLength
        descriptor.mipmapLevelCount = texture.mipmapLevelCount
        // The decoder's own choices are preserved: replacing them here would silently change how the
        // texture is stored and compressed, which is not what this fix is about.
        descriptor.usage = texture.usage.union(.shaderRead)
        descriptor.storageMode = texture.storageMode
        descriptor.cpuCacheMode = texture.cpuCacheMode
        guard let decoded = device.makeTexture(descriptor: descriptor),
              let uploadBuffer = queue.makeCommandBuffer(),
              let upload = uploadBuffer.makeBlitCommandEncoder() else {
            return nil
        }
        decoded.label = texture.label
        // Uploaded through the blit encoder rather than `replace(region:)` so a private-storage
        // decoder result keeps its storage mode.
        for slice in 0..<sliceCount {
            upload.copy(from: staging, sourceOffset: sliceStride * slice,
                        sourceBytesPerRow: bytesPerRow, sourceBytesPerImage: bytesPerSlice,
                        sourceSize: MTLSize(width: texture.width, height: texture.height, depth: 1),
                        to: decoded, destinationSlice: slice, destinationLevel: 0,
                        destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0))
        }
        // Mip levels are regenerated from the decoded base instead of copied, so they average linear
        // color rather than encoded color.
        if decoded.mipmapLevelCount > 1 { upload.generateMipmaps(for: decoded) }
        upload.endEncoding()
        uploadBuffer.commit()
        uploadBuffer.waitUntilCompleted()
        return uploadBuffer.error == nil ? decoded : nil
    }

    private func decodeColorChannels(
        in buffer: MTLBuffer, sliceCount: Int, sliceStride: Int, pixelsPerSlice: Int, layout: DecodedLayout
    ) {
        let raw = UnsafeMutableRawBufferPointer(start: buffer.contents(), count: sliceStride * sliceCount)
        for slice in 0..<sliceCount {
            let sliceOffset = sliceStride * slice
            if layout.bytesPerChannel == 1 {
                let table = SRGBDecodeTable.unorm8
                for pixel in 0..<pixelsPerSlice {
                    let pixelOffset = sliceOffset + pixel * layout.bytesPerPixel
                    for channel in 0..<layout.colorChannels {
                        let offset = pixelOffset + channel
                        raw.storeBytes(of: table[Int(raw.loadUnaligned(fromByteOffset: offset, as: UInt8.self))],
                                       toByteOffset: offset, as: UInt8.self)
                    }
                }
            } else {
                let table = SRGBDecodeTable.unorm16
                for pixel in 0..<pixelsPerSlice {
                    let pixelOffset = sliceOffset + pixel * layout.bytesPerPixel
                    for channel in 0..<layout.colorChannels {
                        let offset = pixelOffset + channel * 2
                        raw.storeBytes(of: table[Int(raw.loadUnaligned(fromByteOffset: offset, as: UInt16.self))],
                                       toByteOffset: offset, as: UInt16.self)
                    }
                }
            }
        }
    }

    /// `ColorEncoding.decodeToLinear` is a pure function of the stored integer, so each format's whole
    /// domain is tabulated once and shared. A 1024x1024 16-bit map would otherwise evaluate three
    /// million transfer curves while loading.
    private enum SRGBDecodeTable {
        static let unorm8: [UInt8] = (0...255).map {
            UInt8((ColorEncoding.sRGB.decodeToLinear(Float($0) / 255) * 255).rounded())
        }
        static let unorm16: [UInt16] = (0...65535).map {
            UInt16((ColorEncoding.sRGB.decodeToLinear(Float($0) / 65535) * 65535).rounded())
        }
    }

    /// Creates a Metal texture from an in-memory texture asset.
    ///
    /// Block-compressed and two-channel assets upload as they are, with the levels they bring (block
    /// formats) or a generated chain (one uncompressed level). A device without BC support gets the
    /// CPU decode as RGBA8 instead. The asset's channel swizzle becomes the texture's swizzle.
    public func createTexture(
        from asset: TextureAsset,
        colorEncoding: ColorEncoding = .sRGB,
        generateMipmaps: Bool = true
    ) -> MTLTexture? {
        guard asset.hasValidStorage else { return nil }
        if asset.pixelFormat.isBlockCompressed, !device.supportsBCTextureCompression {
            return createDecodedTexture(from: asset, colorEncoding: colorEncoding, generateMipmaps: generateMipmaps)
        }
        let suppliedLevels = asset.mipmapLevelCount
        let generatesLevels = suppliedLevels == 1 && !asset.pixelFormat.isBlockCompressed
            && generateMipmaps && commandQueue != nil && max(asset.width, asset.height) > 1
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: metalPixelFormat(for: asset.pixelFormat, colorEncoding: colorEncoding),
            width: asset.width,
            height: asset.height,
            mipmapped: generatesLevels
        )
        if !generatesLevels { descriptor.mipmapLevelCount = suppliedLevels }
        descriptor.usage = [.shaderRead]
        descriptor.storageMode = .shared
        if !asset.channelSwizzle.isIdentity {
            descriptor.swizzle = Self.metalSwizzle(asset.channelSwizzle)
        }

        let made: MTLTexture? = if let heapArena {
            heapArena.makeTexture(descriptor: descriptor)
        } else {
            device.makeTexture(descriptor: descriptor)
        }
        guard let texture = made else { return nil }
        let uploadBytes = preparedUploadBytes(
            asset.bytes,
            pixelFormat: asset.pixelFormat,
            colorEncoding: colorEncoding,
            pixelWidth: asset.width,
            rowCount: asset.height,
            bytesPerRow: asset.bytesPerRow)
        uploadBytes.withUnsafeBytes { raw in
            guard let baseAddress = raw.baseAddress else { return }
            for level in 0..<suppliedLevels {
                texture.replace(
                    region: MTLRegionMake2D(0, 0, asset.levelWidth(level), asset.levelHeight(level)),
                    mipmapLevel: level,
                    withBytes: baseAddress + asset.levelByteOffset(level),
                    bytesPerRow: level == 0 ? asset.bytesPerRow : asset.pixelFormat.bytesPerRow(width: asset.levelWidth(level))
                )
            }
        }
        if generatesLevels {
            encodeMipmaps(for: texture)
        }
        return texture
    }

    /// The CPU decode of a block-compressed asset as RGBA8 (with every supplied level, or a generated
    /// chain), for a device that cannot sample BC formats.
    private func createDecodedTexture(
        from asset: TextureAsset,
        colorEncoding: ColorEncoding,
        generateMipmaps: Bool
    ) -> MTLTexture? {
        var levels: [[UInt8]] = []
        for level in 0..<asset.mipmapLevelCount {
            guard let pixels = TexturePixelDecoding.rgba8(of: asset, level: level) else { return nil }
            levels.append(pixels)
        }
        let decoded = TextureAsset(
            id: asset.id, revision: asset.revision, width: asset.width, height: asset.height,
            pixelFormat: .rgba8Unorm, bytes: levels.flatMap { $0 }, mipmapLevelCount: asset.mipmapLevelCount)
        // BC4/BC5 hold data: never decode them as sRGB.
        let encoding = asset.pixelFormat.channelCount < 4 ? .linear : colorEncoding
        return createTexture(from: decoded, colorEncoding: encoding, generateMipmaps: generateMipmaps)
    }

    /// Whether `texture`, read as a normal map, carries only X and Y (a two-channel format, or a
    /// swizzle that reads blue as zero), so the shader must rebuild Z.
    static func isTwoChannelNormalSource(_ texture: MTLTexture) -> Bool {
        switch texture.pixelFormat {
        case .rg8Unorm, .rg16Unorm, .rg16Float, .rg32Float, .bc5_rgUnorm:
            return true
        default:
            return texture.swizzle.blue == .zero
        }
    }

    static func metalSwizzle(_ swizzle: TextureChannelSwizzle) -> MTLTextureSwizzleChannels {
        func channel(_ source: TextureChannelSource) -> MTLTextureSwizzle {
            switch source {
            case .zero: return .zero
            case .one: return .one
            case .red: return .red
            case .green: return .green
            case .blue: return .blue
            case .alpha: return .alpha
            }
        }
        return MTLTextureSwizzleChannels(red: channel(swizzle.red), green: channel(swizzle.green),
                                         blue: channel(swizzle.blue), alpha: channel(swizzle.alpha))
    }

    struct DynamicTextureResource {
        let texture: MTLTexture
        let revision: UInt64
    }

    struct DynamicTextureUpdateResult {
        let revision: UInt64
        let uploadedByteCount: Int
    }

    /// Creates one persistent 2D/2D-array allocation from an exact retained snapshot (or latest when nil).
    func createTexture(
        from asset: DynamicTextureAsset,
        snapshot: DynamicTextureAsset.FullSnapshot? = nil,
        colorEncoding: ColorEncoding,
        commandBuffer: MTLCommandBuffer? = nil
    ) -> DynamicTextureResource? {
        // Dynamic textures are region-updated in place and mip-generated on the GPU: uncompressed only.
        guard !asset.pixelFormat.isBlockCompressed else { return nil }
        let snapshot = snapshot ?? asset.fullSnapshot()
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: metalPixelFormat(for: asset.pixelFormat, colorEncoding: colorEncoding),
            width: asset.width,
            height: asset.height,
            mipmapped: asset.mipmapped
        )
        if asset.arrayLength > 1 {
            descriptor.textureType = .type2DArray
            descriptor.arrayLength = asset.arrayLength
        }
        descriptor.usage = [.shaderRead, .pixelFormatView]
        descriptor.storageMode = .shared
        guard let texture = device.makeTexture(descriptor: descriptor) else { return nil }

        let uploadBytes = preparedUploadBytes(
            snapshot.bytes,
            pixelFormat: asset.pixelFormat,
            colorEncoding: colorEncoding,
            pixelWidth: asset.width,
            rowCount: asset.height * asset.arrayLength,
            bytesPerRow: asset.bytesPerRow)
        if let commandBuffer {
            if !encodeFullUpload(uploadBytes, to: texture, asset: asset, on: commandBuffer) {
                uploadFull(uploadBytes, to: texture, asset: asset)
            }
        } else {
            uploadFull(uploadBytes, to: texture, asset: asset)
        }
        if asset.mipmapped {
            encodeMipmaps(
                for: texture,
                slices: Set(0..<asset.arrayLength),
                commandBuffer: commandBuffer
            )
        }
        return DynamicTextureResource(texture: texture, revision: snapshot.revision)
    }

    /// Materializes the requested retained snapshot in an existing compatible allocation.
    func updateTexture(
        _ texture: MTLTexture,
        from asset: DynamicTextureAsset,
        after revision: UInt64,
        through snapshot: DynamicTextureAsset.FullSnapshot? = nil,
        colorEncoding: ColorEncoding,
        commandBuffer: MTLCommandBuffer? = nil
    ) -> DynamicTextureUpdateResult {
        let batch = asset.uploadBatch(
            after: revision,
            through: snapshot ?? asset.fullSnapshot()
        )
        guard batch.revision != revision else {
            return DynamicTextureUpdateResult(revision: revision, uploadedByteCount: 0)
        }

        var touchedSlices: Set<Int> = []
        if let fullBytes = batch.fullBytes {
            let uploadBytes = preparedUploadBytes(
                fullBytes,
                pixelFormat: asset.pixelFormat,
                colorEncoding: colorEncoding,
                pixelWidth: asset.width,
                rowCount: asset.height * asset.arrayLength,
                bytesPerRow: asset.bytesPerRow)
            if let commandBuffer {
                if !encodeFullUpload(uploadBytes, to: texture, asset: asset, on: commandBuffer) {
                    uploadFull(uploadBytes, to: texture, asset: asset)
                }
            } else {
                uploadFull(uploadBytes, to: texture, asset: asset)
            }
            touchedSlices = Set(0..<asset.arrayLength)
        } else {
            let uploads = batch.updates.map { update in
                DynamicTextureAsset.Upload(
                    region: update.region,
                    slice: update.slice,
                    bytes: preparedUploadBytes(
                        update.bytes,
                        pixelFormat: asset.pixelFormat,
                        colorEncoding: colorEncoding,
                        pixelWidth: update.region.width,
                        rowCount: update.region.height,
                        bytesPerRow: update.bytesPerRow),
                    bytesPerRow: update.bytesPerRow)
            }
            if let commandBuffer {
                if !encodeUploads(
                    uploads,
                    to: texture,
                    bytesPerPixel: asset.pixelFormat.bytesPerPixel,
                    on: commandBuffer
                ) {
                    for update in uploads { upload(update, to: texture) }
                }
            } else {
                for update in uploads { upload(update, to: texture) }
            }
            for update in uploads {
                touchedSlices.insert(update.slice)
            }
        }
        if asset.mipmapped, !touchedSlices.isEmpty {
            encodeMipmaps(for: texture, slices: touchedSlices, commandBuffer: commandBuffer)
        }
        return DynamicTextureUpdateResult(
            revision: batch.revision,
            uploadedByteCount: batch.uploadedByteCount
        )
    }

    /// Metal has no sRGB half-float pixel format. RGBA8 references keep using hardware sRGB decode,
    /// while half-float color references are decoded once on the CPU before upload so realtime raster
    /// and the path-tracer atlas both sample linear RGB. Alpha is data and is sanitized but never gamma
    /// decoded; `.linear` half-float uploads remain bit-for-bit untouched, including finite HDR values.
    private func preparedUploadBytes(
        _ bytes: [UInt8],
        pixelFormat: TextureAssetPixelFormat,
        colorEncoding: ColorEncoding,
        pixelWidth: Int,
        rowCount: Int,
        bytesPerRow: Int
    ) -> [UInt8] {
        guard pixelFormat == .rgba16Float,
              colorEncoding == .sRGB,
              pixelWidth > 0,
              rowCount > 0,
              bytesPerRow >= pixelWidth * TextureAssetPixelFormat.rgba16Float.bytesPerPixel,
              bytes.count >= bytesPerRow * rowCount else {
            return bytes
        }

        let halfStride = MemoryLayout<Half>.stride
        let pixelStride = TextureAssetPixelFormat.rgba16Float.bytesPerPixel
        var linearBytes = bytes
        linearBytes.withUnsafeMutableBytes { raw in
            for row in 0..<rowCount {
                let rowOffset = row * bytesPerRow
                for column in 0..<pixelWidth {
                    let pixelOffset = rowOffset + column * pixelStride
                    for channel in 0..<4 {
                        let offset = pixelOffset + channel * halfStride
                        let bits = raw.loadUnaligned(fromByteOffset: offset, as: UInt16.self)
                        let encoded = Float(Half(bitPattern: bits))
                        let decoded = channel < 3
                            ? ColorEncoding.sRGB.decodeToLinear(encoded)
                            : encoded
                        let linear = decoded.isFinite
                            ? min(max(decoded, 0), Float(Half.greatestFiniteMagnitude))
                            : 1
                        raw.storeBytes(
                            of: Half(linear).bitPattern,
                            toByteOffset: offset,
                            as: UInt16.self)
                    }
                }
            }
        }
        return linearBytes
    }

    private func uploadFull(
        _ bytes: [UInt8],
        to texture: MTLTexture,
        asset: DynamicTextureAsset
    ) {
        let bytesPerSlice = asset.bytesPerSlice
        bytes.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            for slice in 0..<asset.arrayLength {
                replace(
                    texture: texture,
                    region: MTLRegionMake2D(0, 0, asset.width, asset.height),
                    slice: slice,
                    bytes: base.advanced(by: slice * bytesPerSlice),
                    bytesPerRow: asset.bytesPerRow,
                    bytesPerImage: bytesPerSlice
                )
            }
        }
    }

    private func upload(
        _ update: DynamicTextureAsset.Upload,
        to texture: MTLTexture
    ) {
        update.bytes.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            replace(
                texture: texture,
                region: MTLRegionMake2D(
                    update.region.x, update.region.y, update.region.width, update.region.height),
                slice: update.slice,
                bytes: base,
                bytesPerRow: update.bytesPerRow,
                bytesPerImage: update.bytesPerRow * update.region.height
            )
        }
    }

    private struct StagedTextureUpload {
        let buffer: MTLBuffer
        let bytesPerRow: Int
        let bytesPerImage: Int
        let region: TextureAssetRegion
        let slice: Int
    }

    /// Encodes a complete dynamic texture upload onto the caller's frame command buffer. A retained
    /// staging buffer avoids mutating a shared texture while an older frame may still sample it and
    /// establishes explicit queue order before the following mip-generation encoder and render passes.
    private func encodeFullUpload(
        _ bytes: [UInt8],
        to texture: MTLTexture,
        asset: DynamicTextureAsset,
        on commandBuffer: MTLCommandBuffer
    ) -> Bool {
        let region = TextureAssetRegion(x: 0, y: 0, width: asset.width, height: asset.height)
        let rowAlignment = max(1, device.minimumLinearTextureAlignment(for: texture.pixelFormat))
        var uploads: [StagedTextureUpload] = []
        uploads.reserveCapacity(asset.arrayLength)
        for slice in 0..<asset.arrayLength {
            guard let upload = makeStagedUpload(
                bytes: bytes,
                sourceOffset: slice * asset.bytesPerSlice,
                sourceBytesPerRow: asset.bytesPerRow,
                region: region,
                slice: slice,
                bytesPerPixel: asset.pixelFormat.bytesPerPixel,
                rowAlignment: rowAlignment
            ) else { return false }
            uploads.append(upload)
        }
        return encode(uploads, to: texture, on: commandBuffer)
    }

    /// Encodes only the changed regions/slices. Each staging row is padded to Metal's portable
    /// buffer-to-texture alignment; source rows may be tightly packed or caller-padded.
    private func encodeUploads(
        _ updates: [DynamicTextureAsset.Upload],
        to texture: MTLTexture,
        bytesPerPixel: Int,
        on commandBuffer: MTLCommandBuffer
    ) -> Bool {
        guard !updates.isEmpty else { return true }
        var uploads: [StagedTextureUpload] = []
        uploads.reserveCapacity(updates.count)
        let rowAlignment = max(1, device.minimumLinearTextureAlignment(for: texture.pixelFormat))
        for update in updates {
            guard let upload = makeStagedUpload(
                bytes: update.bytes,
                sourceOffset: 0,
                sourceBytesPerRow: update.bytesPerRow,
                region: update.region,
                slice: update.slice,
                bytesPerPixel: bytesPerPixel,
                rowAlignment: rowAlignment
            ) else { return false }
            uploads.append(upload)
        }
        return encode(uploads, to: texture, on: commandBuffer)
    }

    private func makeStagedUpload(
        bytes: [UInt8],
        sourceOffset: Int,
        sourceBytesPerRow: Int,
        region: TextureAssetRegion,
        slice: Int,
        bytesPerPixel: Int,
        rowAlignment: Int
    ) -> StagedTextureUpload? {
        let tightBytesPerRow = region.width * bytesPerPixel
        let stagedBytesPerRow = ((tightBytesPerRow + rowAlignment - 1) / rowAlignment) * rowAlignment
        let stagedBytesPerImage = stagedBytesPerRow * region.height
        guard sourceOffset >= 0,
              sourceBytesPerRow >= tightBytesPerRow,
              sourceOffset + sourceBytesPerRow * region.height <= bytes.count else { return nil }

        var staging = [UInt8](repeating: 0, count: stagedBytesPerImage)
        bytes.withUnsafeBytes { source in
            staging.withUnsafeMutableBytes { destination in
                guard let sourceBase = source.baseAddress,
                      let destinationBase = destination.baseAddress else { return }
                for row in 0..<region.height {
                    destinationBase.advanced(by: row * stagedBytesPerRow).copyMemory(
                        from: sourceBase.advanced(by: sourceOffset + row * sourceBytesPerRow),
                        byteCount: tightBytesPerRow
                    )
                }
            }
        }
        guard let buffer = staging.withUnsafeBytes({ raw -> MTLBuffer? in
            guard let baseAddress = raw.baseAddress else { return nil }
            return device.makeBuffer(
                bytes: baseAddress,
                length: raw.count,
                options: .storageModeShared
            )
        }) else { return nil }
        return StagedTextureUpload(
            buffer: buffer,
            bytesPerRow: stagedBytesPerRow,
            bytesPerImage: stagedBytesPerImage,
            region: region,
            slice: slice
        )
    }

    private func encode(
        _ uploads: [StagedTextureUpload],
        to texture: MTLTexture,
        on commandBuffer: MTLCommandBuffer
    ) -> Bool {
        guard let blit = commandBuffer.makeBlitCommandEncoder() else { return false }
        for upload in uploads {
            blit.copy(
                from: upload.buffer,
                sourceOffset: 0,
                sourceBytesPerRow: upload.bytesPerRow,
                sourceBytesPerImage: upload.bytesPerImage,
                sourceSize: MTLSize(
                    width: upload.region.width,
                    height: upload.region.height,
                    depth: 1
                ),
                to: texture,
                destinationSlice: upload.slice,
                destinationLevel: 0,
                destinationOrigin: MTLOrigin(x: upload.region.x, y: upload.region.y, z: 0)
            )
        }
        blit.endEncoding()
        return true
    }

    private func replace(
        texture: MTLTexture,
        region: MTLRegion,
        slice: Int,
        bytes: UnsafeRawPointer,
        bytesPerRow: Int,
        bytesPerImage: Int
    ) {
        if texture.textureType == .type2D {
            texture.replace(
                region: region,
                mipmapLevel: 0,
                withBytes: bytes,
                bytesPerRow: bytesPerRow
            )
        } else {
            texture.replace(
                region: region,
                mipmapLevel: 0,
                slice: slice,
                withBytes: bytes,
                bytesPerRow: bytesPerRow,
                bytesPerImage: bytesPerImage
            )
        }
    }
    
    /// Creates an RGBA texture from raw tightly packed bytes.
    public func createTexture(from bytes: UnsafeRawPointer, width: Int, height: Int, pixelFormat: MTLPixelFormat = .rgba8Unorm) -> MTLTexture? {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: pixelFormat,
            width: width,
            height: height,
            mipmapped: true
        )
        descriptor.usage = [.shaderRead]
        
        guard let texture = device.makeTexture(descriptor: descriptor) else { return nil }
        
        let region = MTLRegionMake2D(0, 0, width, height)
        texture.replace(region: region, mipmapLevel: 0, withBytes: bytes, bytesPerRow: width * 4)
        
        // Generate mipmaps if needed (requires a blit encoder, skipping for simplicity or need to handle it)
        // For now, let's assume we might not need mipmaps or we'll handle it later
        
        return texture
    }

    private func metalPixelFormat(
        for pixelFormat: TextureAssetPixelFormat,
        colorEncoding: ColorEncoding
    ) -> MTLPixelFormat {
        switch pixelFormat {
        case .rgba8Unorm:
            return colorEncoding == .sRGB ? .rgba8Unorm_srgb : .rgba8Unorm
        case .rgba16Float:
            return .rgba16Float
        case .rg8Unorm:
            return .rg8Unorm
        case .r8Unorm:
            return .r8Unorm
        case .bc1RGBA:
            return colorEncoding == .sRGB ? .bc1_rgba_srgb : .bc1_rgba
        case .bc2RGBA:
            return colorEncoding == .sRGB ? .bc2_rgba_srgb : .bc2_rgba
        case .bc3RGBA:
            return colorEncoding == .sRGB ? .bc3_rgba_srgb : .bc3_rgba
        case .bc4R:
            return .bc4_rUnorm
        case .bc5RG:
            return .bc5_rgUnorm
        }
    }

    /// Encodes mip generation onto the caller's frame command buffer when one is supplied. Dynamic
    /// textures use this route during renderer preflight so their base-level upload, mip generation,
    /// and sampling render passes are ordered by one command buffer without a CPU/GPU wait. Callers
    /// outside frame submission retain the synchronous private-command-buffer fallback.
    private func encodeMipmaps(
        for texture: MTLTexture,
        slices: Set<Int>? = nil,
        commandBuffer providedCommandBuffer: MTLCommandBuffer? = nil
    ) {
        if let providedCommandBuffer {
            encodeMipmaps(for: texture, slices: slices, on: providedCommandBuffer)
            return
        }
        guard let commandBuffer = commandQueue?.makeCommandBuffer() else { return }
        guard encodeMipmaps(for: texture, slices: slices, on: commandBuffer) else { return }
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
    }

    @discardableResult
    private func encodeMipmaps(
        for texture: MTLTexture,
        slices: Set<Int>?,
        on commandBuffer: MTLCommandBuffer
    ) -> Bool {
        guard let blit = commandBuffer.makeBlitCommandEncoder() else { return false }
        if texture.textureType == .type2D {
            blit.generateMipmaps(for: texture)
        } else {
            let requested = slices ?? Set(0..<texture.arrayLength)
            for slice in requested.sorted() {
                guard let view = texture.makeTextureView(
                    pixelFormat: texture.pixelFormat,
                    textureType: .type2D,
                    levels: 0..<texture.mipmapLevelCount,
                    slices: slice..<(slice + 1)
                ) else { continue }
                blit.generateMipmaps(for: view)
            }
        }
        blit.endEncoding()
        return true
    }
}
