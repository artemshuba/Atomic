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
    case textureCreationFailed
    /// A file could not be interpreted as a 6-face cubemap (native cube container or 1:6 vertical strip).
    case notACubemap(URL)
    /// `loadCubemap(fromFaces:)` was given other than 6 same-size, same-format faces.
    case invalidCubemapFaces
}

/// Utility for loading file-backed and generated textures into Metal textures.
public class TextureLoader {
    private let device: MTLDevice
    private let textureLoader: MTKTextureLoader
    private let commandQueue: MTLCommandQueue?

    /// Creates a texture loader for a Metal device.
    public init(device: MTLDevice) {
        self.device = device
        self.textureLoader = MTKTextureLoader(device: device)
        self.commandQueue = device.makeCommandQueue()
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
        let maxValue: Float = 65504 // Float16.greatestFiniteMagnitude
        var halfPixels = [Float16](repeating: 0, count: componentCount)
        for i in 0..<componentCount {
            let v = floatPixels[i]
            halfPixels[i] = Float16(v.isFinite ? min(max(v, 0), maxValue) : maxValue)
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
                            bytesPerRow: width * 4 * MemoryLayout<Float16>.size)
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
            return texture
        }
        // Otherwise interpret a 1:6 vertical strip image as the six cube faces.
        var cubeOptions = baseOptions
        cubeOptions[.cubeLayout] = MTKTextureLoader.CubeLayout.vertical
        guard let texture = try? textureLoader.newTexture(URL: url, options: cubeOptions),
              texture.textureType == .typeCube else {
            throw TextureLoaderError.notACubemap(url)
        }
        return texture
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
        return try textureLoader.newTexture(URL: url, options: options)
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
        }
    }
    
    /// Loads image data into a Metal texture.
    public func loadTexture(from data: Data, name: String? = nil, colorEncoding: ColorEncoding = .sRGB) throws -> MTLTexture {
        let options: [MTKTextureLoader.Option: Any] = [
            .generateMipmaps: true,
            .SRGB: colorEncoding == .sRGB
        ]
        return try textureLoader.newTexture(data: data, options: options)
    }

    /// Creates a Metal texture from an in-memory texture asset.
    public func createTexture(
        from asset: TextureAsset,
        colorEncoding: ColorEncoding = .sRGB,
        generateMipmaps: Bool = true
    ) -> MTLTexture? {
        guard asset.hasValidStorage else { return nil }
        let mipmapped = generateMipmaps && commandQueue != nil && max(asset.width, asset.height) > 1
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: metalPixelFormat(for: asset.pixelFormat, colorEncoding: colorEncoding),
            width: asset.width,
            height: asset.height,
            mipmapped: mipmapped
        )
        descriptor.usage = [.shaderRead]
        descriptor.storageMode = .shared

        guard let texture = device.makeTexture(descriptor: descriptor) else { return nil }
        let uploadBytes = preparedUploadBytes(
            asset.bytes,
            pixelFormat: asset.pixelFormat,
            colorEncoding: colorEncoding,
            pixelWidth: asset.width,
            rowCount: asset.height,
            bytesPerRow: asset.bytesPerRow)
        uploadBytes.withUnsafeBytes { raw in
            guard let baseAddress = raw.baseAddress else { return }
            texture.replace(
                region: MTLRegionMake2D(0, 0, asset.width, asset.height),
                mipmapLevel: 0,
                withBytes: baseAddress,
                bytesPerRow: asset.bytesPerRow
            )
        }
        if mipmapped {
            encodeMipmaps(for: texture)
        }
        return texture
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

        let halfStride = MemoryLayout<Float16>.stride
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
                        let encoded = Float(Float16(bitPattern: bits))
                        let decoded = channel < 3
                            ? ColorEncoding.sRGB.decodeToLinear(encoded)
                            : encoded
                        let linear = decoded.isFinite
                            ? min(max(decoded, 0), Float(Float16.greatestFiniteMagnitude))
                            : 1
                        raw.storeBytes(
                            of: Float16(linear).bitPattern,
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
