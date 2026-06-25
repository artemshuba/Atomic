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
        asset.bytes.withUnsafeBytes { raw in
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
        }
    }

    private func encodeMipmaps(for texture: MTLTexture) {
        guard let commandBuffer = commandQueue?.makeCommandBuffer(),
              let blit = commandBuffer.makeBlitCommandEncoder() else {
            return
        }
        blit.generateMipmaps(for: texture)
        blit.endEncoding()
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
    }
}
