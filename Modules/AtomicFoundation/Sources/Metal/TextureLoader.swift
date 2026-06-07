//
//  TextureLoader.swift
//  AtomicFoundation
//
//  Created by Artem Shuba on 25/11/2025.
//

import Foundation
import MetalKit

public class TextureLoader {
    private let device: MTLDevice
    private let textureLoader: MTKTextureLoader
    
    public init(device: MTLDevice) {
        self.device = device
        self.textureLoader = MTKTextureLoader(device: device)
    }
    
    public func loadTexture(from url: URL, colorEncoding: ColorEncoding = .sRGB) throws -> MTLTexture {
        let options: [MTKTextureLoader.Option: Any] = [
            .generateMipmaps: true,
            .SRGB: colorEncoding == .sRGB
        ]
        return try textureLoader.newTexture(URL: url, options: options)
    }
    
    public func loadTexture(from data: Data, name: String? = nil, colorEncoding: ColorEncoding = .sRGB) throws -> MTLTexture {
        let options: [MTKTextureLoader.Option: Any] = [
            .generateMipmaps: true,
            .SRGB: colorEncoding == .sRGB
        ]
        return try textureLoader.newTexture(data: data, options: options)
    }
    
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
}
