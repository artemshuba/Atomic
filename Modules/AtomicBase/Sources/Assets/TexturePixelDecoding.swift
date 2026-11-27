import Foundation

/// CPU decode of ``TextureAsset`` pixels to RGBA8, for consumers that cannot sample the stored format:
/// the path tracer's 8-bit atlas pages, and the raster upload on a device without BC support.
///
/// Block formats decode as Direct3D defines them (BC1's three-colour mode with transparent black when
/// `color0 <= color1`; BC2/BC3 colour always in four-colour mode); channels a format does not store
/// read as Metal samples them (green and blue 0, alpha 255).
enum TexturePixelDecoding {
    /// Level `level` of `asset` as tightly packed RGBA8 (`levelWidth × levelHeight × 4` bytes), with the
    /// asset's channel swizzle applied when `applyingSwizzle`. Nil for RGBA16F or invalid storage.
    static func rgba8(of asset: TextureAsset, level: Int = 0, applyingSwizzle: Bool = true) -> [UInt8]? {
        guard asset.hasValidStorage, level >= 0, level < asset.mipmapLevelCount else { return nil }
        let width = asset.levelWidth(level)
        let height = asset.levelHeight(level)
        let offset = asset.levelByteOffset(level)
        let rowStride = level == 0 ? asset.bytesPerRow : asset.pixelFormat.bytesPerRow(width: width)
        var out: [UInt8]
        switch asset.pixelFormat {
        case .rgba16Float:
            return nil
        case .rgba8Unorm:
            out = [UInt8](repeating: 0, count: width * height * 4)
            for y in 0..<height {
                let source = offset + y * rowStride
                out.replaceSubrange(y * width * 4..<(y + 1) * width * 4, with: asset.bytes[source..<source + width * 4])
            }
        case .rg8Unorm:
            out = [UInt8](repeating: 0, count: width * height * 4)
            for y in 0..<height {
                for x in 0..<width {
                    let source = offset + y * rowStride + x * 2
                    let target = (y * width + x) * 4
                    out[target] = asset.bytes[source]
                    out[target + 1] = asset.bytes[source + 1]
                    out[target + 3] = 255
                }
            }
        case .r8Unorm:
            out = [UInt8](repeating: 0, count: width * height * 4)
            for y in 0..<height {
                for x in 0..<width {
                    let target = (y * width + x) * 4
                    out[target] = asset.bytes[offset + y * rowStride + x]
                    out[target + 3] = 255
                }
            }
        case .bc1RGBA, .bc2RGBA, .bc3RGBA, .bc4R, .bc5RG:
            out = decodeBlocks(asset.bytes, offset: offset, rowStride: rowStride, width: width, height: height,
                               format: asset.pixelFormat)
        }
        if applyingSwizzle, !asset.channelSwizzle.isIdentity {
            applySwizzle(asset.channelSwizzle, to: &out)
        }
        return out
    }

    static func applySwizzle(_ swizzle: TextureChannelSwizzle, to pixels: inout [UInt8]) {
        pixels.withUnsafeMutableBufferPointer { buffer in
            var index = 0
            while index + 3 < buffer.count {
                let texel = SIMD4<UInt16>(UInt16(buffer[index]), UInt16(buffer[index + 1]),
                                          UInt16(buffer[index + 2]), UInt16(buffer[index + 3]))
                let mapped = swizzle.apply(texel, one: 255)
                buffer[index] = UInt8(mapped.x)
                buffer[index + 1] = UInt8(mapped.y)
                buffer[index + 2] = UInt8(mapped.z)
                buffer[index + 3] = UInt8(mapped.w)
                index += 4
            }
        }
    }

    // MARK: - Blocks

    private static func decodeBlocks(_ bytes: [UInt8], offset: Int, rowStride: Int, width: Int, height: Int,
                                     format: TextureAssetPixelFormat) -> [UInt8] {
        var out = [UInt8](repeating: 0, count: width * height * 4)
        let blockBytes = format.bytesPerBlock
        var block = [UInt8](repeating: 0, count: 64)
        bytes.withUnsafeBufferPointer { source in
            for blockY in 0..<((height + 3) / 4) {
                for blockX in 0..<((width + 3) / 4) {
                    let start = offset + blockY * rowStride + blockX * blockBytes
                    decodeBlock(source, at: start, format: format, into: &block)
                    for row in 0..<4 where blockY * 4 + row < height {
                        for column in 0..<4 where blockX * 4 + column < width {
                            let target = ((blockY * 4 + row) * width + blockX * 4 + column) * 4
                            let texel = (row * 4 + column) * 4
                            out[target] = block[texel]
                            out[target + 1] = block[texel + 1]
                            out[target + 2] = block[texel + 2]
                            out[target + 3] = block[texel + 3]
                        }
                    }
                }
            }
        }
        return out
    }

    /// Decodes one block into 16 RGBA8 texels (row-major).
    private static func decodeBlock(_ source: UnsafeBufferPointer<UInt8>, at start: Int,
                                    format: TextureAssetPixelFormat, into block: inout [UInt8]) {
        switch format {
        case .bc1RGBA:
            decodeColor(source, at: start, allowsThreeColorMode: true, into: &block)
        case .bc2RGBA:
            decodeColor(source, at: start + 8, allowsThreeColorMode: false, into: &block)
            for texel in 0..<16 {
                let nibble = (source[start + texel / 2] >> ((texel % 2) * 4)) & 0x0F
                block[texel * 4 + 3] = nibble * 17
            }
        case .bc3RGBA:
            decodeColor(source, at: start + 8, allowsThreeColorMode: false, into: &block)
            decodeChannel(source, at: start, channel: 3, into: &block)
        case .bc4R:
            for texel in 0..<16 { block[texel * 4 + 1] = 0; block[texel * 4 + 2] = 0; block[texel * 4 + 3] = 255 }
            decodeChannel(source, at: start, channel: 0, into: &block)
        case .bc5RG:
            for texel in 0..<16 { block[texel * 4 + 2] = 0; block[texel * 4 + 3] = 255 }
            decodeChannel(source, at: start, channel: 0, into: &block)
            decodeChannel(source, at: start + 8, channel: 1, into: &block)
        case .rgba8Unorm, .rgba16Float, .rg8Unorm, .r8Unorm:
            break
        }
    }

    private static func decodeColor(_ source: UnsafeBufferPointer<UInt8>, at start: Int,
                                    allowsThreeColorMode: Bool, into block: inout [UInt8]) {
        let color0 = UInt16(source[start]) | UInt16(source[start + 1]) << 8
        let color1 = UInt16(source[start + 2]) | UInt16(source[start + 3]) << 8
        let c0 = expand565(color0), c1 = expand565(color1)
        let threeColor = allowsThreeColorMode && color0 <= color1
        let c2 = threeColor ? (c0 &+ c1) / 2 : (c0 &* 2 &+ c1) / 3
        let c3 = threeColor ? SIMD4<Int>(0, 0, 0, 0) : (c0 &+ c1 &* 2) / 3
        let indices = UInt32(source[start + 4]) | UInt32(source[start + 5]) << 8
            | UInt32(source[start + 6]) << 16 | UInt32(source[start + 7]) << 24
        for texel in 0..<16 {
            let color: SIMD4<Int>
            switch (indices >> (texel * 2)) & 3 {
            case 0: color = c0
            case 1: color = c1
            case 2: color = c2
            default: color = c3
            }
            block[texel * 4] = UInt8(color.x)
            block[texel * 4 + 1] = UInt8(color.y)
            block[texel * 4 + 2] = UInt8(color.z)
            block[texel * 4 + 3] = UInt8(color.w)
        }
    }

    /// A BC4-style channel block (two endpoints and 3-bit indices) into `channel` of every texel.
    private static func decodeChannel(_ source: UnsafeBufferPointer<UInt8>, at start: Int, channel: Int,
                                      into block: inout [UInt8]) {
        let a0 = Int(source[start]), a1 = Int(source[start + 1])
        func value(_ index: Int) -> Int {
            switch index {
            case 0: return a0
            case 1: return a1
            default:
                if a0 > a1 { return ((8 - index) * a0 + (index - 1) * a1) / 7 }
                if index == 6 { return 0 }
                if index == 7 { return 255 }
                return ((6 - index) * a0 + (index - 1) * a1) / 5
            }
        }
        var bits: UInt64 = 0
        for byte in 0..<6 { bits |= UInt64(source[start + 2 + byte]) << (8 * byte) }
        for texel in 0..<16 {
            block[texel * 4 + channel] = UInt8(value(Int((bits >> (3 * texel)) & 7)))
        }
    }

    private static func expand565(_ value: UInt16) -> SIMD4<Int> {
        let r = Int(value >> 11) & 31, g = Int(value >> 5) & 63, b = Int(value) & 31
        return SIMD4<Int>(r << 3 | r >> 2, g << 2 | g >> 4, b << 3 | b >> 2, 255)
    }
}
