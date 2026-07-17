//
//  MetalPixelFormatBytes.swift
//  AtomicBase
//
//  Created by Artem Shuba on 17/07/2025.
//

import Metal

/// Bytes-per-pixel for the Metal pixel formats the render graph's transient targets use, for
/// read-only memory accounting. Returns `nil` for an unmapped format so accounting reports `partial`
/// rather than silently undercounting. Covers a single mip / sample only (the graph's transients are
/// mip 1 / sample 1); it is not a general texture sizing utility.
enum MetalPixelFormatBytes {
    static func bytesPerPixel(for format: MTLPixelFormat) -> Int? {
        switch format {
        // 1 byte
        case .r8Unorm, .r8Snorm, .r8Uint, .r8Sint, .a8Unorm, .stencil8:
            return 1
        // 2 bytes
        case .r16Float, .r16Unorm, .r16Snorm, .r16Uint, .r16Sint,
             .rg8Unorm, .rg8Snorm, .rg8Uint, .rg8Sint, .depth16Unorm:
            return 2
        // 4 bytes
        case .r32Float, .r32Uint, .r32Sint,
             .rg16Float, .rg16Unorm, .rg16Snorm, .rg16Uint, .rg16Sint,
             .rgba8Unorm, .rgba8Unorm_srgb, .rgba8Snorm, .rgba8Uint, .rgba8Sint,
             .bgra8Unorm, .bgra8Unorm_srgb,
             .rgb10a2Unorm, .rgb10a2Uint, .rg11b10Float, .rgb9e5Float,
             .depth32Float:
            return 4
        // 5 bytes (packed depth+stencil)
        case .depth32Float_stencil8:
            return 5
        // 8 bytes
        case .rg32Float, .rg32Uint, .rg32Sint,
             .rgba16Float, .rgba16Unorm, .rgba16Snorm, .rgba16Uint, .rgba16Sint:
            return 8
        // 16 bytes
        case .rgba32Float, .rgba32Uint, .rgba32Sint:
            return 16
        default:
            return nil
        }
    }

    /// Convenience over the raw `MTLPixelFormat.rawValue` token stored in a render-graph descriptor.
    static func bytesPerPixel(forRawValue raw: UInt) -> Int? {
        MTLPixelFormat(rawValue: raw).flatMap { bytesPerPixel(for: $0) }
    }
}
