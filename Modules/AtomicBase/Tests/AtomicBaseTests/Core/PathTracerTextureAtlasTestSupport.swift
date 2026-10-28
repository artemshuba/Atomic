import Metal
import XCTest
@testable import AtomicBase

/// Page-aware readback for the multi-page path-tracer material texture atlas, shared by its suites.
///
/// A region names the page its tile lives on, and each page has its own storage format, so a test
/// that wants "the linear value the shader sees at this texel" must route through the page and decode
/// its bytes the way the sampler does — sRGB EOTF for the sRGB page, `/255` for the linear page, a
/// widening for the half page.
extension MetalPathTracerTextureAtlasFrame {
    /// The region table exactly as the kernel indexes it (always at least one entry).
    var regionTable: [GPUPathTracerTextureRegion] {
        let count = max(regionCount, 1)
        let raw = regionsBuffer.contents().bindMemory(to: GPUPathTracerTextureRegion.self, capacity: count)
        return Array(UnsafeBufferPointer(start: raw, count: count))
    }

    /// The page texture holding `region`'s tile.
    func texture(for region: GPUPathTracerTextureRegion) -> MTLTexture {
        texture(for: Self.page(of: region))
    }

    /// Top-left interior texel of `region` on its page (the border ring sits one texel outside it).
    func origin(of region: GPUPathTracerTextureRegion) -> (x: Int, y: Int) {
        let texture = texture(for: region)
        return (
            Int((region.originAndScale.x * Float(texture.width)).rounded()),
            Int((region.originAndScale.y * Float(texture.height)).rounded())
        )
    }

    /// `region`'s interior texel at the local offset `(dx, dy)` (negative offsets reach the border ring),
    /// decoded to the linear RGBA the sampler would return.
    func linearTexel(of region: GPUPathTracerTextureRegion, dx: Int = 0, dy: Int = 0) -> SIMD4<Float> {
        let origin = origin(of: region)
        return linearTexel(page: Self.page(of: region), x: origin.x + dx, y: origin.y + dy)
    }

    /// One texel of a page, read back and decoded to linear floats regardless of the page's format.
    func linearTexel(page: MetalPathTracerTextureAtlasPage, x: Int, y: Int) -> SIMD4<Float> {
        let texture = texture(for: page)
        let bytesPerTexel = page.bytesPerTexel
        var bytes = [UInt8](repeating: 0, count: bytesPerTexel)
        bytes.withUnsafeMutableBytes { raw in
            texture.getBytes(
                raw.baseAddress!,
                bytesPerRow: bytesPerTexel,
                from: MTLRegionMake2D(x, y, 1, 1),
                mipmapLevel: 0
            )
        }
        return Self.decodeTexel(bytes, page: page)
    }

    static func decodeTexel(_ bytes: [UInt8], page: MetalPathTracerTextureAtlasPage) -> SIMD4<Float> {
        switch page {
        case .srgb8:
            return SIMD4<Float>(
                ColorEncoding.sRGB.decodeToLinear(Float(bytes[0]) / 255),
                ColorEncoding.sRGB.decodeToLinear(Float(bytes[1]) / 255),
                ColorEncoding.sRGB.decodeToLinear(Float(bytes[2]) / 255),
                Float(bytes[3]) / 255
            )
        case .linear8:
            return SIMD4<Float>(
                Float(bytes[0]) / 255, Float(bytes[1]) / 255, Float(bytes[2]) / 255, Float(bytes[3]) / 255
            )
        case .half:
            return bytes.withUnsafeBytes { raw in
                SIMD4<Float>(
                    Float(raw.loadUnaligned(fromByteOffset: 0, as: Float16.self)),
                    Float(raw.loadUnaligned(fromByteOffset: 2, as: Float16.self)),
                    Float(raw.loadUnaligned(fromByteOffset: 4, as: Float16.self)),
                    Float(raw.loadUnaligned(fromByteOffset: 6, as: Float16.self))
                )
            }
        }
    }
}

func isValidAtlasRegion(_ region: GPUPathTracerTextureRegion) -> Bool {
    region.originAndScale.z > 0 && region.originAndScale.w > 0
}
