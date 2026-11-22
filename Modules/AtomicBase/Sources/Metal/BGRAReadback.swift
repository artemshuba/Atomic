import Accelerate

/// Readback helpers shared by the still paths.
enum BGRAReadback {
    /// Swaps red and blue in tightly packed 8-bit four-channel `pixels`, `width` × `height`: a BGRA
    /// render target's bytes to the RGBA hosts get. vImage keeps it fast in debug builds, where a
    /// per-pixel Swift loop costs tens of milliseconds a megapixel.
    static func swapRedAndBlue(_ pixels: inout [UInt8], width: Int, height: Int) {
        pixels.withUnsafeMutableBytes { bytes in
            guard let base = bytes.baseAddress, width > 0, height > 0 else { return }
            var buffer = vImage_Buffer(data: base, height: vImagePixelCount(height),
                                       width: vImagePixelCount(width), rowBytes: width * 4)
            let order: [UInt8] = [2, 1, 0, 3]
            _ = vImagePermuteChannels_ARGB8888(&buffer, &buffer, order, vImage_Flags(kvImageNoFlags))
        }
    }
}
