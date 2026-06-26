import Testing
import Foundation
import CoreGraphics
import ImageIO
import AtomicBase
@testable import AtomicEditor

@Suite("Rendered Image PNG Encoder")
struct RenderedImagePNGEncoderTests {
    @Test("Encodes a rendered image into decodable PNG data of matching size")
    func encodesRenderedImageIntoDecodablePNG() throws {
        let width = 3
        let height = 2
        var pixels = [UInt8]()
        // Distinct opaque colors per pixel so a flip/byte-order bug would show.
        for i in 0..<(width * height) {
            pixels.append(contentsOf: [UInt8((i * 30) % 256), UInt8((i * 50) % 256), UInt8((i * 70) % 256), 255])
        }
        let image = RenderedImage(width: width, height: height, rgba8Pixels: pixels)

        let data = try #require(RenderedImagePNGEncoder.pngData(from: image))
        #expect(!data.isEmpty)

        let source = try #require(CGImageSourceCreateWithData(data as CFData, nil))
        let decoded = try #require(CGImageSourceCreateImageAtIndex(source, 0, nil))
        #expect(decoded.width == width)
        #expect(decoded.height == height)
    }

    @Test("Rejects malformed image dimensions")
    func rejectsMalformedImageDimensions() {
        // Pixel buffer does not match width*height*4.
        let mismatched = RenderedImage(width: 4, height: 4, rgba8Pixels: [0, 0, 0, 255])
        #expect(RenderedImagePNGEncoder.pngData(from: mismatched) == nil)

        let empty = RenderedImage(width: 0, height: 0, rgba8Pixels: [])
        #expect(RenderedImagePNGEncoder.pngData(from: empty) == nil)
    }
}
