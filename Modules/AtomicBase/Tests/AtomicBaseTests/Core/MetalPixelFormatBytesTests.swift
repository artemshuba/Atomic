import Metal
import XCTest
@testable import AtomicBase

final class MetalPixelFormatBytesTests: XCTestCase {
    func testKnownFormats() {
        XCTAssertEqual(MetalPixelFormatBytes.bytesPerPixel(for: .r8Unorm), 1)
        XCTAssertEqual(MetalPixelFormatBytes.bytesPerPixel(for: .r16Float), 2)
        XCTAssertEqual(MetalPixelFormatBytes.bytesPerPixel(for: .bgra8Unorm), 4)
        XCTAssertEqual(MetalPixelFormatBytes.bytesPerPixel(for: .rgba16Float), 8)
        XCTAssertEqual(MetalPixelFormatBytes.bytesPerPixel(for: .rgba32Float), 16)
        XCTAssertEqual(MetalPixelFormatBytes.bytesPerPixel(for: .depth32Float), 4)
    }

    func testUnknownFormatIsNil() {
        XCTAssertNil(MetalPixelFormatBytes.bytesPerPixel(for: .invalid))
    }

    func testRawValueBridge() {
        XCTAssertEqual(MetalPixelFormatBytes.bytesPerPixel(forRawValue: UInt(MTLPixelFormat.rgba16Float.rawValue)), 8)
        XCTAssertNil(MetalPixelFormatBytes.bytesPerPixel(forRawValue: 0))
    }
}
