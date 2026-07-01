import CoreGraphics
import ImageIO
import Metal
import XCTest
@testable import AtomicBase

/// Native Metal cubemap asset loading (`TextureLoader.loadCubemap`). Generates asset files on disk and
/// asserts they load into a `.typeCube` texture (the format `MetalRenderer.setEnvironmentCubemap` accepts).
final class CubemapLoaderTests: XCTestCase {
    private lazy var dir: URL = {
        let d = URL(fileURLWithPath: NSTemporaryDirectory()).appendingPathComponent("atomic-cubemap-\(UUID().uuidString)")
        try? FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
        return d
    }()

    override func tearDown() {
        try? FileManager.default.removeItem(at: dir)
        super.tearDown()
    }

    func testLoadCubemapFromSixFaces() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let loader = TextureLoader(device: device)
        let colors: [(CGFloat, CGFloat, CGFloat)] = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1)]
        let urls = try colors.enumerated().map { index, color -> URL in
            let url = dir.appendingPathComponent("face_\(index).png")
            try writeSolidPNG(width: 32, height: 32, rgb: color, to: url)
            return url
        }
        let cube = try loader.loadCubemap(fromFaces: urls)
        XCTAssertEqual(cube.textureType, .typeCube)
        XCTAssertEqual(cube.width, 32)
        XCTAssertEqual(cube.height, 32)
    }

    func testLoadCubemapFromVerticalStrip() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let loader = TextureLoader(device: device)
        let url = dir.appendingPathComponent("strip.png")
        try writeSolidPNG(width: 32, height: 32 * 6, rgb: (0.3, 0.6, 0.9), to: url)  // 1:6 vertical strip
        let cube = try loader.loadCubemap(from: url)
        XCTAssertEqual(cube.textureType, .typeCube)
        XCTAssertEqual(cube.width, 32)
    }

    func testNonCubemapImageThrows() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let loader = TextureLoader(device: device)
        let url = dir.appendingPathComponent("square.png")
        try writeSolidPNG(width: 32, height: 32, rgb: (0.5, 0.5, 0.5), to: url)  // 1:1 — not a cube layout
        XCTAssertThrowsError(try loader.loadCubemap(from: url)) { error in
            guard case TextureLoaderError.notACubemap = error else {
                return XCTFail("expected .notACubemap, got \(error)")
            }
        }
    }

    func testWrongFaceCountThrows() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let loader = TextureLoader(device: device)
        let url = dir.appendingPathComponent("one.png")
        try writeSolidPNG(width: 16, height: 16, rgb: (1, 1, 1), to: url)
        XCTAssertThrowsError(try loader.loadCubemap(fromFaces: [url])) { error in
            guard case TextureLoaderError.invalidCubemapFaces = error else {
                return XCTFail("expected .invalidCubemapFaces, got \(error)")
            }
        }
    }

    private func writeSolidPNG(width: Int, height: Int, rgb: (CGFloat, CGFloat, CGFloat), to url: URL) throws {
        let cs = CGColorSpaceCreateDeviceRGB()
        let ctx = try XCTUnwrap(CGContext(data: nil, width: width, height: height, bitsPerComponent: 8,
                                          bytesPerRow: width * 4, space: cs,
                                          bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
        ctx.setFillColor(red: rgb.0, green: rgb.1, blue: rgb.2, alpha: 1)
        ctx.fill(CGRect(x: 0, y: 0, width: width, height: height))
        let image = try XCTUnwrap(ctx.makeImage())
        let dest = try XCTUnwrap(CGImageDestinationCreateWithURL(url as CFURL, "public.png" as CFString, 1, nil))
        CGImageDestinationAddImage(dest, image, nil)
        XCTAssertTrue(CGImageDestinationFinalize(dest))
    }
}
