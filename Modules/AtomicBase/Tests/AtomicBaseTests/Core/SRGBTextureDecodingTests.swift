import CoreGraphics
import ImageIO
import Metal
import UniformTypeIdentifiers
import XCTest
@testable import AtomicBase

/// `TextureLoader` must hand the shader linear RGB for every `.sRGB` reference, whatever pixel format
/// the decoder picks. Metal only decodes in hardware for `_srgb` formats; 16-bit sources have no such
/// format, so an unconverted 16-bit upload silently feeds gamma-encoded values into shading.
final class SRGBTextureDecodingTests: XCTestCase {
    private lazy var dir: URL = {
        let d = URL(fileURLWithPath: NSTemporaryDirectory()).appendingPathComponent("atomic-srgb-\(UUID().uuidString)")
        try? FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
        return d
    }()

    override func tearDown() {
        try? FileManager.default.removeItem(at: dir)
        super.tearDown()
    }

    /// The encoded channel values written into the fixtures, spanning the sRGB curve's linear toe and
    /// its power segment.
    private static let encoded: (r: Double, g: Double, b: Double) = (0.5, 0.02, 0.9)

    func testSixteenBitSRGBFileDecodesToLinear() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let loader = TextureLoader(device: device)
        let url = dir.appendingPathComponent("wood16.png")
        try writeSolidPNG(bitsPerComponent: 16, rgb: Self.encoded, to: url)

        let texture = try loader.loadTexture(from: url, colorEncoding: .sRGB)
        assertSampledLinear(texture, device: device, source: "16-bit")
    }

    func testEightBitSRGBFileStillDecodesToLinear() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let loader = TextureLoader(device: device)
        let url = dir.appendingPathComponent("wood8.png")
        try writeSolidPNG(bitsPerComponent: 8, rgb: Self.encoded, to: url)

        let texture = try loader.loadTexture(from: url, colorEncoding: .sRGB)
        assertSampledLinear(texture, device: device, source: "8-bit", tolerance: 0.005)
    }

    func testSixteenBitLinearFileIsNotDecoded() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let loader = TextureLoader(device: device)
        let url = dir.appendingPathComponent("data16.png")
        try writeSolidPNG(bitsPerComponent: 16, rgb: Self.encoded, to: url)

        // A `.linear` reference is data (roughness, metalness, packed ORM): it must survive untouched.
        let texture = try loader.loadTexture(from: url, colorEncoding: .linear)
        let sampled = sampledRGB(texture, device: device)
        XCTAssertEqual(Double(sampled.0), Self.encoded.r, accuracy: 0.001, "linear red must not be decoded")
        XCTAssertEqual(Double(sampled.1), Self.encoded.g, accuracy: 0.001, "linear green must not be decoded")
        XCTAssertEqual(Double(sampled.2), Self.encoded.b, accuracy: 0.001, "linear blue must not be decoded")
    }

    func testSixteenBitSRGBCubemapStripDecodesToLinear() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let loader = TextureLoader(device: device)
        let url = dir.appendingPathComponent("sky16.png")
        try writeSolidPNG(bitsPerComponent: 16, rgb: Self.encoded, to: url, width: 8, height: 8 * 6)

        let cube = try loader.loadCubemap(from: url, colorEncoding: .sRGB)
        XCTAssertEqual(cube.textureType, .typeCube)
        assertSampledLinear(cube, device: device, source: "16-bit cube")
    }

    func testRequiredConversionFailureIsReportedForFileDataReferenceAndCube() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let loader = TextureLoader(device: device, conversionQueue: nil)
        let url = dir.appendingPathComponent("conversion-failure16.png")
        try writeSolidPNG(bitsPerComponent: 16, rgb: Self.encoded, to: url)
        let data = try Data(contentsOf: url)
        for load: () throws -> MTLTexture in [
            { try loader.loadTexture(from: url, colorEncoding: .sRGB) },
            { try loader.loadTexture(from: data, colorEncoding: .sRGB) },
            { try loader.loadTexture(.file(url, colorEncoding: .sRGB)) }
        ] {
            XCTAssertThrowsError(try load()) { error in
                guard case TextureLoaderError.textureCreationFailed = error else {
                    return XCTFail("Unexpected conversion failure: \(error)")
                }
            }
        }
        let cube = dir.appendingPathComponent("conversion-failure-cube16.png")
        try writeSolidPNG(bitsPerComponent: 16, rgb: Self.encoded, to: cube, width: 8, height: 48)
        XCTAssertThrowsError(try loader.loadCubemap(from: cube)) { error in
            guard case TextureLoaderError.textureCreationFailed = error else {
                return XCTFail("Unexpected cubemap conversion failure: \(error)")
            }
        }
    }

    func testNoConversionDoesNotRequireTheConversionQueue() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let loader = TextureLoader(device: device, conversionQueue: nil)
        let linear = dir.appendingPathComponent("linear16.png")
        try writeSolidPNG(bitsPerComponent: 16, rgb: Self.encoded, to: linear)
        XCTAssertNoThrow(try loader.loadTexture(from: linear, colorEncoding: .linear))
        let srgb = dir.appendingPathComponent("hardware-srgb8.png")
        try writeSolidPNG(bitsPerComponent: 8, rgb: Self.encoded, to: srgb)
        let texture = try loader.loadTexture(from: srgb, colorEncoding: .sRGB)
        assertSampledLinear(texture, device: device, source: "hardware decode without conversion queue", tolerance: 0.005)
    }

    // MARK: - Assertions

    private func assertSampledLinear(
        _ texture: MTLTexture, device: MTLDevice, source: String, tolerance: Double = 0.001,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        let sampled = sampledRGB(texture, device: device)
        let expected = (ColorEncoding.sRGB.decodeToLinear(Float(Self.encoded.r)),
                        ColorEncoding.sRGB.decodeToLinear(Float(Self.encoded.g)),
                        ColorEncoding.sRGB.decodeToLinear(Float(Self.encoded.b)))
        XCTAssertEqual(Double(sampled.0), Double(expected.0), accuracy: tolerance,
                       "\(source) red sampled as \(sampled.0), expected linear \(expected.0) (format \(texture.pixelFormat))",
                       file: file, line: line)
        XCTAssertEqual(Double(sampled.1), Double(expected.1), accuracy: tolerance,
                       "\(source) green sampled as \(sampled.1), expected linear \(expected.1) (format \(texture.pixelFormat))",
                       file: file, line: line)
        XCTAssertEqual(Double(sampled.2), Double(expected.2), accuracy: tolerance,
                       "\(source) blue sampled as \(sampled.2), expected linear \(expected.2) (format \(texture.pixelFormat))",
                       file: file, line: line)
    }

    /// The value a shader receives from `sample()`: stored bytes, plus the hardware sRGB decode that
    /// only `_srgb` pixel formats perform.
    private func sampledRGB(_ texture: MTLTexture, device: MTLDevice) -> (Float, Float, Float) {
        let stored = storedRGB(texture, device: device)
        guard isSRGBFormat(texture.pixelFormat) else { return stored }
        return (ColorEncoding.sRGB.decodeToLinear(stored.0),
                ColorEncoding.sRGB.decodeToLinear(stored.1),
                ColorEncoding.sRGB.decodeToLinear(stored.2))
    }

    private func isSRGBFormat(_ format: MTLPixelFormat) -> Bool {
        switch format {
        case .rgba8Unorm_srgb, .bgra8Unorm_srgb, .r8Unorm_srgb, .rg8Unorm_srgb, .bgr10_xr_srgb, .bgra10_xr_srgb:
            return true
        default:
            return false
        }
    }

    private func storedRGB(_ texture: MTLTexture, device: MTLDevice) -> (Float, Float, Float) {
        let bytesPerPixel: Int
        switch texture.pixelFormat {
        case .rgba8Unorm, .rgba8Unorm_srgb, .bgra8Unorm, .bgra8Unorm_srgb: bytesPerPixel = 4
        case .rgba16Unorm, .rgba16Float: bytesPerPixel = 8
        case .rgba32Float: bytesPerPixel = 16
        default:
            XCTFail("unhandled readback format \(texture.pixelFormat)")
            return (0, 0, 0)
        }
        let bytesPerRow = texture.width * bytesPerPixel
        guard let buffer = device.makeBuffer(length: bytesPerRow * texture.height, options: .storageModeShared),
              let queue = device.makeCommandQueue(),
              let commandBuffer = queue.makeCommandBuffer(),
              let blit = commandBuffer.makeBlitCommandEncoder() else {
            XCTFail("readback allocation failed")
            return (0, 0, 0)
        }
        blit.copy(from: texture, sourceSlice: 0, sourceLevel: 0,
                  sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                  sourceSize: MTLSize(width: texture.width, height: texture.height, depth: 1),
                  to: buffer, destinationOffset: 0,
                  destinationBytesPerRow: bytesPerRow, destinationBytesPerImage: bytesPerRow * texture.height)
        blit.endEncoding()
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()

        let raw = UnsafeRawBufferPointer(start: buffer.contents(), count: bytesPerPixel)
        let channels: [Float]
        switch texture.pixelFormat {
        case .rgba8Unorm, .rgba8Unorm_srgb:
            channels = (0..<3).map { Float(raw.load(fromByteOffset: $0, as: UInt8.self)) / 255 }
        case .bgra8Unorm, .bgra8Unorm_srgb:
            channels = [2, 1, 0].map { Float(raw.load(fromByteOffset: $0, as: UInt8.self)) / 255 }
        case .rgba16Unorm:
            channels = (0..<3).map { Float(raw.loadUnaligned(fromByteOffset: $0 * 2, as: UInt16.self)) / 65535 }
        case .rgba16Float:
            channels = (0..<3).map { Float(Half(bitPattern: raw.loadUnaligned(fromByteOffset: $0 * 2, as: UInt16.self))) }
        case .rgba32Float:
            channels = (0..<3).map { raw.loadUnaligned(fromByteOffset: $0 * 4, as: Float.self) }
        default:
            channels = [0, 0, 0]
        }
        return (channels[0], channels[1], channels[2])
    }

    // MARK: - Fixtures

    /// Writes a solid PNG whose stored channel values are exactly the requested encoded numbers, so the
    /// test asserts against a known source rather than a re-measured one.
    private func writeSolidPNG(
        bitsPerComponent: Int, rgb: (r: Double, g: Double, b: Double), to url: URL,
        width: Int = 8, height: Int = 8
    ) throws {
        let colorSpace = try XCTUnwrap(CGColorSpace(name: CGColorSpace.sRGB))
        let componentCount = 4
        var data = Data()
        if bitsPerComponent == 16 {
            let values: [UInt16] = [UInt16((rgb.r * 65535).rounded()), UInt16((rgb.g * 65535).rounded()),
                                    UInt16((rgb.b * 65535).rounded()), 65535]
            for _ in 0..<(width * height) {
                for value in values { withUnsafeBytes(of: value.bigEndian) { data.append(contentsOf: $0) } }
            }
        } else {
            let values: [UInt8] = [UInt8((rgb.r * 255).rounded()), UInt8((rgb.g * 255).rounded()),
                                   UInt8((rgb.b * 255).rounded()), 255]
            for _ in 0..<(width * height) { data.append(contentsOf: values) }
        }
        let bitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue
            | (bitsPerComponent == 16 ? CGBitmapInfo.byteOrder16Big.rawValue : 0))
        let provider = try XCTUnwrap(CGDataProvider(data: data as CFData))
        let image = try XCTUnwrap(CGImage(
            width: width, height: height, bitsPerComponent: bitsPerComponent,
            bitsPerPixel: bitsPerComponent * componentCount,
            bytesPerRow: width * componentCount * bitsPerComponent / 8,
            space: colorSpace, bitmapInfo: bitmapInfo, provider: provider,
            decode: nil, shouldInterpolate: false, intent: .defaultIntent))
        let destination = try XCTUnwrap(CGImageDestinationCreateWithURL(
            url as CFURL, UTType.png.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(destination, image, nil)
        XCTAssertTrue(CGImageDestinationFinalize(destination), "PNG write failed")
    }
}
