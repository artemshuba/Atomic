import CoreGraphics
import ImageIO
import XCTest
@testable import AtomicBase

@MainActor
final class RendererEnvironmentReferenceTests: XCTestCase {
    func testMetalBackendLoadsAndClearsPortableEnvironmentReference() throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("atomic-environment-reference-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }

        let imageURL = directory.appendingPathComponent("environment.png")
        try writeSolidImage(to: imageURL)
        let reference = RendererEnvironmentReference(
            url: imageURL,
            layout: .equirectangular,
            cacheDirectory: directory.appendingPathComponent("ibl-cache")
        )
        let renderer = try MetalRenderer()

        try renderer.setEnvironment(reference)

        XCTAssertEqual(renderer.environmentReference, reference)
        XCTAssertEqual(renderer.environmentIBLPreparationState, .preparing)

        try renderer.setEnvironment(nil)

        XCTAssertNil(renderer.environmentReference)
        XCTAssertEqual(renderer.environmentIBLPreparationState, .none)
    }

    private func writeSolidImage(to url: URL) throws {
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let context = try XCTUnwrap(CGContext(
            data: nil,
            width: 8,
            height: 4,
            bitsPerComponent: 8,
            bytesPerRow: 8 * 4,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ))
        context.setFillColor(red: 1, green: 0, blue: 0, alpha: 1)
        context.fill(CGRect(x: 0, y: 0, width: 8, height: 4))
        let image = try XCTUnwrap(context.makeImage())
        let destination = try XCTUnwrap(CGImageDestinationCreateWithURL(
            url as CFURL,
            "public.png" as CFString,
            1,
            nil
        ))
        CGImageDestinationAddImage(destination, image, nil)
        XCTAssertTrue(CGImageDestinationFinalize(destination))
    }
}
