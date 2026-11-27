//
//  CompressedTextureTests.swift
//  AtomicBaseTests
//
// Block-compressed and two-channel texture assets: the byte
//  layout of levels and blocks, BC and RG8 uploads with their own levels, channel swizzles, two-channel
//  normal maps that light like their RGB equivalent, and the path tracer atlas's decode.
//

import Foundation
import Metal
import simd
import XCTest
@testable import AtomicBase

@MainActor
final class CompressedTextureTests: XCTestCase {
    private let size = CGSize(width: 48, height: 48)

    // MARK: - Layout

    func testLevelLayoutOfBlockAndMultiLevelAssets() {
        // 8×8 BC1 with a full chain: 4 blocks of 8 bytes, then 4×4, 2×2 and 1×1, one block each.
        let bc1 = TextureAsset(width: 8, height: 8, pixelFormat: .bc1RGBA, bytes: [UInt8](repeating: 0, count: 56),
                               mipmapLevelCount: 4)
        XCTAssertEqual(bc1.minimumBytesPerRow, 16)
        XCTAssertEqual(bc1.bytesPerRow, 16)
        XCTAssertEqual((0..<4).map(bc1.levelByteCount), [32, 8, 8, 8])
        XCTAssertEqual((0...4).map(bc1.levelByteOffset), [0, 32, 40, 48, 56])
        XCTAssertTrue(bc1.hasValidStorage)

        var short = bc1
        short.bytes.removeLast()
        XCTAssertFalse(short.hasValidStorage, "every level's bytes are required")
        var tooManyLevels = bc1
        tooManyLevels.mipmapLevelCount = 5
        tooManyLevels.bytes += [UInt8](repeating: 0, count: 8)
        XCTAssertFalse(tooManyLevels.hasValidStorage, "an 8×8 chain has four levels")
        var padded = bc1
        padded.bytesPerRow = 20
        XCTAssertFalse(padded.hasValidStorage, "several levels need a tightly packed level 0")

        // A 6×5 BC3 rounds up to 2×2 blocks of 16 bytes.
        let bc3 = TextureAsset(width: 6, height: 5, pixelFormat: .bc3RGBA, bytes: [UInt8](repeating: 0, count: 64))
        XCTAssertEqual(bc3.levelByteCount(0), 64)
        XCTAssertTrue(bc3.hasValidStorage)

        let rg8 = TextureAsset(width: 3, height: 2, pixelFormat: .rg8Unorm, bytes: [UInt8](repeating: 0, count: 12))
        XCTAssertEqual(rg8.bytesPerRow, 6)
        XCTAssertTrue(rg8.hasValidStorage)
        XCTAssertTrue(rg8.isTwoChannelNormalSource)
        XCTAssertTrue(Self.dxt5nm.isTwoChannelNormalSource)

        // One channel of data (a height map): a byte a texel, red alone when decoded.
        let r8 = TextureAsset(width: 3, height: 2, pixelFormat: .r8Unorm, bytes: [10, 20, 30, 40, 50, 60])
        XCTAssertEqual(r8.bytesPerRow, 3)
        XCTAssertTrue(r8.hasValidStorage)
        XCTAssertFalse(r8.isTwoChannelNormalSource)
        XCTAssertEqual(TexturePixelDecoding.rgba8(of: r8)?.prefix(8), [10, 0, 0, 255, 20, 0, 0, 255])
        XCTAssertFalse(Self.rgbNormal.isTwoChannelNormalSource)
    }

    func testSwizzleAndLevelsAreTextureIdentity() {
        let id = UUID()
        let plain = TextureAsset(id: id, width: 4, height: 4, pixelFormat: .bc3RGBA, bytes: [UInt8](repeating: 0, count: 16))
        var swizzled = plain
        swizzled.channelSwizzle = .normalXInAlphaYInGreen
        XCTAssertNotEqual(TextureReference.generated(plain, colorEncoding: .linear),
                          TextureReference.generated(swizzled, colorEncoding: .linear))
        let chain = TextureAsset(id: id, width: 4, height: 4, pixelFormat: .bc3RGBA,
                                 bytes: [UInt8](repeating: 0, count: 48), mipmapLevelCount: 3)
        XCTAssertNotEqual(TextureReference.generated(plain, colorEncoding: .linear),
                          TextureReference.generated(chain, colorEncoding: .linear))
    }

    // MARK: - CPU decode

    func testCPUDecodeOfEachBlockFormat() throws {
        XCTAssertEqual(try XCTUnwrap(TexturePixelDecoding.rgba8(of: Self.bc1Red)).prefix(4), [255, 0, 0, 255])
        // BC1 three-colour mode (color0 <= color1): index 3 is transparent black.
        let punchThrough = TextureAsset(width: 4, height: 4, pixelFormat: .bc1RGBA,
                                        bytes: [0x00, 0x00, 0x1F, 0x00, 0xFF, 0xFF, 0xFF, 0xFF])
        XCTAssertEqual(try XCTUnwrap(TexturePixelDecoding.rgba8(of: punchThrough)).prefix(4), [0, 0, 0, 0])
        XCTAssertEqual(try XCTUnwrap(TexturePixelDecoding.rgba8(of: Self.bc5Normal)).prefix(4), [191, 128, 0, 255])
        XCTAssertEqual(try XCTUnwrap(TexturePixelDecoding.rgba8(of: Self.dxt5nm)).prefix(4), [191, 130, 0, 255],
                       "X from alpha, Y from the 6-bit green")
        // BC2: explicit 4-bit alpha 0x8 → 136.
        let bc2 = TextureAsset(width: 4, height: 4, pixelFormat: .bc2RGBA,
                               bytes: [UInt8](repeating: 0x88, count: 8) + [0x00, 0xF8, 0x00, 0x00, 0, 0, 0, 0])
        XCTAssertEqual(try XCTUnwrap(TexturePixelDecoding.rgba8(of: bc2)).prefix(4), [255, 0, 0, 136])
        // BC4 interpolates between its endpoints: index 2 of (200, 100) in eight-value mode.
        let bc4 = TextureAsset(width: 4, height: 4, pixelFormat: .bc4R,
                               bytes: [200, 100, 0b010, 0, 0, 0, 0, 0])
        XCTAssertEqual(try XCTUnwrap(TexturePixelDecoding.rgba8(of: bc4)).prefix(4), [185, 0, 0, 255])
    }

    // MARK: - Upload

    func testBlockAndTwoChannelAssetsUploadAsTheirOwnFormats() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        try XCTSkipUnless(device.supportsBCTextureCompression, "BC upload needs a device that samples BC")
        let loader = TextureLoader(device: device)

        let levels: [UInt8] = (0..<4).flatMap { level -> [UInt8] in
            [UInt8](repeating: UInt8(level), count: level == 0 ? 32 : 8)
        }
        let chain = TextureAsset(width: 8, height: 8, pixelFormat: .bc1RGBA, bytes: levels, mipmapLevelCount: 4)
        let srgb = try XCTUnwrap(loader.createTexture(from: chain, colorEncoding: .sRGB))
        XCTAssertEqual(srgb.pixelFormat, .bc1_rgba_srgb)
        XCTAssertEqual(srgb.mipmapLevelCount, 4, "the asset's own levels, not a generated chain")
        XCTAssertEqual(try XCTUnwrap(loader.createTexture(from: chain, colorEncoding: .linear)).pixelFormat, .bc1_rgba)

        let single = try XCTUnwrap(loader.createTexture(from: Self.bc1Red, colorEncoding: .sRGB))
        XCTAssertEqual(single.mipmapLevelCount, 1, "the GPU cannot generate compressed levels")

        // The point of passing blocks through: a 512² BC1 takes an eighth of the RGBA8 bytes.
        let compressed = try XCTUnwrap(loader.createTexture(from: TextureAsset(
            width: 512, height: 512, pixelFormat: .bc1RGBA, bytes: [UInt8](repeating: 0, count: 512 * 512 / 2))))
        let plain = try XCTUnwrap(loader.createTexture(from: .rgba8Unorm(
            width: 512, height: 512, bytes: [UInt8](repeating: 0, count: 512 * 512 * 4)), generateMipmaps: false))
        XCTAssertLessThanOrEqual(compressed.allocatedSize * 6, plain.allocatedSize,
                                 "BC1 \(compressed.allocatedSize) bytes vs RGBA8 \(plain.allocatedSize)")

        let bc5 = try XCTUnwrap(loader.createTexture(from: Self.bc5Normal, colorEncoding: .sRGB))
        XCTAssertEqual(bc5.pixelFormat, .bc5_rgUnorm, "two-channel data is never sRGB")
        XCTAssertTrue(TextureLoader.isTwoChannelNormalSource(bc5))

        let rg8 = try XCTUnwrap(loader.createTexture(from: Self.rg8Normal, colorEncoding: .linear))
        XCTAssertEqual(rg8.pixelFormat, .rg8Unorm)
        XCTAssertGreaterThan(rg8.mipmapLevelCount, 1, "one uncompressed level still gets a generated chain")

        let r8 = try XCTUnwrap(loader.createTexture(from: TextureAsset(
            width: 4, height: 4, pixelFormat: .r8Unorm, bytes: [UInt8](repeating: 128, count: 16)), colorEncoding: .sRGB))
        XCTAssertEqual(r8.pixelFormat, .r8Unorm, "one-channel data is never sRGB")
        XCTAssertGreaterThan(r8.mipmapLevelCount, 1)

        let swizzled = try XCTUnwrap(loader.createTexture(from: Self.dxt5nm, colorEncoding: .linear))
        XCTAssertEqual(swizzled.pixelFormat, .bc3_rgba)
        XCTAssertEqual(swizzled.swizzle.red, .alpha)
        XCTAssertEqual(swizzled.swizzle.blue, .zero)
        XCTAssertTrue(TextureLoader.isTwoChannelNormalSource(swizzled))
        XCTAssertFalse(TextureLoader.isTwoChannelNormalSource(try XCTUnwrap(
            loader.createTexture(from: Self.rgbNormal, colorEncoding: .linear))))
    }

    /// A BC1 base colour renders as its RGBA8 equivalent, and a swizzled RGBA8 asset as its swizzled bytes.
    func testCompressedAndSwizzledColourSampleLikeTheirDecode() async throws {
        let renderer = try MetalRenderer()
        try XCTSkipUnless(renderer.device.supportsBCTextureCompression, "BC upload needs a device that samples BC")
        let red = try await unlit(renderer, Self.bc1Red)
        let reference = try await unlit(renderer, .rgba8Unorm(width: 4, height: 4,
                                                              bytes: [UInt8](repeating: 0, count: 64).enumerated().map { $0.offset % 4 == 0 || $0.offset % 4 == 3 ? 255 : 0 }))
        XCTAssertEqual(red, reference, accuracy: 1.5)
        XCTAssertGreaterThan(red.x, 150)

        let stored = TextureAsset(width: 4, height: 4, pixelFormat: .rgba8Unorm,
                                  bytes: Array([UInt8]([40, 200, 90, 255]).repeated(16)),
                                  channelSwizzle: TextureChannelSwizzle(red: .green, green: .red, blue: .zero, alpha: .one))
        let swapped = try await unlit(renderer, stored)
        let expected = try await unlit(renderer, .rgba8Unorm(width: 4, height: 4,
                                                             bytes: Array([UInt8]([200, 40, 0, 255]).repeated(16))))
        XCTAssertEqual(swapped, expected, accuracy: 1.5)
    }

    /// BC5, RG8 and DXT5nm normal maps carry X and Y only; the shading rebuilds Z, so each lights the
    /// surface like the RGB map with the same normal (and unlike a flat one).
    func testTwoChannelNormalMapsLightLikeTheirRGBEquivalent() async throws {
        let renderer = try MetalRenderer()
        try XCTSkipUnless(renderer.device.supportsBCTextureCompression, "BC upload needs a device that samples BC")
        let rgb = try await lit(renderer, normal: Self.rgbNormal)
        let flat = try await lit(renderer, normal: .rgba8Unorm(width: 4, height: 4,
                                                               bytes: Array([UInt8]([128, 128, 255, 255]).repeated(16))))
        XCTAssertGreaterThan(abs(rgb.x - flat.x), 10, "the tilted normal must change the lighting (rgb \(rgb), flat \(flat))")

        for (name, asset) in [("BC5", Self.bc5Normal), ("RG8", Self.rg8Normal), ("DXT5nm", Self.dxt5nm)] {
            let shaded = try await lit(renderer, normal: asset)
            XCTAssertEqual(shaded, rgb, accuracy: 3, "\(name) lit \(shaded), RGB \(rgb)")
        }
    }

    // MARK: - Path tracer atlas

    func testPathTracerAtlasDecodesBlockAndTwoChannelSources() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let references: [TextureReference] = [
            .generated(Self.bc1Red, colorEncoding: .linear),
            .generated(Self.bc5Normal, colorEncoding: .linear),
            .generated(Self.dxt5nm, colorEncoding: .linear),
            .generated(Self.rgbNormal, colorEncoding: .linear),
            .generated(Self.rg8Normal, colorEncoding: .sRGB),
        ]
        let atlas = MetalPathTracerTextureAtlas(device: device)
        let frame = try XCTUnwrap(atlas.frame(for: references, allowsSynchronousBuild: true))
        let regions = frame.regionTable
        XCTAssertEqual(regions.count, references.count)

        XCTAssertEqual(frame.linearTexel(of: regions[0]).x, 1, accuracy: 0.01, "BC1 decoded to red")
        XCTAssertEqual(regions.map { $0.texelSizeAndFlags.z }, [1, 2, 2, 1, 2],
                       "two-channel normal sources are flagged so the kernel rebuilds Z")
        let bc5 = frame.linearTexel(of: regions[1])
        XCTAssertEqual(bc5.x, 191 / 255, accuracy: 0.01)
        XCTAssertEqual(bc5.z, 0, accuracy: 0.01)
        XCTAssertEqual(frame.linearTexel(of: regions[2]).x, 191 / 255, accuracy: 0.01, "the swizzle applies in the atlas")
        XCTAssertEqual(MetalPathTracerTextureAtlasFrame.page(of: regions[4]), .linear8, "two-channel data stays linear")
    }

    // MARK: - Fixtures

    /// One BC1 block of solid red.
    static let bc1Red = TextureAsset(width: 4, height: 4, pixelFormat: .bc1RGBA,
                                     bytes: [0x00, 0xF8, 0x00, 0x00, 0, 0, 0, 0])
    /// A normal tilted toward +X: (0.5, 0, 0.87) in each encoding.
    static let rgbNormal = TextureAsset.rgba8Unorm(width: 4, height: 4,
                                                   bytes: Array([UInt8]([191, 128, 238, 255]).repeated(16)))
    static let bc5Normal = TextureAsset(width: 4, height: 4, pixelFormat: .bc5RG,
                                        bytes: [191, 191, 0, 0, 0, 0, 0, 0, 128, 128, 0, 0, 0, 0, 0, 0])
    static let rg8Normal = TextureAsset(width: 4, height: 4, pixelFormat: .rg8Unorm,
                                        bytes: Array([UInt8]([191, 128]).repeated(16)))
    /// DXT5nm: X in the BC3 alpha block, Y in the colour block's green (128 → 6-bit 32).
    static let dxt5nm = TextureAsset(width: 4, height: 4, pixelFormat: .bc3RGBA,
                                     bytes: [191, 191, 0, 0, 0, 0, 0, 0, 0x00, 0x04, 0x00, 0x04, 0, 0, 0, 0],
                                     channelSwizzle: .normalXInAlphaYInGreen)

    private func unlit(_ renderer: MetalRenderer, _ asset: TextureAsset) async throws -> SIMD3<Float> {
        try await centre(renderer, material: TextureMaterial(diffuse: .generated(asset, colorEncoding: .linear),
                                                             lightingEnabled: false), lit: false)
    }

    private func lit(_ renderer: MetalRenderer, normal: TextureAsset) async throws -> SIMD3<Float> {
        try await centre(renderer, material: TextureMaterial(color: Vector3(0.8, 0.8, 0.8),
                                                             normal: .generated(normal, colorEncoding: .linear),
                                                             specularStrength: 0, roughness: 1), lit: true)
    }

    /// Mean colour (0…255) of the middle of a quad facing the camera.
    private func centre(_ renderer: MetalRenderer, material: Material, lit: Bool) async throws -> SIMD3<Float> {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear), ambientLight: .none))
        let camera = scene.addCamera(position: Vector3(0, 0, 2), lookAt: .zero, fov: 50)
        scene.addMesh(name: "Quad", mesh: Primitives.quad(size: 2), material: material)
        if lit {
            let sun = scene.addLight(name: "Sun", type: .directional, color: Vector3(1, 1, 1), intensity: 2,
                                     castsShadows: false, position: Vector3(4, 0, 2))
            sun.lookAt(target: .zero)
        }
        let rendered = await renderer.renderImage(scene: scene, camera: camera, size: size, supersampleFactor: 1)
        let image = try XCTUnwrap(rendered)
        var sum = SIMD3<Float>(repeating: 0)
        var count: Float = 0
        for y in (image.height * 3 / 8)..<(image.height * 5 / 8) {
            for x in (image.width * 3 / 8)..<(image.width * 5 / 8) {
                let base = (y * image.width + x) * 4
                sum += SIMD3<Float>(Float(image.rgba8Pixels[base]), Float(image.rgba8Pixels[base + 1]),
                                    Float(image.rgba8Pixels[base + 2]))
                count += 1
            }
        }
        return sum / count
    }
}

private extension Array {
    func repeated(_ count: Int) -> [Element] { (0..<count).flatMap { _ in self } }
}

private func XCTAssertEqual(_ a: SIMD3<Float>, _ b: SIMD3<Float>, accuracy: Float, _ message: String = "",
                            file: StaticString = #filePath, line: UInt = #line) {
    XCTAssertLessThanOrEqual(simd_reduce_max(simd_abs(a - b)), accuracy, "\(a) vs \(b) \(message)", file: file, line: line)
}
