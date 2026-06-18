import Metal
import XCTest
@testable import AtomicBase

final class EnvironmentIBLDiskCacheTests: XCTestCase {
    func testDescriptorCacheKeyTracksFileModificationAndSize() throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        let sourceURL = directory.appendingPathComponent("studio.hdr")
        try Data([1, 2, 3]).write(to: sourceURL)
        try FileManager.default.setAttributes(
            [.modificationDate: Date(timeIntervalSince1970: 1_000)],
            ofItemAtPath: sourceURL.path
        )

        let first = MetalEnvironmentIBLDiskCache.makeDescriptor(
            sourceURL: sourceURL,
            sourceTextureWidth: 512,
            sourceTextureHeight: 256,
            settings: Self.defaultSettings
        )

        try Data([1, 2, 3, 4]).write(to: sourceURL)
        try FileManager.default.setAttributes(
            [.modificationDate: Date(timeIntervalSince1970: 2_000)],
            ofItemAtPath: sourceURL.path
        )

        let second = MetalEnvironmentIBLDiskCache.makeDescriptor(
            sourceURL: sourceURL,
            sourceTextureWidth: 512,
            sourceTextureHeight: 256,
            settings: Self.defaultSettings
        )

        XCTAssertNotEqual(first.cacheKey, second.cacheKey)
        XCTAssertNotEqual(first.sourceFileSize, second.sourceFileSize)
        XCTAssertNotEqual(first.sourceModificationTime, second.sourceModificationTime)
    }

    func testDescriptorCacheKeyTracksPrefilterSettings() throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        let sourceURL = directory.appendingPathComponent("studio.hdr")
        try Data([1, 2, 3]).write(to: sourceURL)

        let first = MetalEnvironmentIBLDiskCache.makeDescriptor(
            sourceURL: sourceURL,
            sourceTextureWidth: 512,
            sourceTextureHeight: 256,
            settings: Self.defaultSettings
        )
        let second = MetalEnvironmentIBLDiskCache.makeDescriptor(
            sourceURL: sourceURL,
            sourceTextureWidth: 512,
            sourceTextureHeight: 256,
            settings: MetalEnvironmentIBLDiskCache.Settings(
                environmentCubeSize: 256,
                irradianceCubeSize: 32,
                prefilteredCubeSize: 64,
                prefilteredMipCount: 5
            )
        )

        XCTAssertNotEqual(first.cacheKey, second.cacheKey)
    }

    func testStoresAndLoadsPreparedCubeTextures() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Requires a Metal device")
        }

        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        let sourceURL = directory.appendingPathComponent("studio.hdr")
        try Data([1, 2, 3]).write(to: sourceURL)

        let cache = MetalEnvironmentIBLDiskCache(rootDirectory: directory.appendingPathComponent("cache"))
        let settings = MetalEnvironmentIBLDiskCache.Settings(
            environmentCubeSize: 4,
            irradianceCubeSize: 2,
            prefilteredCubeSize: 2,
            prefilteredMipCount: 2
        )
        let descriptor = MetalEnvironmentIBLDiskCache.makeDescriptor(
            sourceURL: sourceURL,
            sourceTextureWidth: 4,
            sourceTextureHeight: 2,
            settings: settings
        )
        let irradiance = try makeCubeTexture(device: device, size: 2, mipCount: 1, seed: 7)
        let prefiltered = try makeCubeTexture(device: device, size: 2, mipCount: 2, seed: 19)

        let payload = try cache.makePayload(
            irradiance: irradiance,
            prefiltered: prefiltered,
            descriptor: descriptor
        )
        try cache.store(payload: payload)

        let loaded = try cache.load(device: device, descriptor: descriptor)
        let loadedPayload = try cache.makePayload(
            irradiance: loaded.irradiance,
            prefiltered: loaded.prefiltered,
            descriptor: descriptor
        )

        XCTAssertEqual(loadedPayload.metadata, payload.metadata)
        XCTAssertEqual(loadedPayload.irradianceData, payload.irradianceData)
        XCTAssertEqual(loadedPayload.prefilteredData, payload.prefilteredData)
    }

    private static var defaultSettings: MetalEnvironmentIBLDiskCache.Settings {
        MetalEnvironmentIBLDiskCache.Settings(
            environmentCubeSize: 256,
            irradianceCubeSize: 32,
            prefilteredCubeSize: 128,
            prefilteredMipCount: 6
        )
    }

    private func makeTemporaryDirectory() throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("AtomicBaseTests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    private func makeCubeTexture(device: MTLDevice,
                                 size: Int,
                                 mipCount: Int,
                                 seed: Int) throws -> MTLTexture {
        let descriptor = MTLTextureDescriptor.textureCubeDescriptor(
            pixelFormat: .rgba16Float,
            size: size,
            mipmapped: mipCount > 1
        )
        descriptor.mipmapLevelCount = mipCount
        descriptor.storageMode = .shared
        descriptor.usage = [.shaderRead, .shaderWrite]

        let texture = try XCTUnwrap(device.makeTexture(descriptor: descriptor))
        for mip in 0..<mipCount {
            let mipSize = max(1, size >> mip)
            let rowBytes = mipSize * 8
            let imageBytes = rowBytes * mipSize
            let region = MTLRegionMake2D(0, 0, mipSize, mipSize)

            for face in 0..<6 {
                var bytes = [UInt8](repeating: 0, count: imageBytes)
                for index in 0..<bytes.count {
                    bytes[index] = UInt8((seed + mip * 17 + face * 31 + index) % 251)
                }
                bytes.withUnsafeBytes { rawBuffer in
                    texture.replace(
                        region: region,
                        mipmapLevel: mip,
                        slice: face,
                        withBytes: rawBuffer.baseAddress!,
                        bytesPerRow: rowBytes,
                        bytesPerImage: imageBytes
                    )
                }
            }
        }
        return texture
    }
}
