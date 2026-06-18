import Foundation
import Metal

struct MetalEnvironmentIBLDiskCache: Sendable {
    private static let cacheNamespace = "AtomicEnvironmentIBL"
    private static let rendererName = "Metal"
    private static let colorPipeline = "ImageIO.extendedLinearSRGB.rgba16Float"

    let rootDirectory: URL

    init(rootDirectory: URL) {
        self.rootDirectory = rootDirectory
    }

    struct Settings: Sendable, Equatable {
        static let currentVersion = 1

        var version: Int = currentVersion
        var environmentCubeSize: Int
        var irradianceCubeSize: Int
        var prefilteredCubeSize: Int
        var prefilteredMipCount: Int
    }

    struct Descriptor: Codable, Sendable, Equatable {
        var version: Int
        var rendererName: String
        var sourcePath: String
        var sourceFileIdentifier: String?
        var sourceModificationTime: TimeInterval?
        var sourceFileSize: Int64?
        var sourceTextureWidth: Int
        var sourceTextureHeight: Int
        var colorPipeline: String
        var environmentCubeSize: Int
        var irradianceCubeSize: Int
        var prefilteredCubeSize: Int
        var prefilteredMipCount: Int
        var irradiancePixelFormatRawValue: UInt
        var prefilteredPixelFormatRawValue: UInt

        var cacheKey: String {
            MetalEnvironmentIBLDiskCache.stableHash(cacheKeyInput)
        }

        var cacheKeyInput: String {
            [
                "version=\(version)",
                "renderer=\(rendererName)",
                "sourcePath=\(sourcePath)",
                "sourceFileIdentifier=\(sourceFileIdentifier ?? "")",
                "sourceModificationTime=\(sourceModificationTime.map(String.init(describing:)) ?? "")",
                "sourceFileSize=\(sourceFileSize.map(String.init(describing:)) ?? "")",
                "sourceTextureWidth=\(sourceTextureWidth)",
                "sourceTextureHeight=\(sourceTextureHeight)",
                "colorPipeline=\(colorPipeline)",
                "environmentCubeSize=\(environmentCubeSize)",
                "irradianceCubeSize=\(irradianceCubeSize)",
                "prefilteredCubeSize=\(prefilteredCubeSize)",
                "prefilteredMipCount=\(prefilteredMipCount)",
                "irradiancePixelFormat=\(irradiancePixelFormatRawValue)",
                "prefilteredPixelFormat=\(prefilteredPixelFormatRawValue)"
            ].joined(separator: "\n")
        }
    }

    struct TextureMetadata: Codable, Sendable, Equatable {
        var fileName: String
        var width: Int
        var mipCount: Int
        var faceCount: Int
        var pixelFormatRawValue: UInt
        var bytesPerPixel: Int

        var expectedByteCount: Int {
            var total = 0
            for mip in 0..<mipCount {
                let mipSize = max(1, width >> mip)
                total += mipSize * mipSize * faceCount * bytesPerPixel
            }
            return total
        }
    }

    struct CacheMetadata: Codable, Sendable, Equatable {
        var cacheKey: String
        var descriptor: Descriptor
        var irradiance: TextureMetadata
        var prefiltered: TextureMetadata
    }

    struct Payload: @unchecked Sendable {
        var metadata: CacheMetadata
        var irradianceData: Data
        var prefilteredData: Data
    }

    struct LoadedTextures {
        var irradiance: MTLTexture
        var prefiltered: MTLTexture
    }

    enum CacheError: Error {
        case unsupportedTexture
        case textureCreationFailed
        case invalidPayloadSize(expected: Int, actual: Int)
        case invalidMetadata
    }

    static func makeDescriptor(sourceURL: URL,
                               sourceTextureWidth: Int,
                               sourceTextureHeight: Int,
                               settings: Settings) -> Descriptor {
        let standardizedURL = sourceURL.standardizedFileURL
        let resourceKeys: Set<URLResourceKey> = [
            .fileResourceIdentifierKey,
            .contentModificationDateKey,
            .fileSizeKey
        ]
        let resourceValues = try? standardizedURL.resourceValues(forKeys: resourceKeys)
        let sourceIdentifier = resourceValues?.fileResourceIdentifier.map { String(describing: $0) }
        let modificationTime = resourceValues?.contentModificationDate?.timeIntervalSince1970
        let fileSize = resourceValues?.fileSize.map(Int64.init)

        return Descriptor(
            version: settings.version,
            rendererName: rendererName,
            sourcePath: standardizedURL.path,
            sourceFileIdentifier: sourceIdentifier,
            sourceModificationTime: modificationTime,
            sourceFileSize: fileSize,
            sourceTextureWidth: sourceTextureWidth,
            sourceTextureHeight: sourceTextureHeight,
            colorPipeline: colorPipeline,
            environmentCubeSize: settings.environmentCubeSize,
            irradianceCubeSize: settings.irradianceCubeSize,
            prefilteredCubeSize: settings.prefilteredCubeSize,
            prefilteredMipCount: settings.prefilteredMipCount,
            irradiancePixelFormatRawValue: MTLPixelFormat.rgba16Float.rawValue,
            prefilteredPixelFormatRawValue: MTLPixelFormat.rgba16Float.rawValue
        )
    }

    func load(device: MTLDevice, descriptor: Descriptor) throws -> LoadedTextures {
        let entryURL = entryDirectory(for: descriptor)
        let metadataURL = entryURL.appendingPathComponent("metadata.json")
        let metadataData = try Data(contentsOf: metadataURL)
        let metadata = try JSONDecoder().decode(CacheMetadata.self, from: metadataData)

        guard metadata.cacheKey == descriptor.cacheKey,
              metadata.descriptor == descriptor,
              metadata.irradiance.expectedByteCount > 0,
              metadata.prefiltered.expectedByteCount > 0 else {
            throw CacheError.invalidMetadata
        }

        let irradianceData = try Data(contentsOf: entryURL.appendingPathComponent(metadata.irradiance.fileName))
        let prefilteredData = try Data(contentsOf: entryURL.appendingPathComponent(metadata.prefiltered.fileName))
        let irradiance = try makeTexture(device: device, metadata: metadata.irradiance)
        let prefiltered = try makeTexture(device: device, metadata: metadata.prefiltered)

        try fill(texture: irradiance, metadata: metadata.irradiance, data: irradianceData)
        try fill(texture: prefiltered, metadata: metadata.prefiltered, data: prefilteredData)
        return LoadedTextures(irradiance: irradiance, prefiltered: prefiltered)
    }

    func makePayload(irradiance: MTLTexture,
                     prefiltered: MTLTexture,
                     descriptor: Descriptor) throws -> Payload {
        let irradianceMetadata = try makeTextureMetadata(
            for: irradiance,
            expectedWidth: descriptor.irradianceCubeSize,
            expectedMipCount: 1,
            fileName: "irradiance.rgba16f"
        )
        let prefilteredMetadata = try makeTextureMetadata(
            for: prefiltered,
            expectedWidth: descriptor.prefilteredCubeSize,
            expectedMipCount: descriptor.prefilteredMipCount,
            fileName: "prefiltered.rgba16f"
        )
        let metadata = CacheMetadata(
            cacheKey: descriptor.cacheKey,
            descriptor: descriptor,
            irradiance: irradianceMetadata,
            prefiltered: prefilteredMetadata
        )
        return Payload(
            metadata: metadata,
            irradianceData: try copyData(from: irradiance, metadata: irradianceMetadata),
            prefilteredData: try copyData(from: prefiltered, metadata: prefilteredMetadata)
        )
    }

    func store(payload: Payload) throws {
        let entryURL = entryDirectory(for: payload.metadata.descriptor)
        let parentURL = entryURL.deletingLastPathComponent()
        let stagingURL = parentURL.appendingPathComponent(
            ".\(payload.metadata.cacheKey)-\(UUID().uuidString).tmp",
            isDirectory: true
        )
        let fileManager = FileManager.default

        try fileManager.createDirectory(at: parentURL, withIntermediateDirectories: true)
        try fileManager.createDirectory(at: stagingURL, withIntermediateDirectories: true)

        do {
            try payload.irradianceData.write(
                to: stagingURL.appendingPathComponent(payload.metadata.irradiance.fileName),
                options: .atomic
            )
            try payload.prefilteredData.write(
                to: stagingURL.appendingPathComponent(payload.metadata.prefiltered.fileName),
                options: .atomic
            )
            let metadataData = try JSONEncoder().encode(payload.metadata)
            try metadataData.write(to: stagingURL.appendingPathComponent("metadata.json"), options: .atomic)

            if fileManager.fileExists(atPath: entryURL.path) {
                do {
                    _ = try fileManager.replaceItemAt(
                        entryURL,
                        withItemAt: stagingURL,
                        backupItemName: nil,
                        options: []
                    )
                } catch {
                    try? fileManager.removeItem(at: entryURL)
                    try fileManager.moveItem(at: stagingURL, to: entryURL)
                }
            } else {
                try fileManager.moveItem(at: stagingURL, to: entryURL)
            }
        } catch {
            try? fileManager.removeItem(at: stagingURL)
            throw error
        }
    }

    func entryDirectory(for descriptor: Descriptor) -> URL {
        rootDirectory
            .appendingPathComponent(Self.cacheNamespace, isDirectory: true)
            .appendingPathComponent("v\(descriptor.version)", isDirectory: true)
            .appendingPathComponent(descriptor.cacheKey, isDirectory: true)
    }

    private func makeTextureMetadata(for texture: MTLTexture,
                                     expectedWidth: Int,
                                     expectedMipCount: Int,
                                     fileName: String) throws -> TextureMetadata {
        guard texture.textureType == .typeCube,
              texture.width == expectedWidth,
              texture.height == expectedWidth,
              texture.mipmapLevelCount == expectedMipCount,
              let bytesPerPixel = Self.bytesPerPixel(for: texture.pixelFormat) else {
            throw CacheError.unsupportedTexture
        }

        return TextureMetadata(
            fileName: fileName,
            width: texture.width,
            mipCount: texture.mipmapLevelCount,
            faceCount: 6,
            pixelFormatRawValue: texture.pixelFormat.rawValue,
            bytesPerPixel: bytesPerPixel
        )
    }

    private func makeTexture(device: MTLDevice, metadata: TextureMetadata) throws -> MTLTexture {
        guard let pixelFormat = MTLPixelFormat(rawValue: metadata.pixelFormatRawValue),
              Self.bytesPerPixel(for: pixelFormat) == metadata.bytesPerPixel,
              metadata.faceCount == 6 else {
            throw CacheError.unsupportedTexture
        }

        let descriptor = MTLTextureDescriptor.textureCubeDescriptor(
            pixelFormat: pixelFormat,
            size: metadata.width,
            mipmapped: metadata.mipCount > 1
        )
        descriptor.mipmapLevelCount = metadata.mipCount
        descriptor.storageMode = .shared
        descriptor.usage = [.shaderRead, .shaderWrite]

        guard let texture = device.makeTexture(descriptor: descriptor) else {
            throw CacheError.textureCreationFailed
        }
        return texture
    }

    private func copyData(from texture: MTLTexture, metadata: TextureMetadata) throws -> Data {
        var data = Data()
        data.reserveCapacity(metadata.expectedByteCount)

        for mip in 0..<metadata.mipCount {
            let mipSize = max(1, metadata.width >> mip)
            let rowBytes = mipSize * metadata.bytesPerPixel
            let imageBytes = rowBytes * mipSize
            let region = MTLRegionMake2D(0, 0, mipSize, mipSize)

            for face in 0..<metadata.faceCount {
                var faceBytes = [UInt8](repeating: 0, count: imageBytes)
                faceBytes.withUnsafeMutableBytes { rawBuffer in
                    guard let baseAddress = rawBuffer.baseAddress else { return }
                    texture.getBytes(
                        baseAddress,
                        bytesPerRow: rowBytes,
                        bytesPerImage: imageBytes,
                        from: region,
                        mipmapLevel: mip,
                        slice: face
                    )
                }
                data.append(contentsOf: faceBytes)
            }
        }

        guard data.count == metadata.expectedByteCount else {
            throw CacheError.invalidPayloadSize(expected: metadata.expectedByteCount, actual: data.count)
        }
        return data
    }

    private func fill(texture: MTLTexture, metadata: TextureMetadata, data: Data) throws {
        guard data.count == metadata.expectedByteCount else {
            throw CacheError.invalidPayloadSize(expected: metadata.expectedByteCount, actual: data.count)
        }

        try data.withUnsafeBytes { rawBuffer in
            guard let baseAddress = rawBuffer.baseAddress else {
                throw CacheError.invalidPayloadSize(expected: metadata.expectedByteCount, actual: data.count)
            }
            var offset = 0
            for mip in 0..<metadata.mipCount {
                let mipSize = max(1, metadata.width >> mip)
                let rowBytes = mipSize * metadata.bytesPerPixel
                let imageBytes = rowBytes * mipSize
                let region = MTLRegionMake2D(0, 0, mipSize, mipSize)

                for face in 0..<metadata.faceCount {
                    texture.replace(
                        region: region,
                        mipmapLevel: mip,
                        slice: face,
                        withBytes: baseAddress.advanced(by: offset),
                        bytesPerRow: rowBytes,
                        bytesPerImage: imageBytes
                    )
                    offset += imageBytes
                }
            }
        }
    }

    private static func bytesPerPixel(for pixelFormat: MTLPixelFormat) -> Int? {
        switch pixelFormat {
        case .rgba16Float:
            return 8
        default:
            return nil
        }
    }

    private static func stableHash(_ input: String) -> String {
        var hash: UInt64 = 14_695_981_039_346_656_037
        for byte in input.utf8 {
            hash = (hash ^ UInt64(byte)) &* 1_099_511_628_211
        }
        let hex = String(hash, radix: 16)
        return String(repeating: "0", count: max(0, 16 - hex.count)) + hex
    }
}
