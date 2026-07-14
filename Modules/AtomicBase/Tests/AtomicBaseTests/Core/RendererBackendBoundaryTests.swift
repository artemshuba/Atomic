import Metal
import XCTest
@testable import AtomicBase

final class RendererBackendBoundaryTests: XCTestCase {
    func testNeutralSourceDirectoriesDoNotGainNativeGPUImports() throws {
        let allowedImports: Set<String> = [
            "Assets/AssetLoading.swift",
            "Runtime/Renderer.swift",
            "Runtime/SceneRuntime.swift",
            "Runtime/SceneView.swift",
            "Runtime/RenderViewSurfaceView.swift",
        ]

        let importedFiles = try neutralSwiftFiles().compactMap { url -> String? in
            let source = try String(contentsOf: url, encoding: .utf8)
            guard source.split(separator: "\n").contains(where: {
                $0 == "import Metal" || $0 == "import MetalKit"
            }) else { return nil }
            return relativeSourcePath(url)
        }

        XCTAssertTrue(
            Set(importedFiles).isSubset(of: allowedImports),
            "A neutral source outside the R1 allowlist imported Metal or MetalKit: \(importedFiles)"
        )
    }

    func testExistingNativeGPUReferencesAreAllowlistedAndCannotGrow() throws {
        // R1 freezes the existing debt while later slices remove it. A lower count is deliberately
        // accepted so R3-R6 can shrink this table without first updating the test.
        let maximumNativeCodeLines = [
            "Assets/AssetLoading.swift": 1,
            "Runtime/Renderer.swift": 18,
            "Runtime/SceneRuntime.swift": 1,
            "Runtime/SceneView.swift": 19,
            "Runtime/RenderViewSurfaceView.swift": 14,
        ]

        for url in neutralSwiftFiles() {
            let relativePath = relativeSourcePath(url)
            let source = try String(contentsOf: url, encoding: .utf8)
            let nativeCodeLineCount = source.split(separator: "\n").filter { line in
                let trimmed = line.trimmingCharacters(in: .whitespaces)
                guard !trimmed.hasPrefix("//") else { return false }
                return trimmed.range(
                    of: #"\b(?:MTL|MTK|CAMetal)[A-Za-z0-9_]*\b"#,
                    options: .regularExpression
                ) != nil
            }.count

            let allowedCount = maximumNativeCodeLines[relativePath] ?? 0
            XCTAssertLessThanOrEqual(
                nativeCodeLineCount,
                allowedCount,
                "New native GPU API leaked into neutral source: \(relativePath)"
            )
        }
    }

    func testConfigurationAndFrameTargetContractsAreBackendNeutral() throws {
        let rendererSource = try source("Runtime/Renderer.swift")
        let configuration = try declaration(
            named: "public struct RenderConfiguration",
            endingBefore: "public extension ColorEncoding",
            in: rendererSource
        )
        XCTAssertNil(configuration.range(of: #"\b(?:MTL|MTK|CAMetal)[A-Za-z0-9_]*\b"#, options: .regularExpression))

        let frameSource = try source("Rendering/RenderFrameSnapshot.swift")
        let target = try declaration(
            named: "public struct RenderFrameTargetSnapshot",
            endingBefore: "public struct RenderFrameSnapshot",
            in: frameSource
        )
        XCTAssertNil(target.range(of: #"\b(?:MTL|MTK|CAMetal)[A-Za-z0-9_]*\b"#, options: .regularExpression))
        XCTAssertFalse(target.contains("RawValue"))
    }

    func testNeutralSceneRuntimeDoesNotSelectOrConstructMetalBackend() throws {
        let runtimeSource = try source("Runtime/SceneRuntime.swift")
        XCTAssertFalse(runtimeSource.contains("MetalRenderer"))
        XCTAssertFalse(runtimeSource.contains("MetalRenderBackendFactory"))

        let backendSource = try source("Rendering/RenderBackend.swift")
        XCTAssertTrue(backendSource.contains("package protocol RenderBackendFactory"))
        XCTAssertTrue(backendSource.contains("package protocol RenderBackend"))
        XCTAssertFalse(backendSource.contains("import Metal"))
        XCTAssertFalse(backendSource.contains("import MetalKit"))
    }

    func testNeutralValuesPreserveMetalDefaultsAtTheBackendAdapter() {
        XCTAssertEqual(RendererColorFormat.automatic.metalPixelFormat, .bgra8Unorm_srgb)
        XCTAssertEqual(RendererColorFormat.sdr.metalPixelFormat, .bgra8Unorm_srgb)
        XCTAssertEqual(RendererColorFormat.sdrLinear.metalPixelFormat, .bgra8Unorm)
        XCTAssertEqual(RendererColorFormat.extendedLinear.metalPixelFormat, .rgba16Float)
        XCTAssertEqual(RendererDepthStencilFormat.depth32Float.metalPixelFormat, .depth32Float)
        XCTAssertEqual(RendererDepthStencilFormat.depth32FloatStencil8.metalPixelFormat, .depth32Float_stencil8)
        XCTAssertEqual(RendererDepthStencilFormat.stencil8.metalPixelFormat, .stencil8)

        let configuration = RenderConfiguration()
        XCTAssertEqual(configuration.metalColorPixelFormat, .bgra8Unorm_srgb)
        XCTAssertEqual(configuration.metalClearColor.red, Double(configuration.clearColor.red), accuracy: 1e-12)
    }

    func testCapabilitiesAndTargetDescriptorsSanitizeInvalidDimensions() {
        let capabilities = RendererCapabilities(
            supportedSampleCounts: [-4, 0, 2, 4],
            maximumTextureDimension2D: 0
        )
        XCTAssertEqual(capabilities.supportedSampleCounts, [2, 4])
        XCTAssertEqual(capabilities.maximumTextureDimension2D, 1)

        let target = RenderTargetDescriptor(width: 0, height: -2, sampleCount: 0)
        XCTAssertEqual(target.width, 1)
        XCTAssertEqual(target.height, 1)
        XCTAssertEqual(target.sampleCount, 1)
        XCTAssertEqual(target.colorFormat, .automatic)
        XCTAssertEqual(target.depthStencilFormat, .depth32Float)
    }

    func testSurfaceHandlesIncludeBackendAndGenerationInIdentity() {
        let metal = RenderBackendID(rawValue: "metal")
        let other = RenderBackendID(rawValue: "recording")
        let first = RenderSurfaceHandle(backendID: metal, index: 7, generation: 1)

        XCTAssertNotEqual(first, RenderSurfaceHandle(backendID: metal, index: 7, generation: 2))
        XCTAssertNotEqual(first, RenderSurfaceHandle(backendID: other, index: 7, generation: 1))
        XCTAssertEqual(RenderFrameDestination.surface(first), .surface(first))
    }

    private func declaration(named start: String, endingBefore end: String, in source: String) throws -> Substring {
        let startRange = try XCTUnwrap(source.range(of: start))
        let endRange = try XCTUnwrap(source.range(of: end, range: startRange.upperBound..<source.endIndex))
        return source[startRange.lowerBound..<endRange.lowerBound]
    }

    private func source(_ relativePath: String) throws -> String {
        try String(contentsOf: sourcesRoot().appendingPathComponent(relativePath), encoding: .utf8)
    }

    private func neutralSwiftFiles() -> [URL] {
        let root = sourcesRoot()
        return ["Assets", "Rendering", "Runtime"].flatMap { directory -> [URL] in
            let directoryURL = root.appendingPathComponent(directory)
            guard let enumerator = FileManager.default.enumerator(
                at: directoryURL,
                includingPropertiesForKeys: nil
            ) else {
                XCTFail("Could not enumerate \(directoryURL.path)")
                return []
            }
            return enumerator.compactMap { $0 as? URL }.filter { $0.pathExtension == "swift" }
        }
    }

    private func relativeSourcePath(_ url: URL) -> String {
        String(url.path.dropFirst(sourcesRoot().path.count + 1))
    }

    private func sourcesRoot() -> URL {
        var directory = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
        while directory.lastPathComponent != "AtomicBase" {
            directory.deleteLastPathComponent()
        }
        return directory.appendingPathComponent("Sources")
    }
}
