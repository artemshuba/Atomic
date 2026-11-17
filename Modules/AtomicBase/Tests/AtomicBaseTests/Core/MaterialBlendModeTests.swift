//
//  MaterialBlendModeTests.swift
//  AtomicBaseTests
//
//  `SurfaceBlendMode.alphaBlend` on the stock materials: routing into the transparent queue, the
//  uniform flag, coverage from the base-colour alpha or a dedicated opacity map in a raster render,
//  the path-tracer approximation, and `.amaterial` / `.ascene` round-trips.
//

import Foundation
import Metal
import XCTest
@testable import AtomicBase

@MainActor
final class MaterialBlendModeTests: XCTestCase {
    private static let renderSize = 64

    // MARK: - Contract

    func testBlendModeDefaultsToOpaqueAndRoutesAlphaBlendToTheTransparentQueue() {
        XCTAssertEqual(SurfaceProperties().blendMode, .opaque)
        let opaque = TextureMaterial()
        XCTAssertEqual(RasterMaterialSnapshot.texture(RenderTextureMaterialSnapshot(material: opaque)).rasterTransmission, 0)

        let blended = TextureMaterial(blendMode: .alphaBlend)
        XCTAssertEqual(blended.blendMode, .alphaBlend)
        XCTAssertEqual(blended.surface.blendMode, .alphaBlend)
        XCTAssertEqual(RasterMaterialSnapshot.texture(RenderTextureMaterialSnapshot(material: blended)).rasterTransmission, 1,
                       "an alpha-blended surface is transparent for routing, so it writes no depth and casts no shadow")
        XCTAssertEqual(blended.surface.transmission, 0, "routing must not turn it into glass")
        XCTAssertEqual((blended as any Material).rasterTransmission, 1)

        let basic = BasicMaterial(blendMode: .alphaBlend)
        XCTAssertEqual(RasterMaterialSnapshot.basic(RenderBasicMaterialSnapshot(material: basic)).rasterTransmission, 1)
        var descriptor = TextureMaterialDescriptor()
        descriptor.blendMode = .alphaBlend
        XCTAssertEqual(descriptor.surface.blendMode, .alphaBlend)
    }

    func testUniformsFlagAlphaBlendOnlyWhenSet() {
        XCTAssertEqual(MaterialUniforms.surface(color: Vector3(1, 1, 1)).alphaMask, .zero,
                       "an opaque material must encode exactly as before")
        let blended = MaterialUniforms.surface(color: Vector3(1, 1, 1), blendMode: .alphaBlend, hasOpacityTexture: true)
        XCTAssertEqual(blended.alphaMask, SIMD4<Float>(0, 1, 0, 1))
    }

    func testPathTracerTreatsAlphaBlendAsAHalfCoverageCutout() {
        let diffuse = TextureReference.file(URL(fileURLWithPath: "/tmp/albedo.png"), colorEncoding: .sRGB)
        let mask = TextureReference.file(URL(fileURLWithPath: "/tmp/mask.png"), colorEncoding: .linear)
        let slots: [TextureReference: Float] = [diffuse: 0, mask: 1]
        func lanes(_ material: TextureMaterial) -> (Float, Float) {
            let packed = MetalPathTracerPass.materialTriangleLanes(
                for: .texture(RenderTextureMaterialSnapshot(material: material)), textureSlotsByReference: slots)
            return (packed.opacityThreshold, packed.textureSlots3.y)
        }
        let blended = lanes(TextureMaterial(diffuse: diffuse, opacityTexture: mask, blendMode: .alphaBlend))
        XCTAssertEqual(blended.0, 0.5, accuracy: 1e-6)
        XCTAssertEqual(blended.1, 1, "the opacity map drives the approximation too")
        XCTAssertEqual(lanes(TextureMaterial(diffuse: diffuse, opacityThreshold: 0.8, blendMode: .alphaBlend)).0,
                       0.8, accuracy: 1e-6, "a higher authored threshold wins")
        XCTAssertEqual(lanes(TextureMaterial(diffuse: diffuse)).0, 0)
    }

    // MARK: - Raster

    /// A green quad at half coverage over a red backdrop, both unlit: the result mixes both colours.
    /// The same quad left opaque hides the backdrop, so the blend comes from the mode, not the texture.
    func testRasterAlphaBlendMixesWithTheBackground() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal unavailable") }
        let renderer = try MetalRenderer()

        let blended = try await Self.render(alpha: 128, opacity: nil, mode: .alphaBlend, renderer: renderer)
        XCTAssertGreaterThan(blended.red, 90, "half the red backdrop must show through (got \(blended))")
        XCTAssertGreaterThan(blended.green, 90, "half the green quad must show (got \(blended))")
        XCTAssertLessThan(abs(blended.red - blended.green), 50, "half coverage mixes evenly (got \(blended))")

        let opaque = try await Self.render(alpha: 128, opacity: nil, mode: .opaque, renderer: renderer)
        XCTAssertLessThan(opaque.red, 10, "an opaque quad ignores its texture alpha (got \(opaque))")
        XCTAssertGreaterThan(opaque.green, 200)
    }

    /// A dedicated opacity map replaces the base-colour alpha as coverage.
    func testRasterAlphaBlendReadsTheOpacityMap() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal unavailable") }
        let renderer = try MetalRenderer()
        let hidden = try await Self.render(alpha: 255, opacity: 0, mode: .alphaBlend, renderer: renderer)
        XCTAssertGreaterThan(hidden.red, 200, "zero opacity must leave the backdrop (got \(hidden))")
        XCTAssertLessThan(hidden.green, 20)
        let shown = try await Self.render(alpha: 0, opacity: 255, mode: .alphaBlend, renderer: renderer)
        XCTAssertGreaterThan(shown.green, 200, "full opacity must show the quad (got \(shown))")
        XCTAssertLessThan(shown.red, 20)
    }

    // MARK: - Formats

    func testMaterialDocumentRoundTripsBlendModeAndOmitsItWhenOpaque() throws {
        let directory = URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
        let blended = TextureMaterial(diffuse: .file(directory.appendingPathComponent("decal.png")), blendMode: .alphaBlend)
        let document = AtomicMaterialAssetDocument(material: blended, targetDirectoryURL: directory)
        XCTAssertEqual(document.blendMode, .alphaBlend)
        let data = try JSONEncoder().encode(document)
        XCTAssertTrue(String(decoding: data, as: UTF8.self).contains("\"blendMode\":\"alphaBlend\""))
        let decoded = try JSONDecoder().decode(AtomicMaterialAssetDocument.self, from: data)
        let restored = try XCTUnwrap(try decoded.makeMaterial(baseURL: directory) as? TextureMaterial)
        XCTAssertEqual(restored.blendMode, .alphaBlend)

        let opaque = AtomicMaterialAssetDocument(material: BasicMaterial(), targetDirectoryURL: directory)
        XCTAssertNil(opaque.blendMode)
        XCTAssertFalse(String(decoding: try JSONEncoder().encode(opaque), as: UTF8.self).contains("blendMode"),
                       "opaque materials must save exactly as before the field existed")
    }

    func testSceneMaterialLoadsBlendModeAndRejectsUnknownModes() async throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("atomic-blend-scene-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }

        func load(_ mode: String) async throws -> SceneAsset {
            let scene = """
            {"version":1,"nodes":[{"name":"Decal","primitive":{"type":"quad"},
              "material":{"type":"basic","blendMode":"\(mode)"}}]}
            """
            let sceneURL = directory.appendingPathComponent("\(mode).ascene")
            try Data(scene.utf8).write(to: sceneURL)
            let loader = AtomicSceneAssetLoader()
            let loaded = try await loader.load(
                AssetLoadRequest(url: sceneURL, requestedKind: .scene),
                context: AssetLoadingContext(registry: AssetRegistry(loaders: [loader])))
            guard case .scene(let asset) = loaded else { throw XCTSkip("not a scene") }
            return asset
        }
        let asset = try await load("alphaBlend")
        guard case .basic(let descriptor)? = asset.nodes.first?.material else {
            return XCTFail("expected a basic material")
        }
        XCTAssertEqual(descriptor.blendMode, .alphaBlend)

        do {
            _ = try await load("glow")
            XCTFail("an unknown blend mode must be rejected")
        } catch let error as AtomicSceneAssetLoaderError {
            guard case .unsupportedMaterialBlendMode(_, let mode, _) = error else {
                return XCTFail("unexpected error \(error)")
            }
            XCTAssertEqual(mode, "glow")
        }
    }

    // MARK: - Helpers

    private struct Color: CustomStringConvertible {
        var red: Double, green: Double, blue: Double
        var description: String { String(format: "r%.0f g%.0f b%.0f", red, green, blue) }
    }

    private static func solidTexture(rgb: UInt8, alpha: UInt8, encoding: ColorEncoding) -> TextureReference {
        let side = 8
        var bytes = [UInt8](repeating: rgb, count: side * side * 4)
        for index in stride(from: 3, to: bytes.count, by: 4) { bytes[index] = alpha }
        let asset = DynamicTextureAsset(width: side, height: side, mipmapped: false, initialBytes: bytes)
        return TextureReference.dynamic(asset, colorEncoding: encoding).pinDynamicTextureForRenderFrame()
    }

    /// Mean colour of the frame's middle, where only the quad (over the backdrop) is visible.
    private static func render(alpha: UInt8, opacity: UInt8?, mode: SurfaceBlendMode,
                               renderer: MetalRenderer) async throws -> Color {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear), ambientLight: .none))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 2), lookAt: .zero, fov: 50)
        scene.addMesh(name: "Backdrop", mesh: Primitives.quad(size: 8),
                      material: BasicMaterial(color: Vector3(1, 0, 0), lightingEnabled: false),
                      position: Vector3(0, 0, -4))
        let quad = TextureMaterial(
            diffuse: solidTexture(rgb: 255, alpha: alpha, encoding: .sRGB),
            opacityTexture: opacity.map { solidTexture(rgb: $0, alpha: 255, encoding: .linear) },
            lightingEnabled: false, blendMode: mode, cullMode: .none)
        quad.color = Vector3(0, 1, 0)
        scene.addMesh(name: "Quad", mesh: Primitives.quad(size: 2), material: quad)
        let rendered = await renderer.renderImage(
            scene: scene, camera: cameraNode,
            size: CGSize(width: renderSize, height: renderSize), supersampleFactor: 1)
        let image = try XCTUnwrap(rendered)
        var r = 0.0, g = 0.0, b = 0.0, n = 0.0
        for y in (image.height * 3 / 8)..<(image.height * 5 / 8) {
            for x in (image.width * 3 / 8)..<(image.width * 5 / 8) {
                let base = (y * image.width + x) * 4
                r += Double(image.rgba8Pixels[base])
                g += Double(image.rgba8Pixels[base + 1])
                b += Double(image.rgba8Pixels[base + 2])
                n += 1
            }
        }
        return Color(red: r / n, green: g / n, blue: b / n)
    }
}
