//
//  MaterialAdditiveBlendTests.swift
//  AtomicBaseTests
//
//  `SurfaceBlendMode.additive` on the stock materials: routing into the transparent queue, the hot
//  flag, the sorted raster path (offscreen still), the weighted-OIT live path (its own draw into the
//  scene colour before the composite), the path tracer letting rays through, and the formats.
//

import Foundation
import Metal
import XCTest
@testable import AtomicBase

@MainActor
final class MaterialAdditiveBlendTests: XCTestCase {
    private let size = CGSize(width: 64, height: 64)

    // MARK: - Contract

    func testAdditiveRoutesToTheTransparentQueueAndFlagsTheItem() {
        func snapshot(_ mode: SurfaceBlendMode) -> RasterMaterialSnapshot {
            .texture(RenderTextureMaterialSnapshot(material: TextureMaterial(blendMode: mode)))
        }
        XCTAssertEqual(snapshot(.additive).rasterTransmission, 1,
                       "an additive surface is transparent for routing: no depth write, no shadow")
        XCTAssertTrue(snapshot(.additive).rasterBlendsAdditively)
        XCTAssertFalse(snapshot(.alphaBlend).rasterBlendsAdditively)
        XCTAssertFalse(snapshot(.opaque).rasterBlendsAdditively)
        XCTAssertTrue(RasterMaterialSnapshot.basic(RenderBasicMaterialSnapshot(material: BasicMaterial(blendMode: .additive)))
            .rasterBlendsAdditively)

        let projection = RasterMaterialProjection(snapshot(.additive))
        XCTAssertTrue(projection.isAdditive)
        XCTAssertEqual(projection.transmission, 1)
        XCTAssertFalse(RasterMaterialProjection(snapshot(.alphaBlend)).isAdditive)

        XCTAssertEqual(MaterialUniforms.surface(color: Vector3(1, 1, 1), blendMode: .additive).alphaMask.w, 1,
                       "coverage is the resolved opacity, as for alpha blend")
    }

    func testPathTracerLetsRaysThroughAdditiveSurfaces() {
        func threshold(_ material: RenderMaterialSnapshot) -> Float {
            MetalPathTracerPass.materialTriangleLanes(for: material, textureSlotsByReference: [:]).opacityThreshold
        }
        XCTAssertGreaterThan(threshold(.basic(RenderBasicMaterialSnapshot(material: BasicMaterial(blendMode: .additive)))), 1,
                             "no coverage reaches the threshold, so every hit is skipped")
        XCTAssertGreaterThan(threshold(.texture(RenderTextureMaterialSnapshot(material: TextureMaterial(blendMode: .additive)))), 1)
        XCTAssertEqual(threshold(.basic(RenderBasicMaterialSnapshot(material: BasicMaterial()))), 0)
    }

    // MARK: - Raster

    /// Sorted transparency (the offscreen still): a green quad at half coverage over a red backdrop
    /// adds its green and leaves the red whole, where alpha blend would halve the red.
    func testSortedAdditiveAddsToTheBackground() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal unavailable") }
        let renderer = try MetalRenderer()
        let added = try Self.meanCentre(await renderer.renderImage(
            scene: Self.scene(mode: .additive).scene, camera: Self.scene(mode: .additive).camera,
            size: size, supersampleFactor: 1))
        let blended = try Self.meanCentre(await renderer.renderImage(
            scene: Self.scene(mode: .alphaBlend).scene, camera: Self.scene(mode: .alphaBlend).camera,
            size: size, supersampleFactor: 1))
        XCTAssertGreaterThan(added.red, 240, "addition must leave the backdrop whole (got \(added))")
        XCTAssertGreaterThan(added.green, 90, "half the quad's green must be added (got \(added))")
        XCTAssertLessThan(added.green, 230, "only half of it: coverage scales what is added (got \(added))")
        XCTAssertGreaterThan(added.red, blended.red + 30, "alpha blend hides part of the backdrop, addition does not "
                             + "(additive \(added), alpha \(blended))")
    }

    /// The live frame with weighted OIT: the additive quad draws into the scene colour on its own and
    /// still adds; an alpha-blended quad in front of it, composited by OIT afterwards, dims it.
    func testWeightedOITFrameAddsAndDimsAdditiveBehindTransparentSurfaces() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal unavailable") }
        let renderer = try MetalRenderer()

        let alone = Self.scene(mode: .additive, cornerCard: true)
        let addedImage = await renderer.renderAccumulatedImage(
            scene: alone.scene, camera: alone.camera, size: size, frames: 1)
        XCTAssertTrue(renderer.stats.usedWeightedOIT,
                      "the corner card is an ordinary transparent surface, so the frame must use weighted OIT")
        let added = try Self.meanCentre(addedImage)
        XCTAssertGreaterThan(added.red, 240, "addition must leave the backdrop whole (got \(added))")
        XCTAssertGreaterThan(added.green, 90, "the additive quad must not be lost to the OIT targets (got \(added))")

        let covered = Self.scene(mode: .additive, cornerCard: true, frontVeil: true)
        let dimmed = try Self.meanCentre(await renderer.renderAccumulatedImage(
            scene: covered.scene, camera: covered.camera, size: size, frames: 1))
        XCTAssertTrue(renderer.stats.usedWeightedOIT)
        XCTAssertLessThan(dimmed.green, added.green * 0.85,
                          "a transparent veil in front must dim the glow behind it (alone \(added), veiled \(dimmed))")
        XCTAssertGreaterThan(dimmed.blue, 60, "the veil itself must show (got \(dimmed))")
    }

    /// A frame whose only transparent surface adds keeps sorted transparency: weighted OIT would open
    /// its targets for nothing.
    func testAdditiveOnlyFrameKeepsSortedTransparency() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal unavailable") }
        let renderer = try MetalRenderer()
        let alone = Self.scene(mode: .additive)
        let added = try Self.meanCentre(await renderer.renderAccumulatedImage(
            scene: alone.scene, camera: alone.camera, size: size, frames: 1))
        XCTAssertFalse(renderer.stats.usedWeightedOIT)
        XCTAssertGreaterThan(added.red, 240, "got \(added)")
        XCTAssertGreaterThan(added.green, 90, "got \(added)")
    }

    // MARK: - Formats

    func testMaterialDocumentAndSceneCarryAdditive() async throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("atomic-additive-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }

        let glow = BasicMaterial(color: Vector3(0, 1, 0), blendMode: .additive)
        let data = try JSONEncoder().encode(AtomicMaterialAssetDocument(material: glow, targetDirectoryURL: directory))
        XCTAssertTrue(String(decoding: data, as: UTF8.self).contains("\"blendMode\":\"additive\""))
        let decoded = try JSONDecoder().decode(AtomicMaterialAssetDocument.self, from: data)
        let restored = try XCTUnwrap(try decoded.makeMaterial(baseURL: directory) as? BasicMaterial)
        XCTAssertEqual(restored.blendMode, .additive)

        let sceneURL = directory.appendingPathComponent("glow.ascene")
        try Data("""
        {"version":1,"nodes":[{"name":"Glow","primitive":{"type":"quad"},
          "material":{"type":"basic","blendMode":"additive"}}]}
        """.utf8).write(to: sceneURL)
        let loader = AtomicSceneAssetLoader()
        let loaded = try await loader.load(
            AssetLoadRequest(url: sceneURL, requestedKind: .scene),
            context: AssetLoadingContext(registry: AssetRegistry(loaders: [loader])))
        guard case .scene(let asset) = loaded, case .basic(let descriptor)? = asset.nodes.first?.material else {
            return XCTFail("expected a scene with a basic material")
        }
        XCTAssertEqual(descriptor.blendMode, .additive)
    }

    // MARK: - Helpers

    private struct Color: CustomStringConvertible {
        var red: Double, green: Double, blue: Double
        var description: String { String(format: "r%.0f g%.0f b%.0f", red, green, blue) }
    }

    private static func solidTexture(red: UInt8, green: UInt8, blue: UInt8, alpha: UInt8) -> TextureReference {
        let side = 8
        var bytes = [UInt8](repeating: 0, count: side * side * 4)
        for index in stride(from: 0, to: bytes.count, by: 4) {
            bytes[index] = red; bytes[index + 1] = green; bytes[index + 2] = blue; bytes[index + 3] = alpha
        }
        let asset = DynamicTextureAsset(width: side, height: side, mipmapped: false, initialBytes: bytes)
        return TextureReference.dynamic(asset, colorEncoding: .sRGB).pinDynamicTextureForRenderFrame()
    }

    private static func card(red: UInt8 = 0, green: UInt8 = 0, blue: UInt8 = 0, alpha: UInt8,
                             mode: SurfaceBlendMode) -> TextureMaterial {
        TextureMaterial(diffuse: solidTexture(red: red, green: green, blue: blue, alpha: alpha),
                        lightingEnabled: false, blendMode: mode, cullMode: .none)
    }

    /// An unlit red backdrop, a green quad at half coverage filling the view, and optionally a small
    /// alpha-blended card in a corner (outside the measured centre, to make the frame use weighted
    /// OIT) and a half-covering blue veil in front of the quad.
    private static func scene(mode: SurfaceBlendMode, cornerCard: Bool = false,
                              frontVeil: Bool = false) -> (scene: Scene, camera: Node) {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear), ambientLight: .none))
        let camera = scene.addCamera(position: Vector3(0, 0, 2), lookAt: .zero, fov: 50)
        scene.addMesh(name: "Backdrop", mesh: Primitives.quad(size: 8),
                      material: BasicMaterial(color: Vector3(1, 0, 0), lightingEnabled: false),
                      position: Vector3(0, 0, -4))
        scene.addMesh(name: "Glow", mesh: Primitives.quad(size: 2),
                      material: card(green: 255, alpha: 128, mode: mode))
        if cornerCard {
            scene.addMesh(name: "Corner", mesh: Primitives.quad(size: 0.2),
                          material: card(blue: 255, alpha: 128, mode: .alphaBlend),
                          position: Vector3(0.75, 0.75, 0.1))
        }
        if frontVeil {
            scene.addMesh(name: "Veil", mesh: Primitives.quad(size: 2),
                          material: card(blue: 255, alpha: 160, mode: .alphaBlend),
                          position: Vector3(0, 0, 0.5))
        }
        return (scene, camera)
    }

    /// Mean colour of the frame's middle, where only the quads over the backdrop are visible.
    private static func meanCentre(_ rendered: RenderedImage?) throws -> Color {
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
