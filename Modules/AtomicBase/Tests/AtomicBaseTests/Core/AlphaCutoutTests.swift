//
//  AlphaCutoutTests.swift
//  AtomicBaseTests
//
//  Alpha-cutout (opacity threshold) material channel: scalar contract, GPU/uniform packing,
//  `.amaterial` / `.ascene` round-trips, ModelIO import inference, and end-to-end raster and
//  path-traced renders proving a masked texel shows the background through it.
//

import CoreGraphics
import Foundation
import ImageIO
import Metal
import UniformTypeIdentifiers
import XCTest
@testable import AtomicBase

@MainActor
final class AlphaCutoutTests: XCTestCase {

    // MARK: - Channel contract

    func testOpacityThresholdDefaultsToDisabledAndClamps() {
        XCTAssertEqual(SurfaceProperties().opacityThreshold, 0, "the channel must default to off")

        var surface = SurfaceProperties(opacityThreshold: 0.5)
        XCTAssertEqual(surface.opacityThreshold, 0.5)
        surface.opacityThreshold = 3
        XCTAssertEqual(surface.opacityThreshold, 1, "above-range thresholds clamp to 1")
        surface.opacityThreshold = -1
        XCTAssertEqual(surface.opacityThreshold, 0, "below-range thresholds clamp to 0")

        // Mirrored onto both material classes and both descriptors.
        let basic = BasicMaterial(opacityThreshold: 0.25)
        XCTAssertEqual(basic.opacityThreshold, 0.25)
        XCTAssertEqual(basic.surface.opacityThreshold, 0.25)
        let textured = TextureMaterial(opacityThreshold: 0.75)
        XCTAssertEqual(textured.opacityThreshold, 0.75)
        XCTAssertEqual(TextureMaterialDescriptor(opacityThreshold: 0.4).opacityThreshold, 0.4)
        XCTAssertEqual(BasicMaterialDescriptor(opacityThreshold: 0.4).opacityThreshold, 0.4)
    }

    // MARK: - GPU packing

    func testMaterialUniformsEncodeCutoutLaneAndStayZeroWhenDisabled() {
        let off = MaterialUniforms.surface(color: Vector3(1, 1, 1))
        XCTAssertEqual(off.alphaMask, .zero,
                       "a material without the channel must encode exactly as it did before it existed")

        let on = MaterialUniforms.surface(color: Vector3(1, 1, 1), opacityThreshold: 0.5, hasOpacityTexture: true)
        XCTAssertEqual(on.alphaMask.x, 0.5, accuracy: 1e-6)
        XCTAssertEqual(on.alphaMask.y, 1, "a bound mask map selects the red-channel source")

        let clamped = MaterialUniforms.surface(color: Vector3(1, 1, 1), opacityThreshold: 4)
        XCTAssertEqual(clamped.alphaMask.x, 1)
        XCTAssertEqual(clamped.alphaMask.y, 0, "no mask map means the base-colour alpha source")
    }

    func testPathTracerPackingCarriesThresholdAndMaskSlot() {
        let mask = TextureReference.file(URL(fileURLWithPath: "/tmp/mask.png"), colorEncoding: .linear)
        let diffuse = TextureReference.file(URL(fileURLWithPath: "/tmp/albedo.png"), colorEncoding: .sRGB)
        let material = TextureMaterial(
            diffuse: diffuse, opacityTexture: mask, opacityThreshold: 0.5)
        let snapshot = RenderMaterialSnapshot.texture(RenderTextureMaterialSnapshot(material: material))
        let slots: [TextureReference: Float] = [diffuse: 0, mask: 1]
        let lanes = MetalPathTracerPass.materialTriangleLanes(for: snapshot, textureSlotsByReference: slots)

        XCTAssertEqual(lanes.opacityThreshold, 0.5, accuracy: 1e-6)
        XCTAssertEqual(lanes.textureSlots3.y, 1, "the dedicated mask must resolve to its atlas slot")

        // Without a dedicated map the slot stays -1, which tells the shader to read base-colour alpha.
        let baseAlphaOnly = TextureMaterial(diffuse: diffuse, opacityThreshold: 0.5)
        let baseLanes = MetalPathTracerPass.materialTriangleLanes(
            for: .texture(RenderTextureMaterialSnapshot(material: baseAlphaOnly)),
            textureSlotsByReference: slots)
        XCTAssertEqual(baseLanes.textureSlots3.y, -1)
        XCTAssertEqual(baseLanes.opacityThreshold, 0.5, accuracy: 1e-6)

        // A material without the channel packs the lane at the zero it always held.
        let opaque = TextureMaterial(diffuse: diffuse)
        let opaqueLanes = MetalPathTracerPass.materialTriangleLanes(
            for: .texture(RenderTextureMaterialSnapshot(material: opaque)),
            textureSlotsByReference: slots)
        XCTAssertEqual(opaqueLanes.opacityThreshold, 0)
        XCTAssertEqual(opaqueLanes.textureSlots3.y, -1)
    }

    func testRasterSnapshotReportsCutoutWithoutMakingItTransparent() throws {
        let diffuse = TextureReference.file(URL(fileURLWithPath: "/tmp/albedo.png"), colorEncoding: .sRGB)
        let cutout = TextureMaterial(diffuse: diffuse, opacityThreshold: 0.5)
        let snapshot = RasterMaterialSnapshot.texture(RenderTextureMaterialSnapshot(material: cutout))
        XCTAssertEqual(snapshot.rasterOpacityThreshold, 0.5, accuracy: 1e-6)
        XCTAssertEqual(snapshot.rasterTransmission, 0,
                       "a cutout must stay in the opaque queue — it discards, it does not blend")

        // The prepasses read opacity from the base-colour texture unless a dedicated mask is bound.
        let inputs = try XCTUnwrap(MetalAlphaCutout.inputs(for: snapshot))
        XCTAssertEqual(inputs.reference, diffuse)
        XCTAssertFalse(inputs.usesRedChannel)
        XCTAssertEqual(inputs.threshold, 0.5, accuracy: 1e-6)

        let mask = TextureReference.file(URL(fileURLWithPath: "/tmp/mask.png"), colorEncoding: .linear)
        let masked = TextureMaterial(diffuse: diffuse, opacityTexture: mask, opacityThreshold: 0.5)
        let maskedInputs = MetalAlphaCutout.inputs(
            for: .texture(RenderTextureMaterialSnapshot(material: masked)))
        XCTAssertEqual(maskedInputs?.reference, mask)
        XCTAssertEqual(maskedInputs?.usesRedChannel, true)

        // No threshold, or a threshold with nothing to sample, means no cutout pipeline.
        XCTAssertNil(MetalAlphaCutout.inputs(
            for: .texture(RenderTextureMaterialSnapshot(material: TextureMaterial(diffuse: diffuse)))))
        XCTAssertNil(MetalAlphaCutout.inputs(
            for: .texture(RenderTextureMaterialSnapshot(material: TextureMaterial(opacityThreshold: 0.5)))))
    }

    // MARK: - Formats

    func testMaterialDocumentRoundTripsCutoutChannel() throws {
        let directory = URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
        let material = TextureMaterial(
            diffuse: .file(directory.appendingPathComponent("albedo.png")),
            opacityTexture: .file(directory.appendingPathComponent("mask.png"), colorEncoding: .linear),
            opacityThreshold: 0.5,
            cullMode: .none)
        let document = AtomicMaterialAssetDocument(material: material, targetDirectoryURL: directory)
        XCTAssertEqual(document.opacityThreshold, 0.5)
        XCTAssertEqual(document.opacityTexture, "mask.png")

        let data = try JSONEncoder().encode(document)
        let decoded = try JSONDecoder().decode(AtomicMaterialAssetDocument.self, from: data)
        let restored = try XCTUnwrap(try decoded.makeMaterial(baseURL: directory) as? TextureMaterial)
        XCTAssertEqual(restored.opacityThreshold, 0.5)
        XCTAssertNotNil(restored.opacityTexture)
        XCTAssertEqual(restored.cullMode, .none)
    }

    func testMaterialDocumentWithoutCutoutKeysDecodesAsDisabled() throws {
        // Documents written before the channel existed carry neither key; they must stay opaque.
        let json = """
        {"version":1,"type":"basic","color":[1,1,1],"colorEncoding":"sRGB","roughness":0.5,
         "metallic":0,"specularStrength":0.5,"isEmissive":false,"lightingEnabled":true,
         "usesVertexColor":false,"cullMode":"back"}
        """
        let decoded = try JSONDecoder().decode(
            AtomicMaterialAssetDocument.self, from: Data(json.utf8))
        XCTAssertNil(decoded.opacityThreshold)
        let material = try XCTUnwrap(try decoded.makeMaterial() as? BasicMaterial)
        XCTAssertEqual(material.opacityThreshold, 0)
    }

    func testSceneMaterialLoadsCutoutChannel() async throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("atomic-cutout-scene-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try Self.writeMaskPNG(to: directory.appendingPathComponent("albedo.png"))

        let scene = """
        {"version":1,"nodes":[{"name":"Leaf","primitive":{"type":"cube"},
          "material":{"type":"textured","diffuseTexture":"albedo.png",
                      "opacityThreshold":0.5,"cullMode":"none"}}]}
        """
        let sceneURL = directory.appendingPathComponent("Main.ascene")
        try Data(scene.utf8).write(to: sceneURL)

        let loader = AtomicSceneAssetLoader()
        let registry = AssetRegistry(loaders: [loader])
        let loaded = try await loader.load(
            AssetLoadRequest(url: sceneURL, requestedKind: .scene),
            context: AssetLoadingContext(registry: registry))
        guard case .scene(let sceneAsset) = loaded else { return XCTFail("expected a scene asset") }
        let node = try XCTUnwrap(sceneAsset.nodes.first)
        guard case .textured(let descriptor)? = node.material else {
            return XCTFail("expected a textured material")
        }
        XCTAssertEqual(descriptor.opacityThreshold, 0.5)
        XCTAssertEqual(descriptor.cullMode, .none)
    }

    // MARK: - ModelIO import

    /// A USD `UsdPreviewSurface` whose `opacity` is connected to the base-colour texture's alpha is an
    /// alpha mask. ModelIO reports neither the authored `opacityThreshold` nor the mesh's `doubleSided`
    /// flag, so the importer infers the glTF/USD 0.5 cutoff and a two-sided cull mode from the shape of
    /// the `.opacity` property alone — this test pins that inference.
    func testModelIOImportInfersCutoffAndTwoSidedFromAMaskedOpacity() async throws {
        let descriptor = try await Self.importFirstMaterial(opacityIsTexture: true)
        guard case .textured(let textured) = descriptor else {
            return XCTFail("a masked material must import as textured")
        }
        XCTAssertEqual(textured.opacityThreshold, 0.5,
                       "the importer assumes the glTF/USD default cutoff")
        XCTAssertEqual(textured.cullMode, .none,
                       "masked cards are authored two-sided; back-face culling loses half of them")
        XCTAssertNil(textured.opacityTexture,
                     "the mask is the base-colour file, so opacity comes from its alpha")
        XCTAssertEqual(textured.transmission, 0,
                       "a mask must not be mistaken for glass")
    }

    /// A *scalar* opacity keeps its existing meaning: uniform see-through, mapped to transmission, with
    /// no alpha test and no cull-mode change.
    func testModelIOImportKeepsScalarOpacityAsTransmission() async throws {
        let descriptor = try await Self.importFirstMaterial(opacityIsTexture: false)
        switch descriptor {
        case .textured(let textured):
            XCTAssertEqual(textured.opacityThreshold, 0)
            XCTAssertEqual(textured.cullMode, .back)
            XCTAssertEqual(textured.transmission, 0.75, accuracy: 1e-4)
        case .basic(let basic):
            XCTAssertEqual(basic.opacityThreshold, 0)
            XCTAssertEqual(basic.cullMode, .back)
            XCTAssertEqual(basic.transmission, 0.75, accuracy: 1e-4)
        }
    }

    // MARK: - Raster and path-traced renders

    /// End-to-end raster: a green quad whose left half is opaque and right half is masked out, in front
    /// of a red backdrop. With the cutout on, the masked half shows the backdrop; with it off (the
    /// compatibility default) the same quad renders solid.
    func testRasterCutoutShowsBackgroundThroughTheMaskedHalf() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal unavailable") }
        let renderer = try MetalRenderer()

        let masked = try await Self.renderRaster(threshold: 0.5, renderer: renderer)
        XCTAssertTrue(masked.left.isGreen,
                      "the opaque half must still show the quad (got \(masked.left))")
        XCTAssertTrue(masked.right.isRed,
                      "the masked half must show the backdrop behind it (got \(masked.right))")

        let solid = try await Self.renderRaster(threshold: 0, renderer: renderer)
        XCTAssertTrue(solid.left.isGreen, "threshold 0 must keep the pre-cutout look (got \(solid.left))")
        XCTAssertTrue(solid.right.isGreen,
                      "threshold 0 must not discard anything (got \(solid.right))")
    }

    /// A masked texel must not write depth, whatever the draw order. The opaque queue is sorted by render
    /// state, not scene order, so a card can be drawn before the surface behind it — two textured,
    /// back-culled materials go by material slot. The forward fragment used to discard the section cut
    /// and the cutout in two separate calls, and with that shape the GPU kept the depth of texels the
    /// cutout rejected: a fully transparent card drawn first hid the red quad behind it and the blue
    /// backdrop drawn before both showed through. Both scene orders run, so whichever one the sort draws
    /// cutout-first is covered.
    func testRasterMaskedTexelsDoNotOccludeSurfacesDrawnAfterThem() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal unavailable") }
        let renderer = try MetalRenderer()
        for cutoutAddedFirst in [false, true] {
            let scene = Scene(environment: SceneEnvironment(
                background: .color(Vector3(0, 0, 0), colorEncoding: .linear),
                ambientLight: .none))
            let cameraNode = scene.addCamera(position: Vector3(0, 0, 2), lookAt: .zero, fov: 50)
            scene.addMesh(name: "Backdrop", mesh: Primitives.quad(size: 8),
                          material: BasicMaterial(color: Vector3(0, 0, 1), lightingEnabled: false),
                          position: Vector3(0, 0, -4))

            let surface = TextureMaterial(diffuse: Self.makeSolidTexture(alpha: 255), lightingEnabled: false)
            surface.color = Vector3(1, 0, 0)
            let card = TextureMaterial(diffuse: Self.makeSolidTexture(alpha: 0), lightingEnabled: false,
                                       opacityThreshold: 0.5, cullMode: .back)
            card.color = Vector3(0, 1, 0)
            func addSurface() {
                scene.addMesh(name: "Surface", mesh: Primitives.quad(size: 2), material: surface,
                              position: Vector3(0, 0, -0.05))
            }
            func addCard() {
                scene.addMesh(name: "Card", mesh: Primitives.quad(size: 2), material: card)
            }
            if cutoutAddedFirst { addCard(); addSurface() } else { addSurface(); addCard() }

            let rendered = await renderer.renderImage(
                scene: scene, camera: cameraNode,
                size: CGSize(width: Self.renderSize, height: Self.renderSize), supersampleFactor: 1)
            let regions = Self.regions(of: try XCTUnwrap(rendered))
            for (side, color) in [("left", regions.left), ("right", regions.right)] {
                XCTAssertTrue(color.isRed,
                              "card added \(cutoutAddedFirst ? "first" : "second"): the surface behind a "
                              + "fully masked card must stay visible on the \(side) (got \(color))")
            }
        }
    }

    /// The same scene through the path tracer, on both backends: masked texels must be transparent to
    /// primary rays, and the hardware and software traversals must agree.
    func testPathTracerCutoutShowsBackgroundThroughTheMaskedHalf() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let library = try Self.makeAtomicBaseLibrary()
        let renderer = await RenderActor.shared.run {
            MetalPathTracerStillImageRenderer(device: device, queue: queue)
        }

        for backend in [RayTracingBackend.compute, .automatic] {
            let masked = try await Self.renderPathTraced(
                threshold: 0.5, backend: backend, renderer: renderer, library: library, device: device)
            XCTAssertTrue(masked.left.isGreen,
                          "\(backend): the opaque half must show the quad (got \(masked.left))")
            XCTAssertTrue(masked.right.isRed,
                          "\(backend): the masked half must show the backdrop (got \(masked.right))")

            let solid = try await Self.renderPathTraced(
                threshold: 0, backend: backend, renderer: renderer, library: library, device: device)
            XCTAssertTrue(solid.right.isGreen,
                          "\(backend): threshold 0 must not discard anything (got \(solid.right))")
        }
    }

    /// A close opaque layer remains visible through a cutout even far from the ray origin.
    func testDistantCutoutDoesNotSkipCloseOpaqueLayer() async throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let library = try Self.makeAtomicBaseLibrary()
        let renderer = await RenderActor.shared.run {
            MetalPathTracerStillImageRenderer(device: device, queue: queue)
        }
        for backend in [RayTracingBackend.compute, .hardware] {
            if backend == .hardware && !device.supportsRaytracing { continue }
            for distance: Float in [100, 1000] {
                let regions = try await Self.renderPathTraced(
                    threshold: 0.5, backend: backend, renderer: renderer, library: library,
                    device: device, cameraDistance: distance, backdropGap: distance * 0.00005)
                XCTAssertTrue(regions.left.isGreen, "\(backend), \(distance): opaque mask half \(regions.left)")
                XCTAssertTrue(regions.right.isRed, "\(backend), \(distance): close opaque backdrop \(regions.right)")
            }
        }
    }

    // MARK: - Fixtures

    /// Mean colour of a screen region, and the two identity checks the render tests assert on. Comparing
    /// which channel dominates keeps the assertions independent of exposure and tone mapping while still
    /// pinning *which surface* is visible, not merely that something changed.
    private struct RegionColor: CustomStringConvertible {
        var red: Double
        var green: Double
        var blue: Double

        var isGreen: Bool { green > red * 2 && green > 20 }
        var isRed: Bool { red > green * 2 && red > 20 }
        var description: String {
            String(format: "r%.0f g%.0f b%.0f", red, green, blue)
        }
    }

    private struct RenderRegions {
        var left: RegionColor
        var right: RegionColor
    }

    private static let renderSize = 64

    /// Left half opaque, right half fully transparent; RGB is white so the material's own base colour
    /// decides the visible tint.
    /// A white texture with one alpha everywhere: 255 for an opaque surface, 0 for a card with nothing
    /// left after the cutout.
    private static func makeSolidTexture(alpha: UInt8) -> TextureReference {
        let side = 8
        var bytes = [UInt8](repeating: 255, count: side * side * 4)
        for index in stride(from: 3, to: bytes.count, by: 4) { bytes[index] = alpha }
        let asset = DynamicTextureAsset(width: side, height: side, mipmapped: false, initialBytes: bytes)
        return TextureReference.dynamic(asset, colorEncoding: .sRGB).pinDynamicTextureForRenderFrame()
    }

    private static func makeHalfMaskedTexture() -> TextureReference {
        let side = 8
        var bytes: [UInt8] = []
        bytes.reserveCapacity(side * side * 4)
        for _ in 0..<side {
            for x in 0..<side {
                let alpha: UInt8 = x < side / 2 ? 255 : 0
                bytes.append(contentsOf: [255, 255, 255, alpha])
            }
        }
        let asset = DynamicTextureAsset(width: side, height: side, mipmapped: false, initialBytes: bytes)
        return TextureReference.dynamic(asset, colorEncoding: .sRGB).pinDynamicTextureForRenderFrame()
    }

    /// A green masked quad filling the frame, with a red backdrop behind it. Both unlit, so the pixels
    /// report which surface won rather than how it was shaded.
    private static func makeCutoutScene(threshold: Float, cameraDistance: Float = 2, backdropGap: Float = 4) -> (Scene, CameraComponent, Node) {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear),
            ambientLight: .none))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, cameraDistance), lookAt: .zero, fov: 50)

        let backdrop = BasicMaterial(color: Vector3(1, 0, 0), lightingEnabled: false)
        scene.addMesh(name: "Backdrop", mesh: Primitives.quad(size: cameraDistance * 4), material: backdrop,
                      position: Vector3(0, 0, -backdropGap))

        let leaf = TextureMaterial(
            diffuse: makeHalfMaskedTexture(),
            lightingEnabled: false,
            opacityThreshold: threshold,
            cullMode: .none)
        leaf.color = Vector3(0, 1, 0)
        scene.addMesh(name: "Leaf", mesh: Primitives.quad(size: cameraDistance), material: leaf)

        let camera = cameraNode.getComponent(CameraComponent.self)!
        return (scene, camera, cameraNode)
    }

    /// Mean colour of a band well inside each half, away from the mask's own boundary so bilinear
    /// filtering across the seam cannot decide the result.
    private static func regions(of image: RenderedImage) -> RenderRegions {
        func mean(xRange: Range<Int>) -> RegionColor {
            var r = 0.0, g = 0.0, b = 0.0, n = 0.0
            for y in (image.height / 4)..<(image.height * 3 / 4) {
                for x in xRange {
                    let base = (y * image.width + x) * 4
                    r += Double(image.rgba8Pixels[base])
                    g += Double(image.rgba8Pixels[base + 1])
                    b += Double(image.rgba8Pixels[base + 2])
                    n += 1
                }
            }
            return RegionColor(red: r / n, green: g / n, blue: b / n)
        }
        let w = image.width
        return RenderRegions(
            left: mean(xRange: (w * 12 / 100)..<(w * 38 / 100)),
            right: mean(xRange: (w * 62 / 100)..<(w * 88 / 100)))
    }

    private static func renderRaster(threshold: Float, renderer: MetalRenderer) async throws -> RenderRegions {
        let (scene, camera, cameraNode) = makeCutoutScene(threshold: threshold)
        _ = camera
        let rendered = await renderer.renderImage(
            scene: scene, camera: cameraNode,
            size: CGSize(width: renderSize, height: renderSize), supersampleFactor: 1)
        return regions(of: try XCTUnwrap(rendered))
    }

    private static func renderPathTraced(
        threshold: Float,
        backend: RayTracingBackend,
        renderer: MetalPathTracerStillImageRenderer,
        library: MTLLibrary,
        device: MTLDevice,
        cameraDistance: Float = 2,
        backdropGap: Float = 4
    ) async throws -> RenderRegions {
        let (scene, camera, _) = makeCutoutScene(threshold: threshold, cameraDistance: cameraDistance, backdropGap: backdropGap)
        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let rendered = await renderer.renderImage(
            snapshot: snapshot,
            backend: backend,
            targetWidth: renderSize,
            targetHeight: renderSize,
            supersampleFactor: 1,
            exposure: 0,
            toneMappingMode: .none,
            qualitySettings: RendererPathTracerSettings(
                maxBounces: 1, denoiseStrength: 0, upscalerMode: .native,
                samplingBudget: .fixedSamples(16), lightSampling: .nee),
            library: library,
            resourceCache: MetalResourceCache(device: device))
        return regions(of: try XCTUnwrap(rendered))
    }

    /// Writes a 2×1 PNG whose left texel is opaque and right texel transparent — enough for ModelIO to
    /// resolve a real texture file for both the base colour and the opacity input.
    private static func writeMaskPNG(to url: URL) throws {
        let width = 2, height = 1
        var bytes: [UInt8] = [255, 255, 255, 255, 255, 255, 255, 0]
        let context = CGContext(
            data: &bytes, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4,
            space: CGColorSpace(name: CGColorSpace.sRGB)!,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
        guard let image = context?.makeImage(),
              let destination = CGImageDestinationCreateWithURL(
                url as CFURL, UTType.png.identifier as CFString, 1, nil) else {
            throw XCTSkip("PNG encoding unavailable")
        }
        CGImageDestinationAddImage(destination, image, nil)
        CGImageDestinationFinalize(destination)
    }

    /// Builds a minimal `.usda` with one quad and one `UsdPreviewSurface`, then imports it through the
    /// engine's ModelIO loader and returns the resulting material descriptor.
    private static func importFirstMaterial(opacityIsTexture: Bool) async throws -> MaterialAsset {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("atomic-cutout-import-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try writeMaskPNG(to: directory.appendingPathComponent("albedo.png"))

        let opacityInput = opacityIsTexture
            ? "float inputs:opacity.connect = </Root/mat/tex.outputs:a>\n                float inputs:opacityThreshold = 0.5"
            : "float inputs:opacity = 0.25"
        let usda = """
        #usda 1.0
        (
            defaultPrim = "Root"
            upAxis = "Y"
        )

        def Xform "Root"
        {
            def Mesh "Quad" (
                prepend apiSchemas = ["MaterialBindingAPI"]
            )
            {
                uniform bool doubleSided = 1
                float3[] extent = [(-1, -1, 0), (1, 1, 0)]
                int[] faceVertexCounts = [3, 3]
                int[] faceVertexIndices = [0, 1, 2, 0, 2, 3]
                rel material:binding = </Root/mat>
                point3f[] points = [(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)]
                texCoord2f[] primvars:st = [(0, 0), (1, 0), (1, 1), (0, 1)] (
                    interpolation = "vertex"
                )
            }

            def Material "mat"
            {
                token outputs:surface.connect = </Root/mat/surface.outputs:surface>

                def Shader "surface"
                {
                    uniform token info:id = "UsdPreviewSurface"
                    color3f inputs:diffuseColor.connect = </Root/mat/tex.outputs:rgb>
                    float inputs:metallic = 0
                    \(opacityInput)
                    float inputs:roughness = 0.5
                    token outputs:surface
                }

                def Shader "tex"
                {
                    uniform token info:id = "UsdUVTexture"
                    asset inputs:file = @./albedo.png@
                    token inputs:sourceColorSpace = "sRGB"
                    float outputs:a
                    float3 outputs:rgb
                }
            }
        }
        """
        let modelURL = directory.appendingPathComponent("mask.usda")
        try Data(usda.utf8).write(to: modelURL)

        let loader = ModelIOSceneAssetLoader()
        let registry = AssetRegistry(loaders: [loader])
        let loaded = try await loader.load(
            AssetLoadRequest(url: modelURL, requestedKind: .scene),
            context: AssetLoadingContext(registry: registry))
        guard case .scene(let sceneAsset) = loaded else {
            throw XCTSkip("ModelIO could not import the generated USD fixture")
        }
        func firstMaterial(_ nodes: [SceneNodeAsset]) -> MaterialAsset? {
            for node in nodes {
                if let material = node.material { return material }
                if let nested = firstMaterial(node.children) { return nested }
            }
            return nil
        }
        guard let material = firstMaterial(sceneAsset.nodes) else {
            throw XCTSkip("ModelIO returned no material for the generated USD fixture")
        }
        return material
    }

    private static func makeAtomicBaseLibrary() throws -> MTLLibrary {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        let testBundle = Bundle(for: AlphaCutoutTests.self)
        for bundle in [testBundle, Bundle.main] {
            if let url = bundle.url(forResource: "Atomic_AtomicBase", withExtension: "bundle"),
               let resourceBundle = Bundle(url: url),
               let library = try? device.makeDefaultLibrary(bundle: resourceBundle) {
                return library
            }
            if let library = try? device.makeDefaultLibrary(bundle: bundle) {
                return library
            }
        }
        throw XCTSkip("AtomicBase Metal library unavailable")
    }
}
