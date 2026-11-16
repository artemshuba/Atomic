//
//  SubsurfaceMaskTests.swift
//  AtomicBaseTests
//
//  Subsurface mask texture (`TextureMaterial.subsurfaceTexture`): uniform and path-tracer packing,
//  descriptor / `.amaterial` / `.ascene` round-trips, and end-to-end raster and path-traced renders
//  proving the red channel weights subsurface scattering per texel.
//

import CoreGraphics
import Foundation
import ImageIO
import Metal
import XCTest
@testable import AtomicBase

@MainActor
final class SubsurfaceMaskTests: XCTestCase {

    // MARK: - Channel contract

    func testMaterialUniformsFlagTheMaskOnlyWhenBound() {
        let off = MaterialUniforms.surface(color: Vector3(1, 1, 1), subsurface: 0.5)
        XCTAssertEqual(off.alphaMask, .zero,
                       "a material without the map must encode exactly as it did before it existed")

        let on = MaterialUniforms.surface(color: Vector3(1, 1, 1), subsurface: 0.5, hasSubsurfaceTexture: true)
        XCTAssertEqual(on.alphaMask.z, 1)
        XCTAssertEqual(on.alphaMask.x, 0, "the mask must not switch the alpha cutout on")
        XCTAssertEqual(on.alphaMask.y, 0)
        XCTAssertEqual(on.subsurface.w, 0.5, accuracy: 1e-6, "the scalar amount stays the per-texel maximum")
    }

    func testPathTracerPackingCarriesTheMaskSlotOnlyWhileScattering() {
        let mask = TextureReference.file(URL(fileURLWithPath: "/tmp/sss-mask.png"), colorEncoding: .linear)
        let diffuse = TextureReference.file(URL(fileURLWithPath: "/tmp/albedo.png"), colorEncoding: .sRGB)
        let slots: [TextureReference: Float] = [diffuse: 0, mask: 1]

        let scattering = TextureMaterial(diffuse: diffuse, subsurfaceTexture: mask, subsurface: 0.6)
        let lanes = MetalPathTracerPass.materialTriangleLanes(
            for: .texture(RenderTextureMaterialSnapshot(material: scattering)), textureSlotsByReference: slots)
        XCTAssertEqual(lanes.textureSlots3.z, 1, "the mask must resolve to its atlas slot")
        XCTAssertEqual(lanes.textureSlots3.y, -1, "the mask must not be read as a cutout mask")

        // A map on a material that does not scatter is never atlased or read.
        let inert = TextureMaterial(diffuse: diffuse, subsurfaceTexture: mask)
        let inertLanes = MetalPathTracerPass.materialTriangleLanes(
            for: .texture(RenderTextureMaterialSnapshot(material: inert)), textureSlotsByReference: slots)
        XCTAssertEqual(inertLanes.textureSlots3.z, -1)

        let uniform = TextureMaterial(diffuse: diffuse, subsurface: 0.6)
        let uniformLanes = MetalPathTracerPass.materialTriangleLanes(
            for: .texture(RenderTextureMaterialSnapshot(material: uniform)), textureSlotsByReference: slots)
        XCTAssertEqual(uniformLanes.textureSlots3.z, -1, "no map keeps the lane at the -1 it always held")
    }

    func testSnapshotCapturesTheMask() {
        let mask = TextureReference.file(URL(fileURLWithPath: "/tmp/sss-mask.png"), colorEncoding: .linear)
        let material = TextureMaterial(subsurfaceTexture: mask, subsurface: 0.5)
        let snapshot = RenderTextureMaterialSnapshot(material: material)
        XCTAssertEqual(snapshot.subsurfaceTexture, mask)
        XCTAssertEqual(snapshot.unpinnedIdentity.subsurfaceTexture, mask)
        XCTAssertNil(RenderTextureMaterialSnapshot(material: TextureMaterial()).subsurfaceTexture)
    }

    // MARK: - Formats

    func testDescriptorMaterializesTheMask() throws {
        let mask = TextureReference.file(URL(fileURLWithPath: "/tmp/sss-mask.png"), colorEncoding: .linear)
        var surface = SurfaceProperties()
        surface.subsurface = 0.4
        let descriptor = TextureMaterialDescriptor(subsurfaceTexture: mask, surface: surface)
        let material = try XCTUnwrap(MaterialAsset.textured(descriptor).makeMaterial() as? TextureMaterial)
        XCTAssertEqual(material.subsurfaceTexture, mask)
        XCTAssertEqual(material.surface.subsurface, 0.4, accuracy: 1e-6)
    }

    func testMaterialDocumentRoundTripsTheMask() throws {
        let directory = URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
        let material = TextureMaterial(
            diffuse: .file(directory.appendingPathComponent("albedo.png")),
            subsurfaceTexture: .file(directory.appendingPathComponent("skin-mask.png"), colorEncoding: .linear),
            subsurface: 0.3)
        let document = AtomicMaterialAssetDocument(material: material, targetDirectoryURL: directory)
        XCTAssertEqual(document.subsurfaceTexture, "skin-mask.png")

        let data = try JSONEncoder().encode(document)
        let decoded = try JSONDecoder().decode(AtomicMaterialAssetDocument.self, from: data)
        let restored = try XCTUnwrap(try decoded.makeMaterial(baseURL: directory) as? TextureMaterial)
        let restoredMask = try XCTUnwrap(restored.subsurfaceTexture)
        XCTAssertEqual(restoredMask.fileURL?.lastPathComponent, "skin-mask.png")
        XCTAssertEqual(restoredMask.colorEncoding, .linear, "a data map must load linear")
        XCTAssertEqual(restored.surface.subsurface, 0.3, accuracy: 1e-6)
    }

    func testMaterialDocumentWithoutTheKeyScattersUniformly() throws {
        let json = """
        {"version":1,"type":"textured","color":[1,1,1],"colorEncoding":"sRGB","roughness":0.5,
         "metallic":0,"specularStrength":0.5,"isEmissive":false,"lightingEnabled":true,
         "usesVertexColor":false,"cullMode":"back","subsurface":0.5}
        """
        let decoded = try JSONDecoder().decode(AtomicMaterialAssetDocument.self, from: Data(json.utf8))
        XCTAssertNil(decoded.subsurfaceTexture)
        let material = try XCTUnwrap(try decoded.makeMaterial() as? TextureMaterial)
        XCTAssertNil(material.subsurfaceTexture)
    }

    func testSceneMaterialLoadsTheMask() async throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("atomic-sss-mask-scene-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try Self.writeGreyPNG(to: directory.appendingPathComponent("skin-mask.png"))

        let scene = """
        {"version":1,"nodes":[{"name":"Body","primitive":{"type":"cube"},
          "material":{"type":"textured","subsurface":0.5,"subsurfaceTexture":"skin-mask.png"}}]}
        """
        let sceneURL = directory.appendingPathComponent("Main.ascene")
        try Data(scene.utf8).write(to: sceneURL)

        let loader = AtomicSceneAssetLoader()
        let registry = AssetRegistry(loaders: [loader])
        let loaded = try await loader.load(
            AssetLoadRequest(url: sceneURL, requestedKind: .scene),
            context: AssetLoadingContext(registry: registry))
        guard case .scene(let sceneAsset) = loaded else { return XCTFail("expected a scene asset") }
        guard case .textured(let descriptor)? = sceneAsset.nodes.first?.material else {
            return XCTFail("expected a textured material")
        }
        XCTAssertEqual(descriptor.subsurfaceTexture?.fileURL?.lastPathComponent, "skin-mask.png")
        XCTAssertEqual(descriptor.subsurfaceTexture?.colorEncoding, .linear)
    }

    // MARK: - End-to-end

    /// A black quad lit only from behind, so all it shows is subsurface back-scatter (red). The mask's
    /// right half is black: that half must lose the scatter while the left half keeps the scalar look.
    func testRasterMaskRemovesScatterWhereItIsBlack() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal unavailable") }
        let renderer = try MetalRenderer()

        let uniform = try await Self.renderRaster(mask: nil, renderer: renderer)
        XCTAssertTrue(uniform.left.isRed && uniform.right.isRed,
                      "without a map both halves scatter (got \(uniform.left) / \(uniform.right))")

        let masked = try await Self.renderRaster(mask: Self.makeHalfMask(), renderer: renderer)
        XCTAssertTrue(masked.left.isRed, "the white half must keep the scatter (got \(masked.left))")
        XCTAssertTrue(masked.right.isDark, "the black half must lose it (got \(masked.right))")
        XCTAssertEqual(masked.left.red, uniform.left.red, accuracy: 4,
                       "a white texel must match the scalar look")
    }

    /// The same weighting through the path tracer's direct lighting, on both backends.
    func testPathTracerMaskRemovesScatterWhereItIsBlack() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let library = try Self.makeAtomicBaseLibrary()
        let renderer = await RenderActor.shared.run {
            MetalPathTracerStillImageRenderer(device: device, queue: queue)
        }
        for backend in [RayTracingBackend.compute, .automatic] {
            let uniform = try await Self.renderPathTraced(
                mask: nil, backend: backend, renderer: renderer, library: library, device: device)
            XCTAssertTrue(uniform.left.isRed && uniform.right.isRed,
                          "\(backend): without a map both halves scatter (got \(uniform.left) / \(uniform.right))")
            let masked = try await Self.renderPathTraced(
                mask: Self.makeHalfMask(), backend: backend, renderer: renderer, library: library, device: device)
            XCTAssertTrue(masked.left.isRed, "\(backend): the white half must keep the scatter (got \(masked.left))")
            XCTAssertTrue(masked.right.isDark, "\(backend): the black half must lose it (got \(masked.right))")
        }
    }

    // MARK: - Helpers

    private struct RegionColor: CustomStringConvertible {
        var red: Double
        var green: Double
        var blue: Double

        var isRed: Bool { red > 40 && red > green * 3 && red > blue * 3 }
        var isDark: Bool { red < 12 && green < 12 && blue < 12 }
        var description: String { String(format: "r%.0f g%.0f b%.0f", red, green, blue) }
    }

    private struct RenderRegions {
        var left: RegionColor
        var right: RegionColor
    }

    private static let renderSize = 64

    /// Left half white (scatter), right half black (no scatter), linear data.
    private static func makeHalfMask() -> TextureReference {
        let side = 8
        var bytes: [UInt8] = []
        bytes.reserveCapacity(side * side * 4)
        for _ in 0..<side {
            for x in 0..<side {
                let value: UInt8 = x < side / 2 ? 255 : 0
                bytes.append(contentsOf: [value, value, value, 255])
            }
        }
        let asset = DynamicTextureAsset(width: side, height: side, mipmapped: false, initialBytes: bytes)
        return TextureReference.dynamic(asset, colorEncoding: .linear).pinDynamicTextureForRenderFrame()
    }

    /// A black, non-specular quad facing the camera with a white directional light behind it shining
    /// toward the camera: diffuse and specular are zero, so the frame shows only the red subsurface
    /// colour the material scatters through.
    private static func makeScene(mask: TextureReference?) -> (Scene, CameraComponent, Node) {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear),
            ambientLight: .none))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 2), lookAt: .zero, fov: 50)
        let light = scene.addLight(name: "Back", type: .directional, intensity: 3, position: Vector3(0, 0, -5))
        light.lookAt(target: Vector3(0, 0, 0))

        let skin = TextureMaterial(
            color: Vector3(0, 0, 0),
            colorEncoding: .linear,
            subsurfaceTexture: mask,
            specularStrength: 0,
            roughness: 1,
            subsurface: 1,
            subsurfaceColor: Vector3(1, 0, 0),
            cullMode: .none)
        scene.addMesh(name: "Skin", mesh: Primitives.quad(size: 2), material: skin)
        return (scene, cameraNode.getComponent(CameraComponent.self)!, cameraNode)
    }

    /// Mean colour well inside each half, away from the mask's own boundary.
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

    private static func renderRaster(mask: TextureReference?, renderer: MetalRenderer) async throws -> RenderRegions {
        let (scene, _, cameraNode) = makeScene(mask: mask)
        let rendered = await renderer.renderImage(
            scene: scene, camera: cameraNode,
            size: CGSize(width: renderSize, height: renderSize), supersampleFactor: 1)
        return regions(of: try XCTUnwrap(rendered))
    }

    private static func renderPathTraced(
        mask: TextureReference?,
        backend: RayTracingBackend,
        renderer: MetalPathTracerStillImageRenderer,
        library: MTLLibrary,
        device: MTLDevice
    ) async throws -> RenderRegions {
        let (scene, camera, _) = makeScene(mask: mask)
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

    private static func writeGreyPNG(to url: URL) throws {
        let bytes: [UInt8] = [128, 128, 128, 255]
        guard let provider = CGDataProvider(data: Data(bytes) as CFData),
              let image = CGImage(width: 1, height: 1, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: 4,
                                  space: CGColorSpaceCreateDeviceRGB(),
                                  bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                                  provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent),
              let destination = CGImageDestinationCreateWithURL(url as CFURL, "public.png" as CFString, 1, nil)
        else { throw XCTSkip("could not encode a PNG") }
        CGImageDestinationAddImage(destination, image, nil)
        guard CGImageDestinationFinalize(destination) else { throw XCTSkip("could not write a PNG") }
    }

    private static func makeAtomicBaseLibrary() throws -> MTLLibrary {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        let testBundle = Bundle(for: SubsurfaceMaskTests.self)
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
