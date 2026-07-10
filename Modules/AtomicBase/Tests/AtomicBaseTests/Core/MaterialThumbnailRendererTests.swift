import XCTest
import Metal
@testable import AtomicBase

final class MaterialThumbnailRendererTests: XCTestCase {
    @MainActor
    func testRendersBasicMaterialThumbnailAtBackingPixelSize() async throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "Requires a Metal device")
        let renderer = try MaterialThumbnailRenderer()

        let __pt25 = await renderer.thumbnail(
            for: BasicMaterial(color: Vector3(0.8, 0.2, 0.2)),
            size: CGSize(width: 64, height: 64),
            scale: 2
        )
        let image = try XCTUnwrap(__pt25)

        XCTAssertEqual(image.width, 128)
        XCTAssertEqual(image.height, 128)
    }

    @MainActor
    func testReturnsCachedImageForIdenticalMaterialAndDistinctForChangedContent() async throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "Requires a Metal device")
        let renderer = try MaterialThumbnailRenderer()
        let size = CGSize(width: 48, height: 48)

        let red = BasicMaterial(color: Vector3(0.8, 0.2, 0.2))
        let __pt26 = await renderer.thumbnail(for: red, size: size)
        let first = try XCTUnwrap(__pt26)
        let __pt27 = await renderer.thumbnail(for: red, size: size)
        let second = try XCTUnwrap(__pt27)
        XCTAssertTrue(first === second, "Identical material content should hit the cache")

        let blue = BasicMaterial(color: Vector3(0.2, 0.3, 0.8))
        let __pt28 = await renderer.thumbnail(for: blue, size: size)
        let other = try XCTUnwrap(__pt28)
        XCTAssertFalse(first === other, "Changed material content should produce a new thumbnail")
    }

    @MainActor
    func testSignatureTracksTextureAndSurfaceChanges() {
        let base = TextureMaterial(
            diffuse: TextureReference(url: URL(fileURLWithPath: "/tmp/Oak.png"))
        )
        let sameContent = TextureMaterial(
            diffuse: TextureReference(url: URL(fileURLWithPath: "/tmp/Oak.png"))
        )
        let differentTexture = TextureMaterial(
            diffuse: TextureReference(url: URL(fileURLWithPath: "/tmp/Walnut.png"))
        )

        XCTAssertEqual(
            MaterialThumbnailRenderer.signature(for: base),
            MaterialThumbnailRenderer.signature(for: sameContent)
        )
        XCTAssertNotEqual(
            MaterialThumbnailRenderer.signature(for: base),
            MaterialThumbnailRenderer.signature(for: differentTexture)
        )

        let lightmapped = TextureMaterial()
        let beforeLightmap = MaterialThumbnailRenderer.signature(for: lightmapped)
        lightmapped.lightmapTexture = .file(URL(fileURLWithPath: "/tmp/Lightmap.exr"), colorEncoding: .linear)
        XCTAssertNotEqual(beforeLightmap, MaterialThumbnailRenderer.signature(for: lightmapped))

        let grid = GridMaterial()
        let beforeGrid = MaterialThumbnailRenderer.signature(for: grid)
        grid.surface.roughness = 0.2
        XCTAssertNotEqual(beforeGrid, MaterialThumbnailRenderer.signature(for: grid))

        let shader = ShaderMaterial(shaderID: "preview")
        let beforeFallback = MaterialThumbnailRenderer.signature(for: shader)
        shader.fallbackSurface.metallic = 0.8
        XCTAssertNotEqual(beforeFallback, MaterialThumbnailRenderer.signature(for: shader))
    }
}
