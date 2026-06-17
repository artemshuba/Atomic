import XCTest
import Metal
@testable import AtomicBase

final class MaterialThumbnailRendererTests: XCTestCase {
    @MainActor
    func testRendersBasicMaterialThumbnailAtBackingPixelSize() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "Requires a Metal device")
        let renderer = try MaterialThumbnailRenderer()

        let image = try XCTUnwrap(renderer.thumbnail(
            for: BasicMaterial(color: Vector3(0.8, 0.2, 0.2)),
            size: CGSize(width: 64, height: 64),
            scale: 2
        ))

        XCTAssertEqual(image.width, 128)
        XCTAssertEqual(image.height, 128)
    }

    @MainActor
    func testReturnsCachedImageForIdenticalMaterialAndDistinctForChangedContent() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "Requires a Metal device")
        let renderer = try MaterialThumbnailRenderer()
        let size = CGSize(width: 48, height: 48)

        let red = BasicMaterial(color: Vector3(0.8, 0.2, 0.2))
        let first = try XCTUnwrap(renderer.thumbnail(for: red, size: size))
        let second = try XCTUnwrap(renderer.thumbnail(for: red, size: size))
        XCTAssertTrue(first === second, "Identical material content should hit the cache")

        let blue = BasicMaterial(color: Vector3(0.2, 0.3, 0.8))
        let other = try XCTUnwrap(renderer.thumbnail(for: blue, size: size))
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
    }
}
