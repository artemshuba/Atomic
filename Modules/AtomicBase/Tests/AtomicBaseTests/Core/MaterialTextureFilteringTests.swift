import XCTest
@testable import AtomicBase

/// `TextureMaterial.textureFiltering`: `.nearest` point-samples its maps in the raster path, and the
/// per-draw sampler switch leaves `.linear` materials in the same frame filtered as before.
@MainActor
final class MaterialTextureFilteringTests: XCTestCase {
    private static let size = 96

    func testSnapshotCarriesTheFiltering() {
        let material = TextureMaterial(diffuse: Self.checkerTexture(), lightingEnabled: false)
        XCTAssertEqual(RenderTextureMaterialSnapshot(material: material).textureFiltering, .linear)
        material.textureFiltering = .nearest
        XCTAssertEqual(RenderTextureMaterialSnapshot(material: material).textureFiltering, .nearest)
    }

    /// Two magnified 2×2 checkers in one frame: the nearest one keeps hard texel edges, the linear one
    /// blends across its whole width. Either draw order must give each quad its own sampler.
    func testNearestKeepsHardTexelEdgesBesideALinearMaterial() async throws {
        let renderer = try MetalRenderer()
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear),
            ambientLight: .none))
        let camera = scene.addCamera(position: Vector3(0, 0, 3), lookAt: .zero, fov: 50)
        for (x, filtering) in [(Float(-0.7), MaterialTextureFiltering.nearest), (0.7, .linear)] {
            let material = TextureMaterial(diffuse: Self.checkerTexture(), lightingEnabled: false, cullMode: .none)
            material.textureFiltering = filtering
            scene.addMesh(name: "\(filtering)", mesh: Primitives.quad(size: 1.2), material: material,
                          position: Vector3(x, 0, 0))
        }

        let rendered = await renderer.renderImage(scene: scene, camera: camera,
                                                  size: CGSize(width: Self.size, height: Self.size),
                                                  supersampleFactor: 1)
        let image = try XCTUnwrap(rendered)
        // A row a quarter of the way down crosses both quads through their upper texel row.
        let row = Self.size / 2 - 12
        let nearest = Self.midToneCount(image, row: row, columns: 8..<40)
        let linear = Self.midToneCount(image, row: row, columns: 56..<88)
        XCTAssertLessThanOrEqual(nearest, 2, "nearest: only the texel edge itself may fall between the two tones")
        XCTAssertGreaterThanOrEqual(linear, 12, "linear: magnified texels blend into a ramp")
    }

    /// Black and white texels in a 2×2 checker.
    private static func checkerTexture() -> TextureReference {
        var bytes: [UInt8] = []
        for y in 0..<2 {
            for x in 0..<2 {
                let value: UInt8 = (x + y).isMultiple(of: 2) ? 255 : 0
                bytes.append(contentsOf: [value, value, value, 255])
            }
        }
        let asset = DynamicTextureAsset(width: 2, height: 2, mipmapped: true, initialBytes: bytes)
        return TextureReference.dynamic(asset, colorEncoding: .sRGB).pinDynamicTextureForRenderFrame()
    }

    /// Pixels in `columns` of `row` whose green value lies well between the span's darkest and
    /// brightest.
    private static func midToneCount(_ image: RenderedImage, row: Int, columns: Range<Int>) -> Int {
        let values = columns.map { Int(image.rgba8Pixels[(row * image.width + $0) * 4 + 1]) }
        guard let low = values.min(), let high = values.max(), high - low > 100 else { return -1 }
        let margin = (high - low) / 10
        return values.filter { $0 > low + margin && $0 < high - margin }.count
    }
}
