import MetalKit
import XCTest
@testable import AtomicBase

@MainActor
final class LightmapTests: XCTestCase {
    private func redLightmap() -> TextureReference {
        TextureReference.generated(
            TextureAsset.rgba8Unorm(id: UUID(), revision: 0, width: 1, height: 1, bytes: [255, 0, 0, 255]),
            colorEncoding: .linear)
    }

    /// A lightmap multiplies the surface albedo: an unlit white surface with a solid red lightmap
    /// renders red. This is the baked-lit path (e.g. Quake BSP) using the secondary UV.
    func testLightmapMultipliesAlbedoIntoOutput() async throws {
        let renderer = try MetalRenderer()
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear)))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 3), lookAt: .zero, fov: 60)
        scene.addMesh(
            name: "Wall",
            mesh: Primitives.cube(size: 2),
            material: TextureMaterial(lightmapTexture: redLightmap(), lightingEnabled: false))

        let __pt24 = await renderer.renderImage(
            scene: scene, camera: cameraNode,
            size: CGSize(width: 48, height: 48), supersampleFactor: 1)
        let image = try XCTUnwrap(__pt24)

        let index = (24 * 48 + 24) * 4
        let r = Int(image.rgba8Pixels[index])
        let g = Int(image.rgba8Pixels[index + 1])
        let b = Int(image.rgba8Pixels[index + 2])
        XCTAssertGreaterThan(r, 120, "lit-white x red-lightmap should be bright red")
        XCTAssertGreaterThan(r, g + 60, "lightmap must zero the green channel")
        XCTAssertGreaterThan(r, b + 60, "lightmap must zero the blue channel")
    }

    /// A textured material document round-trips its lightmap path into the live material (the
    /// .amaterial / .ascene save-load path the editor uses).
    func testTexturedMaterialDocumentRoundTripsLightmap() throws {
        let document = AtomicMaterialAssetDocument(
            type: "textured",
            diffuseTexture: "albedo.png",
            lightmapTexture: "lightmap.png")
        let material = try document.makeMaterial(
            baseURL: URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true))
        let textured = try XCTUnwrap(material as? TextureMaterial)
        XCTAssertNotNil(textured.lightmapTexture, "lightmap path must round-trip into the material")
    }

    /// The collector keeps the lightmap texture resident by gathering its reference.
    func testLightmapTextureIsGatheredByCollector() throws {
        let lightmap = redLightmap()
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 3), lookAt: .zero, fov: 60)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addMesh(
            name: "Wall",
            mesh: Primitives.cube(size: 1),
            material: TextureMaterial(lightmapTexture: lightmap))

        let submission = SceneRenderCollector().collect(scene: scene, camera: camera)
        XCTAssertTrue(submission.activeTextureReferences.contains(lightmap))
    }
}
