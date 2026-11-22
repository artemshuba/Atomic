import XCTest
@testable import AtomicBase

/// Sky occlusion (`RendererSkyOcclusionSettings`): the ambient term reaches a surface only as far as it
/// sees the sky.
///
/// A white floor lit by ambient light alone, with a slab hanging over its left half, seen from the
/// side under the slab. Without sky occlusion the ambient lights both halves alike; with it the floor
/// under the slab goes dark and the open floor keeps its light.
@MainActor
final class SkyOcclusionTests: XCTestCase {
    private static let imageWidth = 96
    private static let imageHeight = 64

    func testTheFloorUnderASlabLosesTheSky() async throws {
        let off = try await renderFloor(skyOcclusion: RendererSkyOcclusionSettings())
        let on = try await renderFloor(skyOcclusion: RendererSkyOcclusionSettings(isEnabled: true))

        XCTAssertEqual(off.covered, off.open, accuracy: off.open * 0.05, "without occlusion the ambient is even")
        XCTAssertLessThan(on.covered, off.covered * 0.25, "under the slab the floor sees no sky")
        XCTAssertGreaterThan(on.open, off.open * 0.8, "the open floor keeps nearly all of its sky")
    }

    func testStrengthBlendsTowardTheUnoccludedAmbient() async throws {
        let full = try await renderFloor(skyOcclusion: RendererSkyOcclusionSettings(isEnabled: true))
        let half = try await renderFloor(skyOcclusion: RendererSkyOcclusionSettings(isEnabled: true, strength: 0.5))

        XCTAssertGreaterThan(half.covered, full.covered * 1.5)
    }

    func testTheMapIsReusedWhileTheCastersStayPut() async throws {
        let renderer = try MetalRenderer()
        var settings = renderer.shadowSettings
        settings.skyOcclusion = RendererSkyOcclusionSettings(isEnabled: true)
        renderer.shadowSettings = settings
        let (scene, camera) = makeScene()

        _ = await renderer.renderImage(scene: scene, camera: camera, size: CGSize(width: 32, height: 32),
                                       supersampleFactor: 1)
        let first = renderer.skyOcclusionDrawCountForTesting
        _ = await renderer.renderImage(scene: scene, camera: camera, size: CGSize(width: 32, height: 32),
                                       supersampleFactor: 1)

        XCTAssertEqual(first, 1, "the first frame draws the map")
        XCTAssertEqual(renderer.skyOcclusionDrawCountForTesting, 1, "an unchanged scene reuses it")
    }

    // MARK: - Fixture

    private func makeScene() -> (Scene, Node) {
        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0)),
                                                        ambientLight: .color(Vector3(1, 1, 1))))
        let white = BasicMaterial(color: Vector3(0.8, 0.8, 0.8), colorEncoding: .linear,
                                  specularStrength: 0, roughness: 1)
        scene.addMesh(name: "Floor", mesh: Primitives.plane(width: 30, depth: 30), material: white)
        // The slab covers the left half (x < 0) from 2.5 m up, past the camera, so the covered floor in
        // view is far from the slab's edges.
        scene.addMesh(name: "Slab", mesh: Primitives.cube(size: 1), material: white,
                      position: Vector3(-7.5, 2.6, 0), scale: Vector3(15, 0.2, 30))
        let camera = scene.addCamera(position: Vector3(0, 1.2, 7), lookAt: Vector3(0, 0, 0), fov: 70)
        return (scene, camera)
    }

    /// Mean floor brightness (0–255) of the covered (left) and open (right) floor in the image's lower
    /// part, away from the seam.
    private func renderFloor(skyOcclusion: RendererSkyOcclusionSettings) async throws -> (covered: Float, open: Float) {
        let renderer = try MetalRenderer()
        var settings = renderer.shadowSettings
        settings.skyOcclusion = skyOcclusion
        renderer.shadowSettings = settings
        let (scene, camera) = makeScene()

        let rendered = await renderer.renderImage(
            scene: scene, camera: camera,
            size: CGSize(width: Self.imageWidth, height: Self.imageHeight), supersampleFactor: 1)
        let image = try XCTUnwrap(rendered)
        var covered: Float = 0
        var open: Float = 0
        var count: Float = 0
        for y in (image.height * 3 / 4)..<image.height {
            for x in 0..<(image.width / 3) {
                covered += Float(image.rgba8Pixels[(y * image.width + x) * 4 + 1])
                open += Float(image.rgba8Pixels[(y * image.width + image.width - 1 - x) * 4 + 1])
                count += 1
            }
        }
        return (covered / count, open / count)
    }
}
