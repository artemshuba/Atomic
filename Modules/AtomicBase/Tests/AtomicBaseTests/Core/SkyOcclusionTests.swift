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

    /// The top of a wall just under a thin ceiling sees no sky. With probes spread evenly along the
    /// slanted rays, the first probe was already above the ceiling's top and the band under the
    /// ceiling lit up.
    func testTheTopOfAWallUnderAThinCeilingStaysDark() async throws {
        let covered = try await renderWall(withCeiling: true)
        let open = try await renderWall(withCeiling: false)

        // The top quarter of the wall, found in the open render (the wall is the lit band of rows).
        let litRows = (0..<open.height).filter { rowBrightness(open, row: $0) > 10 }
        let top = try XCTUnwrap(litRows.first)
        let bottom = try XCTUnwrap(litRows.last)
        let band = top...(top + (bottom - top) / 4)
        let coveredTop = band.map { rowBrightness(covered, row: $0) }.reduce(0, +) / Float(band.count)
        let openTop = band.map { rowBrightness(open, row: $0) }.reduce(0, +) / Float(band.count)

        XCTAssertLessThan(coveredTop, openTop * 0.3)
    }

    /// Nor does the strip right under the ceiling: the first probe of a slanted ray must meet a
    /// ceiling of 10 cm before it climbs past the ceiling's top, or the top of every wall under a
    /// ceiling shows a lit band.
    func testTheStripRightUnderAThinCeilingStaysDark() async throws {
        let covered = try await renderWall(withCeiling: true)
        let open = try await renderWall(withCeiling: false)

        let litRows = (0..<open.height).filter { rowBrightness(open, row: $0) > 10 }
        let top = try XCTUnwrap(litRows.first)
        let bottom = try XCTUnwrap(litRows.last)
        // The top tenth of the wall: its highest 25 cm.
        let band = top...(top + (bottom - top) / 10)
        let coveredTop = band.map { rowBrightness(covered, row: $0) }.max() ?? 0
        let openTop = band.map { rowBrightness(open, row: $0) }.reduce(0, +) / Float(band.count)

        XCTAssertLessThan(coveredTop, openTop * 0.2)
    }

    /// A host that exposes rooms up for their daylight scales the sun under a roof the same way; the open
    /// floor keeps it as it is.
    func testTheSunUnderARoofTakesItsShelteredScale() async throws {
        let plain = try await renderFloor(skyOcclusion: RendererSkyOcclusionSettings(isEnabled: true),
                                          sunIntensity: Self.dimSunIntensity)
        let scaled = try await renderFloor(
            skyOcclusion: RendererSkyOcclusionSettings(isEnabled: true,
                                                       shelteredDirectionalIntensity: Self.shelteredSunScale),
            sunIntensity: Self.dimSunIntensity)

        XCTAssertGreaterThan(plain.covered, 8, "the sun reaches the floor under the slab")
        XCTAssertGreaterThan(scaled.covered, plain.covered * 1.8, "under the slab the sun is scaled up")
        XCTAssertEqual(scaled.open, plain.open, accuracy: 1, "the open floor keeps its sun")
    }

    // MARK: - Fixture

    /// A sun this bright keeps the floor below white, so a scale shows.
    private static let dimSunIntensity: Float = 0.15
    /// The sheltered scale the sun test sets: about 1.5 EV.
    private static let shelteredSunScale: Float = 3

    /// A 6 × 2.5 m wall facing +x, seen from +x, lit by ambient light alone under sky occlusion; with a
    /// thin ceiling from the wall to 2 m in front of it, just above the wall's top.
    private func renderWall(withCeiling: Bool) async throws -> RenderedImage {
        let renderer = try MetalRenderer()
        var settings = renderer.shadowSettings
        settings.skyOcclusion = RendererSkyOcclusionSettings(isEnabled: true, reach: 2.5)
        renderer.shadowSettings = settings
        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0)),
                                                        ambientLight: .color(Vector3(1, 1, 1))))
        let white = BasicMaterial(color: Vector3(0.8, 0.8, 0.8), colorEncoding: .linear,
                                  specularStrength: 0, roughness: 1)
        // The plane's +y normal turned onto +x; its width becomes the wall's height.
        scene.addMesh(name: "Wall", mesh: Primitives.plane(width: 2.5, depth: 6), material: white,
                      position: Vector3(0, 1.25, 0), rotation: Vector3(0, 0, -.pi / 2))
        if withCeiling {
            scene.addMesh(name: "Ceiling", mesh: Primitives.cube(size: 1), material: white,
                          position: Vector3(1, 2.6, 0), scale: Vector3(2, 0.1, 6))
        }
        let camera = scene.addCamera(position: Vector3(4, 1.25, 0), lookAt: Vector3(0, 1.25, 0), fov: 60)

        let rendered = await renderer.renderImage(scene: scene, camera: camera,
                                                  size: CGSize(width: 64, height: 64), supersampleFactor: 1)
        return try XCTUnwrap(rendered)
    }

    /// Mean green value (0–255) of the middle third of `row`.
    private func rowBrightness(_ image: RenderedImage, row: Int) -> Float {
        let columns = (image.width / 3)..<(image.width * 2 / 3)
        let total = columns.reduce(Float(0)) { $0 + Float(image.rgba8Pixels[(row * image.width + $1) * 4 + 1]) }
        return total / Float(columns.count)
    }

    /// The floor and the slab, lit by ambient light alone, or by a sun of `sunIntensity` that casts no shadow,
    /// so it reaches the floor under the slab too.
    private func makeScene(sunIntensity: Float? = nil) -> (Scene, Node) {
        let ambient: Float = sunIntensity == nil ? 1 : 0
        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0)),
                                                        ambientLight: .color(Vector3(ambient, ambient, ambient))))
        if let sunIntensity {
            let sun = scene.addLight(name: "Sun", type: .directional, intensity: sunIntensity, castsShadows: false,
                                     position: Vector3(0, 10, 0))
            sun.lookAt(target: sun.position + Vector3(0.2, -1, -0.3))
        }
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
    private func renderFloor(skyOcclusion: RendererSkyOcclusionSettings,
                             sunIntensity: Float? = nil) async throws -> (covered: Float, open: Float) {
        let renderer = try MetalRenderer()
        var settings = renderer.shadowSettings
        settings.skyOcclusion = skyOcclusion
        renderer.shadowSettings = settings
        let (scene, camera) = makeScene(sunIntensity: sunIntensity)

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
