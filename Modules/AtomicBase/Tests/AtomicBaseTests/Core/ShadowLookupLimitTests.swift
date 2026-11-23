import XCTest
@testable import AtomicBase

/// The shader looks up the directional shadow only where a caster can be in the map. The image is
/// exactly what looking it up everywhere draws.
@MainActor
final class ShadowLookupLimitTests: XCTestCase {
    private let size = CGSize(width: 320, height: 200)

    func testLimitedLookupsDrawTheSameImage() async throws {
        let renderer = try MetalRenderer()
        let sunDirections = [Vector3(-5, 2, 5), Vector3(3, 9, 1), Vector3(-1, 4, -6)]

        for sun in sunDirections {
            for (cascades, softness) in [(1, Float(0)), (1, 4), (2, 12), (4, 2)] {
                for cameraPosition in [Vector3(0, 12, 14), Vector3(0, 1.6, 9), Vector3(0.4, 1.2, 0.6)] {
                    var shadows = renderer.shadowSettings
                    shadows.cascadeCount = cascades
                    shadows.softness = softness
                    shadows.strength = 1
                    renderer.shadowSettings = shadows
                    let (scene, camera) = makeScene(sun: sun, cameraPosition: cameraPosition)

                    renderer.limitsShadowLookupsToCasters = false
                    let everywhere = try await render(renderer, scene, camera)
                    renderer.limitsShadowLookupsToCasters = true
                    let limited = try await render(renderer, scene, camera)

                    XCTAssertEqual(
                        limited.rgba8Pixels, everywhere.rgba8Pixels,
                        "sun \(sun), \(cascades) cascades, softness \(softness), camera \(cameraPosition)")
                }
            }
        }
    }

    /// The scene of the parity test has shadows, so a test that compared two unshadowed images would show.
    func testTheSceneIsShadowed() async throws {
        let renderer = try MetalRenderer()
        let (scene, camera) = makeScene(sun: Vector3(-5, 2, 5), cameraPosition: Vector3(0, 12, 14))
        let shadowed = try await render(renderer, scene, camera)
        renderer.shadowSettings.isEnabled = false
        let lit = try await render(renderer, scene, camera)

        XCTAssertNotEqual(shadowed.rgba8Pixels, lit.rgba8Pixels)
    }

    func testRectIsTheCastersInClipSpace() throws {
        let viewProjection = DirectionalShadowFitting.orthographic(
            left: -10, right: 10, bottom: -10, top: 10, near: -10, far: 10)
        let bounds = AxisAlignedBoundingBox(min: Vector3(-5, 0, -1), max: Vector3(2.5, 10, 1))

        let rects = MetalShadowPass.cascadeCasterRects(
            casterBounds: bounds, cascadeViewProjections: [viewProjection])

        let rect = try XCTUnwrap(rects.first)
        XCTAssertEqual(rect.x, -0.5, accuracy: 1e-5)
        XCTAssertEqual(rect.y, 0, accuracy: 1e-5)
        XCTAssertEqual(rect.z, 0.25, accuracy: 1e-5)
        XCTAssertEqual(rect.w, 1, accuracy: 1e-5)
    }

    /// A caster without bounds may be anywhere, so the lookups stay unlimited.
    func testCastersWithoutBoundsLimitNothing() {
        XCTAssertTrue(MetalShadowPass.cascadeCasterRects(
            casterBounds: nil, cascadeViewProjections: [.identity()]).isEmpty)
    }

    /// A small house on a wide ground that only receives: most of the ground is out of its shadow's reach.
    private func makeScene(sun: Vector3, cameraPosition: Vector3) -> (Scene, Node) {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.4, 0.5, 0.6), colorEncoding: .linear),
            ambientLight: .color(Vector3(0.12, 0.12, 0.14))
        ))
        let camera = scene.addCamera(position: cameraPosition, lookAt: Vector3(0, 0.8, -0.5), fov: 60,
                                     near: 0.1, far: 200)
        let light = scene.addLight(name: "Sun", type: .directional, color: Vector3(1, 0.95, 0.9), intensity: 3,
                                   castsShadows: true, position: sun)
        light.lookAt(target: .zero)

        scene.addMesh(name: "Ground", mesh: Primitives.plane(width: 120, depth: 120),
                      material: BasicMaterial(color: Vector3(0.5, 0.55, 0.5)), castsShadows: false)
        let walls: [(Float, Float, Float, Float)] = [(0, 2, 5, 0.15), (0, -2, 5, 0.15), (2.5, 0, 0.15, 4)]
        for (x, z, width, depth) in walls {
            scene.addMesh(name: "Wall", mesh: Primitives.box(width: width, height: 2.7, depth: depth),
                          material: BasicMaterial(color: Vector3(0.8, 0.8, 0.8)), position: Vector3(x, 1.35, z))
        }
        scene.addMesh(name: "Ball", mesh: Primitives.sphere(radius: 0.4),
                      material: BasicMaterial(color: Vector3(0.8, 0.3, 0.2)), position: Vector3(-4, 0.8, 3))
        return (scene, camera)
    }

    private func render(_ renderer: MetalRenderer, _ scene: Scene, _ camera: Node) async throws -> RenderedImage {
        let image = await renderer.renderImage(scene: scene, camera: camera, size: size, supersampleFactor: 1)
        return try XCTUnwrap(image)
    }
}
