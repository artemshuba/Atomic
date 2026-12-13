import CoreGraphics
import Metal
import XCTest
@testable import AtomicBase

/// Ray-traced shadows of a rect light on a face the lamp lights at a grazing angle.
///
/// A 1 × 1 m lamp hangs 0.3 m over a unit box, centred over the box's front edge, so half of the lamp lies
/// behind the plane of the front face. Nothing stands between that face and the half of the lamp it sees.
/// The shading's LTC integral already leaves out the half behind the face; rays toward it run into the box
/// itself, and counting them as shadow halved the face's light (the Cornell box's
/// tall block kept 72-92% of its light in front of the lamp).
@MainActor
final class RectLightShadowHorizonTests: XCTestCase {
    /// Side of the rendered square, pixels.
    private static let side = 32
    /// Least share of the unshadowed light the face must keep: the mask is a few noisy rays per pixel and
    /// the box's top edge is near the lamp.
    private static let keptShare = 0.93

    override func setUp() async throws {
        guard MTLCreateSystemDefaultDevice()?.supportsRaytracing == true else {
            throw XCTSkip("No hardware ray tracing")
        }
    }

    func testAFaceTheLampLightsAtAGrazingAngleIsNotShadowedByItself() async throws {
        let open = try await renderFrontFace(shadowed: false, cached: false)
        XCTAssertGreaterThan(open, 0.02, "the lamp lights the front face")

        for cached in [false, true] {
            let shadowed = try await renderFrontFace(shadowed: true, cached: cached)
            XCTAssertGreaterThan(shadowed, open * Self.keptShare,
                                 "cached \(cached): shadowed \(shadowed) vs unshadowed \(open)")
        }
    }

    // MARK: - Fixture

    /// Mean linear red of the box's front face.
    private func renderFrontFace(shadowed: Bool, cached: Bool) async throws -> Double {
        let scene = Scene(environment: SceneEnvironment(background: .color(.zero, colorEncoding: .linear),
                                                        ambientLight: .none))
        let white = BasicMaterial(color: Vector3(0.7, 0.7, 0.7), colorEncoding: .linear)
        scene.addMesh(name: "Box", mesh: Primitives.cube(size: 1).withLightmapCharts(), material: white,
                      position: Vector3(0, 0.5, 0))
        let lamp = scene.addLight(type: .area, color: Vector3(1, 1, 1), intensity: 4, range: 1000,
                                  castsShadows: shadowed, shadowTechnique: .rayTraced, areaWidth: 1,
                                  areaHeight: 1, isTwoSided: false, position: Vector3(0, 1.3, 0.5))
        lamp.lookAt(target: Vector3(0, 0, 0.5))
        let camera = scene.addCamera(position: Vector3(0, 0.5, 4), lookAt: Vector3(0, 0.5, 0.5), fov: 8,
                                     near: 0.01, far: 50)

        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        renderer.toneMappingMode = .none
        renderer.exposure = 0
        renderer.bloom = RendererBloomSettings(isEnabled: false)
        renderer.colorGrading = RendererColorGradeSettings(isEnabled: false)
        renderer.shadowSettings.rayTracedShadowDenoise = false
        renderer.shadowSettings.cachesRayTracedShadowsOnSurfaces = cached
        let size = CGSize(width: Self.side, height: Self.side)
        let rendered = await renderer.renderImage(scene: scene, camera: camera, size: size, supersampleFactor: 1)
        let image = try XCTUnwrap(rendered)

        var sum = 0.0
        let range = (Self.side / 4)..<(Self.side * 3 / 4)
        for y in range {
            for x in range {
                let code = Double(image.rgba8Pixels[(y * image.width + x) * 4]) / 255
                sum += code <= 0.04045 ? code / 12.92 : pow((code + 0.055) / 1.055, 2.4)
            }
        }
        return sum / Double(range.count * range.count)
    }
}
