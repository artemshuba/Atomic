import XCTest
@testable import AtomicBase

/// Point-light shadows (`sample_point_shadow`): the disk's rim and middle are looked up first, and the rest of it only
/// where they differ. What is narrower than the disk must not slip between them.
@MainActor
final class PointShadowTests: XCTestCase {
    private static let imageSize = CGSize(width: 128, height: 128)

    func testABroadShadowIsDarkThroughoutAndTheLightAroundItWhole() async throws {
        let row = try await renderRow(occluder: 0.5, softness: 4)

        XCTAssertLessThan(row[row.count / 2], 10, "in the shadow")
        XCTAssertGreaterThan(row[4], 80, "beside it")
    }

    func testAPolesShadowIsNotLost() async throws {
        // Twice the light's distance away, the disk of 4 texels is about 5 cm across.
        let row = try await renderRow(occluder: 0.02, softness: 4)
        let lit = row[4]

        XCTAssertGreaterThan(lit, 80)
        XCTAssertLessThan(row.min() ?? lit, lit * 0.75, "a pole of 2 cm still casts a shadow")
    }

    /// A bulb of some size draws a caster near it with a wide penumbra far below, where a point draws a hard edge:
    /// a lampshade's rim must not cut a circle into the floor.
    func testABulbsSizeSoftensTheShadowOfACasterNearIt() async throws {
        let point = try await renderRow(occluder: 0.2, softness: 1, occluderHeight: 3)
        let bulb = try await renderRow(occluder: 0.2, softness: 1, occluderHeight: 3, sourceRadius: 0.05)

        XCTAssertGreaterThan(penumbraColumns(bulb), penumbraColumns(point) * 3, "the bulb's penumbra is wider")
        XCTAssertLessThan(bulb[bulb.count / 2], 10, "the middle of the shadow stays dark")
        XCTAssertGreaterThan(bulb[4], 80, "beside it is lit")
    }

    /// The wide search of a bulb's shadow still finds a thin caster.
    func testAPolesShadowIsNotLostUnderABulb() async throws {
        let row = try await renderRow(occluder: 0.02, softness: 1, sourceRadius: 0.03)
        let lit = row[4]

        XCTAssertGreaterThan(lit, 80)
        XCTAssertLessThan(row.min() ?? lit, lit * 0.75, "a pole of 2 cm still casts a shadow")
    }

    /// Columns between the shadow's dark middle and the lit floor round it.
    private func penumbraColumns(_ row: [Float]) -> Int {
        let lit = row[4]
        return row.filter { $0 > lit * 0.1 && $0 < lit * 0.9 }.count
    }

    /// Mean green (0–255), over the middle rows, of each column of a floor 4 m under a point light of `sourceRadius`,
    /// with a bar of `occluder` metres across `occluderHeight` metres up.
    private func renderRow(occluder: Float, softness: Float, occluderHeight: Float = 2,
                           sourceRadius: Float = 0) async throws -> [Float] {
        let renderer = try MetalRenderer()
        var shadows = renderer.shadowSettings
        shadows.softness = softness
        renderer.shadowSettings = shadows
        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0)),
                                                        ambientLight: .color(Vector3(0, 0, 0))))
        let white = BasicMaterial(color: Vector3(0.8, 0.8, 0.8), colorEncoding: .linear,
                                  specularStrength: 0, roughness: 1)
        scene.addMesh(name: "Floor", mesh: Primitives.plane(width: 10, depth: 10), material: white)
        scene.addMesh(name: "Bar", mesh: Primitives.cube(size: 1), material: white,
                      position: Vector3(0, occluderHeight, 0), scale: Vector3(occluder, occluder, 6))
        scene.addLight(type: .point, intensity: 40, range: 12, sourceRadius: sourceRadius, castsShadows: true,
                       position: Vector3(0, 4, 0))
        // From under the bar, so that only its shadow is in view.
        let camera = scene.addCamera(position: Vector3(0, 1.6, 0.01), lookAt: Vector3(0, 0, 0), fov: 70)

        let rendered = await renderer.renderImage(scene: scene, camera: camera, size: Self.imageSize,
                                                  supersampleFactor: 1)
        let image = try XCTUnwrap(rendered)
        let rows = (image.height * 3 / 8)..<(image.height * 5 / 8)
        return (0..<image.width).map { column in
            rows.map { Float(image.rgba8Pixels[($0 * image.width + column) * 4 + 1]) }.reduce(0, +) / Float(rows.count)
        }
    }
}
