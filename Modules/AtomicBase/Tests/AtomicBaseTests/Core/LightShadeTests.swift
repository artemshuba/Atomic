import XCTest
@testable import AtomicBase

/// A point light's shade (`LightShade`): the light leaves whole through the shade's openings and at the
/// shade's transmittance through its sides.
@MainActor
final class LightShadeTests: XCTestCase {
    private static let imageSize = CGSize(width: 128, height: 128)
    /// The shade's transmittance in the tests: a quarter, as a pale fabric lets through.
    private static let transmittance: Float = 0.25

    func testTheOpeningLetsTheLightThroughWholeAndTheSidesAShare() async throws {
        let bare = try await renderRow(shade: nil)
        // The bare light at the transmittance's share of its intensity: the picture's encoding and tone curve
        // then cancel out of the comparison.
        let dimmed = try await renderRow(shade: nil, intensityScale: Self.transmittance)
        let shaded = try await renderRow(shade: Self.shade(transmittance: Self.transmittance))
        let under = bare.count / 2
        // 2 m aside of a light 1 m up: 63° from its down axis, well past the 30° opening.
        let aside = under + bare.count / 3

        XCTAssertEqual(shaded[under], bare[under], accuracy: 3, "under the bottom opening, as bare")
        XCTAssertGreaterThan(bare[aside], 40)
        XCTAssertLessThan(shaded[aside], bare[aside] - 20)
        XCTAssertEqual(shaded[aside], dimmed[aside], accuracy: 3, "through the side, at its transmittance")
    }

    func testAShadeOfNoTransmittanceKeepsTheSidesDark() async throws {
        let shaded = try await renderRow(shade: Self.shade(transmittance: 0))
        let under = shaded.count / 2

        XCTAssertGreaterThan(shaded[under], 40)
        XCTAssertLessThan(shaded[under + shaded.count / 3], 2)
    }

    private static func shade(transmittance: Float) -> LightShade {
        LightShade(bottomOpeningAngle: .pi / 6, topOpeningAngle: .pi / 6, edgeSoftness: 0.05,
                   transmittance: Vector3(transmittance, transmittance, transmittance))
    }

    /// Mean green (0–255), over the middle rows, of each column of a floor seen from 3 m above, lit by a point
    /// light 1 m up with `shade`, at `intensityScale` of its intensity.
    private func renderRow(shade: LightShade?, intensityScale: Float = 1) async throws -> [Float] {
        let renderer = try MetalRenderer()
        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0)),
                                                        ambientLight: .color(Vector3(0, 0, 0))))
        let white = BasicMaterial(color: Vector3(0.8, 0.8, 0.8), colorEncoding: .linear,
                                  specularStrength: 0, roughness: 1)
        scene.addMesh(name: "Floor", mesh: Primitives.plane(width: 10, depth: 10), material: white)
        scene.addLight(type: .point, intensity: 6 * intensityScale, range: 8, shade: shade, position: Vector3(0, 1, 0))
        let camera = scene.addCamera(position: Vector3(0, 3, 0.01), lookAt: Vector3(0, 0, 0), fov: 90)

        let rendered = await renderer.renderImage(scene: scene, camera: camera, size: Self.imageSize,
                                                  supersampleFactor: 1)
        let image = try XCTUnwrap(rendered)
        let rows = (image.height * 7 / 16)..<(image.height * 9 / 16)
        return (0..<image.width).map { column in
            rows.map { Float(image.rgba8Pixels[($0 * image.width + column) * 4 + 1]) }.reduce(0, +) / Float(rows.count)
        }
    }
}
