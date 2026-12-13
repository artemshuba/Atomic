import CoreGraphics
import Metal
import XCTest
@testable import AtomicBase

/// Which faces of an emissive mesh send out light in the path tracer.
///
/// An emissive panel hangs 1 m over a grey floor. A face its material culls emits nothing, as the raster
/// draws nothing there: the default material lights only the side the panel faces, a two-sided one both.
/// The path tracer used to emit from both faces whatever the material said, so a panel lamp under a ceiling
/// lit the ceiling too (Cornell box 10% over a one-sided reference).
@MainActor
final class PathTracerEmitterSidednessTests: XCTestCase {
    /// Side of the rendered square, pixels.
    private static let side = 24
    /// Share of the two-sided panel's light the floor may get from a panel facing away from it.
    private static let darkShare = 0.01
    /// How far a panel facing the floor may stray from the two-sided one: path-tracer noise.
    private static let tolerance = 0.06

    override func setUp() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device unavailable") }
    }

    func testOnlyTheFacesTheMaterialDrawsEmit() async throws {
        let twoSided = try await renderFloor(facesDown: false, cullMode: .none)
        let facingAway = try await renderFloor(facesDown: false, cullMode: .back)
        let facingFloor = try await renderFloor(facesDown: true, cullMode: .back)

        XCTAssertGreaterThan(twoSided, 0.02, "the two-sided panel lights the floor")
        XCTAssertLessThan(facingAway, twoSided * Self.darkShare,
                          "a panel facing away \(facingAway) vs two-sided \(twoSided)")
        XCTAssertEqual(facingFloor, twoSided, accuracy: twoSided * Self.tolerance,
                       "a panel facing the floor \(facingFloor) vs two-sided \(twoSided)")
    }

    // MARK: - Fixture

    /// Mean linear red of the floor under the panel, path traced.
    private func renderFloor(facesDown: Bool, cullMode: MaterialCullMode) async throws -> Double {
        let scene = Scene(environment: SceneEnvironment(background: .color(.zero, colorEncoding: .linear),
                                                        ambientLight: .none))
        scene.addMesh(name: "Floor", mesh: Primitives.plane(width: 8, depth: 8),
                      material: BasicMaterial(color: Vector3(0.5, 0.5, 0.5), colorEncoding: .linear))
        let panel = BasicMaterial(color: .zero, colorEncoding: .linear)
        panel.emissionColor = Vector3(1, 1, 1)
        panel.emissionStrength = 4
        panel.cullMode = cullMode
        // The plane faces +Y; half a turn about X turns it to the floor.
        scene.addMesh(name: "Panel", mesh: Primitives.plane(width: 1, depth: 1), material: panel,
                      position: Vector3(0, 1, 0), rotation: Vector3(facesDown ? .pi : 0, 0, 0))
        // Low over the floor and looking past the panel's edge, so the camera never meets the panel.
        let camera = scene.addCamera(position: Vector3(0, 0.4, 3), lookAt: Vector3(0, 0, 0), fov: 10,
                                     near: 0.01, far: 50)

        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        renderer.renderMode = .pathTracer
        renderer.toneMappingMode = .none
        renderer.exposure = 0
        renderer.bloom = RendererBloomSettings(isEnabled: false)
        renderer.colorGrading = RendererColorGradeSettings(isEnabled: false)
        renderer.pathTracerSettings = RendererPathTracerSettings(
            maxBounces: 1,
            denoiseStrength: 0,
            upscalerMode: .native,
            samplingBudget: .fixedSamples(256),
            pathTracerDisplayTransform: RendererToneMappingMode.none
        )
        let size = CGSize(width: Self.side, height: Self.side)
        let rendered = await renderer.renderImage(scene: scene, camera: camera, size: size, supersampleFactor: 1)
        let image = try XCTUnwrap(rendered)

        var sum = 0.0
        for y in 0..<Self.side {
            for x in 0..<Self.side {
                let code = Double(image.rgba8Pixels[(y * image.width + x) * 4]) / 255
                sum += code <= 0.04045 ? code / 12.92 : pow((code + 0.055) / 1.055, 2.4)
            }
        }
        return sum / Double(Self.side * Self.side)
    }
}
