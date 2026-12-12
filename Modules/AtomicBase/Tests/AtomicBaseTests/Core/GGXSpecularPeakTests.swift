import CoreGraphics
import Metal
import XCTest
@testable import AtomicBase

/// The GGX highlight peak: a sharper lobe concentrates the same energy into a brighter, smaller peak, so
/// the mirror reflection of a light must grow brighter as roughness falls, down to the 0.04 floor.
@MainActor
final class GGXSpecularPeakTests: XCTestCase {
    /// Side of the rendered square, pixels.
    private static let side = 64
    /// Sun intensity: dim enough that the 0.04 peak (≈ 199 · intensity / 4) stays below display white.
    private static let sunIntensity: Float = 0.015

    func testRasterHighlightGrowsAsRoughnessFalls() async throws {
        try await assertPeakGrows(mode: .realtime)
    }

    func testPathTracedHighlightGrowsAsRoughnessFalls() async throws {
        try await assertPeakGrows(mode: .pathTracer)
    }

    // MARK: - Scene

    private func assertPeakGrows(mode: RendererMode) async throws {
        let roughnesses: [Float] = [0.04, 0.06, 0.08, 0.1]
        var peaks: [Int] = []
        for roughness in roughnesses {
            peaks.append(try await centreRed(roughness: roughness, mode: mode))
        }
        for (sharper, wider) in zip(peaks.indices, peaks.indices.dropFirst()) {
            XCTAssertGreaterThan(
                peaks[sharper], peaks[wider] + 5,
                "\(mode): roughness \(roughnesses[sharper]) must peak above \(roughnesses[wider]) (\(peaks))")
        }
    }

    /// Red at the picture's centre: a metal plane mirroring an overhead sun straight into the camera.
    private func centreRed(roughness: Float, mode: RendererMode) async throws -> Int {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device unavailable") }
        let scene = Scene(environment: SceneEnvironment(
            background: .color(.zero, colorEncoding: .linear), ambientLight: .none))
        let metal = BasicMaterial(color: Vector3(1, 1, 1), colorEncoding: .linear)
        metal.surface.metallic = 1
        metal.surface.roughness = roughness
        scene.addMesh(name: "Plane", mesh: Primitives.plane(width: 10, depth: 10), material: metal)
        scene.addLight(name: "Sun", type: .directional, intensity: Self.sunIntensity, rotation: Vector3(-.pi / 2, 0, 0))
        let camera = scene.addCamera(position: Vector3(0, 3, 0.001), lookAt: .zero, fov: 10, near: 0.01, far: 50)

        let renderer = try MetalRenderer()
        renderer.renderMode = mode
        renderer.toneMappingMode = .none
        renderer.exposure = 0
        renderer.bloom = RendererBloomSettings(isEnabled: false)
        renderer.colorGrading = RendererColorGradeSettings(isEnabled: false)
        renderer.pathTracerBackend = .compute
        renderer.pathTracerSettings = RendererPathTracerSettings(
            maxBounces: 2, denoiseStrength: 0, upscalerMode: .native, samplingBudget: .fixedSamples(4),
            pathTracerDisplayTransform: RendererToneMappingMode.none)
        let size = CGSize(width: Self.side, height: Self.side)
        let rendered = await renderer.renderImage(scene: scene, camera: camera, size: size, supersampleFactor: 1)
        let image = try XCTUnwrap(rendered)
        let centre = (Self.side / 2 * image.width + Self.side / 2) * 4
        return Int(image.rgba8Pixels[centre])
    }
}
