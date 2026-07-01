import Metal
import XCTest
@testable import AtomicBase

/// planet-scale scenes, slice A. NOTE: this renders through the offscreen still path (`renderImage`),
/// which is a simplified **direct** forward render with **no HDR scene-color stage** — so the reduced-
/// resolution composite (a live render-graph feature) is NOT active here. What this guards is that the
/// collector split (`separateReducedResolution`) does **not drop** a flagged shell: it must still render
/// (full-res, via the normal transparent bucket) in the offscreen path. Verifying the actual reduced-
/// resolution downsample + composite requires the live render-graph path (editor/app); it is not
/// reachable headlessly through `renderImage`.
@MainActor
final class ReducedResolutionRenderTests: XCTestCase {
    private func makeShellLibrary(_ device: MTLDevice) throws -> MTLLibrary {
        let headerURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("../../../Sources/Metal/AtomicShaderMaterial.h")
            .standardizedFileURL
        let header = try String(contentsOf: headerURL, encoding: .utf8)
        let source = header + """

        fragment float4 f_reduced_shell(ShaderMaterialVertex in [[stage_in]],
                                        constant ShaderMaterialParameters& params [[buffer(5)]]) {
            return params.vector0;
        }
        """
        return try device.makeLibrary(source: source, options: nil)
    }

    private func greenAtCenter(reducedScale: Float?) throws -> (r: Int, g: Int, b: Int) {
        let renderer = try MetalRenderer()
        renderer.bloom.isEnabled = true // force the HDR scene-color path (sceneColorActive)
        let library = try makeShellLibrary(renderer.device)
        try renderer.registerShaderMaterial(MetalShaderMaterialDefinition(
            shaderID: "atomic.test.reduced.shell",
            fragmentFunctionName: "f_reduced_shell",
            library: library))

        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0)), ambientLight: .none))
        let camera = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero, fov: 60)
        let material = ShaderMaterial(
            shaderID: "atomic.test.reduced.shell",
            parameters: ShaderMaterialParameters([SIMD4<Float>(0, 1, 0, 0.9)]),
            fallbackSurface: SurfaceProperties(baseColor: Vector3(0, 1, 0), transmission: 0.5),
            rasterBlendMode: .alphaBlend,
            reducedResolution: reducedScale.map { RendererReducedResolutionSettings(scale: $0, upsample: .bilinear) })
        scene.addMesh(name: "Shell", mesh: Primitives.sphere(radius: 1.4), material: material)

        let image = try XCTUnwrap(renderer.renderImage(
            scene: scene, camera: camera, size: CGSize(width: 96, height: 96), supersampleFactor: 1))
        let idx = (48 * image.width + 48) * 4
        return (Int(image.rgba8Pixels[idx]), Int(image.rgba8Pixels[idx + 1]), Int(image.rgba8Pixels[idx + 2]))
    }

    func testReducedResolutionShellStillCompositesIntoScene() throws {
        let reduced = try greenAtCenter(reducedScale: 0.5)
        XCTAssertGreaterThan(reduced.g, 40, "the reduced-resolution shell must still composite into the scene")
        XCTAssertGreaterThan(reduced.g, reduced.r, "green shell dominates")
        XCTAssertGreaterThan(reduced.g, reduced.b, "green shell dominates")

        // A full-resolution shell (no flag) renders the same content — the flag must not change *whether*
        // the shell appears, only how it is sampled.
        let full = try greenAtCenter(reducedScale: nil)
        XCTAssertGreaterThan(full.g, 40, "the unflagged shell composites (control)")
    }
}
