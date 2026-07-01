import Metal
import XCTest
@testable import AtomicBase

/// A host raster `ShaderMaterial` can register a weighted-OIT
/// fragment (returning `AtomicOITFragmentOut` via `atomic_encode_weighted_oit`) so transparent custom
/// fragments composite through the engine's weighted-OIT pass instead of falling back to fallback-surface
/// shading. These tests use the public `registerShaderMaterial` API with a host-compiled library.
@MainActor
final class ShaderMaterialWeightedOITTests: XCTestCase {
    private var headerURL: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("../../../Sources/Metal/AtomicShaderMaterial.h")
            .standardizedFileURL
    }

    /// A host library with a forward fragment + a weighted-OIT fragment, both built from the public header
    /// — exactly how a consuming app ships an OIT-capable shader material.
    private func makeHostLibrary(_ device: MTLDevice) throws -> MTLLibrary {
        let header = try String(contentsOf: headerURL, encoding: .utf8)
        let source = header + """

        fragment float4 f_oit_test_forward(ShaderMaterialVertex in [[stage_in]],
                                           constant ShaderMaterialParameters& params [[buffer(5)]]) {
            return params.vector0;
        }
        fragment AtomicOITFragmentOut f_oit_test_oit(ShaderMaterialVertex in [[stage_in]],
                                                     constant ShaderMaterialParameters& params [[buffer(5)]]) {
            return atomic_encode_weighted_oit(params.vector0, in.position.z);
        }
        """
        return try device.makeLibrary(source: source, options: nil)
    }

    func testRegistersWeightedOITFragment() throws {
        let renderer = try MetalRenderer()
        let library = try makeHostLibrary(renderer.device)
        XCTAssertNoThrow(try renderer.registerShaderMaterial(MetalShaderMaterialDefinition(
            shaderID: "atomic.test.oit.ok",
            fragmentFunctionName: "f_oit_test_forward",
            oitFragmentFunctionName: "f_oit_test_oit",
            library: library)),
            "a valid OIT fragment must register (its AtomicOITFragmentOut output compiles from the header)")
    }

    func testMissingOITFragmentThrows() throws {
        let renderer = try MetalRenderer()
        let library = try makeHostLibrary(renderer.device)
        XCTAssertThrowsError(try renderer.registerShaderMaterial(MetalShaderMaterialDefinition(
            shaderID: "atomic.test.oit.bad",
            fragmentFunctionName: "f_oit_test_forward",
            oitFragmentFunctionName: "f_does_not_exist",
            library: library)),
            "registering a missing OIT fragment must fail rather than silently drop OIT support")
    }

    func testTransparentOITShaderMaterialRendersThroughCustomFragment() throws {
        let renderer = try MetalRenderer()
        let library = try makeHostLibrary(renderer.device)
        try renderer.registerShaderMaterial(MetalShaderMaterialDefinition(
            shaderID: "atomic.test.oit.render",
            fragmentFunctionName: "f_oit_test_forward",
            oitFragmentFunctionName: "f_oit_test_oit",
            library: library))

        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0), colorEncoding: .linear)))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero, fov: 60)
        scene.addMesh(
            name: "OIT Shell",
            mesh: Primitives.cube(size: 1.6),
            material: ShaderMaterial(
                shaderID: "atomic.test.oit.render",
                parameters: ShaderMaterialParameters([SIMD4<Float>(0, 1, 0, 0.85)]),
                // Red fallback surface: a green result proves the custom fragment ran (not fallback shading).
                fallbackSurface: SurfaceProperties(baseColor: Vector3(1, 0, 0), transmission: 0.5),
                rasterBlendMode: .alphaBlend))

        let image = try XCTUnwrap(renderer.renderImage(
            scene: scene,
            camera: cameraNode,
            size: CGSize(width: 64, height: 64),
            supersampleFactor: 1))

        // The transparent custom fragment must contribute its green over the black background — whether the
        // frame resolves through weighted OIT (custom OIT fragment) or the simple transparent pass.
        let idx = ((32) * image.width + 32) * 4
        let r = Int(image.rgba8Pixels[idx]), g = Int(image.rgba8Pixels[idx + 1]), b = Int(image.rgba8Pixels[idx + 2])
        XCTAssertGreaterThan(g, 40, "the custom transparent fragment's green must show")
        XCTAssertGreaterThan(g, r, "green must dominate red")
        XCTAssertGreaterThan(g, b, "green must dominate blue")
    }
}
