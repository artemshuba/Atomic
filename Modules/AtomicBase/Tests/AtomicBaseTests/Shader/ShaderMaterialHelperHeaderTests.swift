import Metal
import XCTest
@testable import AtomicBase

/// The public ShaderMaterial helper header. Validates the header compiles exactly as
/// a host compiles it (a custom fragment that includes it, reads the bound frame/lights, and uses the
/// reusable shading helpers), and that its ABI structs stay in sync with the engine's internal layouts.
final class ShaderMaterialHelperHeaderTests: XCTestCase {
    private var headerURL: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("../../../Sources/Metal/AtomicShaderMaterial.h")
            .standardizedFileURL
    }

    private var shaderCommonURL: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("../../../Sources/Metal/ShaderCommon.h")
            .standardizedFileURL
    }

    func testHeaderAndHelpersCompileAsAHostWould() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let header = try ShaderMaterialABISource.header()
        // A host water-style fragment: include the header, read the key light from buffer(2), use every
        // reusable helper. This is exactly the compile a consuming app performs.
        let source = header + """

        fragment float4 f_atomic_water_helper_test(ShaderMaterialVertex in [[stage_in]],
                                                   constant ShaderMaterialFrame& frame [[buffer(1)]],
                                                   constant SceneLight* lights [[buffer(2)]],
                                                   constant ShaderMaterialParameters& params [[buffer(5)]]) {
            float3 sunDir;
            float3 sunRadiance;
            atomic_primary_directional_light(lights, uint(frame.ambientColorAndLightCount.w), sunDir, sunRadiance);
            float3 N = atomic_ripple_normal(normalize(in.normal), in.uv,
                                          params.vector4, params.vector3, frame.cameraPositionAndTime.w);
            float3 V = normalize(frame.cameraPositionAndTime.xyz - in.worldPos);
            float fresnel = atomic_fresnel_schlick(saturate(dot(N, V)), 0.02);
            float glint = atomic_specular_glint(N, V, sunDir, params.vector1.a);
            float3 color = params.vector0.rgb * saturate(dot(N, sunDir)) + glint + fresnel;
            return float4(color, 1.0);
        }
        """
        XCTAssertNoThrow(
            try device.makeLibrary(source: source, options: nil),
            "the public ShaderMaterial header + helpers must compile exactly as a host compiles them")
    }

    func testHeaderAbiStaysInSyncWithEngineLayouts() throws {
        let header = try String(contentsOf: headerURL, encoding: .utf8)
        let shaderCommon = try String(contentsOf: shaderCommonURL, encoding: .utf8)
        // FrameUniforms/MaterialUniforms were single-sourced into AtomicLightingABI.h (ShaderCommon.h
        // now #includes it), so the engine-layout assertions read that ABI header directly.
        let lightingABI = try String(
            contentsOf: shaderCommonURL.deletingLastPathComponent()
                .appendingPathComponent("AtomicLightingABI.h"),
            encoding: .utf8)

        // SceneLight bound at buffer(2): every field the host reads must match the engine's struct.
        for field in ["positionAndType", "directionAndRange", "colorAndIntensity", "shadowData", "volumetricData"] {
            XCTAssertTrue(header.contains("float4 \(field)"), "header SceneLight missing \(field)")
        }

        // ShaderMaterialFrame mirrors the leading FrameUniforms fields the host relies on, in order.
        for field in ["float4x4 viewProj", "float4 cameraPositionAndTime", "float4 ambientColorAndLightCount"] {
            XCTAssertTrue(header.contains(field), "header ShaderMaterialFrame missing \(field)")
            XCTAssertTrue(lightingABI.contains(field), "engine FrameUniforms no longer has \(field) — header drifted")
        }

        // The custom-texture / params binding indices the header documents must match the engine ABI.
        XCTAssertTrue(shaderCommon.contains("fragment buffer(5)"), "ShaderMaterialParameters ABI moved off buffer(5)")
    }
}
