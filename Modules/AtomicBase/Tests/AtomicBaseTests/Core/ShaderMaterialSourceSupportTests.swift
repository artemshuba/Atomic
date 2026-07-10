import Metal
import XCTest
@testable import AtomicBase

/// `ShaderMaterialSourceSupport` hands hosts the bundled public headers for
/// `makeLibrary(source:)` compilation. The contract: the inlined surface
/// header is self-contained (no unresolved includes) and actually compiles
/// with a surface-shader fragment appended.
final class ShaderMaterialSourceSupportTests: XCTestCase {
    func testInlinedSurfaceHeaderIsSelfContained() throws {
        let header = try ShaderMaterialSourceSupport.inlinedSurfaceShaderHeader()
        XCTAssertFalse(header.contains("#include \"Atomic"), "every engine header include must be inlined")
        XCTAssertTrue(header.contains("struct AtomicSurface"))
        XCTAssertTrue(header.contains("float4 atomic_shade_surface("))
    }

    func testInlinedSurfaceHeaderCompilesWithAFragment() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let fragment = """
        fragment float4 f_source_support_test(ShaderMaterialVertex in [[stage_in]],
            constant ShaderMaterialParameters& params [[buffer(5)]],
            constant MaterialUniforms& material [[buffer(0)]],
            constant FrameUniforms& frame [[buffer(1)]],
            constant SceneLight* lights [[buffer(2)]],
            constant uint4* lightTileHeaders [[buffer(3)]],
            constant uint* lightTileIndices [[buffer(4)]],
            texture2d<float> specularTexture [[texture(1)]],
            depth2d_array<float> shadowTexture [[texture(3)]],
            texturecube<float> irradianceTexture [[texture(8)]],
            texturecube<float> prefilteredTexture [[texture(9)]],
            texture2d<float> brdfLUT [[texture(10)]],
            texturecube_array<float> pointShadowTexture [[texture(11)]],
            depth2d_array<float> spotShadowTexture [[texture(12)]],
            texture2d<float> refractiveSceneTexture [[texture(16)]],
            texture2d<float> atmosphereTransmittanceLUT [[texture(22)]],
            texture2d_array<float> rtShadowMask [[texture(23)]],
            texture3d<float> atmosphereAerialRadianceLUT [[texture(27)]],
            texture3d<float> atmosphereAerialTransmittanceLUT [[texture(28)]],
            sampler textureSampler [[sampler(0)]],
            sampler shadowSampler [[sampler(1)]]) {
            AtomicSurface s;
            s.baseColor = params.vector0.rgb;
            s.opacity = 1.0;
            s.normal = in.normal;
            s.roughness = 0.5;
            s.metallic = 0.0;
            s.specular = 1.0;
            s.clearcoat = 0.0;
            s.clearcoatRoughness = 0.1;
            s.ambientOcclusion = 1.0;
            s.emission = float3(0.0);
            return atomic_shade_surface(s, in, specularTexture, shadowTexture, irradianceTexture,
                prefilteredTexture, brdfLUT, pointShadowTexture, spotShadowTexture, refractiveSceneTexture,
                atmosphereTransmittanceLUT, atmosphereAerialRadianceLUT,
                atmosphereAerialTransmittanceLUT, rtShadowMask,
                textureSampler, shadowSampler, material, frame, lights,
                lightTileHeaders, lightTileIndices);
        }
        """
        let source = try ShaderMaterialSourceSupport.inlinedSurfaceShaderHeader() + "\n" + fragment
        let library = try device.makeLibrary(source: source, options: nil)
        XCTAssertNotNil(library.makeFunction(name: "f_source_support_test"))
    }
}
