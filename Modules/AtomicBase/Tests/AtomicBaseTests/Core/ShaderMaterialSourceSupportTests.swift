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
            constant ShaderMaterialParameters& params [[buffer(5)]]
            ATOMIC_SURFACE_LIGHTING_BINDINGS) {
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
            return atomic_shade_surface(s, in ATOMIC_SURFACE_LIGHTING_ARGS);
        }
        """
        let source = try ShaderMaterialSourceSupport.inlinedSurfaceShaderHeader() + "\n" + fragment
        let library = try device.makeLibrary(source: source, options: nil)
        XCTAssertNotNil(library.makeFunction(name: "f_source_support_test"))
    }
}
