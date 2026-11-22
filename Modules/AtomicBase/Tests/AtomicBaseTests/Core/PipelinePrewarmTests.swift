import Metal
import XCTest
@testable import AtomicBase

/// The background prewarm builds, off the main thread, the same pipelines a renderer builds on it, and
/// every one of them builds: a renamed function or a changed descriptor would leave it failing quietly.
@MainActor
final class PipelinePrewarmTests: XCTestCase {
    /// The MSAA sample count of the view the prewarm prepares for.
    nonisolated private static let viewSampleCount = 4
    /// A host fragment drawing its first parameter vector.
    private static let solidFragment = """

    fragment float4 f_prewarm_test_solid(ShaderMaterialVertex in [[stage_in]],
                                         constant ShaderMaterialParameters& params [[buffer(5)]])
    {
        (void)in;
        return params.vector0;
    }
    """

    func testEveryForwardPipelineBuilds() async throws {
        let colorPixelFormat = RenderConfiguration().metalColorPixelFormat
        let outcome = await Task.detached {
            MetalPipelinePrewarm.run(colorPixelFormat: colorPixelFormat, viewSampleCount: Self.viewSampleCount)
        }.value

        XCTAssertEqual(outcome.failed, 0)
        XCTAssertGreaterThan(outcome.built, 0)
    }

    func testEveryShaderMaterialVariantBuilds() async throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let library = try await device.makeLibrary(source: try ShaderMaterialABISource.header() + "\n"
                                                 + Self.solidFragment,
                                             options: nil)
        let colorPixelFormat = RenderConfiguration().metalColorPixelFormat
        let outcome = await Task.detached {
            MetalPipelinePrewarm.runShaderMaterial(library: library,
                                                   fragmentFunctionName: "f_prewarm_test_solid",
                                                   colorPixelFormat: colorPixelFormat,
                                                   viewSampleCount: Self.viewSampleCount)
        }.value

        XCTAssertEqual(outcome, MetalPipelinePrewarm.Outcome(built: 4, failed: 0),
                       "view and scene-colour formats, single-sample and MSAA")
    }

    func testARendererDrawsAfterThePrewarm() async throws {
        await MetalRenderer.prewarmPipelines(viewSampleCount: Self.viewSampleCount)
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        let scene = Scene()
        let camera = scene.addCamera(position: Vector3(0, 0, 4), lookAt: Vector3(0, 0, 0), fov: 60)
        scene.addMesh(name: "Cube", mesh: Primitives.cube(size: 1),
                      material: BasicMaterial(color: Vector3(1, 0, 0)))

        let image = await renderer.renderImage(scene: scene, camera: camera, size: CGSize(width: 32, height: 32),
                                               supersampleFactor: 1)
        XCTAssertNotNil(image)
    }
}
