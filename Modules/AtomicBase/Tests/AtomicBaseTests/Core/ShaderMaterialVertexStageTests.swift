import Metal
import XCTest
@testable import AtomicBase

/// A host `ShaderMaterial` may replace the engine's forward vertex stage with its own function, so
/// geometry is displaced on the GPU (wind sway, water) instead of by moving nodes on the CPU — which
/// would turn static instances into per-frame movers and cost the whole scene's collect every frame.
///
/// These tests use the public `registerShaderMaterial` API with a host-compiled library, exactly as a
/// consuming app ships one.
@MainActor
final class ShaderMaterialVertexStageTests: XCTestCase {

    /// A host library whose vertex function pushes every vertex along +X by a parameter, written the
    /// way a host writes one: a displacement function plus the public macro.
    private func makeHostLibrary(_ device: MTLDevice) throws -> MTLLibrary {
        let header = try ShaderMaterialABISource.vertexHeader()
        let source = header + """

        void test_push_x(thread AtomicVertexDisplacement& v, constant ShaderMaterialParameters& params) {
            v.position.x += params.vector0.x;
        }
        ATOMIC_SHADER_MATERIAL_VERTEX(v_test_push, test_push_x)

        fragment float4 f_test_flat(ShaderMaterialVertex in [[stage_in]],
                                    constant ShaderMaterialParameters& params [[buffer(5)]]) {
            return float4(0, 1, 0, 1);
        }
        """
        return try device.makeLibrary(source: source, options: nil)
    }

    func testWarmPaddingMutationRestoresDisplacedPixels() async throws {
        for indexed in [false, true] {
            let renderer = try MetalRenderer()
            renderer.useSpatialIndex = indexed
            let library = try makeHostLibrary(renderer.device)
            try renderer.registerShaderMaterial(MetalShaderMaterialDefinition(
                shaderID: "atomic.test.vertex.padding", fragmentFunctionName: "f_test_flat",
                vertexFunctionName: "v_test_push", library: library))
            let scene = Scene(environment: SceneEnvironment(
                background: .color(.zero, colorEncoding: .linear)))
            let camera = scene.addCamera(position: Vector3(0, 0, 6), lookAt: .zero, fov: 60)
            let material = ShaderMaterial(shaderID: "atomic.test.vertex.padding",
                parameters: ShaderMaterialParameters([SIMD4<Float>(-20, 0, 0, 0)]),
                fallbackSurface: SurfaceProperties(baseColor: Vector3(1, 0, 0)), rasterBlendMode: .opaque)
            let node = scene.addMesh(name: "Displaced into view", mesh: Primitives.cube(),
                                     material: material, position: Vector3(20, 0, 0))
            let component = try XCTUnwrap(node.getComponent(MeshComponent.self))
            for padding: Float in [0, 20, 0] {
                component.boundsPadding = padding
                let rendered = await renderer.renderImage(scene: scene, camera: camera,
                    size: CGSize(width: 64, height: 64), options: RenderImageOptions(includesPostProcessing: false))
                let image = try XCTUnwrap(rendered)
                let center = (32 * 64 + 32) * 4
                XCTAssertLessThan(image.rgba8Pixels[center], 10)
                if padding > 0 { XCTAssertGreaterThan(image.rgba8Pixels[center + 1], 240) }
                else { XCTAssertLessThan(image.rgba8Pixels[center + 1], 10) }
            }
        }
    }

    func testHostVertexFunctionRegisters() throws {
        let renderer = try MetalRenderer()
        let library = try makeHostLibrary(renderer.device)
        XCTAssertNoThrow(try renderer.registerShaderMaterial(MetalShaderMaterialDefinition(
            shaderID: "atomic.test.vertex.ok",
            fragmentFunctionName: "f_test_flat",
            vertexFunctionName: "v_test_push",
            library: library)),
            "a vertex function built from the public header must register")
    }

    func testMissingVertexFunctionThrows() throws {
        let renderer = try MetalRenderer()
        let library = try makeHostLibrary(renderer.device)
        XCTAssertThrowsError(try renderer.registerShaderMaterial(MetalShaderMaterialDefinition(
            shaderID: "atomic.test.vertex.missing",
            fragmentFunctionName: "f_test_flat",
            vertexFunctionName: "v_does_not_exist",
            library: library)),
            "a missing vertex function must fail registration, not silently fall back to v_main")
    }

    /// Renders the same mesh with the same material twice, displacing only on the second pass, and
    /// requires the geometry to actually land somewhere else on screen. This is the test that would
    /// fail if the pipeline quietly kept `v_main`.
    func testDisplacementMovesRenderedGeometry() async throws {
        func renderColumnCoverage(pushX: Float) async throws -> (left: Int, right: Int) {
            let renderer = try MetalRenderer()
            let library = try makeHostLibrary(renderer.device)
            try renderer.registerShaderMaterial(MetalShaderMaterialDefinition(
                shaderID: "atomic.test.vertex.render",
                fragmentFunctionName: "f_test_flat",
                vertexFunctionName: "v_test_push",
                library: library))

            let scene = Scene(environment: SceneEnvironment(
                background: .color(Vector3(0, 0, 0), colorEncoding: .linear)))
            let cameraNode = scene.addCamera(position: Vector3(0, 0, 6), lookAt: .zero, fov: 60)
            let node = scene.addMesh(
                name: "Displaced",
                mesh: Primitives.cube(size: 1.0),
                material: ShaderMaterial(
                    shaderID: "atomic.test.vertex.render",
                    parameters: ShaderMaterialParameters([SIMD4<Float>(pushX, 0, 0, 0)]),
                    fallbackSurface: SurfaceProperties(baseColor: Vector3(1, 0, 0)),
                    rasterBlendMode: .opaque))
            // The displacement reaches outside the authored bounds; declare it so culling keeps up.
            node.getComponent(MeshComponent.self)?.boundsPadding = abs(pushX)

            let rendered = await renderer.renderImage(
                scene: scene, camera: cameraNode, size: CGSize(width: 64, height: 64),
                supersampleFactor: 1)
            let image = try XCTUnwrap(rendered)

            var left = 0
            var right = 0
            for y in 0..<image.height {
                for x in 0..<image.width {
                    let index = (y * image.width + x) * 4
                    let red = Int(image.rgba8Pixels[index])
                    let green = Int(image.rgba8Pixels[index + 1])
                    // The custom fragment paints flat green; the black background and the red
                    // fallback surface are both excluded by requiring green to dominate.
                    guard green > 100, green > red else { continue }
                    if x < image.width / 2 { left += 1 } else { right += 1 }
                }
            }
            return (left, right)
        }

        let centered = try await renderColumnCoverage(pushX: 0)
        let pushed = try await renderColumnCoverage(pushX: 1.5)

        XCTAssertGreaterThan(centered.left + centered.right, 0, "the undisplaced cube must render")
        XCTAssertEqual(
            Double(centered.left), Double(centered.right), accuracy: Double(centered.right) * 0.25 + 1,
            "an undisplaced cube is centered, so both halves must be covered about equally")
        XCTAssertGreaterThan(
            pushed.right, pushed.left * 3 + 1,
            "pushing every vertex along +X must move the geometry into the right half of the image; "
                + "equal coverage would mean the host vertex function never ran")
    }

    /// The header's `AtomicDrawUniforms` is a hand-mirrored copy of the engine's per-instance draw
    /// data. If the engine's layout moves and the mirror does not, a host reads garbage transforms, so
    /// the sizes and offsets are pinned here the same way the fragment ABI already is.
    func testDrawUniformsMirrorMatchesEngineLayout() throws {
        // A `float3x3` occupies three `float4` columns, so the engine struct is 64 + 48 + 16 bytes.
        XCTAssertEqual(MemoryLayout<GPUDrawUniforms>.size, 128)
        XCTAssertEqual(MemoryLayout<GPUDrawUniforms>.stride, 128)
        XCTAssertEqual(MemoryLayout<GPUDrawUniforms>.alignment, 16)

        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        // MSL has no `offsetof`, so the probe measures the field addresses directly.
        let source = try ShaderMaterialABISource.vertexHeader() + """

        kernel void probe_draw_uniform_layout(device uint* out [[buffer(0)]],
                                              device const AtomicDrawUniforms* draw [[buffer(1)]]) {
            device const char* base = (device const char*)draw;
            out[0] = uint(sizeof(AtomicDrawUniforms));
            out[1] = uint((device const char*)&draw->normalMatrix - base);
            out[2] = uint((device const char*)&draw->clipControl - base);
        }
        """
        let library = try device.makeLibrary(source: source, options: nil)
        let function = try XCTUnwrap(library.makeFunction(name: "probe_draw_uniform_layout"))
        let pipeline = try device.makeComputePipelineState(function: function)
        let buffer = try XCTUnwrap(device.makeBuffer(length: 3 * MemoryLayout<UInt32>.stride))
        let drawBuffer = try XCTUnwrap(
            device.makeBuffer(length: MemoryLayout<GPUDrawUniforms>.stride))
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
        let encoder = try XCTUnwrap(commandBuffer.makeComputeCommandEncoder())
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(buffer, offset: 0, index: 0)
        encoder.setBuffer(drawBuffer, offset: 0, index: 1)
        encoder.dispatchThreads(MTLSize(width: 1, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
        encoder.endEncoding()
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()

        let values = buffer.contents().assumingMemoryBound(to: UInt32.self)
        XCTAssertEqual(Int(values[0]), MemoryLayout<GPUDrawUniforms>.size,
                       "AtomicDrawUniforms must be the same size as the engine's DrawUniforms")
        XCTAssertEqual(Int(values[1]), 64, "normalMatrix must follow the 4x4 model matrix")
        XCTAssertEqual(Int(values[2]), 112, "clipControl must follow the 3x3 normal matrix")
    }
}
