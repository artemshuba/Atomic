import Metal
import XCTest
@testable import AtomicBase

/// the generic 3D-noise + volume-raymarch helpers in the public
/// ShaderMaterial header. Evaluated end-to-end through the public compute harness — 3D noise/fbm
/// range, ray-box intersection, and front-to-back emission/absorption integration (transmittance falls,
/// emission accumulates). A host builds the nebula as a `ShaderMaterial` on a bounding volume from these.
final class NebulaRaymarchHelpersTests: XCTestCase {
    private var headerURL: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("../../../Sources/Metal/AtomicShaderMaterial.h")
            .standardizedFileURL
    }

    func testVolumeHelpersEvaluateThroughComputeHarness() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let harness = try XCTUnwrap(MetalComputeHarness(device: device))
        let header = try String(contentsOf: headerURL, encoding: .utf8)
        let source = header + """

        kernel void nebula_test(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
            float3 p = float3(float(i) * 0.13 + 0.5, float(i) * 0.07 + 1.1, float(i) * 0.09 + 2.3);
            float n = atomic_value_noise_3d(p);
            float f = atomic_fbm_3d(p, 5);

            float3 origin = float3(0.05, 0.02, -2.0);
            float3 dir = float3(0.0, 0.0, 1.0);
            float tNear;
            float tFar;
            bool hit = atomic_ray_box(origin, dir, float3(-1.0), float3(1.0), tNear, tFar);

            float3 color = float3(0.0);
            float transmittance = 1.0;
            if (hit) {
                int steps = 32;
                float dt = (tFar - tNear) / float(steps);
                for (int s = 0; s < steps; ++s) {
                    float3 sp = origin + dir * (tNear + (float(s) + 0.5) * dt);
                    float density = atomic_fbm_3d(sp * 1.5 + 3.0, 4);
                    atomic_volume_integrate_step(color, transmittance, density,
                                                 float3(0.6, 0.4, 0.9), 1.2, dt);
                }
            }

            out[i * 5 + 0] = n;
            out[i * 5 + 1] = f;
            out[i * 5 + 2] = hit ? 1.0 : 0.0;
            out[i * 5 + 3] = transmittance;
            out[i * 5 + 4] = max(color.r, max(color.g, color.b));
        }
        """
        let library = try device.makeLibrary(source: source, options: nil)
        let pipeline = try harness.makePipeline(library: library, function: "nebula_test")

        let count = 64
        func run() throws -> [Float] {
            let out = try XCTUnwrap(harness.makeBuffer(length: count * 5 * MemoryLayout<Float>.stride))
            XCTAssertTrue(harness.dispatch(pipeline: pipeline, threadCount: count, buffers: [out]))
            let ptr = out.contents().bindMemory(to: Float.self, capacity: count * 5)
            return Array(UnsafeBufferPointer(start: ptr, count: count * 5))
        }

        let r = try run()
        var transmittanceSum: Float = 0
        var emissionSum: Float = 0
        for i in 0..<count {
            let n = r[i * 5 + 0], f = r[i * 5 + 1], hit = r[i * 5 + 2]
            let transmittance = r[i * 5 + 3], emission = r[i * 5 + 4]
            XCTAssertGreaterThanOrEqual(n, -0.001); XCTAssertLessThanOrEqual(n, 1.001)
            XCTAssertGreaterThanOrEqual(f, -0.001); XCTAssertLessThanOrEqual(f, 1.001)
            XCTAssertEqual(hit, 1.0, "a ray through the unit box must intersect it")
            XCTAssertGreaterThan(transmittance, 0.0)
            XCTAssertLessThanOrEqual(transmittance, 1.0)
            XCTAssertGreaterThanOrEqual(emission, 0.0)
            transmittanceSum += transmittance
            emissionSum += emission
        }
        // Marching through a positive density field absorbs light and accumulates emission.
        XCTAssertLessThan(transmittanceSum / Float(count), 1.0, "density must reduce transmittance")
        XCTAssertGreaterThan(emissionSum, 0.0, "emission must accumulate along the ray")

        XCTAssertEqual(r, try run(), "volume helpers are deterministic")
    }
}
