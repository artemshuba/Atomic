import Metal
import XCTest
@testable import AtomicBase

/// the generic noise/coverage helpers in the public ShaderMaterial
/// header. Evaluated end-to-end through the public compute harness — exactly how a host compiles
/// shader source — checking range, that the coverage parameter drives cloud density, and determinism.
final class CloudNoiseHelpersTests: XCTestCase {
    private var headerURL: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("../../../Sources/Metal/AtomicShaderMaterial.h")
            .standardizedFileURL
    }

    func testCloudNoiseHelpersEvaluateThroughComputeHarness() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let harness = try XCTUnwrap(MetalComputeHarness(device: device))
        let header = try String(contentsOf: headerURL, encoding: .utf8)
        let source = header + """

        kernel void cloud_test(device float* out [[buffer(0)]],
                               constant float& coverage [[buffer(1)]],
                               uint i [[thread_position_in_grid]]) {
            float2 p = float2(float(i) * 0.137 + 0.5, float(i) * 0.071 + 1.3);
            out[i * 3 + 0] = atomic_value_noise(p);
            float f = atomic_fbm(p, 5);
            out[i * 3 + 1] = f;
            out[i * 3 + 2] = atomic_cloud_coverage(f, coverage, 0.1);
        }
        """
        let library = try device.makeLibrary(source: source, options: nil)
        let pipeline = try harness.makePipeline(library: library, function: "cloud_test")

        let count = 256
        func run(coverage: Float) throws -> [Float] {
            let out = try XCTUnwrap(harness.makeBuffer(length: count * 3 * MemoryLayout<Float>.stride))
            let cov = try XCTUnwrap(harness.makeBuffer([coverage]))
            XCTAssertTrue(harness.dispatch(pipeline: pipeline, threadCount: count, buffers: [out, cov]))
            let ptr = out.contents().bindMemory(to: Float.self, capacity: count * 3)
            return Array(UnsafeBufferPointer(start: ptr, count: count * 3))
        }

        let low = try run(coverage: 0.2)
        let high = try run(coverage: 0.8)

        // value noise / fbm / coverage all land in [0, 1].
        for v in low {
            XCTAssertGreaterThanOrEqual(v, -0.001)
            XCTAssertLessThanOrEqual(v, 1.001)
        }

        func meanCoverage(_ samples: [Float]) -> Float {
            var sum: Float = 0
            var n = 0
            for i in stride(from: 2, to: samples.count, by: 3) { sum += samples[i]; n += 1 }
            return sum / Float(n)
        }
        XCTAssertGreaterThan(meanCoverage(high), meanCoverage(low),
                             "a higher coverage parameter yields more cloud cover")

        // Deterministic for the same inputs.
        XCTAssertEqual(low, try run(coverage: 0.2))
    }
}
