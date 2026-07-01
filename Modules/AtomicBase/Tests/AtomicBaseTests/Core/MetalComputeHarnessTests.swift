import Metal
import XCTest
@testable import AtomicBase

/// The public GPU compute harness. The test plays the host role — it compiles its
/// own trivial kernel (the engine never compiles source), then registers it, allocates buffers,
/// dispatches, and reads the result back, exactly as a real host (procedural maps, N-body) would.
final class MetalComputeHarnessTests: XCTestCase {
    func testHostKernelDispatchAndReadback() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let harness = try XCTUnwrap(MetalComputeHarness(device: device))

        // Host-supplied (host-compiled) kernel: scales each element by a uniform factor.
        let source = """
        #include <metal_stdlib>
        using namespace metal;
        kernel void scale(device float* data [[buffer(0)]],
                          constant float& factor [[buffer(1)]],
                          uint i [[thread_position_in_grid]]) {
            data[i] *= factor;
        }
        """
        let library = try device.makeLibrary(source: source, options: nil)
        let pipeline = try harness.makePipeline(library: library, function: "scale")

        let input: [Float] = [1, 2, 3, 4, 5]
        let data = try XCTUnwrap(harness.makeBuffer(input))
        let factor = try XCTUnwrap(harness.makeBuffer([Float(3)]))

        XCTAssertTrue(harness.dispatch(pipeline: pipeline, threadCount: input.count, buffers: [data, factor]))

        let out = data.contents().bindMemory(to: Float.self, capacity: input.count)
        XCTAssertEqual(Array(UnsafeBufferPointer(start: out, count: input.count)), [3, 6, 9, 12, 15])
    }

    func testExplicitGridDispatchWritesEveryThreadgroup() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let harness = try XCTUnwrap(MetalComputeHarness(device: device))
        let source = """
        #include <metal_stdlib>
        using namespace metal;
        kernel void fill(device uint* data [[buffer(0)]], uint i [[thread_position_in_grid]]) {
            data[i] = i;
        }
        """
        let library = try device.makeLibrary(source: source, options: nil)
        let pipeline = try harness.makePipeline(library: library, function: "fill")
        let count = 64
        let buffer = try XCTUnwrap(harness.makeBuffer(length: count * MemoryLayout<UInt32>.stride))

        XCTAssertTrue(harness.dispatch(
            pipeline: pipeline,
            threadgroupsPerGrid: MTLSize(width: count / 8, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 8, height: 1, depth: 1),
            buffers: [buffer]))

        let out = buffer.contents().bindMemory(to: UInt32.self, capacity: count)
        XCTAssertEqual(Array(UnsafeBufferPointer(start: out, count: count)), (0..<count).map { UInt32($0) })
    }
}
