import Foundation
import Metal
import XCTest
@testable import AtomicBase

/// Cross-renderer base-color agreement on the benchmark's real maps. The raster `TextureLoader` and the
/// path tracer's atlas reach the GPU by different routes — hardware sRGB formats, an 8-bit sRGB atlas
/// page, or a software decode — and a shader must receive the same linear color from all of them.
///
/// The maps are third-party bytes kept out of version control, so this skips unless they are on disk;
/// see `Fixtures/RTPTBenchmark.md`. `ATOMIC_RTPT_TEXTURE_PROBE` overrides the directory.
final class RTPTTextureDecodingProbeTests: XCTestCase {
    private static let diffuseMaps = ["wood_floor_deck_diff_1k.png", "brick_wall_001_diffuse_1k.png",
                                      "rusty_metal_02_diff_1k.png", "fabric_pattern_07_col_2_1k.png"]

    private static let shader = """
    #include <metal_stdlib>
    using namespace metal;
    kernel void probe(texture2d<float> raster [[texture(0)]], texture2d<float> atlas [[texture(1)]],
                      constant float4 &region [[buffer(0)]], device float4 *out [[buffer(1)]],
                      uint2 p [[thread_position_in_grid]]) {
        if (p.x >= 64 || p.y >= 64) return;
        constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::nearest);
        float2 uv = (float2(p * 16 + 8) + 0.5) / 1024.0;
        uint i = p.y * 64 + p.x;
        out[i * 2] = raster.sample(s, uv, level(0));
        out[i * 2 + 1] = atlas.sample(s, region.xy + uv * region.zw, level(0));
    }
    """

    func testRasterAndPathTracerAgreeOnBaseColor() throws {
        // .../Modules/AtomicBase/Tests/AtomicBaseTests/Core/<this file> -> the checkout root.
        let checkout = (0..<6).reduce(URL(fileURLWithPath: #filePath)) { url, _ in url.deletingLastPathComponent() }
        let root = URL(fileURLWithPath: ProcessInfo.processInfo.environment["ATOMIC_RTPT_TEXTURE_PROBE"]
            ?? checkout.appendingPathComponent("Fixtures/RTPTBenchmark.atomicproject/Assets/Textures").path)
        guard Self.diffuseMaps.allSatisfy({ FileManager.default.fileExists(atPath: root.appendingPathComponent($0).path) })
        else { throw XCTSkip("Benchmark maps absent; see Fixtures/RTPTBenchmark.md") }

        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let library = try device.makeLibrary(source: Self.shader, options: nil)
        let pipeline = try device.makeComputePipelineState(function: XCTUnwrap(library.makeFunction(name: "probe")))
        let queue = try XCTUnwrap(device.makeCommandQueue())

        for name in Self.diffuseMaps {
            let url = root.appendingPathComponent(name)
            let raster = try TextureLoader(device: device).loadTexture(from: url, colorEncoding: .sRGB)
            let atlas = MetalPathTracerTextureAtlas(device: device)
            let reference: TextureReference = .file(url, colorEncoding: .sRGB)
            let built: MetalPathTracerTextureAtlasFrame? = atlas.frame(for: [reference], allowsSynchronousBuild: true)
            let frame = try XCTUnwrap(built)
            let gpuRegion = frame.regionsBuffer.contents().load(as: GPUPathTracerTextureRegion.self)
            let atlasTexture = frame.texture(for: MetalPathTracerTextureAtlasFrame.page(of: gpuRegion))
            var region = gpuRegion.originAndScale

            let output = try XCTUnwrap(device.makeBuffer(length: 4096 * 2 * 16, options: .storageModeShared))
            let command = try XCTUnwrap(queue.makeCommandBuffer())
            let encoder = try XCTUnwrap(command.makeComputeCommandEncoder())
            encoder.setComputePipelineState(pipeline)
            encoder.setTexture(raster, index: 0)
            encoder.setTexture(atlasTexture, index: 1)
            encoder.setBytes(&region, length: 16, index: 0)
            encoder.setBuffer(output, offset: 0, index: 1)
            encoder.dispatchThreads(MTLSize(width: 64, height: 64, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
            encoder.endEncoding()
            command.commit()
            command.waitUntilCompleted()
            XCTAssertEqual(command.status, .completed)

            let pixels = output.contents().bindMemory(to: SIMD4<Float>.self, capacity: 8192)
            let samples = Float(4096)
            var rasterMean = SIMD3<Float>.zero
            var pathTracerMean = SIMD3<Float>.zero
            for index in 0..<4096 {
                for channel in 0..<3 {
                    rasterMean[channel] += pixels[2 * index][channel] / samples
                    pathTracerMean[channel] += pixels[2 * index + 1][channel] / samples
                }
            }
            // Nearest-neighbour, LOD zero, before lighting, exposure, denoising and tone mapping. The
            // tolerance covers 16-bit-unorm versus 8-bit sRGB page quantisation, nothing larger: a
            // missing transfer decode moves a mid-tone by more than 0.2.
            for channel in 0..<3 {
                XCTAssertEqual(rasterMean[channel], pathTracerMean[channel], accuracy: 0.002,
                               "\(name) channel \(channel): raster \(rasterMean) vs path tracer \(pathTracerMean), raster format \(raster.pixelFormat)")
            }
        }
    }
}
