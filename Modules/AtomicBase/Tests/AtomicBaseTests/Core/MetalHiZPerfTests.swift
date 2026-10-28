//
//  MetalHiZPerfTests.swift
//  AtomicBaseTests
//
//  Perf harness + robustness fixtures for the Hi-Z pyramid + visibility classify. Self-contained
//  (own helpers) so it does not collide with MetalHiZVisibilityPassTests / MetalHiZPyramidPassTests.
//

import XCTest
import Metal
@testable import AtomicBase

@MainActor
final class MetalHiZPerfTests: XCTestCase {
    private struct Rig {
        let device: MTLDevice
        let queue: MTLCommandQueue
        let pyramid: MetalHiZPyramidPass
        let visibility: MetalHiZVisibilityPass
    }

    private func makeRig() throws -> Rig {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let library = try makeAtomicBaseLibrary(device: device)
        let pyramid = MetalHiZPyramidPass(device: device, storageMode: .private)
        try pyramid.configure(library: library)
        let visibility = MetalHiZVisibilityPass(device: device, frameSlotCount: 1)
        try visibility.configure(library: library)
        return Rig(device: device, queue: queue, pyramid: pyramid, visibility: visibility)
    }

    private func makeColorSource(_ device: MTLDevice, width: Int, height: Int, fill: Float) throws -> MTLTexture {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r32Float, width: width, height: height, mipmapped: false)
        descriptor.storageMode = .shared
        descriptor.usage = [.shaderRead]
        let texture = try XCTUnwrap(device.makeTexture(descriptor: descriptor))
        let values = [Float](repeating: fill, count: width * height)
        values.withUnsafeBytes { raw in
            texture.replace(region: MTLRegionMake2D(0, 0, width, height),
                            mipmapLevel: 0, withBytes: raw.baseAddress!, bytesPerRow: width * 4)
        }
        return texture
    }

    // MARK: - Perf harness

    /// Measures GPU time for pyramid build + classify of a large candidate set at a realistic
    /// resolution in an isolated Release run. Debug keeps the independent classification/culling
    /// correctness tests below; GPU scheduling under concurrent functional tests is not a benchmark.
    func testBuildAndClassifyGPUCostIsSmall() throws {
        #if DEBUG
        throw XCTSkip("GPU timing qualification requires an isolated Release run.")
        #else
        let rig = try makeRig()
        let width = 2048, height = 1536
        let candidateCount = 20_000
        let source = try makeColorSource(rig.device, width: width, height: height, fill: 0.6)

        var candidates: [GPUVisibilityCandidate] = []
        candidates.reserveCapacity(candidateCount)
        var seed: UInt64 = 0x1234_5678
        func rnd() -> Float { seed = seed &* 6364136223846793005 &+ 1; return Float(seed >> 40) / Float(1 << 24) }
        for i in 0 ..< candidateCount {
            let x = rnd() * Float(width - 64), y = rnd() * Float(height - 64)
            let w = 8 + rnd() * 56, h = 8 + rnd() * 56
            var c = GPUVisibilityCandidate()
            c.renderItemIndex = UInt32(i)
            c.minX = x; c.minY = y; c.maxX = x + w; c.maxY = y + h
            c.nearestDepth = rnd()
            candidates.append(c)
        }

        let cmd = try XCTUnwrap(rig.queue.makeCommandBuffer())
        rig.pyramid.build(source: source, commandBuffer: cmd)
        let pyramidTexture = try XCTUnwrap(rig.pyramid.pyramidTexture)
        rig.visibility.classify(candidates: candidates, pyramid: pyramidTexture,
                                mip0Width: width, mip0Height: height, mipCount: rig.pyramid.mipCount,
                                frameSlot: 0, commandBuffer: cmd)
        cmd.commit()
        cmd.waitUntilCompleted()

        let gpuMilliseconds = (cmd.gpuEndTime - cmd.gpuStartTime) * 1000
        print("Hi-Z build+classify GPU: \(String(format: "%.3f", gpuMilliseconds)) ms — \(candidateCount) candidates @ \(width)x\(height), \(rig.pyramid.mipCount) mips")
        XCTAssertEqual(cmd.status, .completed)
        XCTAssertNil(cmd.error)
        XCTAssertTrue(gpuMilliseconds.isFinite && gpuMilliseconds > 0, "GPU timing unavailable")
        XCTAssertLessThan(gpuMilliseconds, 20, "Hi-Z diagnostics GPU cost regressed badly")
        #endif
    }

    // MARK: - Robustness

    // debugResults() is a DEBUG-only read-back seam on MetalHiZVisibilityPass; these two
    // classification-readback tests compile only in DEBUG (the normal `swift test` path).
    #if DEBUG
    func testFullScreenRectClampsToTopMipAndIsConservative() throws {
        let rig = try makeRig()
        let width = 1024, height = 1024
        let source = try makeColorSource(rig.device, width: width, height: height, fill: 0.2)   // uniform near
        var c = GPUVisibilityCandidate()
        c.minX = 0; c.minY = 0; c.maxX = Float(width); c.maxY = Float(height); c.nearestDepth = 0.9

        let cmd = try XCTUnwrap(rig.queue.makeCommandBuffer())
        rig.pyramid.build(source: source, commandBuffer: cmd)
        let pyramidTexture = try XCTUnwrap(rig.pyramid.pyramidTexture)
        rig.visibility.classify(candidates: [c], pyramid: pyramidTexture,
                                mip0Width: width, mip0Height: height, mipCount: rig.pyramid.mipCount,
                                frameSlot: 0, commandBuffer: cmd)
        cmd.commit()
        cmd.waitUntilCompleted()

        let result = rig.visibility.debugResults(frameSlot: 0, count: 1)[0]
        // A screen-filling rect selects the clamped top mip; uniform near depth 0.2 < 0.9 → occluded,
        // and the mip level is clamped within range (no out-of-bounds read).
        XCTAssertEqual(result.state, GPUVisibilityResult.stateOccluded)
        XCTAssertLessThan(Int(result.mipLevel), rig.pyramid.mipCount)
    }

    func testCornerEdgeRectDoesNotCrashAndClassifies() throws {
        let rig = try makeRig()
        let width = 512, height = 512
        let source = try makeColorSource(rig.device, width: width, height: height, fill: 0.2)
        var c = GPUVisibilityCandidate()
        c.minX = Float(width - 3); c.minY = Float(height - 3)
        c.maxX = Float(width); c.maxY = Float(height); c.nearestDepth = 0.9

        let cmd = try XCTUnwrap(rig.queue.makeCommandBuffer())
        rig.pyramid.build(source: source, commandBuffer: cmd)
        let pyramidTexture = try XCTUnwrap(rig.pyramid.pyramidTexture)
        rig.visibility.classify(candidates: [c], pyramid: pyramidTexture,
                                mip0Width: width, mip0Height: height, mipCount: rig.pyramid.mipCount,
                                frameSlot: 0, commandBuffer: cmd)
        cmd.commit()
        cmd.waitUntilCompleted()

        let result = rig.visibility.debugResults(frameSlot: 0, count: 1)[0]
        XCTAssertEqual(result.state, GPUVisibilityResult.stateOccluded)   // behind the near wall, clamped read
    }
    #endif

    // MARK: - Debug capture

    func testCaptureMipReadsBackPyramidLevels() throws {
        let rig = try makeRig()   // pyramid is .private — capture must blit into a shared staging buffer
        let width = 128, height = 128
        let source = try makeColorSource(rig.device, width: width, height: height, fill: 0.4)
        let cmd = try XCTUnwrap(rig.queue.makeCommandBuffer())
        rig.pyramid.build(source: source, commandBuffer: cmd)
        cmd.commit()
        cmd.waitUntilCompleted()

        let mip0 = try XCTUnwrap(rig.pyramid.captureMip(level: 0, commandQueue: rig.queue))
        XCTAssertEqual(mip0.width, 128)
        XCTAssertEqual(mip0.height, 128)
        XCTAssertEqual(mip0.depths.count, 128 * 128)
        for value in mip0.depths { XCTAssertEqual(value, 0.4, accuracy: 1e-6) }

        let top = try XCTUnwrap(rig.pyramid.captureMip(level: rig.pyramid.mipCount - 1, commandQueue: rig.queue))
        XCTAssertEqual(top.width, 1)
        XCTAssertEqual(top.height, 1)
        XCTAssertEqual(top.depths[0], 0.4, accuracy: 1e-6)

        XCTAssertNil(rig.pyramid.captureMip(level: 999, commandQueue: rig.queue))   // out of range
    }

    // MARK: - Previous-frame culling plumbing

    func testOccludedObjectIDsReportsOnlyOccludedCandidates() throws {
        let rig = try makeRig()
        let width = 256, height = 256
        let source = try makeColorSource(rig.device, width: width, height: height, fill: 0.2)   // near wall

        func candidate(id: UInt32, nearest: Float) -> GPUVisibilityCandidate {
            var c = GPUVisibilityCandidate()
            c.minX = 50; c.minY = 50; c.maxX = 90; c.maxY = 90
            c.nearestDepth = nearest
            c.objectIDLow = id
            return c
        }
        let candidates = [candidate(id: 42, nearest: 0.8),   // behind the wall → occluded
                          candidate(id: 7, nearest: 0.1)]    // in front → visible

        let cmd = try XCTUnwrap(rig.queue.makeCommandBuffer())
        rig.pyramid.build(source: source, commandBuffer: cmd)
        let pyramidTexture = try XCTUnwrap(rig.pyramid.pyramidTexture)
        rig.visibility.classify(candidates: candidates, pyramid: pyramidTexture,
                                mip0Width: width, mip0Height: height, mipCount: rig.pyramid.mipCount,
                                frameSlot: 0, commandBuffer: cmd)
        cmd.commit()
        cmd.waitUntilCompleted()

        XCTAssertEqual(rig.visibility.occludedObjectIDs(frameSlot: 0, candidateCount: 2), [42])
    }

    private func makeAtomicBaseLibrary(device: MTLDevice) throws -> MTLLibrary {
        let testBundle = Bundle(for: MetalHiZPerfTests.self)
        for bundle in [testBundle, Bundle.main] {
            if let url = bundle.url(forResource: "Atomic_AtomicBase", withExtension: "bundle"),
               let resourceBundle = Bundle(url: url),
               let library = try? device.makeDefaultLibrary(bundle: resourceBundle) {
                return library
            }
            if let library = try? device.makeDefaultLibrary(bundle: bundle) {
                return library
            }
        }
        throw XCTSkip("AtomicBase Metal library unavailable")
    }
}
