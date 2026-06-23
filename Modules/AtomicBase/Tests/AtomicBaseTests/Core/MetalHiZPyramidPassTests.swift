//
//  MetalHiZPyramidPassTests.swift
//  AtomicBaseTests
//

import XCTest
import Metal
@testable import AtomicBase

@MainActor
final class MetalHiZPyramidPassTests: XCTestCase {
    // MARK: - Setup helpers

    private func makeDeviceAndPass() throws -> (MTLDevice, MTLCommandQueue, MetalHiZPyramidPass) {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let library = try makeAtomicBaseLibrary(device: device)
        let pass = MetalHiZPyramidPass(device: device, storageMode: .shared)
        try pass.configure(library: library)
        return (device, queue, pass)
    }

    /// A CPU-writable single-channel `r32Float` source with the given row-major values.
    private func makeColorSource(_ device: MTLDevice, width: Int, height: Int, values: [Float]) throws -> MTLTexture {
        precondition(values.count == width * height)
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r32Float, width: width, height: height, mipmapped: false)
        descriptor.storageMode = .shared
        descriptor.usage = [.shaderRead]
        let texture = try XCTUnwrap(device.makeTexture(descriptor: descriptor))
        values.withUnsafeBytes { raw in
            texture.replace(region: MTLRegionMake2D(0, 0, width, height),
                            mipmapLevel: 0, withBytes: raw.baseAddress!, bytesPerRow: width * 4)
        }
        return texture
    }

    private func readMip(_ texture: MTLTexture, level: Int) -> [Float] {
        let width = max(1, texture.width >> level)
        let height = max(1, texture.height >> level)
        var out = [Float](repeating: 0, count: width * height)
        out.withUnsafeMutableBytes { raw in
            texture.getBytes(raw.baseAddress!, bytesPerRow: width * 4,
                             from: MTLRegionMake2D(0, 0, width, height), mipmapLevel: level)
        }
        return out
    }

    private func build(_ pass: MetalHiZPyramidPass, _ queue: MTLCommandQueue, source: MTLTexture) throws {
        let cmd = try XCTUnwrap(queue.makeCommandBuffer())
        pass.build(source: source, commandBuffer: cmd)
        cmd.commit()
        cmd.waitUntilCompleted()
    }

    private func makeAtomicBaseLibrary(device: MTLDevice) throws -> MTLLibrary {
        let testBundle = Bundle(for: MetalHiZPyramidPassTests.self)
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

    // MARK: - Dimensions

    func testMipCountAndDimensionsPowerOfTwo() throws {
        let (device, queue, pass) = try makeDeviceAndPass()
        let source = try makeColorSource(device, width: 64, height: 64, values: [Float](repeating: 0.5, count: 64 * 64))
        try build(pass, queue, source: source)
        XCTAssertEqual(pass.width, 64)
        XCTAssertEqual(pass.height, 64)
        XCTAssertEqual(pass.mipCount, 7)   // 64,32,16,8,4,2,1
        XCTAssertEqual(MetalHiZPyramidPass.mipCount(width: 64, height: 64), 7)
    }

    func testMipCountNonPowerOfTwo() throws {
        let (device, queue, pass) = try makeDeviceAndPass()
        let source = try makeColorSource(device, width: 50, height: 30, values: [Float](repeating: 0.3, count: 50 * 30))
        try build(pass, queue, source: source)
        // floor(log2(50)) + 1 = 6 → 50,25,12,6,3,1
        XCTAssertEqual(pass.mipCount, 6)
        XCTAssertEqual(pass.pyramidTexture?.mipmapLevelCount, 6)
    }

    // MARK: - Max reduction

    func testMaxReductionTakesFarthestOfFourChildren() throws {
        let (device, queue, pass) = try makeDeviceAndPass()
        // 2x2: top mip (1x1) must be the max of all four.
        let source = try makeColorSource(device, width: 2, height: 2, values: [0.1, 0.4, 0.2, 0.9])
        try build(pass, queue, source: source)
        let top = readMip(try XCTUnwrap(pass.pyramidTexture), level: 1)
        XCTAssertEqual(top.count, 1)
        XCTAssertEqual(top[0], 0.9, accuracy: 1e-6)
    }

    func testFarValuePropagatesToTopMip() throws {
        let (device, queue, pass) = try makeDeviceAndPass()
        var values = [Float](repeating: 0.5, count: 64 * 64)
        values[37 * 64 + 21] = 0.99   // a single far spike
        let source = try makeColorSource(device, width: 64, height: 64, values: values)
        try build(pass, queue, source: source)
        let top = readMip(try XCTUnwrap(pass.pyramidTexture), level: pass.mipCount - 1)
        XCTAssertEqual(top.count, 1)
        XCTAssertEqual(top[0], 0.99, accuracy: 1e-6)
    }

    // MARK: - Edge absorption (odd / non-power-of-two dimensions)

    func testEdgeAbsorbDanglingColumnOddWidth() throws {
        let (device, queue, pass) = try makeDeviceAndPass()
        // 5x1 → mip1 width = floor(5/2) = 2. child[0]=max(p0,p1), child[1]=max(p2,p3,p4).
        // p4 is the largest and lives in the dangling odd column: it must NOT be dropped.
        let source = try makeColorSource(device, width: 5, height: 1, values: [0.1, 0.2, 0.3, 0.4, 0.95])
        try build(pass, queue, source: source)
        let mip1 = readMip(try XCTUnwrap(pass.pyramidTexture), level: 1)
        XCTAssertEqual(mip1.count, 2)
        XCTAssertEqual(mip1[0], 0.2, accuracy: 1e-6)
        XCTAssertEqual(mip1[1], 0.95, accuracy: 1e-6)   // dangling p4 absorbed
    }

    func testEdgeAbsorbDanglingRowOddHeight() throws {
        let (device, queue, pass) = try makeDeviceAndPass()
        // 1x5 → mip1 height = 2. child[1]=max(p2,p3,p4); p4 largest in the dangling odd row.
        let source = try makeColorSource(device, width: 1, height: 5, values: [0.1, 0.2, 0.3, 0.4, 0.95])
        try build(pass, queue, source: source)
        let mip1 = readMip(try XCTUnwrap(pass.pyramidTexture), level: 1)
        XCTAssertEqual(mip1.count, 2)
        XCTAssertEqual(mip1[0], 0.2, accuracy: 1e-6)
        XCTAssertEqual(mip1[1], 0.95, accuracy: 1e-6)
    }

    // MARK: - MSAA conservative resolve

    // NOTE: this only proves the MSAA init path reads the multisample depth and writes mip 0 (all
    // samples equal here). It does NOT prove `max(sample0…sampleN)` over *differing* samples — that
    // needs a fixture that writes distinct per-sample depths, which lands with the renderer-owned
    // conservative MSAA-max depth source before visibility classification consumes the pyramid.
    func testMSAAResolveReadsMultisampleDepth() throws {
        let (device, queue, pass) = try makeDeviceAndPass()
        guard device.supportsTextureSampleCount(4) else { throw XCTSkip("4x MSAA unavailable") }

        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float, width: 8, height: 8, mipmapped: false)
        descriptor.textureType = .type2DMultisample
        descriptor.sampleCount = 4
        descriptor.storageMode = .private
        descriptor.usage = [.renderTarget, .shaderRead]
        guard let msaaDepth = device.makeTexture(descriptor: descriptor) else {
            throw XCTSkip("MSAA depth with shaderRead unavailable")
        }

        // Clear all samples to a known far depth, then build the pyramid from the MSAA depth.
        let cmd = try XCTUnwrap(queue.makeCommandBuffer())
        let rpd = MTLRenderPassDescriptor()
        rpd.depthAttachment.texture = msaaDepth
        rpd.depthAttachment.loadAction = .clear
        rpd.depthAttachment.clearDepth = 0.7
        rpd.depthAttachment.storeAction = .store
        try XCTUnwrap(cmd.makeRenderCommandEncoder(descriptor: rpd)).endEncoding()
        pass.build(source: msaaDepth, commandBuffer: cmd)
        cmd.commit()
        cmd.waitUntilCompleted()

        let mip0 = readMip(try XCTUnwrap(pass.pyramidTexture), level: 0)
        XCTAssertEqual(mip0.count, 64)
        for value in mip0 { XCTAssertEqual(value, 0.7, accuracy: 1e-5) }
    }
}
