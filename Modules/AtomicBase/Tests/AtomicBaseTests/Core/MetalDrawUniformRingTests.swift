import Metal
import simd
import XCTest
@testable import AtomicBase

private final class ConcurrentDrawUniformUpload: @unchecked Sendable {
    let ring: MetalDrawUniformRing
    let uniforms: [GPUDrawUniforms]
    let frameSlot: Int

    init(ring: MetalDrawUniformRing, uniforms: [GPUDrawUniforms], frameSlot: Int) {
        self.ring = ring
        self.uniforms = uniforms
        self.frameSlot = frameSlot
    }

    func run(iterations: Int) {
        for _ in 0..<iterations {
            _ = ring.upload(uniforms, frameSlot: frameSlot)
        }
    }
}

@MainActor
final class MetalDrawUniformRingTests: XCTestCase {
    private let stride = MemoryLayout<GPUDrawUniforms>.stride

    func testDrawUniformLayoutIsExactlyOneHundredTwentyEightBytes() {
        XCTAssertEqual(MetalDrawUniformRing.elementStride, 128)
        XCTAssertEqual(MemoryLayout<GPUDrawUniforms>.size, 128)
        XCTAssertEqual(MemoryLayout<GPUDrawUniforms>.stride, 128)
        XCTAssertEqual(MemoryLayout<GPUDrawUniforms>.alignment, 16)
        XCTAssertEqual(MemoryLayout<GPUDrawUniforms>.offset(of: \.model), 0)
        XCTAssertEqual(MemoryLayout<GPUDrawUniforms>.offset(of: \.normalMatrix), 64)
        XCTAssertEqual(MemoryLayout<GPUDrawUniforms>.offset(of: \.clipControl), 112)
    }

    func testThreeLiveSlotsAndDedicatedOffscreenSlotAreDistinctAndReused() throws {
        let device = try makeDevice()
        var requestedLengths: [Int] = []
        let ring = MetalDrawUniformRing(
            initialElementCapacity: 1,
            maximumBufferLength: stride * 16,
            bufferAllocator: { length in
                requestedLengths.append(length)
                return device.makeBuffer(length: length, options: .storageModeShared)
            }
        )

        XCTAssertEqual(MetalDrawUniformRing.liveFrameSlotCount, 3)
        XCTAssertEqual(MetalDrawUniformRing.offscreenFrameSlot, 3)
        XCTAssertEqual(MetalDrawUniformRing.defaultFrameSlotCount, 4)

        let bindings = try (0..<4).map { slot in
            try XCTUnwrap(ring.prepare(instanceCount: 1, frameSlot: slot))
        }
        XCTAssertTrue(bindings.allSatisfy(\.didAllocate))
        let identities = Set(bindings.map { ObjectIdentifier($0.buffer) })
        XCTAssertEqual(identities.count, 4, "three live slots plus offscreen must own four allocations")
        XCTAssertEqual(requestedLengths, [stride, stride, stride, stride])

        let liveAgain = try XCTUnwrap(ring.prepare(instanceCount: 1, frameSlot: 0))
        let offscreenAgain = try XCTUnwrap(
            ring.prepare(instanceCount: 1, frameSlot: MetalDrawUniformRing.offscreenFrameSlot)
        )
        XCTAssertFalse(liveAgain.didAllocate)
        XCTAssertFalse(offscreenAgain.didAllocate)
        XCTAssertTrue(liveAgain.buffer === bindings[0].buffer)
        XCTAssertTrue(offscreenAgain.buffer === bindings[3].buffer)
        XCTAssertFalse(liveAgain.buffer === offscreenAgain.buffer)
        XCTAssertEqual(requestedLengths, [stride, stride, stride, stride], "steady state must not allocate")
    }

    func testGrowthDoublesDeterministicallyAndStableCapacityDoesNotAllocate() throws {
        let device = try makeDevice()
        var requestedLengths: [Int] = []
        let ring = MetalDrawUniformRing(
            frameSlotCount: 1,
            initialElementCapacity: 2,
            maximumBufferLength: stride * 32,
            bufferAllocator: { length in
                requestedLengths.append(length)
                return device.makeBuffer(length: length, options: .storageModeShared)
            }
        )

        var capacities: [Int] = []
        var identities: [ObjectIdentifier] = []
        for count in [1, 2, 3, 4, 5, 9] {
            let binding = try XCTUnwrap(ring.prepare(instanceCount: count, frameSlot: 0))
            capacities.append(binding.elementCapacity)
            identities.append(ObjectIdentifier(binding.buffer))
        }

        XCTAssertEqual(capacities, [2, 2, 4, 4, 8, 16])
        XCTAssertEqual(requestedLengths, [stride * 2, stride * 4, stride * 8, stride * 16])
        XCTAssertEqual(identities[0], identities[1])
        XCTAssertEqual(identities[2], identities[3])
        XCTAssertNotEqual(identities[1], identities[2])
        XCTAssertNotEqual(identities[3], identities[4])
        XCTAssertNotEqual(identities[4], identities[5])
    }

    func testNonPowerOfTwoMaximumClampsLastValidGrowth() throws {
        let device = try makeDevice()
        var requestedLengths: [Int] = []
        let ring = MetalDrawUniformRing(
            frameSlotCount: 1,
            initialElementCapacity: 2,
            maximumBufferLength: stride * 6,
            bufferAllocator: { length in
                requestedLengths.append(length)
                return device.makeBuffer(length: length, options: .storageModeShared)
            }
        )

        let binding = try XCTUnwrap(ring.prepare(instanceCount: 5, frameSlot: 0))
        XCTAssertEqual(binding.elementCapacity, 6)
        XCTAssertEqual(binding.capacityByteCount, stride * 6)
        XCTAssertEqual(requestedLengths, [stride * 6])
    }

    func testMaximumLimitRejectsWholeRequestBeforeAllocation() throws {
        let device = try makeDevice()
        var requestedLengths: [Int] = []
        let ring = MetalDrawUniformRing(
            frameSlotCount: 1,
            initialElementCapacity: 2,
            maximumBufferLength: stride * 4,
            bufferAllocator: { length in
                requestedLengths.append(length)
                return device.makeBuffer(length: length, options: .storageModeShared)
            }
        )

        XCTAssertNil(ring.prepare(instanceCount: 0, frameSlot: 0))
        XCTAssertNil(ring.prepare(instanceCount: 5, frameSlot: 0))
        XCTAssertNil(ring.prepare(instanceCount: Int.max, frameSlot: 0))
        XCTAssertTrue(requestedLengths.isEmpty)

        let binding = try XCTUnwrap(ring.prepare(instanceCount: 4, frameSlot: 0))
        XCTAssertEqual(binding.instanceCount, 4)
        XCTAssertEqual(binding.usedByteCount, stride * 4)
        XCTAssertEqual(binding.elementCapacity, 4)
        XCTAssertEqual(requestedLengths, [stride * 4])
    }

    func testAllocationFailureReturnsNilAndPreservesPreviousBufferAndBytes() throws {
        let device = try makeDevice()
        var requestedLengths: [Int] = []
        var forceFailure = false
        let ring = MetalDrawUniformRing(
            frameSlotCount: 1,
            initialElementCapacity: 2,
            maximumBufferLength: stride * 8,
            bufferAllocator: { length in
                requestedLengths.append(length)
                guard !forceFailure else { return nil }
                return device.makeBuffer(length: length, options: .storageModeShared)
            }
        )

        let originalValues = [makeUniform(marker: 11), makeUniform(marker: 22)]
        let original = try XCTUnwrap(ring.upload(originalValues, frameSlot: 0))
        forceFailure = true

        let replacement = [
            makeUniform(marker: 101),
            makeUniform(marker: 102),
            makeUniform(marker: 103),
        ]
        XCTAssertNil(ring.upload(replacement, frameSlot: 0), "caller must receive scalar-fallback signal")

        let recovered = try XCTUnwrap(ring.prepare(instanceCount: 2, frameSlot: 0))
        XCTAssertTrue(recovered.buffer === original.buffer, "failed growth must not discard the old slot")
        XCTAssertEqual(requestedLengths, [stride * 2, stride * 4])

        let stored = recovered.buffer.contents().assumingMemoryBound(to: GPUDrawUniforms.self)
        XCTAssertEqual(stored[0].model.columns.3.x, 11)
        XCTAssertEqual(stored[1].model.columns.3.x, 22)
        XCTAssertEqual(stored[0].clipControl.x, 11)
        XCTAssertEqual(stored[1].clipControl.x, 22)
    }

    func testUploadPreservesContiguousInstanceOrderAndEveryField() throws {
        let device = try makeDevice()
        let ring = MetalDrawUniformRing(
            frameSlotCount: 1,
            initialElementCapacity: 4,
            maximumBufferLength: stride * 4,
            bufferAllocator: { length in
                device.makeBuffer(length: length, options: .storageModeShared)
            }
        )
        let source = [makeUniform(marker: 3), makeUniform(marker: 7), makeUniform(marker: 13)]

        let binding = try XCTUnwrap(ring.upload(source, frameSlot: 0))
        XCTAssertEqual(binding.instanceCount, 3)
        XCTAssertEqual(binding.elementCapacity, 4)
        XCTAssertEqual(binding.offset, 0)
        XCTAssertEqual(binding.usedByteCount, stride * 3)

        let stored = binding.buffer.contents().assumingMemoryBound(to: GPUDrawUniforms.self)
        for index in source.indices {
            let marker = source[index].clipControl.x
            XCTAssertEqual(stored[index].model.columns.3.x, marker)
            XCTAssertEqual(stored[index].normalMatrix.columns.0.x, marker)
            XCTAssertEqual(stored[index].clipControl, SIMD4<Float>(repeating: marker))
        }
    }

    func testCallerSlotWrappingMatchesOtherMetalFrameRings() throws {
        let device = try makeDevice()
        let ring = MetalDrawUniformRing(
            initialElementCapacity: 1,
            maximumBufferLength: stride * 4,
            bufferAllocator: { length in
                device.makeBuffer(length: length, options: .storageModeShared)
            }
        )

        let offscreen = try XCTUnwrap(ring.prepare(instanceCount: 1, frameSlot: 3))
        let positiveWrapped = try XCTUnwrap(ring.prepare(instanceCount: 1, frameSlot: 7))
        let negativeWrapped = try XCTUnwrap(ring.prepare(instanceCount: 1, frameSlot: -1))
        XCTAssertTrue(offscreen.buffer === positiveWrapped.buffer)
        XCTAssertTrue(offscreen.buffer === negativeWrapped.buffer)
    }

    func testWholeSnapshotMarkersStayStableAcrossNormalAndCapEncodeGroups() throws {
        let device = try makeDevice()
        let ring = MetalDrawUniformRing(
            frameSlotCount: 1,
            initialElementCapacity: 8,
            maximumBufferLength: stride * 8,
            bufferAllocator: { length in
                device.makeBuffer(length: length, options: .storageModeShared)
            }
        )
        let normal = [10, 20, 30, 40].map { makeUniform(marker: Float($0)) }
        let cap = [110, 120, 130, 140].map { makeUniform(marker: Float($0)) }
        let wholeSnapshot = normal + cap

        let first = try XCTUnwrap(ring.upload(wholeSnapshot, frameSlot: 0))
        let firstPointer = first.buffer.contents().assumingMemoryBound(to: GPUDrawUniforms.self)
        // Models two normal groups using baseInstance 1/count 2 and 3/count 1, plus a cap group using
        // the immutable second-region offset 4 + baseInstance 0/count 2.
        XCTAssertEqual((1..<3).map { firstPointer[$0].clipControl.x }, [20, 30])
        XCTAssertEqual((3..<4).map { firstPointer[$0].clipControl.x }, [40])
        XCTAssertEqual((4..<6).map { firstPointer[$0].clipControl.x }, [110, 120])

        let repeated = try XCTUnwrap(ring.upload(wholeSnapshot, frameSlot: 0))
        XCTAssertTrue(repeated.buffer === first.buffer, "same-capacity encode groups must not replace the buffer")
        let repeatedPointer = repeated.buffer.contents().assumingMemoryBound(to: GPUDrawUniforms.self)
        XCTAssertEqual((0..<8).map { repeatedPointer[$0].clipControl.x },
                       [10, 20, 30, 40, 110, 120, 130, 140])
    }

    func testConcurrentLiveAndOffscreenUploadsRemainSlotIsolated() throws {
        let device = try makeDevice()
        let ring = MetalDrawUniformRing(
            initialElementCapacity: 4,
            maximumBufferLength: stride * 8,
            bufferAllocator: { length in
                device.makeBuffer(length: length, options: .storageModeShared)
            }
        )
        let live = ConcurrentDrawUniformUpload(
            ring: ring,
            uniforms: [makeUniform(marker: 1), makeUniform(marker: 2), makeUniform(marker: 3)],
            frameSlot: 0
        )
        let offscreen = ConcurrentDrawUniformUpload(
            ring: ring,
            uniforms: [makeUniform(marker: 101), makeUniform(marker: 102), makeUniform(marker: 103)],
            frameSlot: MetalDrawUniformRing.offscreenFrameSlot
        )
        let group = DispatchGroup()
        group.enter()
        DispatchQueue.global(qos: .userInitiated).async {
            live.run(iterations: 64)
            group.leave()
        }
        group.enter()
        DispatchQueue.global(qos: .userInitiated).async {
            offscreen.run(iterations: 64)
            group.leave()
        }
        XCTAssertEqual(group.wait(timeout: .now() + 5), .success)

        let liveBinding = try XCTUnwrap(ring.prepare(instanceCount: 3, frameSlot: 0))
        let offscreenBinding = try XCTUnwrap(ring.prepare(
            instanceCount: 3,
            frameSlot: MetalDrawUniformRing.offscreenFrameSlot
        ))
        XCTAssertFalse(liveBinding.buffer === offscreenBinding.buffer)
        let livePointer = liveBinding.buffer.contents().assumingMemoryBound(to: GPUDrawUniforms.self)
        let offscreenPointer = offscreenBinding.buffer.contents().assumingMemoryBound(to: GPUDrawUniforms.self)
        XCTAssertEqual((0..<3).map { livePointer[$0].clipControl.x }, [1, 2, 3])
        XCTAssertEqual((0..<3).map { offscreenPointer[$0].clipControl.x }, [101, 102, 103])
    }

    private func makeDevice() throws -> MTLDevice {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        return device
    }

    private func makeUniform(marker: Float) -> GPUDrawUniforms {
        var model = matrix_identity_float4x4
        model.columns.3 = SIMD4<Float>(marker, marker + 1, marker + 2, 1)
        var normalMatrix = matrix_identity_float3x3
        normalMatrix.columns.0.x = marker
        return GPUDrawUniforms(
            model: model,
            normalMatrix: normalMatrix,
            clipControl: SIMD4<Float>(repeating: marker)
        )
    }
}
