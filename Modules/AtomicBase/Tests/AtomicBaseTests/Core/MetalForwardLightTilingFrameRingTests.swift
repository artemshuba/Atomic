//
//  MetalForwardLightTilingFrameRingTests.swift
//  AtomicBaseTests
//
//  Regression tests for the frames-in-flight buffer ring of the forward tiled-light path.
//
//  `MetalForwardLightTiling`'s per-frame buffers (tile headers, tile index lists, the culling
//  kernel's per-light bounds input, and the GPU light array) are rewritten from the CPU every
//  frame. With `MetalFramesInFlight` allowing several frames in flight, sharing a single buffer
//  across frames lets frame N's CPU writes race the GPU reads of frame N-1 — visible as
//  tile-shaped lighting corruption (black tiles) during fast camera motion, when consecutive
//  frames' tile lists differ. These tests pin the fix: each frame slot must own distinct buffers,
//  reused only within its slot.
//

import XCTest
import Metal
import simd
@testable import AtomicBase

@MainActor
final class MetalForwardLightTilingFrameRingTests: XCTestCase {
    private struct Harness {
        let device: MTLDevice
        let queue: MTLCommandQueue
        let tiling: MetalForwardLightTiling
    }

    private func makeHarness(frameSlotCount: Int, configuresGPUCulling: Bool = false) throws -> Harness {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let tiling = MetalForwardLightTiling(device: device, frameSlotCount: frameSlotCount)
        if configuresGPUCulling {
            try tiling.configure(library: makeAtomicBaseLibrary(device: device))
        }
        return Harness(device: device, queue: queue, tiling: tiling)
    }

    private var testLights: [RenderLight] {
        [
            RenderLight(
                type: .point,
                position: Vector3(0, 1, 0),
                direction: Vector3(0, -1, 0),
                color: Vector3(1, 1, 1),
                intensity: 5,
                range: 4
            ),
            RenderLight(
                type: .point,
                position: Vector3(2, 1, -3),
                direction: Vector3(0, -1, 0),
                color: Vector3(1, 0.8, 0.6),
                intensity: 3,
                range: 6
            ),
        ]
    }

    /// Perspective view-projection (detached camera at the origin) that keeps the test lights in
    /// front of the near plane or conservatively binned to all tiles.
    private var testViewProjection: simd_float4x4 {
        let camera = CameraComponent()
        camera.setAspect(width: 256, height: 256)
        return (camera.projectionMatrix * camera.viewMatrix).metalSIMD
    }

    // MARK: - GPU tiling path

    func testGPUTilingBuffersAreDistinctPerFrameSlotAndReusedWithinASlot() throws {
        let harness = try makeHarness(frameSlotCount: 3, configuresGPUCulling: true)
        let viewportSize = CGSize(width: 256, height: 256)

        func bindings(frameSlot: Int) throws -> MetalForwardLightTiling.Bindings {
            let cmd = try XCTUnwrap(harness.queue.makeCommandBuffer())
            let result = harness.tiling.computeTilesGPU(
                lights: testLights,
                viewProjection: testViewProjection,
                viewportSize: viewportSize,
                frameSlot: frameSlot,
                commandBuffer: cmd
            )
            cmd.commit()
            cmd.waitUntilCompleted()
            return try XCTUnwrap(result, "GPU light culling pipeline should be available on a real device")
        }

        let slot0 = try bindings(frameSlot: 0)
        let slot1 = try bindings(frameSlot: 1)
        let slot0Again = try bindings(frameSlot: 0)

        // Distinct slots must not share buffers: a shared buffer lets frame N's writes race the
        // GPU reads of an earlier in-flight frame.
        XCTAssertFalse(slot0.headerBuffer === slot1.headerBuffer,
                       "tile header buffer must be ringed per frame slot")
        XCTAssertFalse(slot0.indexBuffer === slot1.indexBuffer,
                       "tile index buffer must be ringed per frame slot")
        let bounds0 = try XCTUnwrap(harness.tiling.debugLightBoundsBuffer(frameSlot: 0))
        let bounds1 = try XCTUnwrap(harness.tiling.debugLightBoundsBuffer(frameSlot: 1))
        XCTAssertFalse(bounds0 === bounds1,
                       "CPU-written light bounds buffer must be ringed per frame slot")

        // The same slot must reuse its buffers (no per-frame allocation once sizes are stable).
        XCTAssertTrue(slot0.headerBuffer === slot0Again.headerBuffer,
                      "slot buffers should be reused across frames in the same slot")
        XCTAssertTrue(slot0.indexBuffer === slot0Again.indexBuffer,
                      "slot buffers should be reused across frames in the same slot")
    }

    // MARK: - CPU tiling path

    func testCPUTilingBuffersAreDistinctPerFrameSlotAndReusedWithinASlot() throws {
        let harness = try makeHarness(frameSlotCount: 3)
        let viewportSize = CGSize(width: 256, height: 256)

        func bindings(frameSlot: Int) throws -> MetalForwardLightTiling.Bindings {
            try XCTUnwrap(harness.tiling.updateTiles(
                lights: testLights,
                viewProjection: testViewProjection,
                viewportSize: viewportSize,
                frameSlot: frameSlot
            ))
        }

        let slot0 = try bindings(frameSlot: 0)
        let slot1 = try bindings(frameSlot: 1)
        let slot2 = try bindings(frameSlot: 2)
        let slot0Again = try bindings(frameSlot: 0)

        XCTAssertFalse(slot0.headerBuffer === slot1.headerBuffer,
                       "tile header buffer must be ringed per frame slot")
        XCTAssertFalse(slot0.indexBuffer === slot1.indexBuffer,
                       "tile index buffer must be ringed per frame slot")
        XCTAssertFalse(slot1.headerBuffer === slot2.headerBuffer,
                       "tile header buffer must be ringed per frame slot")
        XCTAssertTrue(slot0.headerBuffer === slot0Again.headerBuffer,
                      "slot buffers should be reused across frames in the same slot")

        // Same inputs in different slots produce identical tile data (the ring must not change results).
        XCTAssertEqual(slot0.options, slot1.options)
        let headerBytes0 = Data(bytes: slot0.headerBuffer.contents(), count: slot0.headerBuffer.length)
        let headerBytes1 = Data(bytes: slot1.headerBuffer.contents(), count: slot1.headerBuffer.length)
        XCTAssertEqual(headerBytes0, headerBytes1)
    }

    // MARK: - Light array upload

    func testLightArrayBufferIsRingedPerFrameSlot() throws {
        let harness = try makeHarness(frameSlotCount: 2)
        let lights = [GPULight.empty]

        let slot0 = try XCTUnwrap(harness.tiling.uploadLights(lights, frameSlot: 0))
        let slot1 = try XCTUnwrap(harness.tiling.uploadLights(lights, frameSlot: 1))
        let slot0Again = try XCTUnwrap(harness.tiling.uploadLights(lights, frameSlot: 0))

        XCTAssertFalse(slot0 === slot1, "GPU light array buffer must be ringed per frame slot")
        XCTAssertTrue(slot0 === slot0Again, "slot buffers should be reused across frames in the same slot")
    }

    // MARK: - Out-of-range slots

    func testOutOfRangeFrameSlotMapsIntoRingInsteadOfTrapping() throws {
        let harness = try makeHarness(frameSlotCount: 2)
        let viewportSize = CGSize(width: 128, height: 128)

        let wrapped = try XCTUnwrap(harness.tiling.updateTiles(
            lights: testLights,
            viewProjection: testViewProjection,
            viewportSize: viewportSize,
            frameSlot: 5
        ))
        let direct = try XCTUnwrap(harness.tiling.updateTiles(
            lights: testLights,
            viewProjection: testViewProjection,
            viewportSize: viewportSize,
            frameSlot: 1
        ))
        XCTAssertTrue(wrapped.headerBuffer === direct.headerBuffer,
                      "slot 5 must wrap to slot 1 in a 2-slot ring")
    }

    private func makeAtomicBaseLibrary(device: MTLDevice) throws -> MTLLibrary {
        let testBundle = Bundle(for: MetalForwardLightTilingFrameRingTests.self)
        for bundle in [testBundle, Bundle.main] {
            if let url = bundle.url(forResource: "Atomic_AtomicBase", withExtension: "bundle"),
               let resourceBundle = Bundle(url: url),
               let library = try? device.makeDefaultLibrary(bundle: resourceBundle) {
                return library
            }
        }
        throw XCTSkip("AtomicBase Metal library bundle unavailable")
    }
}
