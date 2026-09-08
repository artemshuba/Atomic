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
import Synchronization
import QuartzCore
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
        let tiling = MetalForwardLightTiling(device: device, frameSlotCount: frameSlotCount, tileCapacityLimit: 64)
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

    func testGPUOverflowObservationPreservesShadingIndicesAndSurvivesSlotReuse() throws {
        let harness = try makeHarness(frameSlotCount: 2, configuresGPUCulling: true)
        let lights = (0..<70).map { _ in RenderLight(type: .directional, position: .zero,
            direction: Vector3(0, -1, 0), color: Vector3(1, 1, 1), intensity: 1, range: 1) }
        let viewport = CGSize(width: 128, height: 128)
        func encode(_ values: [RenderLight], slot: Int, observation: MetalLightTilingObservation? = nil)
            throws -> (MTLCommandBuffer, MetalForwardLightTiling.Bindings) {
            let command = try XCTUnwrap(harness.queue.makeCommandBuffer())
            let bindings = try XCTUnwrap(harness.tiling.computeTilesGPU(lights: values,
                viewProjection: testViewProjection, viewportSize: viewport, frameSlot: slot,
                commandBuffer: command, overflowObservation: observation))
            command.commit()
            command.waitUntilCompleted()
            XCTAssertEqual(command.status, .completed)
            return (command, bindings)
        }
        let (_, baseline) = try encode(lights, slot: 0)
        let baselineIndices = Data(bytes: baseline.indexBuffer.contents(), count: 16 * 64 * 4)
        let headers = baseline.headerBuffer.contents().assumingMemoryBound(to: SIMD4<UInt32>.self)
        for tile in 0..<16 { XCTAssertEqual(headers[tile], SIMD4(UInt32(tile * 64), 64, 0, 0)) }
        let samples = Mutex<[RenderLightTilingSample]>([])
        let first = MetalLightTilingObservation(frameIndex: 41) { sample in samples.withLock { $0.append(sample) } }
        let (command, measured) = try encode(lights, slot: 0, observation: first)
        XCTAssertEqual(Data(bytes: measured.indexBuffer.contents(), count: 16 * 64 * 4), baselineIndices)
        for tile in 0..<16 { XCTAssertEqual(headers[tile], SIMD4(UInt32(tile * 64), 64, 6, 0)) }
        first.readCompleted(command)
        // Reading occurs before release; publishing may run after that slot has been rewritten.
        let second = MetalLightTilingObservation(frameIndex: 42) { sample in samples.withLock { $0.append(sample) } }
        let (sparseCommand, reused) = try encode(Array(lights.prefix(1)), slot: 0, observation: second)
        XCTAssertTrue(reused.headerBuffer === measured.headerBuffer)
        second.readCompleted(sparseCommand)
        first.publish()
        second.publish()
        first.publish()
        XCTAssertEqual(samples.withLock { $0 }, [
            RenderLightTilingSample(frameIndex: 41, gpuGridCount: 1, gpuTileCount: 16, gpuOverflowCount: 96),
            RenderLightTilingSample(frameIndex: 42, gpuGridCount: 1, gpuTileCount: 16, gpuOverflowCount: 0)])
    }

    func testGPUOverflowFramesInFlightKeepIndependentResults() throws {
        let harness = try makeHarness(frameSlotCount: 2, configuresGPUCulling: true)
        let samples = Mutex<[RenderLightTilingSample]>([])
        var pending: [(MTLCommandBuffer, MetalLightTilingObservation)] = []
        for (slot, count) in [(0, 70), (1, 65)] {
            let observation = MetalLightTilingObservation(frameIndex: UInt64(slot)) { sample in
                samples.withLock { $0.append(sample) }
            }
            let lights = (0..<count).map { _ in RenderLight(type: .directional, position: .zero,
                direction: Vector3(0, -1, 0), color: Vector3(1, 1, 1), intensity: 1, range: 1) }
            let command = try XCTUnwrap(harness.queue.makeCommandBuffer())
            XCTAssertNotNil(harness.tiling.computeTilesGPU(lights: lights, viewProjection: testViewProjection,
                viewportSize: CGSize(width: 128, height: 128), frameSlot: slot, commandBuffer: command,
                overflowObservation: observation))
            pending.append((command, observation))
        }
        for (command, _) in pending { command.commit() }
        for (command, observation) in pending {
            command.waitUntilCompleted()
            observation.readCompleted(command)
            observation.publish()
        }
        XCTAssertEqual(samples.withLock { $0.map(\.gpuOverflowCount) }, [96, 16])
    }

    func testMissingIncompleteAndMalformedGPUReadbackRemainUnavailable() throws {
        let harness = try makeHarness(frameSlotCount: 1)
        let samples = Mutex<[RenderLightTilingSample]>([])
        let buffer = try XCTUnwrap(harness.device.makeBuffer(length: 16, options: .storageModeShared))
        for index in 0..<3 {
            let observation = MetalLightTilingObservation(frameIndex: UInt64(index)) { sample in
                samples.withLock { $0.append(sample) }
            }
            let command = try XCTUnwrap(harness.queue.makeCommandBuffer())
            if index == 1 { observation.register(headers: buffer, tileCount: 1) } // uncommitted
            if index == 2 { observation.register(headers: buffer, tileCount: 2) } // invalid extent
            if index != 1 { command.commit(); command.waitUntilCompleted() }
            observation.readCompleted(command)
            observation.publish()
        }
        XCTAssertEqual(samples.withLock { $0.count }, 3)
        XCTAssertTrue(samples.withLock { $0.allSatisfy { $0.gpuOverflowCount == nil } })
    }

    /// Opt-in Release microbenchmark; kernel/CPU binning overhead, never native frame cadence.
    func testGPUOverflowCountingPerformance() throws {
        #if DEBUG
        throw XCTSkip("GPU light-tiling timings require Release")
        #else
        guard ProcessInfo.processInfo.environment["ATOMIC_LIGHT_TILING_PERF"] == "1",
              let output = ProcessInfo.processInfo.environment["ATOMIC_LIGHT_TILING_PERF_OUTPUT"] else {
            throw XCTSkip("Set ATOMIC_LIGHT_TILING_PERF and its output path for kernel measurements")
        }
        struct Row: Codable {
            let pattern: String
            let mode: String
            let round: Int
            let cpuAndGPUSeconds: Double
            let gpuSeconds: Double
            let overflow: Int?
        }
        let harness = try makeHarness(frameSlotCount: 1, configuresGPUCulling: true)
        let reference = MetalForwardLightTiling(device: harness.device, tileCapacityLimit: 64)
        let lossless = MetalForwardLightTiling(device: harness.device)
        try lossless.configure(library: makeAtomicBaseLibrary(device: harness.device))
        // Exact pre-observation kernel from 0cb327b1; only the Metal standard header is prepended.
        let source = "#include <metal_stdlib>\nusing namespace metal;\n" + Self.referenceCullingKernel
        try reference.configure(library: harness.device.makeLibrary(source: source, options: nil))
        let fixture = StressSceneFactory.make(.lights512, scale: .full)
        let camera = try XCTUnwrap(fixture.scene.activeCamera?.getComponent(CameraComponent.self))
        camera.setAspect(width: 2560, height: 1440)
        let collector = SceneRenderCollector()
        collector.maxLights = 512
        let lights = collector.collect(scene: fixture.scene, camera: camera).lights
        XCTAssertEqual(lights.count, 512)
        let worst = (0..<512).map { _ in RenderLight(type: .directional, position: .zero,
            direction: Vector3(0, -1, 0), color: Vector3(1, 1, 1), intensity: 1, range: 1) }
        let vp = (camera.projectionMatrix * camera.viewMatrix).metalSIMD
        let latest = Mutex<Int?>(nil)
        var rows: [Row] = []
        for (pattern, input) in [("lights512", lights), ("directional512-worst", worst)] {
            for round in -8..<30 {
                let modes = ["reference", "disabled", "enabled", "lossless"]
                // Reference/diagnostic modes keep the historical 64-entry host stride.
                for offset in 0..<modes.count {
                    let mode = modes[(max(0, round) + offset) % modes.count]
                    let started = CACurrentMediaTime()
                    let observation: MetalLightTilingObservation? = (mode == "enabled" || mode == "lossless")
                        ? MetalLightTilingObservation(frameIndex: UInt64(max(0, round))) { sample in
                            latest.withLock { $0 = sample.gpuOverflowCount }
                        } : nil
                    let command = try XCTUnwrap(harness.queue.makeCommandBuffer())
                    let tiling = mode == "reference" ? reference : (mode == "lossless" ? lossless : harness.tiling)
                    XCTAssertNotNil(tiling.computeTilesGPU(lights: input, viewProjection: vp,
                        viewportSize: CGSize(width: 2560, height: 1440), frameSlot: 0,
                        commandBuffer: command, overflowObservation: observation))
                    command.commit()
                    command.waitUntilCompleted()
                    observation?.readCompleted(command)
                    observation?.publish()
                    let elapsed = CACurrentMediaTime() - started
                    let gpu = command.gpuEndTime - command.gpuStartTime
                    XCTAssertEqual(command.status, .completed)
                    XCTAssertGreaterThan(gpu, 0)
                    let overflow = (mode == "enabled" || mode == "lossless") ? latest.withLock { $0 } : nil
                    if mode == "enabled", pattern == "directional512-worst" { XCTAssertEqual(overflow, 1_612_800) }
                    if mode == "lossless" { XCTAssertEqual(overflow, 0) }
                    if round >= 0 { rows.append(Row(pattern: pattern, mode: mode, round: round,
                        cpuAndGPUSeconds: elapsed, gpuSeconds: gpu, overflow: overflow)) }
                }
            }
        }
        let samples = try JSONSerialization.jsonObject(with: JSONEncoder().encode(rows))
        try JSONSerialization.data(withJSONObject: ["schemaVersion": 1, "configuration": "Release",
            "scope": "light-tiling kernel and synchronous CPU setup/readback; not native cadence",
            "width": 2560, "height": 1440, "submittedLights": 512, "tiles": 3600,
            "referenceCommit": "0cb327b1", "samples": samples], options: [.sortedKeys])
            .write(to: URL(fileURLWithPath: output), options: .withoutOverwriting)
        #endif
    }

    // SHA256 of the kernel text below (before adding the Metal standard header): 05e9c5cd5bb6496fe601f8a3523a46c54d3a6aee4e5e0b003cfa986eb7824192
    private static let referenceCullingKernel = #"""
    kernel void forwardLightCulling(
        constant uint4* lightTileBounds [[buffer(0)]],   // per light: (minTileX, minTileY, maxTileX, maxTileY); x = 0xFFFFFFFF means skip
        constant uint4& params          [[buffer(1)]],   // (tileColumns, tileRows, lightCount, maxLightsPerTile)
        device uint4* lightTileHeaders  [[buffer(2)]],   // per tile: (indexBase, count, 0, 0)
        device uint* lightTileIndices   [[buffer(3)]],   // fixed stride: tile * maxLightsPerTile + slot
        uint tileIndex                  [[thread_position_in_grid]]
    ) {
        uint columns = params.x;
        uint lightCount = params.z;
        uint maxPerTile = params.w;
        uint tileCount = columns * params.y;
        if (tileIndex >= tileCount) {
            return;
        }

        uint tileX = tileIndex % columns;
        uint tileY = tileIndex / columns;
        uint base = tileIndex * maxPerTile;

        uint count = 0;
        for (uint light = 0; light < lightCount && count < maxPerTile; ++light) {
            uint4 b = lightTileBounds[light];
            if (tileX >= b.x && tileX <= b.z && tileY >= b.y && tileY <= b.w) {
                lightTileIndices[base + count] = light;
                count += 1;
            }
        }

        lightTileHeaders[tileIndex] = uint4(base, count, 0, 0);
    }
    """#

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
