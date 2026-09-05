import Metal
import XCTest
@testable import AtomicBase

/// Measurement + regression coverage: multi-sample temporal frames
/// were CPU-bound, not GPU-bound.
///
/// The probe test attributes the cost of `temporalSamplesPerFrame` at the pass level — CPU time spent
/// *encoding* `renderMetalRT` versus the command buffer's own GPU span — on a synthetic scene with a
/// realistic instance count (hundreds of BLASes, the shape that made the per-sample `useResource` sweep
/// and re-bind expensive). Run it in Release; a `-Onone` number is not a signal.
///
///     DEVELOPER_DIR=/Applications/Xcode-beta.app/Contents/Developer \
///       swift test -c release --filter PathTracerTemporalMultisampleCostTests
final class PathTracerTemporalMultisampleCostTests: XCTestCase {

    /// Probe, not a gate: prints the N-sweep table (`[PT TEMPORAL COST]`) so the cost shape is
    /// attributable on any machine. Timing assertions here are deliberately direction-only and loose —
    /// deterministic structure is asserted by the tests below, per the perf-gate policy (deterministic
    /// counters hard-gate, timings are advisory).
    @MainActor
    func testTemporalSampleSweepProbe() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        guard device.supportsRaytracing else { throw XCTSkip("Hardware ray tracing unavailable") }
        let library = try makeAtomicBaseLibrary(device: device)
        let queue = try XCTUnwrap(device.makeCommandQueue())

        let scene = makeInstanceHeavyScene()
        let camera = try XCTUnwrap(scene.cameraNode.getComponent(CameraComponent.self))
        let snapshot = SceneRenderSnapshot.make(scene: scene.scene, camera: camera)

        print("[PT TEMPORAL COST] scene: \(snapshot.items.count) instances, "
            + "\(snapshot.items.reduce(0) { $0 + $1.triangleCount }) triangles, 640x305 internal")

        var rows: [(n: Int, encodeMs: Double, gpuMs: Double)] = []
        for samples in [1, 2, 4, 8] {
            let result = try measure(
                samplesPerFrame: samples,
                snapshot: snapshot,
                device: device,
                library: library,
                queue: queue
            )
            rows.append((samples, result.encodeMs, result.gpuMs))
            print(String(
                format: "[PT TEMPORAL COST] N=%d  encodeCPU %7.3f ms  gpuSpan %7.3f ms  encoders/frame %d",
                samples, result.encodeMs, result.gpuMs, result.encoderCount
            ))
        }

        // Direction-only sanity: 8× the traced samples must cost measurably more GPU than 1× — the
        // request's core complaint was that the *reported* GPU number did not move at all while CPU
        // exploded. Loose factor to stay robust across devices.
        let first = try XCTUnwrap(rows.first)
        let last = try XCTUnwrap(rows.last)
        XCTAssertGreaterThan(
            last.gpuMs, first.gpuMs * 2,
            "tracing 8x the samples must show up in the command buffer's GPU span"
        )
    }

    /// The structural fix, hard-gated: one frame encodes ONE compute encoder for all inner samples
    /// (plus the resolve encoder), not one per sample. Deterministic — no wall clock.
    @MainActor
    func testMultiSampleFrameEncodesOneTraceEncoder() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        guard device.supportsRaytracing else { throw XCTSkip("Hardware ray tracing unavailable") }
        let library = try makeAtomicBaseLibrary(device: device)
        let queue = try XCTUnwrap(device.makeCommandQueue())

        let scene = makeInstanceHeavyScene(staticCount: 24)
        let camera = try XCTUnwrap(scene.cameraNode.getComponent(CameraComponent.self))
        let snapshot = SceneRenderSnapshot.make(scene: scene.scene, camera: camera)

        let harness = try makeHarness(
            samplesPerFrame: 8,
            device: device,
            library: library
        )
        _ = try renderOneFrame(harness: harness, snapshot: snapshot, queue: queue, wait: true)
        let stats = try renderOneFrame(harness: harness, snapshot: snapshot, queue: queue, wait: true)

        XCTAssertEqual(
            stats.pathTracerTraceEncoderCount, 1,
            "all inner samples must share one compute encoder — per-sample encoders re-bound "
                + "every resource (including the whole BLAS residency sweep) eight times per frame"
        )
        XCTAssertEqual(stats.pathTracerSampleCount >= 8, true)
    }

    /// Refactor guard: the single-encoder path must be sample-exact against the semantics the
    /// multi-encoder path had — on a static scene, one N=4 frame accumulates bit-identically to four
    /// sequential N=1 temporal frames (same dispatch sequence, same seeds, same blend indices).
    @MainActor
    func testMultiSampleFrameMatchesSequentialSingleSampleFrames() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        guard device.supportsRaytracing else { throw XCTSkip("Hardware ray tracing unavailable") }
        let library = try makeAtomicBaseLibrary(device: device)
        let queue = try XCTUnwrap(device.makeCommandQueue())

        let scene = makeInstanceHeavyScene(staticCount: 12)
        let camera = try XCTUnwrap(scene.cameraNode.getComponent(CameraComponent.self))
        let snapshot = SceneRenderSnapshot.make(scene: scene.scene, camera: camera)

        let batched = try makeHarness(samplesPerFrame: 4, device: device, library: library)
        let batchedPixels = try renderAndReadOutput(
            harness: batched, snapshot: snapshot, queue: queue, frames: 1)

        let sequential = try makeHarness(samplesPerFrame: 1, device: device, library: library)
        let sequentialPixels = try renderAndReadOutput(
            harness: sequential, snapshot: snapshot, queue: queue, frames: 4)

        XCTAssertEqual(batchedPixels.count, sequentialPixels.count)
        var maxDelta: Float = 0
        for index in 0..<batchedPixels.count {
            maxDelta = max(maxDelta, abs(batchedPixels[index] - sequentialPixels[index]))
        }
        XCTAssertEqual(
            maxDelta, 0,
            "one N=4 frame and four N=1 frames are the same dispatch sequence and must accumulate "
                + "bit-identically on a static scene"
        )
    }

    /// Join real command spans per frame; a failed first or last command must leave the prior timing
    /// untouched and must not contaminate a later successful frame's timing.
    func testGPUFrameTimeSumsOnlyACompleteSuccessfulCommandGroup() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let store = MetalGPUFrameTimeStore()
        store.record(seconds: 42, completedAt: 1)
        for failedStage in ["trace", "chrome", "none"] {
            let commands = try ["trace", "chrome"].map { stage -> (MTLCommandBuffer, String) in
                let command = try XCTUnwrap(queue.makeCommandBuffer())
                let buffer = try XCTUnwrap(device.makeBuffer(length: 4096))
                let encoder = try XCTUnwrap(command.makeBlitCommandEncoder())
                encoder.fill(buffer: buffer, range: 0..<4096, value: 7)
                encoder.endEncoding()
                return (command, stage)
            }
            let policy = MetalCommandCompletionPolicy(failureOverride: { stage in
                stage == failedStage ? RenderFailure(stage: stage, message: "Injected failure") : nil
            })
            let group = MetalCommandCompletionGroup(commands: commands, policy: policy, gpuFrameTime: store)
            group.markEncodedFrame()
            let done = expectation(description: "frame group \(failedStage)")
            group.notify { cause in
                XCTAssertEqual(cause?.stage, failedStage == "none" ? nil : failedStage)
                done.fulfill()
            }
            for (command, _) in commands { command.commit() }
            wait(for: [done], timeout: 10)
            if failedStage == "none" {
                let sum = commands.reduce(0.0) { $0 + max(0, $1.0.gpuEndTime - $1.0.gpuStartTime) }
                XCTAssertEqual(store.lastFrameSeconds, sum, accuracy: 1e-9)
            } else {
                XCTAssertEqual(store.lastFrameSeconds, 42, "A failed frame cannot publish partial timing")
                XCTAssertEqual(store.completedFramesPerSecond, 0, "A failed frame cannot advance cadence")
            }
        }
        store.record(seconds: -1, completedAt: 3)
        XCTAssertEqual(store.lastFrameSeconds, 0)
    }

    // MARK: - Harness

    private struct Harness {
        var pass: MetalPathTracerPass
        var builder: MetalRTAccelerationStructureBuilder
        var resourceCache: MetalResourceCache
    }

    private struct SweepResult {
        var encodeMs: Double
        var gpuMs: Double
        var encoderCount: Int
    }

    @MainActor
    private func makeHarness(
        samplesPerFrame: Int,
        device: MTLDevice,
        library: MTLLibrary
    ) throws -> Harness {
        let settings = RendererPathTracerSettings(
            maxBounces: 4,
            denoiseStrength: 0,
            upscalerMode: .temporal,
            temporalSamplesPerFrame: samplesPerFrame,
            lightSampling: .restir
        )
        let pass = MetalPathTracerPass(
            device: device,
            maximumDimension: 640,
            frameSlotCount: 1,
            qualitySettings: settings,
            buildsMaterialTextureAtlasSynchronously: true
        )
        try pass.configure(library: library)
        return Harness(
            pass: pass,
            builder: MetalRTAccelerationStructureBuilder(device: device),
            resourceCache: MetalResourceCache(device: device)
        )
    }

    @MainActor
    private func renderOneFrame(
        harness: Harness,
        snapshot: SceneRenderSnapshot,
        queue: MTLCommandQueue,
        wait: Bool
    ) throws -> RendererStats {
        let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
        var stats = RendererStats()
        let accelerationFrame = try XCTUnwrap(
            harness.builder.makeFrame(snapshot: snapshot, commandBuffer: commandBuffer))
        _ = try XCTUnwrap(harness.pass.renderMetalRT(
            snapshot: snapshot,
            requestedWidth: 640,
            requestedHeight: 305,
            exposure: 0,
            toneMappingMode: .none,
            frameSlot: 0,
            commandBuffer: commandBuffer,
            resourceCache: harness.resourceCache,
            accelerationFrame: accelerationFrame,
            stats: &stats
        ))
        commandBuffer.commit()
        if wait {
            commandBuffer.waitUntilCompleted()
            XCTAssertNil(commandBuffer.error)
        }
        return stats
    }

    @MainActor
    private func measure(
        samplesPerFrame: Int,
        snapshot: SceneRenderSnapshot,
        device: MTLDevice,
        library: MTLLibrary,
        queue: MTLCommandQueue
    ) throws -> SweepResult {
        let harness = try makeHarness(samplesPerFrame: samplesPerFrame, device: device, library: library)

        // Warm-up: builds the BLAS cache, atlas, pipelines, and settles the accumulation ping-pong.
        for _ in 0..<3 {
            _ = try renderOneFrame(harness: harness, snapshot: snapshot, queue: queue, wait: true)
        }

        var encodeSeconds = 0.0
        var gpuSeconds = 0.0
        var encoderCount = 0
        let frames = 20
        for _ in 0..<frames {
            let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
            var stats = RendererStats()
            let accelerationFrame = try XCTUnwrap(
                harness.builder.makeFrame(snapshot: snapshot, commandBuffer: commandBuffer))
            let encodeStart = CACurrentMediaTime()
            _ = try XCTUnwrap(harness.pass.renderMetalRT(
                snapshot: snapshot,
                requestedWidth: 640,
                requestedHeight: 305,
                exposure: 0,
                toneMappingMode: .none,
                frameSlot: 0,
                commandBuffer: commandBuffer,
                resourceCache: harness.resourceCache,
                accelerationFrame: accelerationFrame,
                stats: &stats
            ))
            encodeSeconds += CACurrentMediaTime() - encodeStart
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
            XCTAssertNil(commandBuffer.error)
            gpuSeconds += max(0, commandBuffer.gpuEndTime - commandBuffer.gpuStartTime)
            encoderCount = stats.pathTracerTraceEncoderCount
        }

        return SweepResult(
            encodeMs: encodeSeconds / Double(frames) * 1000,
            gpuMs: gpuSeconds / Double(frames) * 1000,
            encoderCount: encoderCount
        )
    }

    private struct InstanceHeavyScene {
        var scene: Scene
        var cameraNode: Node
    }

    /// Hundreds of *distinct* meshes (one BLAS each — sharing a mesh would share one BLAS and hide the
    /// per-sample `useResource` sweep cost), a floor, and a couple of lights. Camera sees the field.
    @MainActor
    private func makeInstanceHeavyScene(staticCount: Int = 300) -> InstanceHeavyScene {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.02, 0.02, 0.03), colorEncoding: .linear),
            ambientLight: .color(Vector3(0.05, 0.05, 0.06))
        ))
        let cameraNode = scene.addCamera(position: Vector3(0, 14, 30), lookAt: .zero, fov: 60, far: 300)
        scene.addLight(type: .directional, color: Vector3(1, 0.95, 0.9), intensity: 2,
                       rotation: Vector3(-0.9, 0.5, 0))
        scene.addLight(type: .point, color: Vector3(1, 1, 1), intensity: 20, range: 80,
                       position: Vector3(0, 12, 8))
        scene.addMesh(
            name: "Floor",
            mesh: Primitives.cube(size: 1),
            material: BasicMaterial(color: Vector3(0.5, 0.5, 0.5)),
            position: Vector3(0, -0.5, 0),
            scale: Vector3(80, 1, 80)
        )
        let side = Int(Float(staticCount).squareRoot().rounded(.up))
        var placed = 0
        for row in 0..<side where placed < staticCount {
            for column in 0..<side where placed < staticCount {
                let material = BasicMaterial(color: Vector3(
                    0.3 + 0.5 * Float(row % 3) / 2,
                    0.4,
                    0.3 + 0.5 * Float(column % 3) / 2
                ))
                scene.addMesh(
                    name: "Box\(placed)",
                    mesh: Primitives.cube(size: 1),
                    material: material,
                    position: Vector3(
                        Float(column) * 2.2 - Float(side),
                        0.5 + Float((row + column) % 3),
                        Float(row) * 2.2 - Float(side)
                    )
                )
                placed += 1
            }
        }
        return InstanceHeavyScene(scene: scene, cameraNode: cameraNode)
    }

    private func makeAtomicBaseLibrary(device: MTLDevice) throws -> MTLLibrary {
        let testBundle = Bundle(for: PathTracerTemporalMultisampleCostTests.self)
        for bundle in [testBundle, Bundle.main] {
            if let resourceURL = bundle.url(forResource: "Atomic_AtomicBase", withExtension: "bundle"),
               let resourceBundle = Bundle(url: resourceURL),
               let library = try? device.makeDefaultLibrary(bundle: resourceBundle) {
                return library
            }
            if let library = try? device.makeDefaultLibrary(bundle: bundle) {
                return library
            }
        }
        throw XCTSkip("AtomicBase Metal library unavailable")
    }

    /// Renders `frames` frames and reads back the *last* frame's output via a blit into a shared buffer
    /// (the output texture is private storage — `getBytes` on it is invalid).
    @MainActor
    private func renderAndReadOutput(
        harness: Harness,
        snapshot: SceneRenderSnapshot,
        queue: MTLCommandQueue,
        frames: Int
    ) throws -> [Float] {
        let device = queue.device
        var readback: MTLBuffer?
        var width = 0
        var height = 0
        for frameIndex in 0..<frames {
            let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
            var stats = RendererStats()
            let accelerationFrame = try XCTUnwrap(
                harness.builder.makeFrame(snapshot: snapshot, commandBuffer: commandBuffer))
            let frame = try XCTUnwrap(harness.pass.renderMetalRT(
                snapshot: snapshot,
                requestedWidth: 96,
                requestedHeight: 64,
                exposure: 0,
                toneMappingMode: .none,
                frameSlot: 0,
                commandBuffer: commandBuffer,
                resourceCache: harness.resourceCache,
                accelerationFrame: accelerationFrame,
                stats: &stats
            ))
            if frameIndex == frames - 1 {
                let texture = frame.texture
                width = texture.width
                height = texture.height
                let bytesPerPixel = 4 * MemoryLayout<Float16>.stride
                let buffer = try XCTUnwrap(device.makeBuffer(
                    length: width * height * bytesPerPixel,
                    options: .storageModeShared
                ))
                let blit = try XCTUnwrap(commandBuffer.makeBlitCommandEncoder())
                blit.copy(
                    from: texture, sourceSlice: 0, sourceLevel: 0,
                    sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                    sourceSize: MTLSize(width: width, height: height, depth: 1),
                    to: buffer, destinationOffset: 0,
                    destinationBytesPerRow: width * bytesPerPixel,
                    destinationBytesPerImage: width * height * bytesPerPixel
                )
                blit.endEncoding()
                readback = buffer
            }
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
            XCTAssertNil(commandBuffer.error)
        }
        let buffer = try XCTUnwrap(readback)
        let componentCount = width * height * 4
        let raw = buffer.contents().bindMemory(to: Float16.self, capacity: componentCount)
        return (0..<componentCount).map { Float(raw[$0]) }
    }
}
