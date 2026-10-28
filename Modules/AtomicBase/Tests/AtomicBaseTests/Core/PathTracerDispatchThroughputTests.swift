import CryptoKit
import Metal
import QuartzCore
import XCTest
@testable import AtomicBase

final class PathTracerDispatchThroughputTests: XCTestCase {
    func testDefaultPipelineBoundsHardwareRTWithoutChangingComputeFallback() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let library = try loadLibrary(device)
        let automatic = MetalPathTracerPass(device: device)
        let legacy = MetalPathTracerPass(device: device, traceThreadgroupLimit: 0)
        try automatic.configure(library: library)
        try legacy.configure(library: library)
        let expected = device.supportsFamily(.apple9)
            ? [legacy.configuredTraceThreadgroupLimits[0], 128]
            : legacy.configuredTraceThreadgroupLimits
        XCTAssertEqual(automatic.configuredTraceThreadgroupLimits, expected)
    }

    private struct Harness {
        let limit: Int
        let pass: MetalPathTracerPass
        let builder: MetalRTAccelerationStructureBuilder
        let cache: MetalResourceCache
        var cpuMS: [Double] = []
        var gpuMS: [Double] = []
        var output: MTLTexture?
    }

    /// Opt-in, isolated Release measurement. Rotates variant order each frame, warming every pipeline
    /// before timing. The command span includes trace + resolve and any cached AS maintenance; it is
    /// not a hardware counter for the trace encoder alone. No drawable or FPS claim.
    @MainActor
    func testInterleavedDispatchLimitsOnBenchmark() async throws {
        let env = ProcessInfo.processInfo.environment
        guard let destination = env["ATOMIC_PT_DISPATCH_OUTPUT"],
              let scenePath = env["ATOMIC_PT_DISPATCH_SCENE"] else {
            throw XCTSkip("Opt-in Release dispatch benchmark")
        }
        let output = URL(fileURLWithPath: destination)
        guard !FileManager.default.fileExists(atPath: output.path) else { throw CocoaError(.fileWriteFileExists) }
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        guard device.supportsRaytracing else { throw XCTSkip("Hardware ray tracing unavailable") }
        let library = try loadLibrary(device)
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let registry = AssetRegistry(loaders: [AtomicMaterialAssetLoader(), AtomicSceneAssetLoader()])
        let loaded = try await registry.load(AssetLoadRequest(url: URL(fileURLWithPath: scenePath), requestedKind: .scene),
                                             context: AssetLoadingContext(registry: registry))
        guard case .scene(let asset) = loaded, asset.issues.isEmpty else { throw CocoaError(.coderInvalidValue) }
        let scene = Scene()
        scene.addSceneAsset(asset, deduplicateInlineMaterials: true)
        var rows: [[String: Any]] = []
        for (name, width, samples) in [("Overview", 1280, 1), ("Materials", 1280, 1),
                                       ("Glass", 1280, 1), ("Overview", 640, 1), ("Overview", 640, 2)] {
            let node = try XCTUnwrap(scene.root.children.first { $0.name == name })
            let camera = try XCTUnwrap(node.getComponent(CameraComponent.self))
            camera.aspect = 16.0 / 9.0
            let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
            var harnesses = try [0, 64, 128, 256].map { limit in
                let pass = MetalPathTracerPass(device: device, maximumDimension: width, frameSlotCount: 1,
                    qualitySettings: RendererPathTracerSettings(maxBounces: 6, denoiseStrength: 0,
                        upscalerMode: samples > 1 ? .temporal : .native,
                        samplingBudget: .convergeTo(samples: 256), temporalSamplesPerFrame: samples),
                    buildsMaterialTextureAtlasSynchronously: true, traceThreadgroupLimit: limit)
                try pass.configure(library: library)
                return Harness(limit: limit, pass: pass, builder: MetalRTAccelerationStructureBuilder(device: device),
                               cache: MetalResourceCache(device: device))
            }
            // Thirty identical sample sequences per variant; rotate who runs first to reduce drift.
            for frameIndex in 0..<30 {
                for offset in 0..<harnesses.count {
                    let index = (frameIndex + offset) % harnesses.count
                    let command = try XCTUnwrap(queue.makeCommandBuffer())
                    var stats = RendererStats()
                    let start = CACurrentMediaTime()
                    let acceleration = try XCTUnwrap(harnesses[index].builder.makeFrame(snapshot: snapshot, commandBuffer: command))
                    let frame = try XCTUnwrap(harnesses[index].pass.renderMetalRT(snapshot: snapshot,
                        requestedWidth: width, requestedHeight: width * 9 / 16, exposure: 0,
                        toneMappingMode: .acesApproximation, frameSlot: 0, commandBuffer: command,
                        resourceCache: harnesses[index].cache, accelerationFrame: acceleration, stats: &stats))
                    let cpuMS = (CACurrentMediaTime() - start) * 1000
                    await withCheckedContinuation { continuation in
                        command.addCompletedHandler { _ in continuation.resume() }
                        command.commit()
                    }
                    XCTAssertEqual(command.status, .completed)
                    let gpuMS = (command.gpuEndTime - command.gpuStartTime) * 1000
                    XCTAssertGreaterThan(gpuMS, 0)
                    if frameIndex >= 6 {
                        harnesses[index].cpuMS.append(cpuMS)
                        harnesses[index].gpuMS.append(gpuMS)
                    }
                    harnesses[index].output = frame.texture
                    XCTAssertEqual(stats.pathTracerTextureAtlasDownscaledTextureCount, 0)
                }
            }
            let reference = try read(try XCTUnwrap(harnesses[0].output), queue: queue)
            for harness in harnesses {
                let pixels = try read(try XCTUnwrap(harness.output), queue: queue)
                let identical = pixels == reference
                XCTAssertTrue(identical, "Dispatch limit \(harness.limit) changed output for \(name)")
                let sorted = harness.gpuMS.sorted()
                let median = sorted[sorted.count / 2]
                print("PT_DISPATCH \(name) width=\(width) spp=\(samples) limit=\(harness.limit) gpuMedianMS=\(median) identical=\(identical)")
                rows.append(["camera": name, "width": width, "samplesPerFrame": samples,
                    "requestedLimit": harness.limit, "actualPipelineLimits": harness.pass.configuredTraceThreadgroupLimits,
                    "cpuMS": harness.cpuMS, "gpuMS": harness.gpuMS, "gpuMedianMS": median,
                    "byteIdenticalToLegacy": identical,
                    "outputSHA256": SHA256.hash(data: pixels).map { String(format: "%02x", $0) }.joined()])
            }
        }
        let result: [String: Any] = ["schema": "atomic.pt-dispatch-probe@1", "device": device.name,
            "warmupFrames": 6, "measuredFramesPerVariant": 24, "rows": rows,
            "scope": "Interleaved trace+resolve command GPU spans, not native FPS; output readback after timing."]
        try JSONSerialization.data(withJSONObject: result, options: [.sortedKeys, .prettyPrinted])
            .write(to: output, options: .withoutOverwriting)
    }

    private func loadLibrary(_ device: MTLDevice) throws -> MTLLibrary {
        for bundle in [Bundle(for: Self.self), Bundle.main] {
            if let url = bundle.url(forResource: "Atomic_AtomicBase", withExtension: "bundle"),
               let resource = Bundle(url: url), let library = try? device.makeDefaultLibrary(bundle: resource) { return library }
            if let library = try? device.makeDefaultLibrary(bundle: bundle) { return library }
        }
        throw XCTSkip("AtomicBase Metal library unavailable")
    }

    private func read(_ texture: MTLTexture, queue: MTLCommandQueue) throws -> Data {
        let stride = texture.width * 8 // rgba16Float resolve target
        XCTAssertEqual(texture.pixelFormat, .rgba16Float)
        let buffer = try XCTUnwrap(queue.device.makeBuffer(length: stride * texture.height, options: .storageModeShared))
        let command = try XCTUnwrap(queue.makeCommandBuffer())
        let blit = try XCTUnwrap(command.makeBlitCommandEncoder())
        blit.copy(from: texture, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(),
                  sourceSize: MTLSize(width: texture.width, height: texture.height, depth: 1), to: buffer,
                  destinationOffset: 0, destinationBytesPerRow: stride, destinationBytesPerImage: stride * texture.height)
        blit.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        XCTAssertEqual(command.status, .completed)
        return Data(bytes: buffer.contents(), count: stride * texture.height)
    }
}
