import CryptoKit
import Metal
import QuartzCore
import XCTest
@testable import AtomicBase

final class PathTracerBLASPolicyTests: XCTestCase {
    private struct Harness {
        let label: String
        let pass: MetalPathTracerPass
        let builder: MetalRTAccelerationStructureBuilder
        let cache: MetalResourceCache
        var gpuMS: [Double] = []
        var buildGPU: [Double] = []
        var buildCPU: [Double] = []
        var frameBytes = 0
        var blasBytes = 0
        var output: MTLTexture?
    }

    /// Isolated Release probe. Cold build-only commands are measured separately from warm
    /// trace+resolve commands. One command in flight; variant order rotates; readback is untimed.
    @MainActor
    func testInterleavedBLASPolicies() async throws {
        let env = ProcessInfo.processInfo.environment
        guard let destination = env["ATOMIC_PT_BLAS_OUTPUT"],
              let scenePath = env["ATOMIC_PT_DISPATCH_SCENE"] else {
            throw XCTSkip("Opt-in Release BLAS policy benchmark")
        }
        #if DEBUG
        throw XCTSkip("BLAS performance requires Release")
        #else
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
        let mover = try XCTUnwrap(scene.root.children.first { $0.name == "Mover" })
        let originalPosition = mover.position
        var rows: [[String: Any]] = []
        let policies: [(String, MTLAccelerationStructureUsage)] = [
            ("fastBuild", .preferFastBuild), ("default", []), ("fastIntersection", .preferFastIntersection)]
        for (name, width, samples, moving) in [("Overview", 1280, 1, false), ("Materials", 1280, 1, false),
                ("Glass", 1280, 1, false), ("Overview", 640, 2, false), ("Overview", 640, 2, true)] {
            mover.position = originalPosition
            let node = try XCTUnwrap(scene.root.children.first { $0.name == name })
            let camera = try XCTUnwrap(node.getComponent(CameraComponent.self))
            camera.aspect = 16.0 / 9.0
            var snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
            var harnesses = try policies.map { label, usage in
                let pass = MetalPathTracerPass(device: device, maximumDimension: width, frameSlotCount: 1,
                    qualitySettings: RendererPathTracerSettings(maxBounces: 6, denoiseStrength: 0,
                        upscalerMode: samples > 1 ? .temporal : .native,
                        samplingBudget: .convergeTo(samples: 256), temporalSamplesPerFrame: samples),
                    buildsMaterialTextureAtlasSynchronously: true)
                try pass.configure(library: library)
                return Harness(label: label, pass: pass,
                    builder: MetalRTAccelerationStructureBuilder(device: device, bottomLevelUsage: usage),
                    cache: MetalResourceCache(device: device))
            }
            for repeatIndex in 0..<3 {
                for offset in 0..<harnesses.count {
                    let i = (repeatIndex + offset) % harnesses.count
                    harnesses[i].builder.reset()
                    let command = try XCTUnwrap(queue.makeCommandBuffer())
                    let start = CACurrentMediaTime()
                    let build = harnesses[i].builder.makeFrameResult(snapshot: snapshot, commandBuffer: command)
                    let cpu = (CACurrentMediaTime() - start) * 1000
                    let frame = try XCTUnwrap(build.frame)
                    XCTAssertGreaterThan(build.buildStats.bottomLevelBuilt, 0)
                    await complete(command)
                    harnesses[i].buildCPU.append(cpu)
                    harnesses[i].buildGPU.append((command.gpuEndTime - command.gpuStartTime) * 1000)
                    harnesses[i].frameBytes = frame.memoryByteCount
                    harnesses[i].blasBytes = frame.bottomLevelAccelerationStructures.reduce(0) { $0 + $1.size }
                }
            }
            for frameIndex in 0..<30 {
                if moving {
                    mover.position = originalPosition + Vector3(sin(Float(frameIndex) * 0.2) * 1.5, 0, 0)
                    snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
                }
                for offset in 0..<harnesses.count {
                    let i = (frameIndex + offset) % harnesses.count
                    let command = try XCTUnwrap(queue.makeCommandBuffer())
                    var stats = RendererStats()
                    let build = harnesses[i].builder.makeFrameResult(snapshot: snapshot, commandBuffer: command)
                    XCTAssertEqual(build.buildStats.bottomLevelBuilt, 0, "Moving instances must reuse BLAS")
                    let acceleration = try XCTUnwrap(build.frame)
                    let frame = try XCTUnwrap(harnesses[i].pass.renderMetalRT(snapshot: snapshot,
                        requestedWidth: width, requestedHeight: width * 9 / 16, exposure: 0,
                        toneMappingMode: .acesApproximation, frameSlot: 0, commandBuffer: command,
                        resourceCache: harnesses[i].cache, accelerationFrame: acceleration, stats: &stats))
                    await complete(command)
                    let gpuMS = (command.gpuEndTime - command.gpuStartTime) * 1000
                    XCTAssertGreaterThan(gpuMS, 0)
                    if frameIndex >= 6 { harnesses[i].gpuMS.append(gpuMS) }
                    harnesses[i].output = frame.texture
                    XCTAssertEqual(stats.pathTracerTextureAtlasDownscaledTextureCount, 0)
                }
            }
            let reference = try read(try XCTUnwrap(harnesses[0].output), queue: queue)
            for harness in harnesses {
                let pixels = try read(try XCTUnwrap(harness.output), queue: queue)
                let identical = pixels == reference
                var changedPixels = 0
                var maxError: Float = 0
                var squaredError: Double = 0
                pixels.withUnsafeBytes { actualRaw in
                    reference.withUnsafeBytes { referenceRaw in
                        let actual = actualRaw.bindMemory(to: UInt16.self)
                        let expected = referenceRaw.bindMemory(to: UInt16.self)
                        for pixel in 0..<(actual.count / 4) {
                            var changed = false
                            for channel in 0..<3 {
                                let index = pixel * 4 + channel
                                changed = changed || actual[index] != expected[index]
                                let error = abs(Float(Float16(bitPattern: actual[index])) - Float(Float16(bitPattern: expected[index])))
                                maxError = max(maxError, error)
                                squaredError += Double(error * error)
                            }
                            if changed { changedPixels += 1 }
                        }
                    }
                }
                let pixelCount = width * width * 9 / 16
                if name == "Overview", width == 640, !moving {
                    try pixels.write(to: output.deletingPathExtension().appendingPathExtension(harness.label + ".rgba16f"),
                                     options: .withoutOverwriting)
                }
                XCTAssertTrue(identical, "BLAS policy \(harness.label) changed output for \(name)")
                let sorted = harness.gpuMS.sorted()
                let median = sorted[sorted.count / 2]
                print("PT_BLAS \(name) width=\(width) moving=\(moving) policy=\(harness.label) gpuMedianMS=\(median) identical=\(identical)")
                rows.append(["camera": name, "width": width, "samplesPerFrame": samples, "moving": moving,
                    "policy": harness.label, "gpuMS": harness.gpuMS, "gpuMedianMS": median,
                    "coldBuildGPUms": harness.buildGPU, "coldBuildCPUms": harness.buildCPU,
                    "frameBytesIncludingScratch": harness.frameBytes, "blasBytes": harness.blasBytes,
                    "changedPixels": changedPixels, "pixelCount": pixelCount, "maximumChannelError": maxError,
                    "rgbRMSE": sqrt(squaredError / Double(pixelCount * 3)),
                    "byteIdenticalToFastBuild": identical,
                    "outputSHA256": SHA256.hash(data: pixels).map { String(format: "%02x", $0) }.joined()])
            }
        }
        try JSONSerialization.data(withJSONObject: ["schema": "atomic.pt-blas-probe@1", "device": device.name,
            "warmupFrames": 6, "measuredFramesPerVariant": 24, "rows": rows,
            "scope": "Interleaved trace+resolve and cached/TLAS maintenance GPU spans, not native FPS; cold build-only separate."],
            options: [.sortedKeys, .prettyPrinted]).write(to: output, options: .withoutOverwriting)
        #endif
    }

    @MainActor
    private func complete(_ command: MTLCommandBuffer) async {
        await withCheckedContinuation { continuation in
            command.addCompletedHandler { _ in continuation.resume() }
            command.commit()
        }
        XCTAssertEqual(command.status, .completed)
        XCTAssertNil(command.error)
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
