import AppKit
import CryptoKit
import XCTest
@testable import AtomicBase

/// Opt-in artifact capture through the existing live-preview test seam. Does not require a visible
/// display, does preserve temporal history, and deliberately makes no native cadence claim.
final class RTPTBenchmarkCaptureTests: XCTestCase {
    /// Long-accumulation Atomic references for selected poses of the camera-motion sequence.
    /// These are self-references for reconstruction error, not independent transport ground truth.
    @MainActor
    func testCaptureMotionReferences() async throws {
        let env = ProcessInfo.processInfo.environment
        guard let destination = env["ATOMIC_RTPT_REFERENCE_OUTPUT"],
              let scenePath = env["ATOMIC_RTPT_CAPTURE_SCENE"] else {
            throw XCTSkip("Opt-in motion-pose reference capture")
        }
        let output = URL(fileURLWithPath: destination, isDirectory: true)
        guard !FileManager.default.fileExists(atPath: output.path) else { throw CocoaError(.fileWriteFileExists) }
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        let registry = AssetRegistry(loaders: [AtomicMaterialAssetLoader(), AtomicSceneAssetLoader()])
        let loaded = try await registry.load(AssetLoadRequest(url: URL(fileURLWithPath: scenePath), requestedKind: .scene),
            context: AssetLoadingContext(registry: registry))
        guard case .scene(let asset) = loaded else { throw CocoaError(.coderInvalidValue) }
        XCTAssertTrue(asset.issues.isEmpty)
        let scene = Scene(); scene.addSceneAsset(asset, deduplicateInlineMaterials: true)
        let camera = try XCTUnwrap(scene.root.children.first { $0.name == "Overview" })
        let start = camera.position
        let renderer = try MetalRenderer(configuration: RenderConfiguration(renderMode: .pathTracer,
            pathTracerBackend: .hardware, pathTracerMaximumDimension: 1280,
            pathTracerSettings: RendererPathTracerSettings(maxBounces: 6, denoiseStrength: 0,
                upscalerMode: .native, samplingBudget: .convergeTo(samples: 256))))
        renderer.applySceneRenderSettings(SceneRenderSettings(exposure: 0, toneMappingMode: .acesApproximation,
            bloom: RendererBloomSettings(isEnabled: false), colorGrading: RendererColorGradeSettings(isEnabled: false)))
        defer { renderer.teardown() }
        var hashes: [String: String] = [:]
        for phase in [0, 30, 60, 90, 120, 179] {
            camera.position = start + Vector3(sin(Float(phase) / 60 * .pi / 2) * 1.5, 0, 0)
            let prepared = await renderer.beginPathTracerStillRender(scene: scene, camera: camera,
                size: CGSize(width: 1280, height: 720),
                options: RenderImageOptions(includesPostProcessing: true, shaderTimeOverride: 0))
            let session = try XCTUnwrap(prepared)
            while await session.wantsMoreSamples {
                let accumulated = await session.accumulateSample()
                XCTAssertTrue(accumulated)
                guard accumulated else { throw CocoaError(.coderInvalidValue) }
            }
            let rendered = await session.makeImage()
            let image = try XCTUnwrap(rendered)
            let name = String(format: "frame-%04d.png", phase)
            let bitmap = try XCTUnwrap(NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: image.width,
                pixelsHigh: image.height, bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true,
                isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: image.width * 4, bitsPerPixel: 32))
            let pixels = try XCTUnwrap(bitmap.bitmapData)
            image.rgba8Pixels.withUnsafeBufferPointer { pixels.update(from: $0.baseAddress!, count: $0.count) }
            if let profile = NSColorSpace.sRGB.iccProfileData { bitmap.setProperty(.colorSyncProfileData, withValue: profile) }
            try XCTUnwrap(bitmap.representation(using: .png, properties: [:]))
                .write(to: output.appendingPathComponent(name), options: .withoutOverwriting)
            hashes[name] = SHA256.hash(data: Data(image.rgba8Pixels)).map { String(format: "%02x", $0) }.joined()
        }
        let result: [String: Any] = ["samples": 256, "bounces": 6, "size": [1280, 720],
            "device": renderer.device.name, "pixelSHA256": hashes,
            "engineRevision": env["ATOMIC_BENCHMARK_REVISION"] ?? "unrecorded",
            "reference": "Atomic still self-reference; finite sampling, no independent physical ground truth"]
        try JSONSerialization.data(withJSONObject: result, options: [.prettyPrinted, .sortedKeys])
            .write(to: output.appendingPathComponent("result.json"), options: .withoutOverwriting)
    }

    @MainActor
    func testCaptureLivePreviewSequence() async throws {
        let env = ProcessInfo.processInfo.environment
        guard let destination = env["ATOMIC_RTPT_CAPTURE_OUTPUT"], let scenePath = env["ATOMIC_RTPT_CAPTURE_SCENE"] else {
            throw XCTSkip("Opt-in RT/PT benchmark image capture")
        }
        let output = URL(fileURLWithPath: destination, isDirectory: true)
        guard !FileManager.default.fileExists(atPath: output.path) else { throw CocoaError(.fileWriteFileExists) }
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        let sceneURL = URL(fileURLWithPath: scenePath)
        let registry = AssetRegistry(loaders: [AtomicMaterialAssetLoader(), AtomicSceneAssetLoader()])
        let loaded = try await registry.load(AssetLoadRequest(url: sceneURL, requestedKind: .scene), context: AssetLoadingContext(registry: registry))
        guard case .scene(let asset) = loaded else { throw CocoaError(.coderInvalidValue) }
        XCTAssertTrue(asset.issues.isEmpty, "\(asset.issues)")
        let scene = Scene(); scene.addSceneAsset(asset, deduplicateInlineMaterials: true)
        let camera = try XCTUnwrap(scene.root.children.first { $0.name == "Overview" })
        let start = camera.position
        let motion = env["ATOMIC_RTPT_CAPTURE_MOTION"] ?? "camera"
        guard ["camera", "object"].contains(motion) else { throw CocoaError(.coderInvalidValue) }
        let samplesPerFrame = Int(env["ATOMIC_RTPT_CAPTURE_SPP"] ?? "1") ?? 0
        guard (1...4).contains(samplesPerFrame) else { throw CocoaError(.coderInvalidValue) }
        let denoiseStrength = Float(env["ATOMIC_RTPT_CAPTURE_DENOISE"] ?? "1") ?? -1
        guard (0...1).contains(denoiseStrength) else { throw CocoaError(.coderInvalidValue) }
        let upscaler = RendererUpscalerMode(rawValue: env["ATOMIC_RTPT_CAPTURE_UPSCALER"] ?? "temporal")
        guard let upscaler, [.temporal, .temporalDenoised].contains(upscaler) else { throw CocoaError(.coderInvalidValue) }
        let config = RenderConfiguration(renderMode: .pathTracer, pathTracerBackend: .hardware,
            pathTracerMaximumDimension: 640, pathTracerSettings: RendererPathTracerSettings(maxBounces: 6,
                denoiseStrength: denoiseStrength, denoiser: .svgfFallback, upscalerMode: upscaler,
                samplingBudget: .convergeTo(samples: 256), temporalSamplesPerFrame: samplesPerFrame))
        let renderer = try MetalRenderer(configuration: config)
        // Match the still/native host's controlled look, including the live preview resolve.
        let displaySettings = SceneRenderSettings(exposure: 0, toneMappingMode: .acesApproximation,
            bloom: RendererBloomSettings(isEnabled: false), colorGrading: RendererColorGradeSettings(isEnabled: false))
        renderer.applySceneRenderSettings(displaySettings)
        XCTAssertEqual(renderer.pathTracerSettings.resolvedDisplayTransform, renderer.toneMappingMode)
        defer { renderer.teardown() }
        let size = CGSize(width: 1280, height: 720)
        // The atlas publishes on the main queue. Yield before warmup instead of starving its
        // completion behind a tight synchronous test loop and capturing fallback white materials.
        _ = try XCTUnwrap(renderer.renderPathTracerPreviewImageForTesting(scene: scene, camera: camera, size: size))
        let deadline = Date().addingTimeInterval(20)
        while renderer.hasPendingRenderResources && Date() < deadline {
            try await Task.sleep(for: .milliseconds(10))
            _ = try XCTUnwrap(renderer.renderPathTracerPreviewImageForTesting(scene: scene, camera: camera, size: size))
        }
        XCTAssertFalse(renderer.hasPendingRenderResources, "Texture atlas did not settle")
        guard !renderer.hasPendingRenderResources else { throw CocoaError(.coderInvalidValue) }
        var imageHashes: [String: String] = [:]
        var appliedModes = Set<String>()
        for tick in 0..<240 {
            await Task.yield()
            let phase = max(0, tick-60), t = Float(phase)/60
            if motion == "camera" { camera.position = start + Vector3(sin(t * .pi / 2)*1.5, 0, 0) }
            else if let mover = scene.root.children.first(where: { $0.name == "Mover" }) {
                mover.position = Vector3(phase < 120 ? sin(t * .pi)*1.5 : 0, 0.55, 0.5)
            }
            let image = try XCTUnwrap(renderer.renderPathTracerPreviewImageForTesting(scene: scene, camera: camera, size: size,
                observeStats: { stats in
                    XCTAssertEqual(stats.pathTracerAppliedUpscaler, upscaler, "Capture must not silently fall back")
                    appliedModes.insert(stats.pathTracerAppliedUpscaler.rawValue)
                }))
            guard tick >= 60 else { continue }
            let name = String(format: "frame-%04d.png", phase)
            let bitmap = try XCTUnwrap(NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: image.width, pixelsHigh: image.height,
                bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB,
                bytesPerRow: image.width*4, bitsPerPixel: 32))
            let pixels = try XCTUnwrap(bitmap.bitmapData)
            image.rgba8Pixels.withUnsafeBufferPointer { pixels.update(from: $0.baseAddress!, count: $0.count) }
            if let profile = NSColorSpace.sRGB.iccProfileData { bitmap.setProperty(.colorSyncProfileData, withValue: profile) }
            try XCTUnwrap(bitmap.representation(using: .png, properties: [:])).write(to: output.appendingPathComponent(name), options: .withoutOverwriting)
            imageHashes[name] = SHA256.hash(data: Data(image.rgba8Pixels)).map { String(format: "%02x", $0) }.joined()
        }
        XCTAssertEqual(imageHashes.count, 180)
        var hashes: [String: String] = [:]
        let project = sceneURL.deletingLastPathComponent().deletingLastPathComponent()
        let files = try XCTUnwrap(FileManager.default.enumerator(at: project, includingPropertiesForKeys: [.isRegularFileKey]))
        for case let file as URL in files.allObjects where (try? file.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true {
            hashes[String(file.path.dropFirst(project.path.count+1))] = SHA256.hash(data: try Data(contentsOf: file)).map { String(format: "%02x", $0) }.joined()
        }
        let identity: [String: Any] = ["schema": "atomic.render-lab@1", "arguments": ["motion": motion, "source": "headless-live-preview-test-seam"],
            "projectFilesSHA256": hashes, "configuration": String(reflecting: config), "device": renderer.device.name,
            "displaySettings": String(reflecting: displaySettings),
            "effectiveDisplay": ["raster": renderer.toneMappingMode.rawValue,
                "pt": renderer.pathTracerSettings.resolvedDisplayTransform.rawValue, "exposure": renderer.exposure,
                "bloom": renderer.bloom.isEnabled, "grading": renderer.colorGrading.isEnabled],
            "engineRevision": env["ATOMIC_BENCHMARK_REVISION"] ?? "unrecorded", "rawHDR": "unavailable; display RGBA8"]
        let result: [String: Any] = ["status": "complete", "frames": 180, "warmup": 60, "cadenceEvidenceAvailable": false,
            "source": "headless live PT preview driver, temporal history preserved; no native presentation or renderer orchestration coverage",
            "pixelSHA256": imageHashes, "appliedUpscalers": appliedModes.sorted()]
        for (name, value) in [("identity.json", identity), ("result.json", result)] {
            try JSONSerialization.data(withJSONObject: value, options: [.sortedKeys, .prettyPrinted]).write(to: output.appendingPathComponent(name), options: .withoutOverwriting)
        }
    }
}
