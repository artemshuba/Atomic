// atomic-feature: materials.texture_maps
import AppKit
import AtomicBase
import CryptoKit
import MetalKit
import Synchronization

// Benchmark host only: no renderer behavior changes or release-workload registration.
struct Options {
    var values: [String: String] = [:]
    init() throws {
        let args = Array(CommandLine.arguments.dropFirst())
        guard args.count.isMultiple(of: 2) else { throw LabError.message("Expected --name value pairs") }
        let allowed: Set<String> = ["scene", "output", "capture", "mode", "camera", "motion", "frames", "width", "height", "internal", "samples", "bounces", "denoise", "upscaler", "spp", "backend", "images", "tone-map", "simulation-steps", "simulate"]
        for i in stride(from: 0, to: args.count, by: 2) {
            let key = String(args[i].dropFirst(2))
            guard args[i].hasPrefix("--"), allowed.contains(key), values[key] == nil else { throw LabError.message("Unknown/duplicate option: \(args[i])") }
            values[key] = args[i+1]
        }
        guard values["scene"] != nil, values["output"] != nil else { throw LabError.message("Required: --scene FILE.ascene --output NEW_DIRECTORY") }
        guard ["aces", "none"].contains(string("tone-map", "aces")) else { throw LabError.message("Invalid --tone-map") }
        for (key, range) in [("simulation-steps", 0...600), ("frames", 1...10000), ("width", 64...4096), ("height", 64...4096), ("internal", 32...4096), ("samples", 1...4096), ("bounces", 1...32), ("spp", 1...16)] {
            if let value = values[key] { guard let n = Int(value), range.contains(n) else { throw LabError.message("Invalid --\(key)") } }
        }
        for (key, allowed) in [("simulate", ["yes", "no"]), ("capture", ["still", "native"]), ("mode", ["pt", "rt"]), ("motion", ["static", "camera", "object"]), ("denoise", ["off", "resolve", "svgf"]), ("upscaler", ["native", "spatial", "temporal", "temporalDenoised"]), ("backend", ["auto", "compute", "hardware"]), ("images", ["yes", "no"])] {
            if let v = values[key], !allowed.contains(v) { throw LabError.message("Invalid --\(key)") }
        }
    }
    func string(_ key: String, _ fallback: String) -> String { values[key] ?? fallback }
    func int(_ key: String, _ fallback: Int) -> Int { Int(values[key] ?? "") ?? fallback }
    var output: URL { URL(fileURLWithPath: values["output"]!, isDirectory: true) }
    var size: CGSize { CGSize(width: int("width", 1280), height: int("height", 720)) }
    // A controlled benchmark look shared by both transport paths; never inherit divergent defaults.
    var displaySettings: SceneRenderSettings {
        SceneRenderSettings(exposure: 0,
            toneMappingMode: string("tone-map", "aces") == "aces" ? .acesApproximation : .none,
            bloom: RendererBloomSettings(isEnabled: false),
            colorGrading: RendererColorGradeSettings(isEnabled: false))
    }
    var configuration: RenderConfiguration {
        RenderConfiguration(renderMode: string("mode", "pt") == "pt" ? .pathTracer : .realtime,
            pathTracerBackend: RayTracingBackend(rawValue: string("backend", "hardware"))!,
            pathTracerMaximumDimension: int("internal", 1280), collectsPassTimings: true,
            pathTracerSettings: RendererPathTracerSettings(maxBounces: int("bounces", 6),
                denoiseStrength: string("denoise", "off") == "off" ? 0 : 1,
                denoiser: string("denoise", "off") == "svgf" ? .svgfFallback : .resolveFilter,
                upscalerMode: RendererUpscalerMode(rawValue: string("upscaler", "native"))!,
                samplingBudget: .convergeTo(samples: int("samples", 256)), temporalSamplesPerFrame: int("spp", 1)))
    }
}
enum LabError: Error { case message(String) }
struct Presented: Codable, Sendable {
    let tick: Int
    let frame: UInt64
    let drawableID: UInt64
    let time: Double?
    let requestedAt: Double
}
final class Presentations: Sendable {
    let rows = Mutex<[Presented]>([])
    func append(_ s: RenderPresentationSample, tick: Int, requestedAt: Double) {
        rows.withLock {
            if $0.count < 11000 {
                $0.append(Presented(tick: tick, frame: s.frameIndex, drawableID: s.drawableID,
                                   time: s.presentedTimeSeconds, requestedAt: requestedAt))
            }
        }
    }
}
struct Stat: Codable {
    let frame: UInt64
    let gpuSeconds: Double?
    let cpuPreparationSeconds: Double
    let cpuEncodeSeconds: Double
    let ptWidth: Int
    let ptHeight: Int
    let ptSamples: Int
    let backend: String
    let upscaler: String
    let triangles: Int
    let lights: Int
    let atlasBuilds: Int
    let atlasBytes: Int
    let atlasDownscaledTextures: Int
    let rtShadowLights: Int
    let rtShadowRays: Int
    init(_ s: RendererStats) {
        frame = s.frameIndex; gpuSeconds = s.gpuFrameTimeSeconds > 0 ? s.gpuFrameTimeSeconds : nil
        cpuPreparationSeconds = s.cpuMainPreparationTimeSeconds; cpuEncodeSeconds = s.cpuWorkerEncodeTimeSeconds
        ptWidth = s.pathTracerWidth; ptHeight = s.pathTracerHeight; ptSamples = s.pathTracerSampleCount
        backend = s.pathTracerResolvedBackend.rawValue; upscaler = s.pathTracerAppliedUpscaler.rawValue
        triangles = s.sceneTriangleCount; lights = s.lightCount; atlasBuilds = s.pathTracerTextureAtlasBuildCount
        atlasBytes = s.pathTracerTextureAtlasByteCount
        atlasDownscaledTextures = s.pathTracerTextureAtlasDownscaledTextureCount
        rtShadowLights = s.rayTracedShadowLightCount; rtShadowRays = s.rayTracedShadowRayCount
    }
}

@main @MainActor
final class RenderLab: NSObject, NSApplicationDelegate, MTKViewDelegate {
    var options: Options!
    var renderer: MetalRenderer!
    var scene = Scene()
    var camera: Node!
    var window: NSWindow?
    var view: MTKView?
    var tick = 0
    var busy = false
    var finishing = false
    var stats: [Stat] = []
    var outcomes: [String: Int] = [:]
    var imageCount = 0
    var timer: Timer?
    let presentations = Presentations()
    var cameraStart = Vector3.zero
    var startTime: Double = 0
    var lastTickTime: Double = 0
    var visibilityObservations: [[String: Any]] = []
    var remainedVisible = true
    var identity: [String: Any] = [:]
    let warmup = 60

    static func main() {
        do {
            let app = NSApplication.shared
            let delegate = RenderLab(); delegate.options = try Options()
            app.setActivationPolicy(.regular); app.delegate = delegate
            withExtendedLifetime(delegate) { app.run() }
        } catch { fputs("atomic-render-lab: \(error)\n", stderr); exit(2) }
    }
    func applicationDidFinishLaunching(_ notification: Notification) {
        Task { @MainActor in
            do { try await setup() } catch { fputs("setup: \(error)\n", stderr); exit(2) }
        }
    }
    func setup() async throws {
        guard !FileManager.default.fileExists(atPath: options.output.path) else { throw LabError.message("Output already exists") }
        try FileManager.default.createDirectory(at: options.output, withIntermediateDirectories: true)
        let url = URL(fileURLWithPath: options.values["scene"]!).standardizedFileURL
        let registry = AssetRegistry(loaders: [AtomicMaterialAssetLoader(), AtomicSceneAssetLoader()])
        let loaded = try await registry.load(AssetLoadRequest(url: url, requestedKind: .scene), context: AssetLoadingContext(registry: registry))
        guard case .scene(let asset) = loaded, asset.issues.isEmpty else { throw LabError.message("Scene load failed or reported issues") }
        scene.addSceneAsset(asset, deduplicateInlineMaterials: true)
        for _ in 0..<options.int("simulation-steps", 0) { scene.update(1 / 60) }
        camera = scene.root.children.first { $0.name == options.string("camera", "Overview") && $0.getComponent(CameraComponent.self) != nil }
        guard camera != nil else { throw LabError.message("Unknown camera") }
        camera.getComponent(CameraComponent.self)?.aspect = Float(options.size.width / options.size.height)
        cameraStart = camera.position
        renderer = try MetalRenderer(configuration: options.configuration)
        renderer.applySceneRenderSettings(options.displaySettings)
        guard renderer.pathTracerSettings.resolvedDisplayTransform == renderer.toneMappingMode else {
            throw LabError.message("Raster/PT display transform mismatch")
        }
        renderer.collectsDetailedStats = true
        renderer.statisticsHandler = { [weak self] s in self?.stats.append(Stat(s)) }
        var hashes: [String: String] = [:]
        let project = url.deletingLastPathComponent().deletingLastPathComponent()
        if let files = FileManager.default.enumerator(at: project, includingPropertiesForKeys: [.isRegularFileKey]) {
            for case let file as URL in files.allObjects where (try? file.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true {
                let data = try Data(contentsOf: file)
                hashes[String(file.path.dropFirst(project.path.count + 1))] = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
            }
        }
        identity = ["schema": "atomic.render-lab@1", "arguments": options.values, "device": renderer.device.name,
            "os": ProcessInfo.processInfo.operatingSystemVersionString, "configuration": String(reflecting: options.configuration),
            "displaySettings": String(reflecting: options.displaySettings),
            "effectiveDisplay": ["raster": renderer.toneMappingMode.rawValue,
                "pt": renderer.pathTracerSettings.resolvedDisplayTransform.rawValue, "exposure": renderer.exposure,
                "bloom": renderer.bloom.isEnabled, "grading": renderer.colorGrading.isEnabled],
            "projectFilesSHA256": hashes, "engineRevision": ProcessInfo.processInfo.environment["ATOMIC_BENCHMARK_REVISION"] ?? "unrecorded",
            "timestamp": ISO8601DateFormatter().string(from: Date()), "gpuTimingAttribution": "lagged renderer observation; not same-index presentation",
            "rawHDR": "unavailable through public image API; PNG is display transformed RGBA8",
            "reference": "Atomic self-reference, not independent physical ground truth"]
        try saveJSON(identity, "identity.json")
        if options.string("capture", "still") == "still" { try await still(); return }
        guard let screen = NSScreen.main else { throw LabError.message("No native display") }
        let pointSize = NSSize(width: options.size.width / screen.backingScaleFactor, height: options.size.height / screen.backingScaleFactor)
        let window = NSWindow(contentRect: NSRect(origin: .zero, size: pointSize), styleMask: [.titled, .closable], backing: .buffered, defer: false)
        window.title = "Atomic RT/PT benchmark — \(options.string("motion", "static"))"
        window.isReleasedWhenClosed = false
        let view = MTKView(frame: NSRect(origin: .zero, size: pointSize), device: renderer.device)
        view.autoResizeDrawable = false; view.drawableSize = options.size; view.preferredFramesPerSecond = 60; view.isPaused = true
        try renderer.attachTo(view: view)
        view.framebufferOnly = options.string("images", "no") != "yes"
        renderer.updateDrawableSize(to: options.size); view.delegate = self
        window.contentView = view; window.center(); window.makeKeyAndOrderFront(nil); NSApp.activate()
        self.window = window; self.view = view
        startTime = CACurrentMediaTime(); lastTickTime = startTime
        timer = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in
            Task { @MainActor in
                guard let self, !self.finishing else { return }
                let state: [String: Any] = ["tick": self.tick, "busy": self.busy, "viewPaused": self.view?.isPaused ?? true,
                    "windowVisible": self.window?.isVisible ?? false, "occlusionVisible": self.window?.occlusionState.contains(.visible) ?? false]
                self.visibilityObservations.append(state)
                self.remainedVisible = self.remainedVisible && (self.window?.isVisible == true)
                    && (self.window?.occlusionState.contains(.visible) == true)
                if let data = try? JSONSerialization.data(withJSONObject: state, options: [.sortedKeys]) {
                    try? data.write(to: self.options.output.appendingPathComponent("progress.json"), options: .atomic)
                }
                if CACurrentMediaTime() - self.lastTickTime > 15 { self.finish("native-frame-stall") }
                else if CACurrentMediaTime() - self.startTime > 240 { self.finish("timeout") }
            }
        }
        view.isPaused = false
    }
    func still() async throws {
        let start = CACurrentMediaTime()
        var rows: [[String: Any]] = []
        if renderer.renderMode == .pathTracer {
            guard let session = await renderer.beginPathTracerStillRender(scene: scene, camera: camera, size: options.size,
                options: RenderImageOptions(includesPostProcessing: true, shaderTimeOverride: 0)) else { throw LabError.message("Still session failed") }
            let checkpoints = Set([1, 4, 16, 64, 256, options.int("samples", 256)])
            var traceSeconds = 0.0
            while await session.wantsMoreSamples {
                let t = CACurrentMediaTime()
                guard await session.accumulateSample() else { throw LabError.message("Sample failed: \(String(describing: await session.failure))") }
                traceSeconds += CACurrentMediaTime() - t
                let count = await session.progress.sampleCount
                if checkpoints.contains(count) {
                    guard let img = await session.makeImage() else { throw LabError.message("Still readback failed") }
                    try savePNG(img.rgba8Pixels, width: img.width, height: img.height, name: "spp-\(count).png")
                    rows.append(["samples": count, "accumulationWallSeconds": traceSeconds, "includesReadback": false])
                }
            }
        } else {
            guard let img = await renderer.renderImage(scene: scene, camera: camera, size: options.size,
                options: RenderImageOptions(includesPostProcessing: true, shaderTimeOverride: 0)) else { throw LabError.message("RT still failed") }
            try savePNG(img.rgba8Pixels, width: img.width, height: img.height, name: "rt.png")
        }
        try saveJSON(["status": "complete", "source": "offscreen still; not native FPS", "checkpoints": rows, "totalWallSeconds": CACurrentMediaTime()-start], "result.json")
        print("Complete: \(options.output.path)"); renderer.teardown(); NSApp.terminate(nil)
    }
    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) { renderer?.updateDrawableSize(to: size) }
    func draw(in view: MTKView) {
        guard !busy, !finishing else { return }
        guard tick < warmup + options.int("frames", 300) else {
            finishing = true; view.isPaused = true
            Task { @MainActor in try? await Task.sleep(for: .seconds(2)); self.finish("complete") }
            return
        }
        lastTickTime = CACurrentMediaTime()
        if options.string("simulate", "no") == "yes" { scene.update(1 / 60) }
        let current = tick
        let phase = max(0, current-warmup)
        // Logical 60 Hz trajectory gives exactly the same poses across machines and future versions.
        let t = Float(phase) / 60
        if options.string("motion", "static") == "camera" {
            camera.position = cameraStart + Vector3(sin(t * .pi / 2)*1.5, 0, 0)
        } else if options.string("motion", "static") == "object", let mover = scene.root.children.first(where: { $0.name == "Mover" }) {
            mover.position = Vector3(phase < 120 ? sin(t * .pi)*1.5 : 0, 0.55, 0.5)
        }
        let drawable = options.string("images", "no") == "yes" && current >= warmup ? view.currentDrawable : nil
        busy = options.string("images", "no") == "yes"
        // Finish resource preparation before counting the fixed static warmup; material fallback
        // frames and atlas construction must not leak into the measured trajectory.
        if tick >= warmup || !renderer.hasPendingRenderResources { tick += 1 }
        let requestedAt = CACurrentMediaTime()
        renderer.presentationHandler = { [presentations] sample in
            presentations.append(sample, tick: current, requestedAt: requestedAt)
        }
        renderer.render(scene: scene, cameraOverride: camera) { [weak self] outcome in
            guard let self else { return }
            self.outcomes[String(describing: outcome), default: 0] += 1
            if let drawable, outcome == .presented {
                Task { @MainActor in
                    do { try await self.capture(drawable.texture, index: phase) }
                    catch { self.finish("readback failed: \(error)") }
                    self.busy = false
                }
            } else { self.busy = false }
        }
    }
    func capture(_ texture: MTLTexture, index: Int) async throws {
        guard let queue = renderer.device.makeCommandQueue(), let command = queue.makeCommandBuffer(),
              let buffer = renderer.device.makeBuffer(length: ((texture.width*4+255)/256)*256*texture.height, options: .storageModeShared),
              let blit = command.makeBlitCommandEncoder() else { throw LabError.message("Readback allocation") }
        guard texture.pixelFormat == .bgra8Unorm_srgb || texture.pixelFormat == .bgra8Unorm else { throw LabError.message("Unsupported drawable pixel format") }
        let stride = ((texture.width*4+255)/256)*256
        blit.copy(from: texture, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(), sourceSize: MTLSize(width: texture.width, height: texture.height, depth: 1), to: buffer, destinationOffset: 0, destinationBytesPerRow: stride, destinationBytesPerImage: stride*texture.height)
        blit.endEncoding()
        await withCheckedContinuation { continuation in command.addCompletedHandler { _ in continuation.resume() }; command.commit() }
        guard command.status == .completed else { throw LabError.message("Readback GPU failure") }
        let source = buffer.contents().assumingMemoryBound(to: UInt8.self)
        var rgba = [UInt8](repeating: 255, count: texture.width*texture.height*4)
        for y in 0..<texture.height { for x in 0..<texture.width {
            let src = y*stride+x*4, dst = (y*texture.width+x)*4
            rgba[dst] = source[src+2]; rgba[dst+1] = source[src+1]; rgba[dst+2] = source[src]
        } }
        try savePNG(rgba, width: texture.width, height: texture.height, name: String(format: "frame-%04d.png", index)); imageCount += 1
    }
    func finish(_ status: String) {
        timer?.invalidate(); view?.isPaused = true; finishing = true
        do {
            let rows = presentations.rows.withLock { $0 }
            let valid = rows.filter { $0.tick >= warmup }.compactMap(\.time).filter { $0 > 0 }.sorted()
            let intervals = zip(valid.dropFirst(), valid).map { ($0-$1)*1000 }.sorted()
            let latencies = rows.filter { $0.tick >= warmup }.compactMap { row -> Double? in
                guard let time = row.time, time > row.requestedAt else { return nil }
                return (time - row.requestedAt) * 1000
            }.sorted()
            func percentile(_ q: Double) -> Any { intervals.isEmpty ? NSNull() : intervals[min(intervals.count-1, Int(Double(intervals.count-1)*q))] }
            func latencyPercentile(_ q: Double) -> Any {
                latencies.isEmpty ? NSNull() : latencies[min(latencies.count-1, Int(Double(latencies.count-1)*q))]
            }
            let encoded = try JSONSerialization.jsonObject(with: JSONEncoder().encode(rows))
            try saveJSON(["status": status, "nativePresentation": encoded, "warmupTicks": warmup, "requestedTicks": tick,
                "outcomes": outcomes, "images": imageCount, "measuredPresentationCount": valid.count,
                "cadenceEvidenceAvailable": status == "complete" && remainedVisible && !visibilityObservations.isEmpty
                    && valid.count >= max(2, options.int("frames", 300)/2) && options.string("images", "no") != "yes",
                "visibilityObservations": visibilityObservations,
                "imageReadbackPerturbsCadence": options.string("images", "no") == "yes",
                "presentedIntervalMS": ["p50": percentile(0.5), "p95": percentile(0.95), "p99": percentile(0.99)],
                "requestToPresentationMS": ["p50": latencyPercentile(0.5), "p95": latencyPercentile(0.95), "p99": latencyPercentile(0.99)],
                "presentedFPS": valid.count > 1 && valid.last! > valid.first! ? Double(valid.count-1)/(valid.last!-valid.first!) : NSNull(),
                "wallSeconds": CACurrentMediaTime()-startTime, "deviceAllocatedBytes": renderer.device.currentAllocatedSize], "result.json")
            try JSONEncoder().encode(stats).write(to: options.output.appendingPathComponent("stats.json"))
            print("\(status): \(options.output.path)")
        } catch { fputs("write: \(error)\n", stderr) }
        renderer?.teardown(); exit(status == "complete" ? 0 : 2)
    }
    func saveJSON(_ object: Any, _ name: String) throws {
        try JSONSerialization.data(withJSONObject: object, options: [.prettyPrinted, .sortedKeys]).write(to: options.output.appendingPathComponent(name), options: .withoutOverwriting)
    }
    func savePNG(_ rgba: [UInt8], width: Int, height: Int, name: String) throws {
        guard let bitmap = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: width, pixelsHigh: height, bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: width*4, bitsPerPixel: 32), let p = bitmap.bitmapData else { throw LabError.message("PNG allocation") }
        if let profile = NSColorSpace.sRGB.iccProfileData { bitmap.setProperty(.colorSyncProfileData, withValue: profile) }
        rgba.withUnsafeBufferPointer { p.update(from: $0.baseAddress!, count: $0.count) }
        guard let data = bitmap.representation(using: .png, properties: [:]) else { throw LabError.message("PNG encoding") }
        try data.write(to: options.output.appendingPathComponent(name), options: .withoutOverwriting)
    }
}
