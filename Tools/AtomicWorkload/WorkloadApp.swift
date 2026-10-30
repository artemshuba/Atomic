import AppKit
import AtomicBase
import MetalKit

/// A real-window capture tool, not an offscreen benchmark. No security settings or synthetic user
/// input are used. A locked/occluded/unavailable display leaves explicit failed/incomplete evidence.
@main
@MainActor
final class WorkloadApp: NSObject, NSApplicationDelegate, MTKViewDelegate {
    private var window: NSWindow?
    private var view: MTKView?
    private var renderer: MetalRenderer?
    private var fixture: (any WorkloadFixture)?
    private var capture: PresentationCapture?
    private var lightTilingCapture: LightTilingCapture?
    private var frames: [FrameRow] = []
    private var statistics: [UInt64: FrameStatsRow] = [:]
    private var statisticsOverflow = 0
    private var memory: [MemoryRow] = []
    private var timeout: Timer?
    private var progressTimeout: Timer?
    private var hudTimer: Timer?
    private var captureStartedAt: Double = 0
    private var progressWatchdog: CaptureProgressWatchdog?
    private var windowObservation: [String: Any] = [:]
    private var finishing = false
    private var finished = false
    private var output: URL!
    private var measuredFrames = 10_000
    private let warmupFrames = 300
    private var admission = CaptureAdmission(warmupTarget: 300, measuredTarget: 10_000)
    private var maximumFPS = 0
    private var modeRefreshHz: Double = 0
    private var settings: [String: Any] = [:]
    private var content: [String: Any] = [:]
    private var options: WorkloadOptions!
    private var assets = WorkloadAssets()

    static func main() {
        let options: WorkloadOptions
        do { options = try WorkloadOptions(arguments: Array(CommandLine.arguments.dropFirst())) }
        catch {
            fputs("usage: atomic-workload (--output NEW.json | --offscreen-output NEW.json | --counter-output NEW.json) [--frames 10000] [--workload planetary|dense|interior|assembly|classic|streaming] [--profile minimum|host-extended] [--scenario NAME]\n", stderr)
            exit(2)
        }
        if options.offscreenOnly {
            let output = options.output
            Task { @MainActor in
                do {
                    guard !FileManager.default.fileExists(atPath: output.path) else { throw CocoaError(.fileWriteFileExists) }
                    let assets = try await options.prepareAssets()
                    let renderer = try MetalRenderer(configuration: options.configuration)
                    renderer.collectsDetailedStats = true
                    var content: [String: Any] = [:]
                    do {
                        let fixture = try options.makeFixture(renderer: renderer, assets: assets)
                        content = try fixture.contentDescriptor()
                        if options.countersOnly {
                            try await CounterEvidence.capture(fixture: fixture, renderer: renderer, output: output)
                        } else {
                            try await VisualEvidence.capture(fixture: fixture, renderer: renderer, output: output)
                        }
                    }
                    if !options.countersOnly {
                        try await LifecycleEvidence.capture(renderer: renderer, output: output) {
                            try options.makeFixture(renderer: renderer, assets: assets)
                        }
                    }
                    renderer.teardown()
                    let record: [String: Any] = ["schema": "atomic.workload-companion@1", "workload": options.workload.rawValue,
                                  "termination": options.countersOnly ? "counter-complete" : "companion-complete", "nativePresentation": "not captured", "profile": options.profileID, "content": content]
                    try JSONSerialization.data(withJSONObject: record, options: [.sortedKeys]).write(to: output, options: .withoutOverwriting)
                    print("companion-complete: \(output.path)")
                    exit(0)
                } catch { fputs("offscreen companion failed: \(error)\n", stderr); exit(2) }
            }
            RunLoop.main.run()
            return
        }
        let delegate = WorkloadApp()
        delegate.options = options
        let app = NSApplication.shared
        app.setActivationPolicy(.regular)
        app.delegate = delegate
        withExtendedLifetime(delegate) { app.run() }
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        Task { @MainActor in await startCapture() }
    }

    private func startCapture() async {
        output = options.output
        measuredFrames = options.frames
        admission = CaptureAdmission(warmupTarget: warmupFrames, measuredTarget: measuredFrames)
        guard (100...100_000).contains(measuredFrames),
              !FileManager.default.fileExists(atPath: output.path) else {
            fputs("refusing invalid frame count or existing output\n", stderr); exit(2)
        }
        do {
            assets = try await options.prepareAssets()
            let renderer = try MetalRenderer(configuration: options.configuration)
            self.renderer = renderer
            renderer.collectsDetailedStats = true
            renderer.rasterSampleCount = 4
            let capture = PresentationCapture(limit: admission.tickLimit)
            self.capture = capture
            let lightTilingCapture = LightTilingCapture(limit: admission.tickLimit)
            self.lightTilingCapture = lightTilingCapture
            renderer.lightTilingHandler = { lightTilingCapture.append($0) }
            statistics.reserveCapacity(admission.tickLimit)
            renderer.statisticsHandler = { [weak self] stats in
                guard let self, !self.finished else { return }
                guard self.statistics[stats.frameIndex] != nil || self.statistics.count < self.admission.tickLimit else {
                    self.statisticsOverflow += 1
                    return
                }
                self.statistics[stats.frameIndex] = FrameStatsRow(stats)
                self.fixture?.observe(stats)
            }
            fixture = try options.makeFixture(renderer: renderer, assets: assets)
            content = try fixture!.contentDescriptor()
            guard let screen = NSScreen.main else { finish(reason: "no-screen"); return }
            maximumFPS = screen.maximumFramesPerSecond
            if let id = screen.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber,
               let mode = CGDisplayCopyDisplayMode(CGDirectDisplayID(id.uint32Value)) {
                modeRefreshHz = mode.refreshRate
            }
            let size = NSSize(width: 2560 / screen.backingScaleFactor, height: 1440 / screen.backingScaleFactor)
            let window = NSWindow(contentRect: NSRect(origin: .zero, size: size),
                styleMask: [.titled, .closable], backing: .buffered, defer: false, screen: screen)
            window.title = "Atomic \(options.workload.rawValue) — \(options.profileID)"
            window.isReleasedWhenClosed = false
            let view = MTKView(frame: NSRect(origin: .zero, size: size), device: renderer.device)
            view.autoResizeDrawable = false
            view.drawableSize = CGSize(width: 2560, height: 1440)
            view.preferredFramesPerSecond = options.preferredFPS
            // Bound presentation latency for lower-rate captures; the renderer's duration policy
            // paces actual display while a two-drawable pool limits queued finished frames.
            // This is host policy, not a mutation of other applications' layers.
            if options.preferredFPS < maximumFPS {
                (view.layer as? CAMetalLayer)?.maximumDrawableCount = 2
            }
            view.isPaused = true
            try renderer.attachTo(view: view)
            renderer.updateDrawableSize(to: view.drawableSize)
            view.delegate = self
            window.contentView = view
            if let fixture, fixture.hudText != nil {
                installHUD(in: view, fixture: fixture)
            }
            window.center()
            window.makeKeyAndOrderFront(nil)
            NSApp.activate()
            // Activation is cooperative: a capture launched from a background shell is not activated,
            // and its window would stay behind the active app (occluded, never presenting). Order it
            // in front anyway; this takes no key focus and injects no input.
            window.orderFrontRegardless()
            self.window = window
            self.view = view
            settings = ["drawableWidth": Int(view.drawableSize.width), "drawableHeight": Int(view.drawableSize.height),
                "sampleCount": view.sampleCount, "preferredFramesPerSecond": view.preferredFramesPerSecond,
                "maximumDrawableCount": (view.layer as? CAMetalLayer)?.maximumDrawableCount ?? 0,
                "maximumFramesPerSecond": maximumFPS, "modeRefreshHz": modeRefreshHz,
                "displaySyncEnabled": (view.layer as? CAMetalLayer)?.displaySyncEnabled ?? false,
                "asyncWorker": renderer.usesAsyncRenderWorker,
                "rasterResolutionScale": renderer.rasterResolutionScale,
                "renderMode": renderer.renderMode.rawValue, "device": renderer.device.name,
                "backingScaleFactor": screen.backingScaleFactor,
                "configurationDescription": String(reflecting: options.configuration),
                "overrides": ["atmosphere": renderer.atmosphere.isEnabled, "pointShadowBudget": renderer.shadowSettings.maxPointShadowLights, "shadowsEnabled": renderer.shadowSettings.isEnabled, "detailedStats": true]]
            frames.reserveCapacity(admission.tickLimit)
            timeout = Timer.scheduledTimer(withTimeInterval: 300, repeats: false) { [weak self] _ in
                Task { @MainActor in self?.finish(reason: "capture-timeout") }
            }
            captureStartedAt = CACurrentMediaTime()
            progressWatchdog = CaptureProgressWatchdog(startedAt: captureStartedAt)
            progressTimeout = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in
                Task { @MainActor in
                    guard let self, !self.finishing else { return }
                    let now = CACurrentMediaTime()
                    let visible = self.window?.isVisible == true
                    let unoccluded = self.window?.occlusionState.contains(.visible) == true
                    let hasScreen = self.window?.screen != nil
                    let presented = self.capture?.state.withLock { $0.validTimestampCount } ?? 0
                    self.windowObservation = ["elapsedSeconds": now - self.captureStartedAt,
                        "isVisible": visible, "occlusionVisible": unoccluded, "hasScreen": hasScreen,
                        "applicationActive": NSApp.isActive, "validPresentationCount": presented]
                    if let reason = self.progressWatchdog?.failure(now: now,
                        windowVisible: visible && unoccluded && hasScreen,
                        latestDrawTime: self.frames.last?.startTime, validPresentationCount: presented) {
                        self.finish(reason: reason)
                    }
                }
            }
            view.isPaused = false
        } catch {
            finish(reason: "setup-failed: \(error)")
        }
    }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
        renderer?.updateDrawableSize(to: size)
    }

    func draw(in view: MTKView) {
        guard !finishing, let renderer, let fixture, let capture else { return }
        guard let tick = admission.admit() else {
            finishing = true
            view.isPaused = true
            // Drain asynchronous GPU and presentation callbacks without blocking the main actor.
            Task { @MainActor [weak self] in
                try? await Task.sleep(for: .seconds(3))
                guard let self else { return }
                self.finish(reason: self.admission.isComplete ? "capture-complete" : "request-limit")
            }
            return
        }
        let start = CACurrentMediaTime()
        fixture.advance(tick: tick, measuredFrame: admission.measuredCompleted, measuredFrames: measuredFrames, renderer: renderer)
        frames.append(FrameRow(tick: tick, startTime: start))
        // Capture the host request identity at submission, including requests later coalesced.
        // Renderer frame indices alone cannot identify a host tick which submitted no drawable.
        renderer.presentationHandler = { sample in capture.append(sample, tick: tick) }
        renderer.render(scene: fixture.scene, cameraOverride: fixture.camera) { [weak self] outcome in
            guard let self, !self.finished else { return }
            self.frames[tick].completionTime = CACurrentMediaTime()
            switch outcome {
            case .presented: self.frames[tick].outcome = "gpu-completed"
            case .coalesced: self.frames[tick].outcome = "coalesced"
            case .skipped: self.frames[tick].outcome = "skipped"
            case .failed(let error): self.frames[tick].outcome = "failed: \(error)"
            }
            self.admission.complete(tick: tick, rendered: outcome == .presented)
        }
        frames[tick].submissionSeconds = CACurrentMediaTime() - start
        if tick.isMultiple(of: 120) {
            memory.append(MemoryRow(tick: tick, physicalFootprintBytes: MemoryRow.footprint(),
                                    deviceAllocatedBytes: renderer.device.currentAllocatedSize))
        }
    }

    /// A fixture-provided text HUD over the top-left of the view, refreshed four times per second.
    /// AppKit text, not renderer overlay geometry, so it adds no frame-path work to the measurement.
    private func installHUD(in view: NSView, fixture: any WorkloadFixture) {
        let label = NSTextField(labelWithAttributedString: fixture.hudText ?? NSAttributedString())
        label.translatesAutoresizingMaskIntoConstraints = false
        label.wantsLayer = true
        label.layer?.backgroundColor = NSColor(white: 0, alpha: 0.55).cgColor
        label.layer?.cornerRadius = 6
        view.addSubview(label)
        NSLayoutConstraint.activate([
            label.leadingAnchor.constraint(equalTo: view.leadingAnchor, constant: 12),
            label.topAnchor.constraint(equalTo: view.topAnchor, constant: 12),
        ])
        hudTimer = Timer.scheduledTimer(withTimeInterval: 0.25, repeats: true) { [weak self, weak label] _ in
            Task { @MainActor in
                guard let self, !self.finishing, let text = self.fixture?.hudText else { return }
                label?.attributedStringValue = text
            }
        }
    }

    private func finish(reason: String) {
        guard !finished else { return }
        finished = true
        finishing = true
        timeout?.invalidate()
        progressTimeout?.invalidate()
        hudTimer?.invalidate()
        view?.isPaused = true
        renderer?.presentationHandler = nil
        renderer?.lightTilingHandler = nil
        renderer?.statisticsHandler = nil
        do {
            let encodedFrames = try JSONSerialization.jsonObject(with: JSONEncoder().encode(frames))
            let encodedMemory = try JSONSerialization.jsonObject(with: JSONEncoder().encode(memory))
            let encodedStatistics = try JSONSerialization.jsonObject(with: JSONEncoder().encode(
                statistics.values.sorted { $0.statsFrameIndex < $1.statsFrameIndex }))
            let presentation = capture?.state.withLock { $0 } ?? PresentationCapture.State()
            let encodedPresentation = try JSONSerialization.jsonObject(with: JSONEncoder().encode(presentation.rows))
            let tiling = lightTilingCapture?.state.withLock { $0 } ?? LightTilingCapture.State()
            let encodedTiling = try JSONSerialization.jsonObject(with: JSONEncoder().encode(tiling.rows))
            var record: [String: Any] = ["schema": "atomic.native-workload@1", "workload": options.workload.rawValue,
                "profile": options.profileID, "content": content,
                "termination": reason, "warmupFrames": warmupFrames, "measuredFrames": measuredFrames,
                "measuredBeginTick": admission.measuredBeginTick.map { $0 as Any } ?? NSNull(),
                "completedMeasuredFrames": admission.measuredCompleted,
                "settings": settings, "windowObservation": windowObservation,
                "frames": encodedFrames, "presentations": encodedPresentation,
                "statistics": encodedStatistics, "statisticsOverflow": statisticsOverflow,
                "lightTiling": encodedTiling, "lightTilingOverflow": tiling.overflow,
                "presentationOverflow": presentation.overflow, "memory": encodedMemory,
                "os": ProcessInfo.processInfo.operatingSystemVersionString,
                "uniqueRendererGPUAccounting": "unavailable; deviceAllocatedBytes is a device-wide observation",
                "allocationEvents": "unavailable; requires allocation trace",
                "lifecycleCycles": 0]
            for (key, value) in fixture?.captureSummary ?? [:] { record[key] = value }
            if let diagnostics = renderer?.shadowDiagnostics {
                record["latestShadowDiagnostics"] = ["pointActive": diagnostics.pointShadowActiveCount,
                    "pointRequested": diagnostics.pointShadowRequestedCount, "spotActive": diagnostics.spotShadowActiveCount,
                    "spotRequested": diagnostics.spotShadowRequestedCount]
            }
            let data = try JSONSerialization.data(withJSONObject: record, options: [.sortedKeys])
            try data.write(to: output, options: .withoutOverwriting)
            print("\(reason): \(frames.count) ticks, \(presentation.rows.count) presentation callbacks; \(output.path)")
        } catch {
            fputs("capture write failed: \(error)\n", stderr)
            exit(2)
        }
        Task { @MainActor in
            await CaptureFollowUp.run(nativeTermination: reason) {
                if let renderer, let fixture {
                    do { try await VisualEvidence.capture(fixture: fixture, renderer: renderer, output: output) }
                    catch { fputs("companion visual capture failed: \(error)\n", stderr) }
                }
                fixture = nil
                if let renderer {
                    do { try await LifecycleEvidence.capture(renderer: renderer, output: output) {
                            try options.makeFixture(renderer: renderer, assets: assets)
                        } }
                    catch { fputs("lifecycle capture failed: \(error)\n", stderr) }
                }
            } teardown: {
                renderer?.teardown()
                window?.orderOut(nil)
                NSApp.terminate(nil)
            }
        }
    }
}
