import AppKit
import AtomicBase
import AtomicStreamGrid
import Foundation

enum StreamingScenario: String, CaseIterable, Sendable {
    /// Today's API: attach/detach by distance on the main actor (the "before" numbers).
    case naive
    /// Prepare each wanted cell off the frame path, attach it once its ticket is prepared.
    case prepared
}

/// The world-streaming referee in a native window.
/// The full-size `streamGrid` is walked along its camera path by the naive driver (or, with scenario
/// `prepared`, the prepared driver on the renderer's background executor, so cells attach a few
/// frames after they are wanted), looping; the overlay colours every cell's bounds by state and the HUD
/// shows the frame-path counters.
///
/// HUD and summary totals attribute each published stats row to the leg that is current when the row
/// arrives, which can be a few frames after the tick that caused it. Exact per-frame attribution is
/// the headless referee test's job (`StreamGridNaiveDriverTests`).
@MainActor
final class StreamingFixture: WorkloadFixture {
    let scenario: StreamingScenario
    let grid: StreamGrid
    /// The naive driver (scenario `naive`); `nil` under `prepared`.
    let driver: NaiveStreamingDriver?
    /// The prepared driver (scenario `prepared`); `nil` under `naive`.
    let preparedDriver: PreparedStreamingDriver?
    let path: StreamGridCameraPath
    var scene: Scene { grid.scene }
    var camera: Node { grid.camera }
    private(set) var record = StreamingRunRecord()
    private(set) var currentLeg: StreamGridLeg = .outbound
    private(set) var lastTick = 0
    private(set) var latestStats = RendererStats()
    private var lastRecordedFrameIndex: UInt64?
    private var overlayRevision = -1

    init(scenario: StreamingScenario, assets: StreamGridAssets, renderer: MetalRenderer) {
        self.scenario = scenario
        grid = StreamGrid(assets: assets)
        switch scenario {
        case .naive:
            driver = NaiveStreamingDriver(grid: grid)
            preparedDriver = nil
        case .prepared:
            driver = nil
            preparedDriver = PreparedStreamingDriver(grid: grid, renderer: renderer)
        }
        path = StreamGridCameraPath(configuration: assets.configuration)
        grid.camera.getComponent(CameraComponent.self)?.aspect = 2560.0 / 1440.0
        advance(tick: 0, measuredFrame: 0, measuredFrames: 10_000, renderer: renderer)
    }

    var visualSteps: [WorkloadVisualStep] {
        [.init(name: "baseline", frame: 0),
         .init(name: "away", frame: path.ticks(of: .teleportAway).lowerBound),
         .init(name: "restored", frame: 0)]
    }
    var continuityPair: (String, String) { ("baseline", "restored") }

    var captureSummary: [String: Any] {
        var summary: [String: Any] = ["scenario": scenario.rawValue, "lastLogicalTick": lastTick,
                                      "pathTicks": path.tickCount, "statsAttribution": "leg-current-at-arrival"]
        if let data = try? JSONEncoder().encode(record.legs.reduce(into: [String: StreamingCounters]()) {
               $0[$1.key.rawValue] = $1.value }),
           let legs = try? JSONSerialization.jsonObject(with: data) {
            summary["legs"] = legs
        }
        return summary
    }

    func advance(tick: Int, measuredFrame: Int, measuredFrames: Int, renderer: MetalRenderer) {
        let sample = path.sample(at: tick)
        path.apply(sample, to: camera)
        if let driver {
            record[sample.leg].record(driver.update(cameraPosition: sample.focus))
        } else if let preparedDriver {
            record[sample.leg].record(preparedDriver.update(cameraPosition: sample.focus).structural)
        }
        currentLeg = sample.leg
        lastTick = tick
        if stateRevision != overlayRevision {
            overlayRevision = stateRevision
            if let driver { renderer.viewportOverlays = StreamGridOverlay.settings(for: driver) }
            if let preparedDriver { renderer.viewportOverlays = StreamGridOverlay.settings(for: preparedDriver) }
        }
    }

    private var stateRevision: Int { driver?.stateRevision ?? preparedDriver?.stateRevision ?? 0 }
    private var states: [StreamGridCellID: StreamCellState] { driver?.states ?? preparedDriver?.states ?? [:] }

    func observe(_ stats: RendererStats) {
        latestStats = stats
        // A live frame publishes its row twice, on CPU submission (GPU outcome pending) and again on
        // GPU completion, with the same counters: count each frame once.
        guard lastRecordedFrameIndex.map({ stats.frameIndex > $0 }) ?? true else { return }
        lastRecordedFrameIndex = stats.frameIndex
        record[currentLeg].record(stats)
    }

    func prepareVisual(_ step: WorkloadVisualStep, renderer: MetalRenderer) {
        advance(tick: step.frame, measuredFrame: step.frame, measuredFrames: 10_000, renderer: renderer)
    }

    func editForLifecycle(cycle: Int, renderer: MetalRenderer) {
        advance(tick: path.ticks(of: .teleportAway).lowerBound, measuredFrame: 0, measuredFrames: 10_000,
                renderer: renderer)
    }

    func contentDescriptor() throws -> [String: Any] {
        let configuration = grid.configuration
        return ["scenario": scenario.rawValue, "cells": configuration.cellCount,
                "meshesPerCell": configuration.meshesPerCell,
                "texturesPerCell": StreamGridConfiguration.texturesPerCell,
                "textureSize": configuration.textureSize, "cellSize": configuration.cellSize,
                "loadRadius": configuration.loadRadius, "pathTicks": path.tickCount,
                "uniqueMeshes": configuration.cellCount * configuration.meshesPerCell,
                "uniqueTextureFiles": configuration.cellCount * StreamGridConfiguration.texturesPerCell,
                "contentSHA256": grid.assets.contentSHA256]
    }

    var hudText: NSAttributedString? {
        let stats = latestStats, run = record.total
        let states = self.states.values
        func count(_ state: StreamCellState) -> Int { states.filter { $0 == state }.count }
        func mebibytes(_ bytes: Int) -> String { String(format: "%.1f MiB", Double(bytes) / 1_048_576) }
        let lines = [
            "Streaming referee — \(scenario.rawValue) driver (\(scenario == .naive ? "S0" : "S1"))",
            "leg \(currentLeg.rawValue)   tick \(lastTick % path.tickCount)/\(path.tickCount)   pass \(lastTick / path.tickCount + 1)",
            "cells   attached \(count(.attached))   preparing \(count(.preparing))   evicted \(count(.evicted))   unloaded \(count(.unloaded))",
            String(format: "frame   sync loads %d (%.1f ms)   upload %@   re-decodes %d   mesh re-uploads %d   index rebuilds %d",
                   stats.synchronousTextureLoadCount, stats.synchronousTextureLoadMilliseconds,
                   mebibytes(stats.framePathUploadByteCount), stats.textureRedecodeCount,
                   stats.meshBufferReuploadCount, stats.indexRebuildCount),
            String(format: "run     sync loads %d (%.0f ms, worst frame %.1f ms)   upload %@   re-decodes %d   rebuilds %d/%d structural ticks",
                   run.synchronousTextureLoads, run.synchronousTextureLoadMilliseconds,
                   run.maxFrameSynchronousTextureLoadMilliseconds, mebibytes(run.framePathUploadBytes),
                   run.textureRedecodes, run.indexRebuilds, run.structuralTicks),
            "resident textures \(mebibytes(stats.textureResourceMemoryByteCount))   meshes \(mebibytes(stats.meshBufferMemoryByteCount))",
            String(format: "off-frame   published %d textures + %d meshes (%@)   rejected %d",
                   stats.preparedTexturePublicationCount, stats.preparedMeshPublicationCount,
                   mebibytes(stats.preparedUploadByteCount), stats.preparedPublicationRejectedCount),
        ]
        let font = NSFont.monospacedSystemFont(ofSize: 12, weight: .regular)
        let text = NSMutableAttributedString(string: lines.joined(separator: "\n") + "\n",
                                             attributes: [.font: font, .foregroundColor: NSColor.white])
        for state in StreamCellState.allCases {
            let color = StreamGridOverlay.color(for: state)
            text.append(NSAttributedString(string: "■ ", attributes: [.font: font, .foregroundColor:
                NSColor(srgbRed: CGFloat(color.x), green: CGFloat(color.y), blue: CGFloat(color.z), alpha: 1)]))
            text.append(NSAttributedString(string: "\(state.rawValue)  ",
                                           attributes: [.font: font, .foregroundColor: NSColor.white]))
        }
        return text
    }
}
