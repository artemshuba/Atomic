import AppKit
import AtomicBase
import Foundation

struct WorkloadVisualStep {
    let name: String
    let frame: Int
    var originShift: Int? = nil
}

/// Workload-specific content stays in this executable; the engine sees ordinary scenes/materials.
@MainActor
protocol WorkloadFixture: AnyObject {
    var scene: Scene { get }
    var camera: Node { get }
    var visualSteps: [WorkloadVisualStep] { get }
    var continuityPair: (String, String) { get }
    var captureSummary: [String: Any] { get }
    func advance(tick: Int, measuredFrame: Int, measuredFrames: Int, renderer: MetalRenderer)
    func prepareVisual(_ step: WorkloadVisualStep, renderer: MetalRenderer)
    func editForLifecycle(cycle: Int, renderer: MetalRenderer)
    func contentDescriptor() throws -> [String: Any]
    /// Receives every published native-window stats row (the renderer's statistics handler).
    func observe(_ stats: RendererStats)
    /// Optional window HUD text, refreshed a few times per second while the native capture runs.
    var hudText: NSAttributedString? { get }
}

extension WorkloadFixture {
    func observe(_ stats: RendererStats) {}
    var hudText: NSAttributedString? { nil }
}

extension PlanetaryFixture: WorkloadFixture {
    var visualSteps: [WorkloadVisualStep] {
        [WorkloadVisualStep(name: "overview", frame: 0, originShift: 0),
         WorkloadVisualStep(name: "focus", frame: 2499, originShift: 0),
         WorkloadVisualStep(name: "focus-rebased", frame: 2499, originShift: 100)]
    }
    var continuityPair: (String, String) { ("focus", "focus-rebased") }
    var captureSummary: [String: Any] {
        ["originShiftCount": originShiftCount, "maximumRebaseErrorKM": maximumRebaseError]
    }
    func advance(tick: Int, measuredFrame: Int, measuredFrames: Int, renderer: MetalRenderer) {
        update(measuredFrame: measuredFrame, measuredFrames: measuredFrames, renderer: renderer)
    }
    func prepareVisual(_ step: WorkloadVisualStep, renderer: MetalRenderer) {
        update(measuredFrame: step.frame, measuredFrames: 10_000, renderer: renderer, absoluteShiftOverride: step.originShift)
    }
    func editForLifecycle(cycle: Int, renderer: MetalRenderer) {
        update(measuredFrame: 2499, measuredFrames: 10_000, renderer: renderer, absoluteShiftOverride: cycle)
        clouds.scale = Vector3(1.0001, 1.0001, 1.0001)
    }
}
