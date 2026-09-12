import AtomicBase
import Foundation

/// Measured still-render counters. These do not claim total allocator traffic or native cadence.
@MainActor
enum CounterEvidence {
    struct Row: Codable {
        let step: String
        let kind: String
        let frame: Int
        let stats: FrameStatsRow
    }
    struct Record: Encodable {
        let schema = "atomic.workload-counters@1"
        let allocationScope = "forward-draw-and-particle-buffers"
        let unmeasured = ["total CPU allocation traffic", "other Metal resource allocations", "unique physical GPU ownership"]
        let rows: [Row]
    }

    static func capture(fixture: any WorkloadFixture, renderer: MetalRenderer, output: URL) async throws {
        let record = try await measure(fixture: fixture, renderer: renderer)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(record).write(to: output.deletingPathExtension().appendingPathExtension("counters.json"),
                                          options: .withoutOverwriting)
    }

    static func measure(fixture: any WorkloadFixture, renderer: MetalRenderer,
                        size: CGSize = CGSize(width: 2560, height: 1440)) async throws -> Record {
        renderer.collectsDetailedStats = true
        func render() async throws -> FrameStatsRow {
            guard await renderer.renderImage(scene: fixture.scene, camera: fixture.camera, size: size,
                options: RenderImageOptions(includesPostProcessing: true,
                    honorsReducedResolutionMaterials: true, collectStats: true, shaderTimeOverride: 0)) != nil,
                  renderer.lastOffscreenRasterStats.didRenderFrame else { throw CocoaError(.coderInvalidValue) }
            return FrameStatsRow(renderer.lastOffscreenRasterStats)
        }
        // Warm every registered state (including alternate animation textures) before measuring.
        for step in fixture.visualSteps {
            fixture.prepareVisual(step, renderer: renderer)
            _ = try await render()
        }
        var rows: [Row] = []
        for step in fixture.visualSteps {
            fixture.prepareVisual(step, renderer: renderer)
            rows.append(Row(step: step.name, kind: "changed", frame: step.frame, stats: try await render()))
            // No host mutation here: reuploads or buffer growth on this frame are real regressions.
            rows.append(Row(step: step.name, kind: "warm", frame: step.frame, stats: try await render()))
        }
        return Record(rows: rows)
    }
}
