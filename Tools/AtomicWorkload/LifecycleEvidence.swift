import AtomicBase
import Foundation
import QuartzCore

/// Offscreen lifecycle phase after native timing has ended. Process footprint and device allocation
/// observations are kept separate from logical cache counts and from unique GPU ownership.
@MainActor
enum LifecycleEvidence {
    struct Row: Codable {
        let cycle: Int
        let constructionSeconds: Double
        let totalSeconds: Double
        let settledFootprintBytes: UInt64?
        let deviceAllocatedBytes: Int
        let retainedMeshCacheEntries: Int
        let retainedTextureCacheEntries: Int
    }

    private static func loadAndEdit(renderer: MetalRenderer, cycle: Int, makeFixture: () throws -> any WorkloadFixture) async throws -> Double {
        let started = CACurrentMediaTime()
        let fixture = try makeFixture()
        let construction = CACurrentMediaTime() - started
        let options = RenderImageOptions(includesPostProcessing: true, honorsReducedResolutionMaterials: true,
                                        collectStats: true, shaderTimeOverride: 0)
        guard await renderer.renderImage(scene: fixture.scene, camera: fixture.camera,
            size: CGSize(width: 2560, height: 1440), options: options) != nil else { throw CocoaError(.coderInvalidValue) }
        fixture.editForLifecycle(cycle: cycle, renderer: renderer)
        guard await renderer.renderImage(scene: fixture.scene, camera: fixture.camera,
            size: CGSize(width: 2560, height: 1440), options: options) != nil else { throw CocoaError(.coderInvalidValue) }
        return construction
    }

    /// Cycles run before the measured baseline, recorded with negative indices rather than dropped.
    ///
    /// `phys_footprint` counts driver-owned graphics memory, not only what this renderer allocates.
    /// In native captures that working set grows once — about 72 MiB, measured in two independent
    /// runs — between the first cycle's sample and the second, and then stops. A cycle-zero baseline
    /// therefore reported one-time process warm-up as growth in all one hundred later cycles, while
    /// `MTLDevice.currentAllocatedSize` stayed byte-identical throughout. Two settled cycles precede
    /// the baseline so the measured range starts at the process's steady state.
    static let warmupCycles = 2

    static func capture(renderer: MetalRenderer, output: URL, makeFixture: () throws -> any WorkloadFixture) async throws {
        let empty = Scene()
        let camera = empty.addCamera(position: .zero)
        var rows: [Row] = []
        rows.reserveCapacity(101 + warmupCycles)
        for cycle in -warmupCycles...100 {
            let started = CACurrentMediaTime()
            // Warm-up repeats cycle zero's edit; only the recorded index is negative.
            let construction = try await loadAndEdit(renderer: renderer, cycle: max(0, cycle), makeFixture: makeFixture)
            renderer.atmosphere.isEnabled = false
            renderer.clearResourceCache()
            guard await renderer.renderImage(scene: empty, camera: camera,
                size: CGSize(width: 2560, height: 1440), options: RenderImageOptions(
                    includesPostProcessing: true, collectStats: true, shaderTimeOverride: 0)) != nil else {
                throw CocoaError(.coderInvalidValue)
            }
            // A run-loop/ARC drain outside timing; avoids counting the just-released image's
            // autoreleased wrappers as retained scene state. Missing footprint samples remain nil.
            try await Task.sleep(for: .milliseconds(30))
            rows.append(Row(cycle: cycle, constructionSeconds: construction,
                totalSeconds: CACurrentMediaTime() - started, settledFootprintBytes: MemoryRow.footprint(),
                deviceAllocatedBytes: renderer.device.currentAllocatedSize,
                retainedMeshCacheEntries: renderer.lastOffscreenRasterStats.meshBufferCacheCount,
                retainedTextureCacheEntries: renderer.lastOffscreenRasterStats.textureResourceCacheCount))
        }
        let data = try JSONEncoder().encode(rows)
        try data.write(to: output.deletingPathExtension().appendingPathExtension("lifecycle.json"), options: .withoutOverwriting)
    }
}
