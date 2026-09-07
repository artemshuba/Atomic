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

    private static func loadAndEdit(renderer: MetalRenderer, cycle: Int, profile: PlanetaryProfile, assets: PlanetaryAssets?) async throws -> Double {
        let started = CACurrentMediaTime()
        let fixture = try PlanetaryFixture(renderer: renderer, profile: profile, assets: assets)
        let construction = CACurrentMediaTime() - started
        let options = RenderImageOptions(includesPostProcessing: true, honorsReducedResolutionMaterials: true,
                                        collectStats: true, shaderTimeOverride: 0)
        guard await renderer.renderImage(scene: fixture.scene, camera: fixture.camera,
            size: CGSize(width: 2560, height: 1440), options: options) != nil else { throw CocoaError(.coderInvalidValue) }
        fixture.update(measuredFrame: 2499, measuredFrames: 10_000, renderer: renderer, absoluteShiftOverride: cycle)
        fixture.clouds.scale = Vector3(1.0001, 1.0001, 1.0001)
        guard await renderer.renderImage(scene: fixture.scene, camera: fixture.camera,
            size: CGSize(width: 2560, height: 1440), options: options) != nil else { throw CocoaError(.coderInvalidValue) }
        return construction
    }

    static func capture(renderer: MetalRenderer, output: URL, profile: PlanetaryProfile = .minimum, assets: PlanetaryAssets? = nil) async throws {
        let empty = Scene()
        let camera = empty.addCamera(position: .zero)
        var rows: [Row] = []
        rows.reserveCapacity(101)
        // Cycle zero settles the pipeline/driver caches and is the measured return baseline.
        for cycle in 0...100 {
            let started = CACurrentMediaTime()
            let construction = try await loadAndEdit(renderer: renderer, cycle: cycle, profile: profile, assets: assets)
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
                retainedMeshCacheEntries: renderer.stats.meshBufferCacheCount,
                retainedTextureCacheEntries: renderer.stats.textureResourceCacheCount))
        }
        let data = try JSONEncoder().encode(rows)
        try data.write(to: output.deletingPathExtension().appendingPathExtension("lifecycle.json"), options: .withoutOverwriting)
    }
}
