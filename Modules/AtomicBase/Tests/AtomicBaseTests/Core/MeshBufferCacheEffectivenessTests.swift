import Metal
import XCTest
@testable import AtomicBase

/// Behavioral cache-hit + invalidation coverage for the mesh-buffer GPU cache (``MetalResourceCache``),
/// the `RendererStats.meshUploadCount` / `meshCacheHitCount` / `meshCacheMissCount` counters, and the
/// `MetalFrameResourcePreparer` upload-request path that feeds them.
///
/// A mesh uploaded to the GPU once must be reused on every subsequent frame with unchanged content —
/// re-uploading a static mesh's vertex/index buffers each frame is expensive and invisible to output
/// (identical pixels). These tests run two prepares/uploads with unchanged input and assert the upload
/// runs exactly once (`meshUploadCount == 0` on frame 2, hit count rising), plus invalidation when the
/// mesh content version bumps.
final class MeshBufferCacheEffectivenessTests: XCTestCase {
    @MainActor
    private func makeScene() throws -> (scene: Scene, camera: CameraComponent, node: Node) {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 6), lookAt: Vector3(0, 0, 0), fov: 60, far: 50)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let mesh = Primitives.cubeSphere(radius: 1, subdivisions: 12)
        let node = scene.addMesh(name: "Static", mesh: mesh, position: .zero)
        return (scene, camera, node)
    }

    /// Runs one frame's visible-mesh preparation + upload and returns the frame's stats delta. Mirrors
    /// the live loop: `prepareVisibleMeshes` records hits/misses and builds upload requests for misses,
    /// then `uploadBuffers` performs the actual GPU upload (bumping `meshUploadCount`).
    @MainActor
    private func runFrame(
        preparer: MetalFrameResourcePreparer,
        resourceCache: MetalResourceCache,
        collector: SceneRenderCollector,
        scene: Scene,
        camera: CameraComponent
    ) -> RendererStats {
        var stats = RendererStats()
        let submission = collector.collect(scene: scene, camera: camera)
        let snapshot = RenderFrameSnapshot(submission: submission, camera: camera)
        var requestedKeys = Set<RenderMeshResourceKey>()
        let requests = preparer.prepareVisibleMeshes(
            submission: submission,
            snapshot: snapshot,
            culledObjectIDs: nil,
            requestedKeys: &requestedKeys,
            stats: &stats
        )
        resourceCache.uploadBuffers(for: requests, stats: &stats)
        return stats
    }

    /// A static mesh uploads its GPU buffers on the first frame, then hits the cache with zero uploads
    /// on every later frame. A silent 100%-miss (the bug class) would show `meshUploadCount > 0` here.
    @MainActor
    func testStaticMeshUploadsOnceThenHits() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let resourceCache = MetalResourceCache(device: device)
        let preparer = MetalFrameResourcePreparer(
            resourceCache: resourceCache,
            selectionWirePass: MetalSelectionWirePass(device: device)
        )
        let (scene, camera, _) = try makeScene()
        let collector = SceneRenderCollector()

        let frame1 = runFrame(preparer: preparer, resourceCache: resourceCache, collector: collector, scene: scene, camera: camera)
        XCTAssertEqual(frame1.meshCacheMissCount, 1, "First frame must miss the empty cache.")
        XCTAssertEqual(frame1.meshUploadCount, 1, "First frame must upload the mesh's GPU buffers once.")

        let frame2 = runFrame(preparer: preparer, resourceCache: resourceCache, collector: collector, scene: scene, camera: camera)
        XCTAssertEqual(frame2.meshCacheHitCount, 1, "Second frame with unchanged content must hit the cache.")
        XCTAssertEqual(
            frame2.meshUploadCount,
            0,
            "A static mesh must reuse its cached GPU buffers instead of re-uploading every frame."
        )
        XCTAssertEqual(frame2.meshCacheMissCount, 0)
    }

    /// Mutating the mesh in place (host live-edit) bumps `contentVersion`, invalidating the cache entry,
    /// so exactly one re-upload happens — and then the new content hits again.
    @MainActor
    func testMeshContentChangeReuploadsOnce() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let resourceCache = MetalResourceCache(device: device)
        let preparer = MetalFrameResourcePreparer(
            resourceCache: resourceCache,
            selectionWirePass: MetalSelectionWirePass(device: device)
        )
        let (scene, camera, node) = try makeScene()
        let meshComponent = try XCTUnwrap(node.getComponent(MeshComponent.self))
        let collector = SceneRenderCollector()

        _ = runFrame(preparer: preparer, resourceCache: resourceCache, collector: collector, scene: scene, camera: camera)
        let settled = runFrame(preparer: preparer, resourceCache: resourceCache, collector: collector, scene: scene, camera: camera)
        XCTAssertEqual(settled.meshUploadCount, 0)

        var mutated = meshComponent.mesh
        mutated.vertices[0].position = mutated.vertices[0].position + Vector3(0.5, 0, 0)
        meshComponent.mesh = mutated

        let afterEdit = runFrame(preparer: preparer, resourceCache: resourceCache, collector: collector, scene: scene, camera: camera)
        XCTAssertEqual(
            afterEdit.meshUploadCount,
            1,
            "A mesh content change (contentVersion bump) must re-upload the GPU buffers exactly once."
        )

        let afterSettle = runFrame(preparer: preparer, resourceCache: resourceCache, collector: collector, scene: scene, camera: camera)
        XCTAssertEqual(afterSettle.meshUploadCount, 0, "The new content must hit the cache once uploaded.")
    }
}
