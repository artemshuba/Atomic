import Metal
import XCTest
@testable import AtomicBase

/// Regression coverage for the selection-outline feature-edge cache. A statically selected mesh must
/// extract its feature-edge adjacency once and hit the cache on every subsequent frame; the outline
/// still recomputes when the mesh content, the feature angle, or the selection changes.
final class SelectionWireCacheTests: XCTestCase {
    @MainActor
    private func makeSelectedScene() throws -> (scene: Scene, camera: CameraComponent, node: Node) {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 6), lookAt: Vector3(0, 0, 0), fov: 60, far: 50)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        // A moderately detailed mesh so the O(triangles) extraction is real work, matching the host case.
        let mesh = Primitives.cubeSphere(radius: 1, subdivisions: 24)
        let node = scene.addMesh(name: "Selected", mesh: mesh, position: .zero)
        return (scene, camera, node)
    }

    @MainActor
    private func outlineSettings(for node: Node, featureAngleDegrees: Float = 35) -> RendererObjectOutlineSettings {
        RendererObjectOutlineSettings(
            isEnabled: true,
            targetIDs: [RendererObjectID(node: node)],
            edgeStyle: .featureEdges(featureAngleDegrees: featureAngleDegrees)
        )
    }

    /// A static selection collected twice (two frames, no host mutation) must extract the feature-edge
    /// adjacency exactly once — the second frame is a cache hit. This is the missing regression test:
    /// before the fix, each frame's re-collect handed the preparer a mesh whose cache key differed, so
    /// `makeFeatureEdgeVertices` ran every frame on the main-thread render path.
    @MainActor
    func testStaticSelectionExtractsFeatureEdgesOnce() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let wirePass = MetalSelectionWirePass(device: device)
        let preparer = MetalFrameResourcePreparer(
            resourceCache: MetalResourceCache(device: device),
            selectionWirePass: wirePass
        )

        let (scene, camera, node) = try makeSelectedScene()
        let settings = outlineSettings(for: node)
        // Reuse one collector across frames, exactly like the live render loop (it pools its storage).
        let collector = SceneRenderCollector()

        for _ in 0..<3 {
            // Re-collect a fresh submission + snapshot each frame, as the renderer does — no host edits.
            let submission = collector.collect(scene: scene, camera: camera)
            let snapshot = RenderFrameSnapshot(submission: submission, camera: camera)
            preparer.prepareSelectionWireResources(settings: settings, submission: submission, snapshot: snapshot)
        }

        XCTAssertEqual(
            wirePass.featureEdgeExtractionCount,
            1,
            "A static selection must reuse the cached feature-edge buffers instead of rebuilding adjacency each frame."
        )
    }

    /// A sharp-edged mesh (feature edges present) must also extract once and then hit the cache, so
    /// the fix does not regress the common non-empty case.
    @MainActor
    func testStaticSelectionWithFeatureEdgesExtractsOnce() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let wirePass = MetalSelectionWirePass(device: device)
        let preparer = MetalFrameResourcePreparer(
            resourceCache: MetalResourceCache(device: device),
            selectionWirePass: wirePass
        )

        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 6), lookAt: Vector3(0, 0, 0), fov: 60, far: 50)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        // A cube has sharp 90° creases, so the feature-edge extraction returns a non-empty buffer.
        let node = scene.addMesh(name: "Selected", mesh: Primitives.cube(size: 1), position: .zero)
        let settings = outlineSettings(for: node)
        let collector = SceneRenderCollector()

        for _ in 0..<3 {
            let submission = collector.collect(scene: scene, camera: camera)
            let snapshot = RenderFrameSnapshot(submission: submission, camera: camera)
            preparer.prepareSelectionWireResources(settings: settings, submission: submission, snapshot: snapshot)
        }

        XCTAssertEqual(
            wirePass.featureEdgeExtractionCount,
            1,
            "A static selection with feature edges must extract once and then hit the cache."
        )
    }

    /// A `.silhouette` selection must perform NO feature-edge extraction at all — the outline is a
    /// screen-space contour over the selection mask, so the O(triangles) adjacency build never runs.
    /// This is the performance win: `.silhouette` is strictly cheaper than `.featureEdges`.
    /// Uses the same sharp-edged mesh as ``testStaticSelectionWithFeatureEdgesExtractsOnce`` (which
    /// extracts once), so the difference is purely the style, not the geometry.
    @MainActor
    func testSilhouetteSelectionNeverExtractsFeatureEdges() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let wirePass = MetalSelectionWirePass(device: device)
        let preparer = MetalFrameResourcePreparer(
            resourceCache: MetalResourceCache(device: device),
            selectionWirePass: wirePass
        )

        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 6), lookAt: Vector3(0, 0, 0), fov: 60, far: 50)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        // A cube has sharp creases, so `.featureEdges` would extract; `.silhouette` must not.
        let node = scene.addMesh(name: "Selected", mesh: Primitives.cube(size: 1), position: .zero)
        let settings = RendererObjectOutlineSettings(
            isEnabled: true,
            targetIDs: [RendererObjectID(node: node)],
            outlineStyle: .silhouette
        )
        XCTAssertNil(settings.edgeStyle, "`.silhouette` resolves to no feature-edge overlay.")
        let collector = SceneRenderCollector()

        for _ in 0..<5 {
            let submission = collector.collect(scene: scene, camera: camera)
            let snapshot = RenderFrameSnapshot(submission: submission, camera: camera)
            preparer.prepareSelectionWireResources(settings: settings, submission: submission, snapshot: snapshot)
        }

        XCTAssertEqual(
            wirePass.featureEdgeExtractionCount,
            0,
            "A `.silhouette` selection must never extract feature edges — the contour comes from the mask."
        )
    }

    /// Mutating the mesh in place (host live-resize) bumps `contentVersion`, so the outline must
    /// recompute — the cache entry for the old version is stale.
    @MainActor
    func testMeshContentChangeInvalidatesCache() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let wirePass = MetalSelectionWirePass(device: device)
        let preparer = MetalFrameResourcePreparer(
            resourceCache: MetalResourceCache(device: device),
            selectionWirePass: wirePass
        )

        let (scene, camera, node) = try makeSelectedScene()
        let meshComponent = try XCTUnwrap(node.getComponent(MeshComponent.self))
        let settings = outlineSettings(for: node)
        let collector = SceneRenderCollector()

        func prepareFrame() {
            let submission = collector.collect(scene: scene, camera: camera)
            let snapshot = RenderFrameSnapshot(submission: submission, camera: camera)
            preparer.prepareSelectionWireResources(settings: settings, submission: submission, snapshot: snapshot)
        }

        prepareFrame()
        prepareFrame()
        XCTAssertEqual(wirePass.featureEdgeExtractionCount, 1)

        // In-place vertex edit bumps contentVersion; the outline geometry changed, so recompute is required.
        var mutated = meshComponent.mesh
        mutated.vertices[0].position = mutated.vertices[0].position + Vector3(0.5, 0.5, 0.5)
        meshComponent.mesh = mutated

        prepareFrame()
        prepareFrame()
        XCTAssertEqual(
            wirePass.featureEdgeExtractionCount,
            2,
            "A mesh content change (contentVersion bump) must recompute the feature-edge buffers once."
        )
    }

    /// Changing the feature angle changes the cache key, so the outline must recompute.
    @MainActor
    func testFeatureAngleChangeInvalidatesCache() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let wirePass = MetalSelectionWirePass(device: device)
        let preparer = MetalFrameResourcePreparer(
            resourceCache: MetalResourceCache(device: device),
            selectionWirePass: wirePass
        )

        let (scene, camera, node) = try makeSelectedScene()
        let collector = SceneRenderCollector()

        func prepareFrame(featureAngleDegrees: Float) {
            let submission = collector.collect(scene: scene, camera: camera)
            let snapshot = RenderFrameSnapshot(submission: submission, camera: camera)
            preparer.prepareSelectionWireResources(
                settings: outlineSettings(for: node, featureAngleDegrees: featureAngleDegrees),
                submission: submission,
                snapshot: snapshot
            )
        }

        prepareFrame(featureAngleDegrees: 35)
        prepareFrame(featureAngleDegrees: 35)
        XCTAssertEqual(wirePass.featureEdgeExtractionCount, 1)

        prepareFrame(featureAngleDegrees: 60)
        prepareFrame(featureAngleDegrees: 60)
        XCTAssertEqual(
            wirePass.featureEdgeExtractionCount,
            2,
            "A feature-angle change must recompute the feature-edge buffers once for the new angle."
        )
    }
}
