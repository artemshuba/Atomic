import XCTest
@testable import AtomicBase

final class RenderGraphCaptureTests: XCTestCase {
    @MainActor
    func testArmedCaptureProducesInspectionSnapshotFromRealFrame() async throws {
        let renderer: MetalRenderer
        do {
            renderer = try MetalRenderer()
        } catch {
            throw XCTSkip("no Metal renderer available: \(error)")
        }

        let scene = Scene()
        let cameraNode = Node(name: "Camera")
        let camera = CameraComponent()
        cameraNode.addComponent(camera)
        cameraNode.position = Vector3(0, 0, 5)
        camera.setAspect(width: 320, height: 240)
        scene.root.addChild(cameraNode)
        let cube = Node(name: "Crate")
        cube.addComponent(MeshComponent(mesh: Primitives.cube(size: 1)))
        scene.root.addChild(cube)

        // Unarmed: no capture.
        _ = await renderer.renderAccumulatedImage(scene: scene, camera: cameraNode, size: CGSize(width: 320, height: 240), frames: 1)
        XCTAssertNil(renderer.takeRenderGraphInspection(), "no capture without arming")

        // Armed: one real compiled frame graph is captured.
        renderer.armRenderGraphInspectionCapture()
        _ = await renderer.renderAccumulatedImage(scene: scene, camera: cameraNode, size: CGSize(width: 320, height: 240), frames: 1)
        let snapshot = try XCTUnwrap(renderer.takeRenderGraphInspection(), "armed capture should produce a snapshot")

        XCTAssertFalse(snapshot.passes.isEmpty, "a real frame graph has passes")
        XCTAssertTrue(snapshot.passes.contains { $0.disposition == .scheduled }, "at least one pass is scheduled")

        // Feature decisions were captured from the frame's real gate booleans (all four features).
        let features = Set(snapshot.featureDecisions.map(\.feature))
        XCTAssertTrue(features.isSuperset(of: ["temporalAntiAliasing", "hdrSceneColorOrdering", "screenSpaceGlobalIllumination", "screenSpaceReflections"]))
        for decision in snapshot.featureDecisions where !decision.enabled {
            XCTAssertNotEqual(decision.reason, .enabled, "a disabled feature carries a real reason")
        }

        // Transient memory was accounted from the real pixel formats (physical <= logical, aliasing >= 0).
        let memory = try XCTUnwrap(snapshot.memory)
        XCTAssertTrue(memory.availability == "available" || memory.availability == "partial")
        XCTAssertGreaterThan(memory.logicalTransientBytes, 0)
        XCTAssertLessThanOrEqual(memory.physicalTransientBytes, memory.logicalTransientBytes)
        XCTAssertGreaterThanOrEqual(memory.aliasingSavedBytes, 0)

        // The capture is one-shot: reading clears it.
        XCTAssertNil(renderer.takeRenderGraphInspection())

        // It formats to a well-formed atomic.render-graph payload.
        let payload = RenderGraphInspector.inspect(snapshot, state: "completed", backend: "metal", path: "offscreenRaster", viewport: (320, 240))
        XCTAssertEqual(payload["schema"] as? String, "atomic.render-graph")
        let rendererBlock = try XCTUnwrap(payload["renderer"] as? [String: Any])
        XCTAssertEqual(rendererBlock["path"] as? String, "offscreenRaster")
        let summary = try XCTUnwrap(payload["summary"] as? [String: Any])
        XCTAssertGreaterThan(try XCTUnwrap(summary["scheduledPassCount"] as? Int), 0)
    }
}
