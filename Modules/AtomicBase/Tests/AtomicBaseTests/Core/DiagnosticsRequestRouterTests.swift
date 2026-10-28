import XCTest
@testable import AtomicBase

final class DiagnosticsRequestRouterTests: XCTestCase {
    @MainActor
    private func makeScene() -> Scene {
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
        return scene
    }

    @MainActor
    private func source(scene: Scene, graph: RenderGraphInspectionSnapshot? = nil) -> DiagnosticsCaptureSource {
        DiagnosticsCaptureSource(
            scene: { scene },
            camera: { scene.firstNode(named: "Camera") },
            captureRenderGraph: { graph }
        )
    }

    @MainActor
    private func json(_ data: Data) throws -> [String: Any] {
        try XCTUnwrap(try JSONSerialization.jsonObject(with: data) as? [String: Any])
    }

    @MainActor
    func testInspectWorldAuthoringMarksSourceAttached() async throws {
        let scene = makeScene()
        let request = Data(#"{"op":"inspect-world","world":"authoring","has":"camera"}"#.utf8)
        let response = try json(await DiagnosticsRequestRouter.handle(request, source: source(scene: scene)))

        XCTAssertEqual(response["schema"] as? String, "atomic.world-inspection")
        XCTAssertEqual((response["capture"] as? [String: Any])?["source"] as? String, "attached")
        let entities = try XCTUnwrap(response["entities"] as? [[String: Any]])
        XCTAssertEqual(entities.first?["name"] as? String, "Camera") // --has camera filter applied
    }

    @MainActor
    func testInspectWorldRenderCapturesFrameSnapshot() async throws {
        let scene = makeScene()
        let request = Data(#"{"op":"inspect-world","world":"render"}"#.utf8)
        let response = try json(await DiagnosticsRequestRouter.handle(request, source: source(scene: scene)))

        XCTAssertEqual((response["world"] as? [String: Any])?["kind"] as? String, "render")
        let entities = try XCTUnwrap(response["entities"] as? [[String: Any]])
        XCTAssertTrue(entities.contains { $0["name"] as? String == "Crate" })
    }

    @MainActor
    func testGraphRenderUsesHostCapture() async throws {
        let scene = makeScene()
        let graph = RenderGraphInspectionSnapshot(
            passes: [.init(name: "forward", declarationIndex: 0, executionIndex: 0, disposition: .scheduled, reads: [], writes: ["drawable"], cullReason: nil)],
            resources: [.init(name: "drawable", ownership: "imported", descriptor: nil, firstExecutionIndex: 0, lastExecutionIndex: 0, aliasSlot: nil)],
            edges: [],
            transientSlotCount: 0
        )
        let request = Data(#"{"op":"graph-render"}"#.utf8)
        let response = try json(await DiagnosticsRequestRouter.handle(request, source: source(scene: scene, graph: graph)))

        XCTAssertEqual(response["schema"] as? String, "atomic.render-graph")
        XCTAssertEqual((response["renderer"] as? [String: Any])?["path"] as? String, "liveViewport")
        XCTAssertEqual((response["summary"] as? [String: Any])?["scheduledPassCount"] as? Int, 1)
    }

    @MainActor
    func testErrorsForNoSceneUnknownOpAndBadRequest() async throws {
        let empty = DiagnosticsCaptureSource(scene: { nil }, camera: { nil }, captureRenderGraph: { nil })

        let noScene = try json(await DiagnosticsRequestRouter.handle(Data(#"{"op":"inspect-world"}"#.utf8), source: empty))
        XCTAssertEqual((noScene["error"] as? [String: Any])?["code"] as? String, "noScene")

        let unknown = try json(await DiagnosticsRequestRouter.handle(Data(#"{"op":"frobnicate"}"#.utf8), source: empty))
        XCTAssertEqual((unknown["error"] as? [String: Any])?["code"] as? String, "unknownOp")

        let bad = try json(await DiagnosticsRequestRouter.handle(Data("not json".utf8), source: empty))
        XCTAssertEqual((bad["error"] as? [String: Any])?["code"] as? String, "badRequest")
    }
}
