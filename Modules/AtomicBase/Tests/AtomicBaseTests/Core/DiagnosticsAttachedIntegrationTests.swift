import XCTest
@testable import AtomicBase

// End-to-end: a real DiagnosticsEndpoint whose handler is the DiagnosticsRequestRouter over a live
// scene, driven by DiagnosticsClient across the socket — the whole attached stack minus the editor
// and the CLI process. Not @MainActor: the blocking client runs on a background queue while
// wait(for:) spins the main runloop so the endpoint's @MainActor handler can run.
final class DiagnosticsAttachedIntegrationTests: XCTestCase {
    /// Carries the client's response across the background queue / main-thread boundary.
    private final class ResponseBox: @unchecked Sendable {
        var value: Data?
    }

    func testInspectWorldAuthoringOverTheSocket() throws {
        let path = "/tmp/atomic-diag-\(ProcessInfo.processInfo.globallyUniqueString.prefix(8)).sock"
        // XCTest runs on the main thread; build the live scene + source here (no self capture).
        let source = MainActor.assumeIsolated { () -> DiagnosticsCaptureSource in
            let scene = Scene()
            let camera = Node(name: "Camera")
            camera.addComponent(CameraComponent())
            camera.position = Vector3(0, 0, 5)
            scene.root.addChild(camera)
            scene.root.addChild(Node(name: "Ogre"))
            return DiagnosticsCaptureSource(
                scene: { scene },
                camera: { scene.firstNode(named: "Camera") },
                captureRenderGraph: { nil }
            )
        }
        let endpoint = DiagnosticsEndpoint(socketPath: path, token: "tok") { request in
            await DiagnosticsRequestRouter.handle(request, source: source)
        }
        try endpoint.start()
        defer { endpoint.stop() }

        let done = expectation(description: "response")
        let response = ResponseBox()
        DispatchQueue.global().async {
            let request = Data(#"{"op":"inspect-world","world":"authoring","name":"Ogre"}"#.utf8)
            response.value = try? DiagnosticsClient.send(request: request, toSocketPath: path, token: "tok")
            done.fulfill()
        }
        wait(for: [done], timeout: 5)

        let object = try JSONSerialization.jsonObject(with: try XCTUnwrap(response.value)) as? [String: Any]
        XCTAssertEqual(object?["schema"] as? String, "atomic.world-inspection")
        XCTAssertEqual((object?["capture"] as? [String: Any])?["source"] as? String, "attached")
        let entities = try XCTUnwrap(object?["entities"] as? [[String: Any]])
        XCTAssertEqual(entities.first?["name"] as? String, "Ogre")
    }

    func testDiscoveryRoundTrip() throws {
        let path = "/tmp/atomic-disc-\(ProcessInfo.processInfo.globallyUniqueString.prefix(8)).json"
        defer { DiagnosticsEndpointDiscovery.remove(at: path) }
        let descriptor = DiagnosticsEndpointDiscovery.Descriptor(socketPath: "/tmp/x.sock", token: "abc", pid: 1234)
        try DiagnosticsEndpointDiscovery.write(descriptor, to: path)
        XCTAssertEqual(DiagnosticsEndpointDiscovery.read(from: path), descriptor)
    }
}
