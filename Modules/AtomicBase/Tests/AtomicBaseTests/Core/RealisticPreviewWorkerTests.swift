import XCTest
@testable import AtomicBase

final class RealisticPreviewWorkerTests: XCTestCase {
    @MainActor
    func testWorkerPublishesCompletedFrameFromBackgroundRequest() throws {
        let worker = RealisticPreviewWorker(renderer: testRenderer())
        let snapshot = try previewSnapshot(color: Vector3(0.8, 0.8, 0.8))

        let key = worker.request(snapshot: snapshot, requestedWidth: 128, requestedHeight: 128)
        let frame = try waitForFrame(worker: worker, key: key)

        XCTAssertEqual(frame.key, key)
        XCTAssertEqual(frame.image.width, 64)
        XCTAssertEqual(frame.image.height, 64)
        XCTAssertEqual(frame.attributes.count, frame.image.width * frame.image.height)
        XCTAssertTrue(frame.attributes.contains { $0.hitDistance > 0 })
        XCTAssertEqual(frame.sampleCount, 1)
    }

    @MainActor
    func testWorkerAccumulatesAnotherSampleForRepeatedMatchingRequest() throws {
        let worker = RealisticPreviewWorker(renderer: testRenderer())
        let snapshot = try previewSnapshot(color: Vector3(0.8, 0.8, 0.8))

        let key = worker.request(snapshot: snapshot, requestedWidth: 128, requestedHeight: 128)
        _ = try waitForFrame(worker: worker, key: key, minimumSampleCount: 1)
        let repeatedKey = worker.request(snapshot: snapshot, requestedWidth: 128, requestedHeight: 128)
        let frame = try waitForFrame(worker: worker, key: repeatedKey, minimumSampleCount: 2)

        XCTAssertEqual(repeatedKey, key)
        XCTAssertEqual(frame.sampleCount, 2)
    }

    @MainActor
    func testWorkerPublishesOnlyLatestRequestedFrame() throws {
        let worker = RealisticPreviewWorker(renderer: testRenderer())
        let firstSnapshot = try previewSnapshot(color: Vector3(1, 0, 0))
        let latestSnapshot = try previewSnapshot(color: Vector3(0, 1, 0))

        let firstKey = worker.request(snapshot: firstSnapshot, requestedWidth: 128, requestedHeight: 128)
        let latestKey = worker.request(snapshot: latestSnapshot, requestedWidth: 128, requestedHeight: 128)
        let latestFrame = try waitForFrame(worker: worker, key: latestKey)

        XCTAssertNil(worker.completedFrame(for: firstKey))
        XCTAssertEqual(latestFrame.key, latestKey)
    }

    @MainActor
    func testWorkerRequestKeyTracksViewTransform() throws {
        let worker = RealisticPreviewWorker(renderer: testRenderer())
        let snapshot = try previewSnapshot(color: Vector3(0.8, 0.8, 0.8))

        let baseKey = worker.request(
            snapshot: snapshot,
            requestedWidth: 128,
            requestedHeight: 128,
            exposure: 0,
            toneMappingMode: .none
        )
        let exposedKey = worker.request(
            snapshot: snapshot,
            requestedWidth: 128,
            requestedHeight: 128,
            exposure: 1,
            toneMappingMode: .none
        )
        let toneMappedKey = worker.request(
            snapshot: snapshot,
            requestedWidth: 128,
            requestedHeight: 128,
            exposure: 0,
            toneMappingMode: .acesApproximation
        )

        XCTAssertNotEqual(baseKey, exposedKey)
        XCTAssertNotEqual(baseKey, toneMappedKey)
    }

    @MainActor
    func testWorkerResetDropsCompletedFrame() throws {
        let worker = RealisticPreviewWorker(renderer: testRenderer())
        let snapshot = try previewSnapshot(color: Vector3(0.8, 0.8, 0.8))

        let key = worker.request(snapshot: snapshot, requestedWidth: 128, requestedHeight: 128)
        _ = try waitForFrame(worker: worker, key: key)
        worker.reset()

        XCTAssertNil(worker.completedFrame(for: key))
    }

    private func testRenderer() -> FirstHitPreviewRenderer {
        FirstHitPreviewRenderer(
            maximumDimension: 64,
            directionalLightAngularRadiusRadians: 0,
            indirectDiffuseBounceIntensity: 0
        )
    }

    @MainActor
    private func previewSnapshot(color: Vector3) throws -> SceneRenderSnapshot {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear),
            ambientLight: .zero
        ))
        let cameraNode = scene.addCamera(position: Vector3(0, 3, 4), lookAt: .zero, fov: 45, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addLight(
            type: .point,
            color: Vector3(1, 1, 1),
            intensity: 8,
            range: 10,
            position: Vector3(0, 3, -4)
        )
        scene.addMesh(
            name: "Preview Floor",
            mesh: Primitives.plane(width: 4, depth: 4),
            material: BasicMaterial(color: color, colorEncoding: .linear, specularStrength: 0.4, roughness: 0.35)
        )
        return SceneRenderSnapshot.make(scene: scene, camera: camera)
    }

    private func waitForFrame(
        worker: RealisticPreviewWorker,
        key: RealisticPreviewRequestKey,
        minimumSampleCount: Int = 1,
        timeout: TimeInterval = 3,
        file: StaticString = #filePath,
        line: UInt = #line
    ) throws -> RealisticPreviewWorker.CompletedFrame {
        let deadline = Date().addingTimeInterval(timeout)
        while Date() < deadline {
            if let frame = worker.completedFrame(for: key), frame.sampleCount >= minimumSampleCount {
                return frame
            }
            Thread.sleep(forTimeInterval: 0.01)
        }
        XCTFail("Timed out waiting for realistic preview frame", file: file, line: line)
        throw NSError(domain: "RealisticPreviewWorkerTests", code: 1)
    }
}
