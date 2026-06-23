import XCTest
@testable import AtomicBase

final class MetalRenderWorkerTests: XCTestCase {
    @MainActor
    func testBeginFrameRecordsSnapshotAndFrameOptions() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 90, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addMesh(name: "Worker Cube", mesh: Primitives.cube(), material: BasicMaterial())
        let target = RenderFrameTargetSnapshot(width: 1280, height: 720, sampleCount: 4)
        let snapshot = RenderFrameSnapshot.make(scene: scene, camera: camera, target: target, time: 1.5)
        let worker = MetalRenderWorker(maxFramesInFlight: 3)

        let first = worker.beginFrame(MetalRenderWorker.FrameInput(
            snapshot: snapshot,
            frameSlot: 2,
            usesRenderGraph: true,
            usesHiZVisibilityCulling: true
        ))
        let second = worker.beginFrame(MetalRenderWorker.FrameInput(
            snapshot: snapshot,
            frameSlot: -5,
            usesRenderGraph: false,
            usesHiZVisibilityCulling: false
        ))

        assertSendable(first)
        XCTAssertEqual(first.workerFrameIndex, 0)
        XCTAssertEqual(second.workerFrameIndex, 1)
        XCTAssertEqual(first.input.frameSlot, 2)
        XCTAssertEqual(second.input.frameSlot, 0)
        XCTAssertTrue(first.input.usesRenderGraph)
        XCTAssertTrue(first.input.usesHiZVisibilityCulling)
        XCTAssertFalse(second.input.usesRenderGraph)
        XCTAssertFalse(second.input.usesHiZVisibilityCulling)
        XCTAssertEqual(first.input.snapshot.target.width, 1280)
        XCTAssertEqual(first.input.snapshot.target.height, 720)
        XCTAssertEqual(first.input.snapshot.time, 1.5, accuracy: 0.000_001)
        XCTAssertEqual(first.input.snapshot.visibleItems.first?.nodeName, "Worker Cube")
    }

    func testWorkerSourceAvoidsUIAndLiveSceneContracts() throws {
        let source = try String(contentsOf: metalRenderWorkerSourceURL(), encoding: .utf8)

        XCTAssertFalse(source.contains("import AppKit"))
        XCTAssertFalse(source.contains("import SwiftUI"))
        XCTAssertFalse(source.contains("import MetalKit"))
        XCTAssertFalse(source.contains("SceneRenderSubmission"))
        XCTAssertFalse(source.contains("Node)"))
        XCTAssertFalse(source.contains("any Material"))
        XCTAssertTrue(source.contains("RenderFrameSnapshot"))
        XCTAssertTrue(source.contains("DispatchQueue(label: label"))
    }

    private func assertSendable<T: Sendable>(_ value: T) {
        _ = value
    }

    private func metalRenderWorkerSourceURL() -> URL {
        var directory = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
        while directory.lastPathComponent != "AtomicBase" {
            directory.deleteLastPathComponent()
        }
        return directory
            .appendingPathComponent("Sources")
            .appendingPathComponent("Metal")
            .appendingPathComponent("MetalRenderWorker.swift")
    }
}
