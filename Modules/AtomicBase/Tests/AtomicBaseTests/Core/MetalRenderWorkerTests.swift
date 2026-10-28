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
            buildsHiZPyramid: true,
            usesHiZVisibilityCulling: true
        ))
        let second = worker.beginFrame(MetalRenderWorker.FrameInput(
            snapshot: snapshot,
            frameSlot: -5,
            buildsHiZPyramid: true,
            usesHiZVisibilityCulling: false
        ))

        assertSendable(first)
        XCTAssertEqual(first.workerFrameIndex, 0)
        XCTAssertEqual(second.workerFrameIndex, 1)
        XCTAssertTrue(first.preparedOnWorkerQueue)
        XCTAssertTrue(second.preparedOnWorkerQueue)
        XCTAssertEqual(first.input.frameSlot, 2)
        XCTAssertEqual(second.input.frameSlot, 0)
        XCTAssertTrue(first.input.buildsHiZPyramid)
        XCTAssertTrue(first.input.usesHiZVisibilityCulling)
        XCTAssertFalse(second.input.usesHiZVisibilityCulling)
        XCTAssertEqual(first.input.snapshot.target.width, 1280)
        XCTAssertEqual(first.input.snapshot.target.height, 720)
        XCTAssertEqual(first.input.snapshot.time, 1.5, accuracy: 0.000_001)
        XCTAssertEqual(first.input.snapshot.visibleItems.first?.nodeName, "Worker Cube")
    }

    @MainActor
    func testFramePlanFreezesGraphAndHiZDecisions() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 90, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addMesh(
            name: "Glass",
            mesh: Primitives.cube(),
            material: BasicMaterial(color: Vector3(0.6, 0.8, 1.0), transmission: 0.5)
        )
        let snapshot = RenderFrameSnapshot.make(scene: scene, camera: camera)
        let worker = MetalRenderWorker(maxFramesInFlight: 3)
        let frame = worker.beginFrame(MetalRenderWorker.FrameInput(
            snapshot: snapshot,
            frameSlot: 1,
            buildsHiZPyramid: true,
            usesHiZVisibilityCulling: true
        ))

        let graphPlan = worker.makeFramePlan(
            for: frame,
            capabilities: MetalRenderWorker.FrameCapabilities(
                postProcessReady: true,
                hasRasterTransparentMainItems: true,
                hasWeightedOITPipeline: true,
                usesMSAA: true
            )
        )

        assertSendable(graphPlan)
        XCTAssertTrue(graphPlan.usesMSAA)
        XCTAssertTrue(graphPlan.sceneColorActive)
        XCTAssertTrue(graphPlan.wantsRefractionSplit)
        XCTAssertTrue(graphPlan.wantsWeightedOIT)
        XCTAssertTrue(graphPlan.runsHiZPyramid)
        XCTAssertTrue(graphPlan.runsHiZVisibility)
        XCTAssertTrue(graphPlan.needsHiZDepthSource)
        XCTAssertTrue(graphPlan.preparedOnWorkerQueue)
    }

    @MainActor
    func testEncodeFrameRunsBodyOffMainThread() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 90, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let snapshot = RenderFrameSnapshot.make(scene: scene, camera: camera)
        let worker = MetalRenderWorker(maxFramesInFlight: 3)
        let frame = worker.beginFrame(MetalRenderWorker.FrameInput(
            snapshot: snapshot,
            frameSlot: 0,
            buildsHiZPyramid: false,
            usesHiZVisibilityCulling: false
        ))
        let plan = worker.makeFramePlan(
            for: frame,
            capabilities: MetalRenderWorker.FrameCapabilities(
                postProcessReady: false,
                hasRasterTransparentMainItems: false,
                hasWeightedOITPipeline: false,
                usesMSAA: false
            )
        )

        let encodedOnMainThread = worker.encodeFrame(for: plan) {
            Thread.isMainThread
        }

        XCTAssertFalse(encodedOnMainThread)
        let absent: Int? = worker.encodeFrame(for: plan) { nil }
        XCTAssertNil(absent, "A nil payload is a published result, not an unfinished job")
        let nested = worker.encodeFrame(for: plan) { worker.encodeFrame(for: plan) { 42 } }
        XCTAssertEqual(nested, 42, "Worker reentry must execute directly without waiting on itself")
    }

    @MainActor
    func testSubmitFrameIfIdleCoalescesWhileWorkerIsBusy() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 90, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let snapshot = RenderFrameSnapshot.make(scene: scene, camera: camera)
        let worker = MetalRenderWorker(maxFramesInFlight: 3)
        let frame = worker.beginFrame(MetalRenderWorker.FrameInput(
            snapshot: snapshot,
            frameSlot: 0,
            buildsHiZPyramid: false,
            usesHiZVisibilityCulling: false
        ))
        let plan = worker.makeFramePlan(
            for: frame,
            capabilities: MetalRenderWorker.FrameCapabilities(
                postProcessReady: false,
                hasRasterTransparentMainItems: false,
                hasWeightedOITPipeline: false,
                usesMSAA: false
            )
        )
        let finished = expectation(description: "async worker frame finished")
        let lock = NSLock()
        var bodyThreadWasMain = true
        var completionThreadWasMain = false
        var completionSawFrameInFlight = false

        let accepted = worker.submitFrameIfIdle(for: plan) {
            lock.lock()
            bodyThreadWasMain = Thread.isMainThread
            lock.unlock()
            Thread.sleep(forTimeInterval: 0.05)
        } completion: {
            lock.lock()
            completionThreadWasMain = Thread.isMainThread
            completionSawFrameInFlight = worker.hasAsyncFrameInFlight
            lock.unlock()
            finished.fulfill()
        }
        let rejected = worker.submitFrameIfIdle(for: plan) {
            XCTFail("coalesced worker frame must not execute")
        } completion: {
            XCTFail("coalesced worker frame must not complete")
        }

        XCTAssertTrue(accepted)
        XCTAssertFalse(rejected)
        XCTAssertTrue(worker.hasAsyncFrameInFlight)
        wait(for: [finished], timeout: 1)
        XCTAssertFalse(worker.hasAsyncFrameInFlight)
        lock.lock()
        let bodyThreadResult = bodyThreadWasMain
        let completionThreadResult = completionThreadWasMain
        let completionInFlightResult = completionSawFrameInFlight
        lock.unlock()
        XCTAssertFalse(bodyThreadResult)
        XCTAssertTrue(completionThreadResult)
        XCTAssertTrue(completionInFlightResult)
    }

    @MainActor
    func testWaitUntilIdleEncodingReturnsAfterSubmittedBodyFinishes() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(
            position: Vector3(0, 0, 5),
            lookAt: Vector3(0, 0, 0),
            fov: 90,
            far: 20
        )
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let snapshot = RenderFrameSnapshot.make(scene: scene, camera: camera)
        let worker = MetalRenderWorker(maxFramesInFlight: 3)
        let frame = worker.beginFrame(MetalRenderWorker.FrameInput(
            snapshot: snapshot,
            frameSlot: 0,
            buildsHiZPyramid: false,
            usesHiZVisibilityCulling: false
        ))
        let plan = worker.makeFramePlan(
            for: frame,
            capabilities: MetalRenderWorker.FrameCapabilities(
                postProcessReady: false,
                hasRasterTransparentMainItems: false,
                hasWeightedOITPipeline: false,
                usesMSAA: false
            )
        )
        let completion = expectation(description: "async completion delivered")
        let lock = NSLock()
        var bodyFinished = false

        XCTAssertTrue(worker.submitFrameIfIdle(for: plan) {
            Thread.sleep(forTimeInterval: 0.05)
            lock.lock()
            bodyFinished = true
            lock.unlock()
        } completion: {
            completion.fulfill()
        })

        worker.waitUntilIdleEncoding()

        lock.lock()
        let didFinishBeforeBarrierReturned = bodyFinished
        lock.unlock()
        XCTAssertTrue(didFinishBeforeBarrierReturned)
        wait(for: [completion], timeout: 1)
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
        XCTAssertTrue(source.contains("serialQueue.async"))
        XCTAssertTrue(source.contains("semaphore.wait()"))
        XCTAssertTrue(source.contains("func encodeFrame<T>(for plan: FramePlan"))
        XCTAssertTrue(source.contains("runOnWorkerQueue(body)"))
        XCTAssertTrue(source.contains("func submitFrameIfIdle("))
        XCTAssertTrue(source.contains("func waitUntilIdleEncoding()"))
        XCTAssertTrue(source.contains("guard !asyncFrameInFlight"))
        XCTAssertTrue(source.contains("defer { didFinishOnMain() }"))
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
