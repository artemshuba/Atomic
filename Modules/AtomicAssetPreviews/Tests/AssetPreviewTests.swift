import AtomicAssets
import AtomicBase
import AppKit
import XCTest
@testable import AtomicAssetPreviews

final class AssetPreviewTests: XCTestCase {
    @MainActor
    func testEffectsAutoplayPauseAndReplacementReleaseOldSimulation() async throws {
        let session = AssetPreviewSession()
        defer { session.close() }
        await session.update(.recipe(try AssetRecipe(ParticleEmitter()).encoded()))
        XCTAssertNil(session.error)
        XCTAssertTrue(session.hasEffects)
        XCTAssertTrue(session.isAnimationPlaying)
        weak let emitter = session.content?.children.first?.getComponent(ParticleEmitterComponent.self)
        XCTAssertNotNil(emitter)
        session.isAnimationPlaying = false
        XCTAssertEqual(emitter?.isSimulationPaused, true)
        await session.update(.recipe(Data("bad recipe".utf8)))
        XCTAssertTrue(session.hasEffects)
        XCTAssertEqual(emitter?.isSimulationPaused, true)
        await session.update(.recipe(try AssetRecipe(Box(width: 1, height: 1, depth: 1)).encoded()))
        XCTAssertFalse(session.hasEffects)
        // Scene's cached update/render indices may retain detached components until their next refresh.
        session.runtime?.renderLoop.scene?.update(1 / 60)
        XCTAssertNil(emitter)
        session.close()
        XCTAssertFalse(session.hasEffects)
    }

    @MainActor
    func testPreviewDragWorksWithoutAKeyWindowAndGeometryUpdatesPreserveCamera() async throws {
        let session = AssetPreviewSession()
        defer { session.close() }
        await session.update(.recipe(try AssetRecipe(Box(width: 2, height: 1, depth: 1)).encoded()))
        let camera = try XCTUnwrap(session.runtime?.renderLoop.scene?.activeCamera)
        let orbit = try XCTUnwrap(camera.getComponent(OrbitCameraControllerComponent.self))
        var expectedRig = orbit.rig
        let capture = PreviewNavigationNSView(frame: NSRect(x: 0, y: 0, width: 640, height: 480))
        capture.session = session
        XCTAssertNil(capture.window) // The preview must not require a key app window.
        let start = NSPoint(x: 100, y: 100)
        let end = NSPoint(x: 140, y: 100)
        func event(_ type: NSEvent.EventType, at point: NSPoint) throws -> NSEvent {
            try XCTUnwrap(NSEvent.mouseEvent(with: type, location: point, modifierFlags: [], timestamp: 0,
                windowNumber: 0, context: nil, eventNumber: 0, clickCount: 1, pressure: 1))
        }
        capture.mouseDown(with: try event(.leftMouseDown, at: start))
        capture.mouseDragged(with: try event(.leftMouseDragged, at: end))
        capture.mouseUp(with: try event(.leftMouseUp, at: end))
        expectedRig.orbit(mouseDelta: Vector2(40, 0))
        XCTAssertEqual(orbit.rig.yaw, expectedRig.yaw, accuracy: 0.0001)
        XCTAssertEqual(camera.position.x, expectedRig.cameraPosition.x, accuracy: 0.0001)
        let position = camera.position
        await session.update(.recipe(try AssetRecipe(Box(width: 5, height: 2, depth: 1)).encoded()))
        XCTAssertTrue(session.runtime?.renderLoop.scene?.activeCamera === camera)
        XCTAssertEqual(camera.position, position)
    }

    @MainActor
    func testNativeMaterializationChangesGeometryAndRetainsLastGoodResultOnError() async throws {
        let session = AssetPreviewSession()
        defer { session.close() }
        let first = try AssetRecipe(Box(width: 2, height: 1, depth: 3).offset(x: 4)).encoded()
        await session.update(.recipe(first))
        XCTAssertNil(session.error)
        let original = try XCTUnwrap(session.content)
        let bounds = try XCTUnwrap(AssetPreviewSession.bounds(of: original))
        XCTAssertEqual(bounds.center.x, 4, accuracy: 0.001)
        XCTAssertEqual(bounds.max.x - bounds.min.x, 2, accuracy: 0.001)
        let runtime = session.runtime
        let second = try AssetRecipe(Box(width: 5, height: 1, depth: 3)).encoded()
        await session.update(.recipe(second))
        let updated = try XCTUnwrap(session.content)
        XCTAssertTrue(session.runtime === runtime)
        XCTAssertNil(original.parent)
        XCTAssertEqual(try XCTUnwrap(AssetPreviewSession.bounds(of: updated)).max.x, 2.5, accuracy: 0.001)
        await session.update(.recipe(Data("invalid JSON".utf8)))
        XCTAssertNotNil(session.error)
        XCTAssertTrue(session.content === updated)
        await session.update(.recipe(first))
        XCTAssertNil(session.error)
        XCTAssertEqual(try XCTUnwrap(AssetPreviewSession.bounds(of: XCTUnwrap(session.content))).center.x, 4, accuracy: 0.001)
    }

    @MainActor
    func testCloseRejectsInFlightLoadAndCanReopen() async throws {
        var pending: CheckedContinuation<[SceneNodeAsset], Never>?
        let session = AssetPreviewSession { _ in
            await withCheckedContinuation { pending = $0 }
        }
        let task = Task { await session.update(.recipe(Data())) }
        while pending == nil { await Task.yield() }
        weak let runtime = session.runtime
        session.close()
        pending?.resume(returning: [])
        await task.value
        XCTAssertNil(session.runtime)
        XCTAssertNil(runtime)
        XCTAssertNil(session.content)
        XCTAssertFalse(session.isLoading)
        pending = nil
        let next = Task { await session.update(.recipe(Data())) }
        while pending == nil { await Task.yield() }
        pending?.resume(returning: [])
        await next.value
        XCTAssertNotNil(session.runtime)
        XCTAssertNotNil(session.content)
        session.close()
    }

    @MainActor
    func testOlderLoadCannotOverwriteANewerResult() async throws {
        var pending: CheckedContinuation<[SceneNodeAsset], Never>?
        let session = AssetPreviewSession { data in
            if data.isEmpty { return await withCheckedContinuation { pending = $0 } }
            return []
        }
        defer { session.close() }
        let old = Task { await session.update(.recipe(Data())) }
        while pending == nil { await Task.yield() }
        await session.update(.recipe(Data([1])))
        let newest = try XCTUnwrap(session.content)
        pending?.resume(returning: [])
        await old.value
        XCTAssertTrue(session.content === newest)
    }
}
