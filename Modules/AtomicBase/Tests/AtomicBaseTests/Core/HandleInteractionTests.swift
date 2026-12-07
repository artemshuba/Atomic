//
//  HandleInteractionTests.swift
//  AtomicBaseTests
//
// Pure-geometry tests for the generic manipulation-handle system:
//  screen-space pick priority + hover, constraint→delta math (signed distance / plane point /
//  signed angle / free translation), transform-bound anchor recompute, default-off parity, and
//  the CPU overlay-geometry emission.
//

import XCTest
import simd
@testable import AtomicBase

@MainActor
final class HandleInteractionTests: XCTestCase {
    private let viewport = Vector2(256, 128)

    /// Camera at (0,0,10) looking toward -Z: the world origin projects to screen center (128, 64).
    private func makeCamera() throws -> (viewProjection: Matrix4x4, position: Vector3) {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 10), lookAt: .zero, fov: 90, far: 100)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        return (camera.projectionMatrix * camera.viewMatrix, cameraNode.worldPosition)
    }

    // MARK: - Anchor recompute

    func testWorldAnchorReturnsFixedPoint() {
        let handle = Handle(id: 1, worldPosition: Vector3(3, -2, 5))
        XCTAssertEqual(handle.worldPosition, Vector3(3, -2, 5))
    }

    func testTransformBoundAnchorTracksTheMatrix() {
        // A translate-by-(10,0,0) world matrix with a local offset of (0,1,0) → world (10,1,0).
        let translated = Matrix4x4.translation(Vector3(10, 0, 0))
        let handle = Handle(id: 2, anchor: .transform(matrix: translated, localOffset: Vector3(0, 1, 0)))
        let p = handle.worldPosition
        XCTAssertEqual(p.x, 10, accuracy: 1e-5)
        XCTAssertEqual(p.y, 1, accuracy: 1e-5)
        XCTAssertEqual(p.z, 0, accuracy: 1e-5)

        // Moving the transform moves the handle with no other change (host doesn't push a new position).
        let moved = Matrix4x4.translation(Vector3(10, 5, 0))
        let handle2 = Handle(id: 2, anchor: .transform(matrix: moved, localOffset: Vector3(0, 1, 0)))
        XCTAssertEqual(handle2.worldPosition.y, 6, accuracy: 1e-5)
    }

    // MARK: - Picking + hover

    func testPickReturnsHandleUnderCursor() throws {
        let camera = try makeCamera()
        // A handle at the origin projects to screen center.
        let set = HandleSet(handles: [Handle(id: 7, worldPosition: .zero, screenSize: 20)])
        let hit = HandlePicker.pick(
            in: set,
            at: Vector2(128, 64),
            viewProjectionMatrix: camera.viewProjection,
            viewportSize: viewport
        )
        XCTAssertEqual(hit?.id, 7)
        XCTAssertEqual(hit?.distanceInPixels ?? .nan, 0, accuracy: 1)
    }

    func testPickMissesWhenCursorIsOutsideRadius() throws {
        let camera = try makeCamera()
        let set = HandleSet(handles: [Handle(id: 7, worldPosition: .zero, screenSize: 12)])
        // Far from screen center → outside the ~10px hit radius.
        let hit = HandlePicker.pick(
            in: set,
            at: Vector2(200, 100),
            viewProjectionMatrix: camera.viewProjection,
            viewportSize: viewport
        )
        XCTAssertNil(hit)
    }

    func testPickTopmostWinsOnOverlap() throws {
        let camera = try makeCamera()
        // Two handles at the same projected point; the later one (id 2) is drawn on top and must win.
        let set = HandleSet(handles: [
            Handle(id: 1, worldPosition: .zero, screenSize: 30),
            Handle(id: 2, worldPosition: .zero, screenSize: 30)
        ])
        let hit = HandlePicker.pick(
            in: set,
            at: Vector2(128, 64),
            viewProjectionMatrix: camera.viewProjection,
            viewportSize: viewport
        )
        XCTAssertEqual(hit?.id, 2)
    }

    func testDisabledOrEmptySetPicksNothing() throws {
        let camera = try makeCamera()
        let disabled = HandleSet(isEnabled: false, handles: [Handle(id: 1, worldPosition: .zero)])
        XCTAssertNil(HandlePicker.pick(in: disabled, at: Vector2(128, 64), viewProjectionMatrix: camera.viewProjection, viewportSize: viewport))
        let empty = HandleSet(handles: [])
        XCTAssertNil(HandlePicker.pick(in: empty, at: Vector2(128, 64), viewProjectionMatrix: camera.viewProjection, viewportSize: viewport))
    }

    func testPickSkipsHandleBehindCamera() throws {
        let camera = try makeCamera()
        // z = 20 is behind the camera (which sits at z = 10 looking toward -Z).
        let set = HandleSet(handles: [Handle(id: 9, worldPosition: Vector3(0, 0, 20), screenSize: 40)])
        let hit = HandlePicker.pick(
            in: set,
            at: Vector2(128, 64),
            viewProjectionMatrix: camera.viewProjection,
            viewportSize: viewport
        )
        XCTAssertNil(hit)
    }

    // MARK: - Constraint → delta math (via the controller)

    func testAlongAxisReportsSignedDistanceStartingAtZero() throws {
        let camera = try makeCamera()
        var controller = HandleInteractionController()
        let handle = Handle(id: 1, worldPosition: .zero, constraint: .alongAxis(Vector3(1, 0, 0)))

        // Begin at screen center (over the anchor) → the reported distance is measured from here.
        controller.begin(
            handle: handle,
            at: Vector2(128, 64),
            viewProjectionMatrix: camera.viewProjection,
            cameraPosition: camera.position,
            viewportSize: viewport
        )

        // Drag to the right → positive distance along +X.
        let right = controller.update(
            at: Vector2(200, 64),
            viewProjectionMatrix: camera.viewProjection,
            cameraPosition: camera.position,
            viewportSize: viewport
        )
        guard case let .alongAxis(distance, axis)? = right else {
            return XCTFail("expected .alongAxis delta, got \(String(describing: right))")
        }
        XCTAssertGreaterThan(distance, 0, "dragging right must report positive distance along +X")
        XCTAssertEqual(axis, Vector3(1, 0, 0))

        // Drag left of center → negative distance.
        let left = controller.update(
            at: Vector2(56, 64),
            viewProjectionMatrix: camera.viewProjection,
            cameraPosition: camera.position,
            viewportSize: viewport
        )
        guard case let .alongAxis(leftDistance, _)? = left else {
            return XCTFail("expected .alongAxis delta")
        }
        XCTAssertLessThan(leftDistance, 0, "dragging left must report negative distance")
    }

    func testOnPlaneReportsWorldPointOnThePlane() throws {
        let camera = try makeCamera()
        var controller = HandleInteractionController()
        // Plane through origin with normal +Z (the XY plane the camera faces).
        let handle = Handle(id: 1, worldPosition: .zero, constraint: .onPlane(normal: Vector3(0, 0, 1)))
        controller.begin(
            handle: handle,
            at: Vector2(128, 64),
            viewProjectionMatrix: camera.viewProjection,
            cameraPosition: camera.position,
            viewportSize: viewport
        )
        let delta = controller.update(
            at: Vector2(200, 40),
            viewProjectionMatrix: camera.viewProjection,
            cameraPosition: camera.position,
            viewportSize: viewport
        )
        guard case let .onPlane(point, normal)? = delta else {
            return XCTFail("expected .onPlane delta, got \(String(describing: delta))")
        }
        // The solved point lies on the z = 0 plane.
        XCTAssertEqual(point.z, 0, accuracy: 1e-3)
        XCTAssertEqual(normal, Vector3(0, 0, 1))
        // Cursor moved right + up → world +X, +Y (screen-y is down, so up-in-screen = +Y in world).
        XCTAssertGreaterThan(point.x, 0)
        XCTAssertGreaterThan(point.y, 0)
    }

    func testAroundAxisReportsSignedAngleStartingAtZero() throws {
        let camera = try makeCamera()
        var controller = HandleInteractionController()
        // Rotate about +Z (axis facing the camera): angle measured in the XY plane.
        let handle = Handle(id: 1, worldPosition: .zero, constraint: .aroundAxis(Vector3(0, 0, 1)))
        // Begin to the right of the anchor (reference angle ~0).
        controller.begin(
            handle: handle,
            at: Vector2(180, 64),
            viewProjectionMatrix: camera.viewProjection,
            cameraPosition: camera.position,
            viewportSize: viewport
        )
        // Move to above the anchor (screen-up = world +Y) → right-handed positive angle about +Z.
        let delta = controller.update(
            at: Vector2(128, 20),
            viewProjectionMatrix: camera.viewProjection,
            cameraPosition: camera.position,
            viewportSize: viewport
        )
        guard case let .aroundAxis(radians, axis)? = delta else {
            return XCTFail("expected .aroundAxis delta, got \(String(describing: delta))")
        }
        XCTAssertEqual(axis, Vector3(0, 0, 1))
        XCTAssertGreaterThan(radians, 0, "CCW motion about +Z (facing camera) must be positive")
        XCTAssertLessThan(radians, Float.pi, "a quarter turn stays within (-π, π]")
    }

    func testFreeReportsWorldTranslationFromAnchor() throws {
        let camera = try makeCamera()
        var controller = HandleInteractionController()
        let handle = Handle(id: 1, worldPosition: .zero, constraint: .free)
        controller.begin(
            handle: handle,
            at: Vector2(128, 64),
            viewProjectionMatrix: camera.viewProjection,
            cameraPosition: camera.position,
            viewportSize: viewport
        )
        // Starting delta at the anchor is ~0.
        let start = controller.update(
            at: Vector2(128, 64),
            viewProjectionMatrix: camera.viewProjection,
            cameraPosition: camera.position,
            viewportSize: viewport
        )
        guard case let .free(startTranslation)? = start else {
            return XCTFail("expected .free delta")
        }
        XCTAssertEqual(startTranslation.length(), 0, accuracy: 1e-2)

        // Cursor right+up → world +X, +Y translation (camera faces -Z, so the free plane is XY).
        let moved = controller.update(
            at: Vector2(200, 30),
            viewProjectionMatrix: camera.viewProjection,
            cameraPosition: camera.position,
            viewportSize: viewport
        )
        guard case let .free(translation)? = moved else {
            return XCTFail("expected .free delta")
        }
        XCTAssertGreaterThan(translation.x, 0)
        XCTAssertGreaterThan(translation.y, 0)
        XCTAssertEqual(translation.z, 0, accuracy: 1e-2)
    }

    func testEndAndCancelReturnActiveIDThenGoIdle() throws {
        let camera = try makeCamera()
        var controller = HandleInteractionController()
        let handle = Handle(id: 42, worldPosition: .zero, constraint: .free)
        controller.begin(
            handle: handle,
            at: Vector2(128, 64),
            viewProjectionMatrix: camera.viewProjection,
            cameraPosition: camera.position,
            viewportSize: viewport
        )
        XCTAssertEqual(controller.activeHandleID, 42)
        XCTAssertEqual(controller.end(), 42)
        XCTAssertNil(controller.activeHandleID)
        XCTAssertNil(controller.update(at: Vector2(0, 0), viewProjectionMatrix: camera.viewProjection, cameraPosition: camera.position, viewportSize: viewport))

        controller.begin(
            handle: handle,
            at: Vector2(128, 64),
            viewProjectionMatrix: camera.viewProjection,
            cameraPosition: camera.position,
            viewportSize: viewport
        )
        XCTAssertEqual(controller.cancel(), 42)
        XCTAssertFalse(controller.isDragging)
    }

    // MARK: - Pure static geometry solves

    func testSolveAlongAxisReturnsNilWhenRayParallelToAxis() {
        // A ray traveling along +X can't uniquely project onto the +X axis.
        let ray = Ray(origin: Vector3(0, 5, 0), direction: Vector3(1, 0, 0))
        XCTAssertNil(HandleInteractionController.solveAlongAxis(ray: ray, anchor: .zero, axis: Vector3(1, 0, 0)))
    }

    func testSolveAlongAxisProjectsPerpendicularRayToTheExactPoint() {
        // A ray hitting the point (4,0,0) head-on (traveling -Z) projects to distance 4 along +X.
        let ray = Ray(origin: Vector3(4, 0, 10), direction: Vector3(0, 0, -1))
        let s = HandleInteractionController.solveAlongAxis(ray: ray, anchor: .zero, axis: Vector3(1, 0, 0))
        XCTAssertEqual(try XCTUnwrap(s), 4, accuracy: 1e-4)
    }

    func testSolveOnPlaneReturnsNilWhenRayParallelToPlane() {
        // A ray traveling within the z = 0 plane never meets it at a unique point.
        let ray = Ray(origin: Vector3(0, 0, 0), direction: Vector3(1, 0, 0))
        XCTAssertNil(HandleInteractionController.solveOnPlane(ray: ray, planePoint: .zero, planeNormal: Vector3(0, 0, 1)))
    }

    func testWrapAngleKeepsSmallStepAcrossTheSeam() {
        // 350° - (-10°) naively = 360°; wrapped it is a small step near 0.
        let deg = Float.pi / 180
        let raw = 350 * deg - (-10 * deg)
        XCTAssertEqual(HandleInteractionController.wrapAngle(raw), 0, accuracy: 1e-4)
    }

    // MARK: - HandleSet policy

    func testRenderColorBrightensHoverAndActive() {
        var set = HandleSet(
            handles: [Handle(id: 1, worldPosition: .zero, color: Vector3(0.4, 0.4, 0.4))],
            hoverBrightness: 1.5,
            activeBrightness: 2
        )
        let handle = set.handles[0]
        XCTAssertEqual(set.renderColor(for: handle).x, 0.4, accuracy: 1e-5, "no hover/active → base color")

        set.hoveredID = 1
        XCTAssertEqual(set.renderColor(for: handle).x, 0.6, accuracy: 1e-5, "hover brightens ×1.5")

        set.activeID = 1
        XCTAssertEqual(set.renderColor(for: handle).x, 0.8, accuracy: 1e-5, "active wins over hover ×2")
    }

    func testRenderColorClampsToOne() {
        let set = HandleSet(handles: [Handle(id: 1, worldPosition: .zero, color: Vector3(0.9, 0.9, 0.9))], activeBrightness: 4, activeID: 1)
        XCTAssertEqual(set.renderColor(for: set.handles[0]).x, 1, accuracy: 1e-5)
    }

    // MARK: - Overlay geometry (default-off parity + shape emission)

    func testOverlayGeometryEmptyWhenSetInactive() throws {
        let camera = try makeCamera()
        let projector = ScreenSpaceProjector(viewProjectionMatrix: camera.viewProjection, width: 256, height: 128)
        // Disabled and empty sets both emit nothing → default-off parity (byte-identical to no handles).
        XCTAssertTrue(HandleOverlayGeometry.makeVertices(
            handles: HandleSet(isEnabled: false, handles: [Handle(id: 1, worldPosition: .zero)]),
            projector: projector,
            drawableSize: SIMD2<Float>(256, 128)
        ).isEmpty)
        XCTAssertTrue(HandleOverlayGeometry.makeVertices(
            handles: HandleSet(handles: []),
            projector: projector,
            drawableSize: SIMD2<Float>(256, 128)
        ).isEmpty)
    }

    func testOverlayGeometryEmitsTrianglesForEachShape() throws {
        let camera = try makeCamera()
        let projector = ScreenSpaceProjector(viewProjectionMatrix: camera.viewProjection, width: 256, height: 128)
        for shape in [HandleShape.dot, .ring, .axisArrow(Vector3(1, 0, 0)), .planeQuad(Vector3(0, 0, 1)),
                      .stretchArrow(axis: Vector3(1, 0, 0), amount: 0.5),
                      .turnArrow(pivot: Vector3(0, 0, -1), axis: Vector3(0, 1, 0), amount: 0.5)] {
            let set = HandleSet(handles: [Handle(id: 1, worldPosition: .zero, shape: shape, screenSize: 24)])
            let vertices = HandleOverlayGeometry.makeVertices(
                handles: set,
                projector: projector,
                drawableSize: SIMD2<Float>(256, 128)
            )
            XCTAssertFalse(vertices.isEmpty, "shape \(shape) must emit geometry")
            XCTAssertEqual(vertices.count % 3, 0, "geometry is whole triangles")
        }
    }

    /// A halo rims a dot with dark bands past its edge, drawn under it; a set without one draws as before.
    func testAHaloRimsADotUnderneath() throws {
        let camera = try makeCamera()
        let projector = ScreenSpaceProjector(viewProjectionMatrix: camera.viewProjection, width: 400, height: 400)
        let size = SIMD2<Float>(400, 400)
        let dot = Handle(id: 1, worldPosition: .zero, shape: .dot, screenSize: 20)
        let plain = HandleOverlayGeometry.makeVertices(handles: HandleSet(handles: [dot]), projector: projector,
                                                       drawableSize: size)
        let halo = HandleHalo(color: Vector3(0, 0, 0), alpha: 0.4, width: 3)
        let rimmed = HandleOverlayGeometry.makeVertices(handles: HandleSet(handles: [dot], halo: halo),
                                                        projector: projector, drawableSize: size)
        let xs = rimmed.map(\.position.x)

        XCTAssertEqual(Array(rimmed.suffix(plain.count)).map(\.position), plain.map(\.position), "the dot on top")
        XCTAssertEqual((xs.max()! - xs.min()!) * 200, 26, accuracy: 0.2, "3 px past each side")
        XCTAssertTrue(rimmed.prefix(rimmed.count - plain.count).allSatisfy { $0.color.w > 0 && $0.color.x == 0 })
    }

    /// A halo rims the arrows a dot and a ring stretch into, as it does the dot, under them.
    func testAHaloRimsTheArrowsUnderneath() throws {
        let camera = try makeCamera()
        let projector = ScreenSpaceProjector(viewProjectionMatrix: camera.viewProjection, width: 400, height: 400)
        let size = SIMD2<Float>(400, 400)
        let halo = HandleHalo(color: Vector3(0, 0, 0), alpha: 0.4, width: 3)
        for shape in [HandleShape.stretchArrow(axis: Vector3(1, 0, 0), amount: 1),
                      .turnArrow(pivot: Vector3(0, 0, -1), axis: Vector3(0, 1, 0), amount: 1)] {
            let handle = Handle(id: 1, worldPosition: .zero, shape: shape, screenSize: 20)
            let plain = HandleOverlayGeometry.makeVertices(handles: HandleSet(handles: [handle]), projector: projector,
                                                           drawableSize: size)
            let rimmed = HandleOverlayGeometry.makeVertices(handles: HandleSet(handles: [handle], halo: halo),
                                                            projector: projector, drawableSize: size)
            func extent(_ vertices: [GPUViewportIconVertex]) -> SIMD2<Float> {
                let xs = vertices.map(\.position.x), ys = vertices.map(\.position.y)
                return SIMD2(xs.max()! - xs.min()!, ys.max()! - ys.min()!) * 200
            }

            XCTAssertEqual(Array(rimmed.suffix(plain.count)).map(\.position), plain.map(\.position), "\(shape) on top")
            XCTAssertTrue(rimmed.prefix(rimmed.count - plain.count).allSatisfy { $0.color.x == 0 && $0.color.w > 0 })
            XCTAssertGreaterThan(extent(rimmed).x, extent(plain).x + 4, "\(shape) rimmed along")
            XCTAssertGreaterThan(extent(rimmed).y, extent(plain).y + 4, "\(shape) rimmed across")
        }
    }

    /// A dot stretches along its axis as seen on screen; one seen end on stays a dot.
    func testAStretchedDotIsLongerAlongItsAxis() throws {
        let camera = try makeCamera()
        let projector = ScreenSpaceProjector(viewProjectionMatrix: camera.viewProjection, width: 400, height: 400)
        func extent(_ axis: Vector3, _ amount: Float) -> SIMD2<Float> {
            let handle = Handle(id: 1, worldPosition: .zero, shape: .stretchArrow(axis: axis, amount: amount),
                                screenSize: 20)
            let points = HandleOverlayGeometry.makeVertices(handles: HandleSet(handles: [handle]), projector: projector,
                                                            drawableSize: SIMD2<Float>(400, 400)).map(\.position)
            let xs = points.map(\.x), ys = points.map(\.y)
            return SIMD2(xs.max()! - xs.min()!, ys.max()! - ys.min()!) * 200
        }

        XCTAssertEqual(extent(Vector3(1, 0, 0), 0).x, 20, accuracy: 0.1)
        XCTAssertEqual(extent(Vector3(1, 0, 0), 0).y, 20, accuracy: 0.1)
        let across = extent(Vector3(1, 0, 0), 1), up = extent(Vector3(0, 1, 0), 1), away = extent(Vector3(0, 0, 1), 1)
        XCTAssertEqual(across.x, 30.8, accuracy: 0.1)
        XCTAssertEqual(across.y, 24.8, accuracy: 0.1)
        XCTAssertEqual(up.y, 30.8, accuracy: 0.1)
        XCTAssertEqual(away.x, 20, accuracy: 0.1)
    }

    /// A ring opens along the way it goes round its pivot: wider than it was across the view, and it is a ring at rest.
    func testARingOpensIntoAnArcRoundItsPivot() throws {
        let camera = try makeCamera()
        let projector = ScreenSpaceProjector(viewProjectionMatrix: camera.viewProjection, width: 400, height: 400)
        func extent(_ amount: Float) -> SIMD2<Float> {
            let shape = HandleShape.turnArrow(pivot: Vector3(0, 0, -2), axis: Vector3(0, 1, 0), amount: amount)
            let handle = Handle(id: 1, worldPosition: .zero, shape: shape, screenSize: 20)
            let points = HandleOverlayGeometry.makeVertices(handles: HandleSet(handles: [handle]), projector: projector,
                                                            drawableSize: SIMD2<Float>(400, 400)).map(\.position)
            let xs = points.map(\.x), ys = points.map(\.y)
            return SIMD2(xs.max()! - xs.min()!, ys.max()! - ys.min()!) * 200
        }

        XCTAssertEqual(extent(0).x, 20, accuracy: 0.1)
        XCTAssertEqual(extent(0).y, 20, accuracy: 0.2)
        XCTAssertGreaterThan(extent(1).x, 32)
        XCTAssertLessThan(extent(1).y, 20)
    }

    // MARK: - Coordinator (input-callback layer: capture, hover callback, drag lifecycle)

    func testCoordinatorCapturesDragOnHandleAndSuppressesScenePick() throws {
        let camera = try makeCamera()
        let coordinator = HandleInteractionCoordinator()
        var beganID: Int?
        var lastDelta: HandleDelta?
        coordinator.onDragBegan = { beganID = $0 }
        coordinator.onDragChanged = { _, delta in lastDelta = delta }
        let set = HandleSet(handles: [Handle(id: 5, worldPosition: .zero, screenSize: 24, constraint: .alongAxis(Vector3(1, 0, 0)))])

        // Pointer down on the handle (screen center) → captured (true), suppresses the scene pick/orbit.
        let captured = coordinator.beginDrag(
            in: set,
            at: Vector2(128, 64),
            viewProjectionMatrix: camera.viewProjection,
            cameraPosition: camera.position,
            viewportSize: viewport
        )
        XCTAssertTrue(captured)
        XCTAssertEqual(beganID, 5)
        XCTAssertTrue(coordinator.isDragging)

        coordinator.updateDrag(at: Vector2(200, 64), viewProjectionMatrix: camera.viewProjection, cameraPosition: camera.position, viewportSize: viewport)
        guard case let .alongAxis(distance, _)? = lastDelta else {
            return XCTFail("expected an .alongAxis delta from the coordinator")
        }
        XCTAssertGreaterThan(distance, 0)
    }

    func testCoordinatorDoesNotCaptureDragOffHandle() throws {
        let camera = try makeCamera()
        let coordinator = HandleInteractionCoordinator()
        let set = HandleSet(handles: [Handle(id: 5, worldPosition: .zero, screenSize: 12)])
        // Pointer down far from the handle → not captured (host falls through to its scene pick / orbit).
        let captured = coordinator.beginDrag(
            in: set,
            at: Vector2(240, 120),
            viewProjectionMatrix: camera.viewProjection,
            cameraPosition: camera.position,
            viewportSize: viewport
        )
        XCTAssertFalse(captured)
        XCTAssertFalse(coordinator.isDragging)
    }

    func testCoordinatorHoverFiresOnlyOnChange() throws {
        let camera = try makeCamera()
        let coordinator = HandleInteractionCoordinator()
        var hoverEvents: [Int?] = []
        coordinator.onHover = { hoverEvents.append($0) }
        let set = HandleSet(handles: [Handle(id: 3, worldPosition: .zero, screenSize: 24)])

        // Over the handle → hover 3.
        coordinator.updateHover(in: set, at: Vector2(128, 64), viewProjectionMatrix: camera.viewProjection, viewportSize: viewport)
        // Still over → no repeat.
        coordinator.updateHover(in: set, at: Vector2(129, 64), viewProjectionMatrix: camera.viewProjection, viewportSize: viewport)
        // Off the handle → hover nil.
        coordinator.updateHover(in: set, at: Vector2(240, 120), viewProjectionMatrix: camera.viewProjection, viewportSize: viewport)
        XCTAssertEqual(hoverEvents, [3, nil])
    }

    func testCoordinatorCancelRestoresIdleAndReportsID() throws {
        let camera = try makeCamera()
        let coordinator = HandleInteractionCoordinator()
        var cancelledID: Int?
        coordinator.onDragCancelled = { cancelledID = $0 }
        let set = HandleSet(handles: [Handle(id: 8, worldPosition: .zero, screenSize: 24, constraint: .free)])
        _ = coordinator.beginDrag(in: set, at: Vector2(128, 64), viewProjectionMatrix: camera.viewProjection, cameraPosition: camera.position, viewportSize: viewport)
        XCTAssertTrue(coordinator.cancelDrag())
        XCTAssertEqual(cancelledID, 8)
        XCTAssertFalse(coordinator.isDragging)
        // Cancelling again when idle is a no-op.
        XCTAssertFalse(coordinator.cancelDrag())
    }

    // MARK: - Per-handle alpha (opacity)

    /// The vertex alpha the overlay emits for a single handle (all emitted vertices share one alpha).
    private func overlayAlpha(for handle: Handle, in set: HandleSet) throws -> Float {
        let camera = try makeCamera()
        let projector = ScreenSpaceProjector(viewProjectionMatrix: camera.viewProjection, width: 256, height: 128)
        let vertices = HandleOverlayGeometry.makeVertices(
            handles: set,
            projector: projector,
            drawableSize: SIMD2<Float>(256, 128)
        )
        let alphas = Set(vertices.map { $0.color.w })
        XCTAssertEqual(alphas.count, 1, "a single handle emits one uniform vertex alpha")
        return try XCTUnwrap(alphas.first)
    }

    func testDefaultAlphaMatchesPreviouslyHardcodedValue() throws {
        // A handle built with the current API (no alpha specified) must be byte-identical to the value
        // the geometry builder previously hardcoded (0.95), so no existing overlay changes appearance.
        XCTAssertEqual(Handle.defaultAlpha, 0.95, accuracy: 0)
        let handle = Handle(id: 1, worldPosition: .zero, screenSize: 20)
        XCTAssertEqual(handle.alpha, 0.95, accuracy: 0, "default handle alpha")
        let emitted = try overlayAlpha(for: handle, in: HandleSet(handles: [handle]))
        XCTAssertEqual(emitted, 0.95, accuracy: 0, "emitted vertex alpha is byte-identical to the old 0.95")
    }

    func testCustomAlphaPropagatesToBuiltVertices() throws {
        let handle = Handle(id: 1, worldPosition: .zero, screenSize: 20, alpha: 0.5)
        XCTAssertEqual(handle.alpha, 0.5, accuracy: 0)
        let emitted = try overlayAlpha(for: handle, in: HandleSet(handles: [handle]))
        XCTAssertEqual(emitted, 0.5, accuracy: 0, "a translucent handle emits its own alpha")
    }

    func testAlphaClampsToUnitRange() throws {
        XCTAssertEqual(Handle(id: 1, worldPosition: .zero, alpha: 1.7).alpha, 1, accuracy: 0, "above-range clamps to 1")
        XCTAssertEqual(Handle(id: 1, worldPosition: .zero, alpha: -0.3).alpha, 0, accuracy: 0, "below-range clamps to 0")
        // The setter clamps too.
        var handle = Handle(id: 1, worldPosition: .zero)
        handle.alpha = 2
        XCTAssertEqual(handle.alpha, 1, accuracy: 0, "the setter clamps like the initializer")
        handle.alpha = -1
        XCTAssertEqual(handle.alpha, 0, accuracy: 0)
    }

    func testAlphaIsOrthogonalToBrighteningPolicy() throws {
        // Brightening scales RGB; opacity is independent — a hovered/active handle keeps its own alpha,
        // and the RGB is brightened as before.
        let handle = Handle(id: 1, worldPosition: .zero, screenSize: 20, color: Vector3(0.4, 0.4, 0.4), alpha: 0.5)
        let set = HandleSet(handles: [handle], hoverBrightness: 1.5, activeBrightness: 2, activeID: 1)
        let camera = try makeCamera()
        let projector = ScreenSpaceProjector(viewProjectionMatrix: camera.viewProjection, width: 256, height: 128)
        let vertices = HandleOverlayGeometry.makeVertices(handles: set, projector: projector, drawableSize: SIMD2<Float>(256, 128))
        let vertex = try XCTUnwrap(vertices.first)
        // Alpha untouched by the ×2 active brightening.
        XCTAssertEqual(vertex.color.w, 0.5, accuracy: 1e-6, "active brightening does not change opacity")
        // RGB brightened ×2 (0.4 → 0.8) as the policy dictates.
        XCTAssertEqual(vertex.color.x, 0.8, accuracy: 1e-5, "RGB is still brightened ×2 by the active policy")
    }

    func testDotGeometryStaysConstantScreenSizeAcrossDistance() throws {
        // The same handle at two camera distances must emit the same on-screen extent (constant pixels).
        func dotExtent(cameraZ: Float) throws -> Float {
            let scene = Scene()
            let cameraNode = scene.addCamera(position: Vector3(0, 0, cameraZ), lookAt: .zero, fov: 90, far: 500)
            let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
            let vp = camera.projectionMatrix * camera.viewMatrix
            let projector = ScreenSpaceProjector(viewProjectionMatrix: vp, width: 256, height: 128)
            let set = HandleSet(handles: [Handle(id: 1, worldPosition: .zero, shape: .dot, screenSize: 20)])
            let vertices = HandleOverlayGeometry.makeVertices(handles: set, projector: projector, drawableSize: SIMD2<Float>(256, 128))
            // Convert NDC back to pixel-x extent.
            let xs = vertices.map { ($0.position.x + 1) * 0.5 * 256 }
            return (xs.max() ?? 0) - (xs.min() ?? 0)
        }
        let near = try dotExtent(cameraZ: 10)
        let far = try dotExtent(cameraZ: 100)
        XCTAssertEqual(near, far, accuracy: 0.5, "screen-space dot size is camera-distance-independent")
    }
}
