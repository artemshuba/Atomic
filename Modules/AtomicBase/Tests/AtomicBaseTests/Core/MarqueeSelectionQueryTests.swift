//
//  MarqueeSelectionQueryTests.swift
//  AtomicBaseTests
//

import XCTest
@testable import AtomicBase

@MainActor
final class MarqueeSelectionQueryTests: XCTestCase {

    // MARK: Pure rectangle/bounds intersection

    private func bounds(_ minX: Float, _ minY: Float, _ maxX: Float, _ maxY: Float) -> ScreenSpaceProjector.ProjectedBounds {
        ScreenSpaceProjector.ProjectedBounds(minX: minX, minY: minY, maxX: maxX, maxY: maxY, nearestDepth: 0.5)
    }

    func testRectNormalizesFromAnyDragDirection() {
        let downRight = MarqueeSelectionQuery.Rect(from: Vector2(10, 20), to: Vector2(50, 80))
        let upLeft = MarqueeSelectionQuery.Rect(from: Vector2(50, 80), to: Vector2(10, 20))
        XCTAssertEqual(downRight, upLeft)
        XCTAssertEqual(downRight.minX, 10)
        XCTAssertEqual(downRight.maxX, 50)
        XCTAssertEqual(downRight.minY, 20)
        XCTAssertEqual(downRight.maxY, 80)
        XCTAssertEqual(downRight.width, 40)
        XCTAssertEqual(downRight.height, 60)
    }

    func testOverlappingRectIntersects() {
        let rect = MarqueeSelectionQuery.Rect(minX: 0, minY: 0, maxX: 100, maxY: 100)
        XCTAssertTrue(MarqueeSelectionQuery.rect(rect, intersects: bounds(40, 40, 60, 60)))
    }

    func testDisjointRectDoesNotIntersect() {
        let rect = MarqueeSelectionQuery.Rect(minX: 0, minY: 0, maxX: 50, maxY: 50)
        XCTAssertFalse(MarqueeSelectionQuery.rect(rect, intersects: bounds(60, 60, 80, 80)))
    }

    func testTouchingEdgeCountsAsIntersection() {
        let rect = MarqueeSelectionQuery.Rect(minX: 0, minY: 0, maxX: 50, maxY: 50)
        XCTAssertTrue(MarqueeSelectionQuery.rect(rect, intersects: bounds(50, 50, 70, 70)))
    }

    func testEnclosedBoundsIntersect() {
        let rect = MarqueeSelectionQuery.Rect(minX: 0, minY: 0, maxX: 100, maxY: 100)
        XCTAssertTrue(MarqueeSelectionQuery.rect(rect, intersects: bounds(45, 45, 55, 55)))
    }

    func testRectFullyInsideBoundsIntersects() {
        // A tiny drag inside a large box still selects it (rect ⊂ bounds).
        let rect = MarqueeSelectionQuery.Rect(minX: 45, minY: 45, maxX: 55, maxY: 55)
        XCTAssertTrue(MarqueeSelectionQuery.rect(rect, intersects: bounds(0, 0, 100, 100)))
    }

    // MARK: Enclose (strict box) predicate

    func testEncloseSelectsFullyContainedBounds() {
        let rect = MarqueeSelectionQuery.Rect(minX: 0, minY: 0, maxX: 100, maxY: 100)
        XCTAssertTrue(MarqueeSelectionQuery.rect(rect, fullyContains: bounds(20, 20, 80, 80)))
    }

    func testEncloseRejectsPartiallyOverlappingBounds() {
        // Bounds spill past the rect's right/bottom edges: intersect yes, enclose no.
        let rect = MarqueeSelectionQuery.Rect(minX: 0, minY: 0, maxX: 50, maxY: 50)
        let straddling = bounds(40, 40, 90, 90)
        XCTAssertTrue(MarqueeSelectionQuery.rect(rect, intersects: straddling))
        XCTAssertFalse(MarqueeSelectionQuery.rect(rect, fullyContains: straddling))
    }

    func testEncloseRejectsBoundsLargerThanRect() {
        // A big floor/wall bound that the rect sits *inside* is an intersect hit but never an enclose hit.
        let rect = MarqueeSelectionQuery.Rect(minX: 45, minY: 45, maxX: 55, maxY: 55)
        let large = bounds(0, 0, 100, 100)
        XCTAssertTrue(MarqueeSelectionQuery.rect(rect, intersects: large))
        XCTAssertFalse(MarqueeSelectionQuery.rect(rect, fullyContains: large))
    }

    func testEncloseAcceptsExactlyMatchingBounds() {
        // A box that exactly fills the rect counts (inclusive edges).
        let rect = MarqueeSelectionQuery.Rect(minX: 10, minY: 10, maxX: 60, maxY: 60)
        XCTAssertTrue(MarqueeSelectionQuery.rect(rect, fullyContains: bounds(10, 10, 60, 60)))
    }

    // MARK: Scene traversal

    private func sceneWithCamera() -> (Scene, Node, CameraComponent) {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 10), lookAt: .zero, fov: 90, far: 100)
        let camera = cameraNode.getComponent(CameraComponent.self)!
        return (scene, cameraNode, camera)
    }

    private func addBox(to parent: Node, at position: Vector3, name: String) -> Node {
        let node = Node(name: name)
        node.position = position
        node.addComponent(MeshComponent(mesh: Primitives.cube(size: 1)))
        parent.addChild(node)
        return node
    }

    func testMarqueeSelectsBoxAtScreenCenter() {
        let (scene, _, camera) = sceneWithCamera()
        let box = addBox(to: scene.root, at: .zero, name: "Center")
        let vp = camera.projectionMatrix * camera.viewMatrix

        // A rect covering the whole 256x256 viewport must catch the centered box.
        let rect = MarqueeSelectionQuery.Rect(minX: 0, minY: 0, maxX: 256, maxY: 256)
        let hits = MarqueeSelectionQuery.nodes(
            inRoot: scene.root, rect: rect, viewProjectionMatrix: vp, viewportSize: Vector2(256, 256)
        )
        XCTAssertEqual(hits.map(\.name), [box.name])
    }

    func testMarqueeExcludesBoxOutsideRect() {
        let (scene, _, camera) = sceneWithCamera()
        _ = addBox(to: scene.root, at: .zero, name: "Center")
        let vp = camera.projectionMatrix * camera.viewMatrix

        // A rect confined to the top-left 20x20 px misses the centered box.
        let rect = MarqueeSelectionQuery.Rect(minX: 0, minY: 0, maxX: 20, maxY: 20)
        let hits = MarqueeSelectionQuery.nodes(
            inRoot: scene.root, rect: rect, viewProjectionMatrix: vp, viewportSize: Vector2(256, 256)
        )
        XCTAssertTrue(hits.isEmpty)
    }

    func testMarqueeSkipsHiddenAndNonSelectableNodes() {
        let (scene, _, camera) = sceneWithCamera()
        let visible = addBox(to: scene.root, at: .zero, name: "Visible")
        let hidden = addBox(to: scene.root, at: .zero, name: "Hidden")
        hidden.isVisible = false
        let locked = addBox(to: scene.root, at: .zero, name: "Locked")
        locked.isSelectable = false
        let vp = camera.projectionMatrix * camera.viewMatrix

        let rect = MarqueeSelectionQuery.Rect(minX: 0, minY: 0, maxX: 256, maxY: 256)
        let hits = MarqueeSelectionQuery.nodes(
            inRoot: scene.root, rect: rect, viewProjectionMatrix: vp, viewportSize: Vector2(256, 256)
        )
        XCTAssertEqual(hits.map(\.name), [visible.name])
    }

    func testMarqueeSelectsLightHelperIconAtScreenCenter() {
        let (scene, _, camera) = sceneWithCamera()
        let light = scene.addLight(name: "Key Light", type: .directional, position: .zero)
        let vp = camera.projectionMatrix * camera.viewMatrix

        // Light/camera helpers do not have mesh bounds; marquee hits their projected 32 px icon bounds.
        let rect = MarqueeSelectionQuery.Rect(minX: 124, minY: 124, maxX: 132, maxY: 132)
        let hits = MarqueeSelectionQuery.nodes(
            inRoot: scene.root, rect: rect, viewProjectionMatrix: vp, viewportSize: Vector2(256, 256)
        )
        XCTAssertEqual(hits.map(\.name), [light.name])
    }

    func testMarqueeSkipsHiddenAndNonSelectableLightHelperIcons() {
        let (scene, _, camera) = sceneWithCamera()
        let hidden = scene.addLight(name: "Hidden Light", type: .directional, position: .zero)
        hidden.isVisible = false
        let locked = scene.addLight(name: "Locked Light", type: .directional, position: .zero)
        locked.isSelectable = false
        let vp = camera.projectionMatrix * camera.viewMatrix

        let rect = MarqueeSelectionQuery.Rect(minX: 0, minY: 0, maxX: 256, maxY: 256)
        let hits = MarqueeSelectionQuery.nodes(
            inRoot: scene.root, rect: rect, viewProjectionMatrix: vp, viewportSize: Vector2(256, 256)
        )
        XCTAssertTrue(hits.isEmpty)
    }

    func testMarqueeReturnsMultipleHitsInDocumentOrder() {
        let (scene, _, camera) = sceneWithCamera()
        let a = addBox(to: scene.root, at: Vector3(-1.5, 0, 0), name: "A")
        let b = addBox(to: scene.root, at: Vector3(1.5, 0, 0), name: "B")
        let vp = camera.projectionMatrix * camera.viewMatrix

        let rect = MarqueeSelectionQuery.Rect(minX: 0, minY: 0, maxX: 256, maxY: 256)
        let hits = MarqueeSelectionQuery.nodes(
            inRoot: scene.root, rect: rect, viewProjectionMatrix: vp, viewportSize: Vector2(256, 256)
        )
        XCTAssertEqual(hits.map(\.name), [a.name, b.name])
    }

    /// A "floor" whose projected footprint is bigger than the viewport rect drawn over the small box, so
    /// the rect can enclose the box while only partially overlapping the floor. Sized to stay in front of
    /// the near plane for the shared 256×256 / z=10 camera.
    private func addLargeFloor(to parent: Node, name: String) -> Node {
        let floor = Node(name: name)
        floor.addComponent(MeshComponent(mesh: Primitives.cube(size: 8)))
        parent.addChild(floor)
        return floor
    }

    /// The rect tightly enclosing `node`'s projected bounds (inset by `inset` px so it fully contains it).
    private func tightRect(
        for node: Node,
        camera: CameraComponent,
        viewportSize: Vector2,
        inset: Float = -2
    ) throws -> MarqueeSelectionQuery.Rect {
        let projector = ScreenSpaceProjector(
            viewProjectionMatrix: camera.projectionMatrix * camera.viewMatrix,
            width: Int(viewportSize.x),
            height: Int(viewportSize.y)
        )
        let worldBounds = try XCTUnwrap(node.getComponent(MeshComponent.self)?.worldBounds)
        let projected = try XCTUnwrap(projector.projectBounds(worldBounds))
        return MarqueeSelectionQuery.Rect(
            minX: projected.minX + inset,
            minY: projected.minY + inset,
            maxX: projected.maxX - inset,
            maxY: projected.maxY - inset
        )
    }

    func testEncloseModeExcludesBackgroundBoundsIntersectModeIncludesThem() throws {
        let (scene, _, camera) = sceneWithCamera()
        let floor = addLargeFloor(to: scene.root, name: "Floor")
        let box = addBox(to: scene.root, at: .zero, name: "Box")
        let vp = camera.projectionMatrix * camera.viewMatrix
        let viewportSize = Vector2(256, 256)

        // A rect that fully encloses the small box but only partially overlaps the larger floor behind it.
        let rect = try tightRect(for: box, camera: camera, viewportSize: viewportSize)

        let intersectHits = MarqueeSelectionQuery.nodes(
            inRoot: scene.root, rect: rect, viewProjectionMatrix: vp, viewportSize: viewportSize,
            mode: .intersect
        )
        // Intersect (default): the big floor is caught too because the rect overlaps its bounds.
        XCTAssertTrue(intersectHits.contains { $0.name == floor.name })
        XCTAssertTrue(intersectHits.contains { $0.name == box.name })

        let encloseHits = MarqueeSelectionQuery.nodes(
            inRoot: scene.root, rect: rect, viewProjectionMatrix: vp, viewportSize: viewportSize,
            mode: .enclose
        )
        // Enclose (strict): only the fully-contained foreground box, never the spilling floor.
        XCTAssertEqual(encloseHits.map(\.name), [box.name])
    }

    func testNodesDefaultsToIntersectMode() throws {
        let (scene, _, camera) = sceneWithCamera()
        let floor = addLargeFloor(to: scene.root, name: "Floor")
        let box = addBox(to: scene.root, at: .zero, name: "Box")
        let vp = camera.projectionMatrix * camera.viewMatrix
        let viewportSize = Vector2(256, 256)
        let rect = try tightRect(for: box, camera: camera, viewportSize: viewportSize)

        // Omitting `mode:` must match the explicit intersect call (backward compatibility).
        let defaulted = MarqueeSelectionQuery.nodes(
            inRoot: scene.root, rect: rect, viewProjectionMatrix: vp, viewportSize: viewportSize
        )
        let explicit = MarqueeSelectionQuery.nodes(
            inRoot: scene.root, rect: rect, viewProjectionMatrix: vp, viewportSize: viewportSize,
            mode: .intersect
        )
        XCTAssertEqual(defaulted.map(\.name), explicit.map(\.name))
        XCTAssertTrue(defaulted.contains { $0.name == floor.name })
    }

    func testIntersectModeSelectsPlaneWhenBoundsCrossNearPlane() throws {
        let (scene, _, camera) = sceneWithCamera()
        let plane = scene.addMesh(
            name: "Plane",
            mesh: Primitives.plane(width: 8, depth: 24)
        )
        let vp = camera.projectionMatrix * camera.viewMatrix
        let viewportSize = Vector2(256, 256)
        let projector = ScreenSpaceProjector(
            viewProjectionMatrix: vp,
            width: Int(viewportSize.x),
            height: Int(viewportSize.y)
        )
        let worldBounds = try XCTUnwrap(plane.getComponent(MeshComponent.self)?.worldBounds)
        XCTAssertNil(projector.projectBounds(worldBounds))

        let rect = MarqueeSelectionQuery.Rect(minX: 120, minY: 120, maxX: 136, maxY: 136)
        let hits = MarqueeSelectionQuery.nodes(
            inRoot: scene.root,
            rect: rect,
            viewProjectionMatrix: vp,
            viewportSize: viewportSize,
            mode: .intersect
        )
        XCTAssertEqual(hits.map(\.name), [plane.name])
    }

    func testDegenerateViewportReturnsNothing() {
        let (scene, _, camera) = sceneWithCamera()
        _ = addBox(to: scene.root, at: .zero, name: "Center")
        let vp = camera.projectionMatrix * camera.viewMatrix
        let rect = MarqueeSelectionQuery.Rect(minX: 0, minY: 0, maxX: 10, maxY: 10)
        XCTAssertTrue(MarqueeSelectionQuery.nodes(
            inRoot: scene.root, rect: rect, viewProjectionMatrix: vp, viewportSize: Vector2(0, 0)
        ).isEmpty)
    }
}
