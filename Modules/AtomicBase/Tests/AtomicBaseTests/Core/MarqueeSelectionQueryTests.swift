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
