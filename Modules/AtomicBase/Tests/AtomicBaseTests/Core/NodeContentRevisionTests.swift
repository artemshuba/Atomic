//
//  NodeContentRevisionTests.swift
//  AtomicBaseTests
//

import XCTest
@testable import AtomicBase

@MainActor
final class NodeContentRevisionTests: XCTestCase {
    func testContentChangesBumpRevisionButTransformsDoNot() {
        let parent = Node(name: "parent")
        let child = Node(name: "child")

        // Structure: reparenting bumps.
        var revision = Node.contentRevision
        parent.addChild(child)
        XCTAssertGreaterThan(Node.contentRevision, revision)

        // Transform: must NOT bump (this is what keeps camera movement from invalidating the index).
        revision = Node.contentRevision
        child.position = Vector3(1, 2, 3)
        child.rotation = Vector3(0, 1, 0)
        XCTAssertEqual(Node.contentRevision, revision)

        // Visibility: a real change bumps.
        revision = Node.contentRevision
        child.isVisible = false
        XCTAssertGreaterThan(Node.contentRevision, revision)

        // Visibility: a no-op assignment does not bump.
        revision = Node.contentRevision
        child.isVisible = false
        XCTAssertEqual(Node.contentRevision, revision)

        // Component attach bumps.
        revision = Node.contentRevision
        let mesh = MeshComponent(mesh: Primitives.cube())
        child.addComponent(mesh)
        XCTAssertGreaterThan(Node.contentRevision, revision)

        // Component detach bumps.
        revision = Node.contentRevision
        child.removeComponent(mesh)
        XCTAssertGreaterThan(Node.contentRevision, revision)

        // Structure: removal bumps.
        revision = Node.contentRevision
        parent.removeChild(child)
        XCTAssertGreaterThan(Node.contentRevision, revision)
    }

    // MARK: - Per-scene revision clocks (Scene.revisions)

    func testSceneRevisionClocksAreIsolatedPerScene() {
        let sceneA = Scene()
        let sceneB = Scene()
        let nodeA = Node(name: "a")
        sceneA.root.addChild(nodeA)

        let bContentBefore = sceneB.revisions.contentRevision
        let bTransformBefore = sceneB.revisions.renderTransformRevision
        let aContentBefore = sceneA.revisions.contentRevision

        nodeA.addComponent(MeshComponent(mesh: Primitives.cube()))
        nodeA.isVisible = false
        _ = nodeA.worldMatrix
        nodeA.position = Vector3(1, 2, 3)

        // Edits in scene A bump only scene A.
        XCTAssertGreaterThan(sceneA.revisions.contentRevision, aContentBefore)
        XCTAssertGreaterThan(sceneA.revisions.renderTransformRevision, 0)
        XCTAssertEqual(sceneB.revisions.contentRevision, bContentBefore)
        XCTAssertEqual(sceneB.revisions.renderTransformRevision, bTransformBefore)
    }

    func testSceneRenderTransformRevisionIgnoresCameraOnlyMovement() {
        let scene = Scene()
        let meshNode = Node(name: "mesh")
        meshNode.addComponent(MeshComponent(mesh: Primitives.cube()))
        scene.root.addChild(meshNode)
        let cameraNode = Node(name: "camera")
        cameraNode.addComponent(CameraComponent())
        scene.root.addChild(cameraNode)

        _ = meshNode.worldMatrix
        _ = cameraNode.worldMatrix

        // A camera-only move must not bump (this is what lets a cached index survive free-look).
        let before = scene.revisions.renderTransformRevision
        cameraNode.position = Vector3(0, 0, 9)
        XCTAssertEqual(scene.revisions.renderTransformRevision, before)

        // A renderable move must bump.
        meshNode.position = Vector3(1, 0, 0)
        XCTAssertGreaterThan(scene.revisions.renderTransformRevision, before)
    }

    func testDetachedSubtreeEditsDoNotBumpSceneUntilAttached() {
        let scene = Scene()
        let detached = Node(name: "detached")

        let before = scene.revisions.contentRevision
        detached.addComponent(MeshComponent(mesh: Primitives.cube()))
        detached.isVisible = false
        XCTAssertEqual(scene.revisions.contentRevision, before)

        // Attaching bumps the target scene, and later edits inside the subtree keep bumping it.
        scene.root.addChild(detached)
        let afterAttach = scene.revisions.contentRevision
        XCTAssertGreaterThan(afterAttach, before)
        detached.isVisible = true
        XCTAssertGreaterThan(scene.revisions.contentRevision, afterAttach)
    }

    func testNodeVisibilityIDsAreUniqueAcrossNodeLifetimes() {
        var seen = Set<UInt64>()
        for _ in 0 ..< 8 {
            // Nodes are created and dropped each iteration; a reused heap address must still
            // produce a fresh visibility ID (the Hi-Z verdict carry-over key).
            let node = Node(name: "temp")
            XCTAssertTrue(seen.insert(node.visibilityID).inserted)
        }
    }
}
