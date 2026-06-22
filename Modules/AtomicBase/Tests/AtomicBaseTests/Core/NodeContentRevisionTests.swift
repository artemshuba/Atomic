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
}
