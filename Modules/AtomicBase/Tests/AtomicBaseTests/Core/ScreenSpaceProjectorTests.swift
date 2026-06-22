//
//  ScreenSpaceProjectorTests.swift
//  AtomicBaseTests
//

import XCTest
import simd
@testable import AtomicBase

@MainActor
final class ScreenSpaceProjectorTests: XCTestCase {
    private func projector(width: Int = 256, height: Int = 128) throws -> ScreenSpaceProjector {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 10), lookAt: .zero, fov: 90, far: 100)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        return ScreenSpaceProjector(
            viewProjectionMatrix: camera.projectionMatrix * camera.viewMatrix,
            width: width, height: height)
    }

    func testLookAtPointProjectsToScreenCenter() throws {
        let projector = try projector()
        let p = try XCTUnwrap(projector.project(.zero))
        XCTAssertEqual(p.x, 128, accuracy: 0.5)
        XCTAssertEqual(p.y, 64, accuracy: 0.5)
        XCTAssertGreaterThan(p.z, 0)
        XCTAssertLessThan(p.z, 1)
    }

    func testPointBehindCameraIsRejected() throws {
        let projector = try projector()
        // Camera sits at z = 10 looking toward -Z; z = 20 is behind it.
        XCTAssertNil(projector.project(Vector3(0, 0, 20)))
    }

    func testNearerBoxHasSmallerNearestDepth() throws {
        let projector = try projector()
        let near = AxisAlignedBoundingBox(min: Vector3(-1, -1, -1), max: Vector3(1, 1, 1))      // ~9 away
        let far = AxisAlignedBoundingBox(min: Vector3(-1, -1, -51), max: Vector3(1, 1, -49))    // ~59 away
        let nearProjected = try XCTUnwrap(projector.projectBounds(near))
        let farProjected = try XCTUnwrap(projector.projectBounds(far))
        XCTAssertLessThan(nearProjected.nearestDepth, farProjected.nearestDepth)
    }

    func testBoxStraddlingNearPlaneIsRejected() throws {
        let projector = try projector()
        // Spans from in front of the camera to behind it.
        let box = AxisAlignedBoundingBox(min: Vector3(-1, -1, -5), max: Vector3(1, 1, 20))
        XCTAssertNil(projector.projectBounds(box))
    }

    func testOffScreenPointStillProjects() throws {
        let projector = try projector(width: 256, height: 128)
        // Far to the right but in front of the camera → projects, just outside the buffer (not nil).
        let p = try XCTUnwrap(projector.project(Vector3(100, 0, 0)))
        XCTAssertGreaterThan(p.x, 256)
    }

    func testProjectedRectOrderedAndOnScreenForCenteredBox() throws {
        let projector = try projector()
        let box = AxisAlignedBoundingBox(min: Vector3(-1, -1, -1), max: Vector3(1, 1, 1))
        let r = try XCTUnwrap(projector.projectBounds(box))
        XCTAssertLessThan(r.minX, r.maxX)
        XCTAssertLessThan(r.minY, r.maxY)
        // A small box around the look-at point straddles screen center.
        XCTAssertLessThan(r.minX, 128)
        XCTAssertGreaterThan(r.maxX, 128)
        XCTAssertLessThan(r.minY, 64)
        XCTAssertGreaterThan(r.maxY, 64)
    }
}
