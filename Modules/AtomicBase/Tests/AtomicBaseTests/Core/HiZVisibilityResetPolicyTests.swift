//
//  HiZVisibilityResetPolicyTests.swift
//  AtomicBaseTests
//
//  Stage 2 correctness fixtures for the previous-frame reuse gate (no draw filtering here): camera
//  moves → reset (no cull), occluder moves / scene changes → reset.
//

import XCTest
import simd
@testable import AtomicBase

final class HiZVisibilityResetPolicyTests: XCTestCase {
    private func baseSignature() -> HiZVisibilityResetPolicy.Signature {
        HiZVisibilityResetPolicy.Signature(
            cameraPosition: Vector3(0, 1, 5),
            cameraForward: Vector3(0, 0, -1),
            projection: matrix_identity_float4x4,
            viewportWidth: 1920, viewportHeight: 1080,
            contentRevision: 7, transformVersion: 3)
    }

    func testReuseWhenSignatureUnchanged() {
        let policy = HiZVisibilityResetPolicy()
        let signature = baseSignature()
        XCTAssertTrue(policy.mayReuse(previous: signature, current: signature))
    }

    func testResetWhenCameraTranslatesBeyondEpsilon() {
        let policy = HiZVisibilityResetPolicy(positionEpsilon: 1e-3)
        var moved = baseSignature()
        moved.cameraPosition = Vector3(0, 1, 5.5)   // 0.5 units → camera moved
        XCTAssertFalse(policy.mayReuse(previous: baseSignature(), current: moved), "camera move → no cull")
    }

    func testReuseWhenCameraTranslationWithinEpsilon() {
        let policy = HiZVisibilityResetPolicy(positionEpsilon: 1e-2)
        var still = baseSignature()
        still.cameraPosition = Vector3(0, 1, 5 + 1e-3)   // sub-epsilon jitter
        XCTAssertTrue(policy.mayReuse(previous: baseSignature(), current: still))
    }

    func testResetWhenCameraRotates() {
        let policy = HiZVisibilityResetPolicy()
        var rotated = baseSignature()
        rotated.cameraForward = Vector3(0.1, 0, -1).normalized()   // small look change
        XCTAssertFalse(policy.mayReuse(previous: baseSignature(), current: rotated), "camera rotate → no cull")
    }

    func testResetWhenViewportChanges() {
        let policy = HiZVisibilityResetPolicy()
        var resized = baseSignature()
        resized.viewportWidth = 1280
        XCTAssertFalse(policy.mayReuse(previous: baseSignature(), current: resized))
    }

    func testResetWhenProjectionChanges() {
        let policy = HiZVisibilityResetPolicy()
        var reprojected = baseSignature()
        reprojected.projection.columns.0.x = 2.0   // different projection
        XCTAssertFalse(policy.mayReuse(previous: baseSignature(), current: reprojected))
    }

    func testResetWhenContentRevisionChanges() {
        let policy = HiZVisibilityResetPolicy()
        var edited = baseSignature()
        edited.contentRevision = 8   // occluder added/removed / visibility / material changed
        XCTAssertFalse(policy.mayReuse(previous: baseSignature(), current: edited))
    }

    func testResetWhenOccluderTransformChanges() {
        let policy = HiZVisibilityResetPolicy()
        var moved = baseSignature()
        moved.transformVersion = 4   // an occluder/occludee moved
        XCTAssertFalse(policy.mayReuse(previous: baseSignature(), current: moved), "occluder move → reset")
    }
}
