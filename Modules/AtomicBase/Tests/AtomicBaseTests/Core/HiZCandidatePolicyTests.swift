//
//  HiZCandidatePolicyTests.swift
//  AtomicBaseTests
//
//  "Never culled" correctness fixtures at the candidate-fill level: transparent, portal, and
//  background-layer surfaces are flagged keep (never classified occluded, so Hi-Z can never cull
//  them). Editor helper/gizmo/overlay meshes are not in `renderItems` at all (separate chrome passes),
//  so they are never candidates — covered structurally rather than by a flag.
//

import XCTest
@testable import AtomicBase

@MainActor
final class HiZCandidatePolicyTests: XCTestCase {
    private func keptFlags(forNodeNamed name: String, in scene: Scene, camera: CameraComponent) -> UInt32? {
        let snapshot = RenderFrameSnapshot.make(
            scene: scene,
            camera: camera,
            target: RenderFrameTargetSnapshot(width: 256, height: 256)
        )
        let projector = ScreenSpaceProjector(
            viewProjectionMatrix: camera.projectionMatrix * camera.viewMatrix, width: 256, height: 256)
        let candidates = MetalHiZVisibilityPass.makeCandidates(
            snapshot: snapshot, projector: projector, width: 256, height: 256)
        guard let index = snapshot.visibleItems.firstIndex(where: { $0.nodeName == name }) else { return nil }
        return candidates[index].flags
    }

    private func makeSceneWithCamera() throws -> (Scene, CameraComponent) {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 10), lookAt: .zero, fov: 60, far: 100)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        return (scene, camera)
    }

    func testOpaqueMainSurfaceIsClassifiable() throws {
        let (scene, camera) = try makeSceneWithCamera()
        _ = scene.addMesh(name: "Opaque", mesh: Primitives.cube(), material: BasicMaterial(), position: .zero)
        let flags = try XCTUnwrap(keptFlags(forNodeNamed: "Opaque", in: scene, camera: camera))
        XCTAssertEqual(flags & GPUVisibilityCandidate.keepFlag, 0)
    }

    func testTransparentSurfaceIsKept() throws {
        let (scene, camera) = try makeSceneWithCamera()
        let glass = BasicMaterial()
        glass.surface.transmission = 1.0
        _ = scene.addMesh(name: "Glass", mesh: Primitives.cube(), material: glass, position: .zero)
        let flags = try XCTUnwrap(keptFlags(forNodeNamed: "Glass", in: scene, camera: camera))
        XCTAssertNotEqual(flags & GPUVisibilityCandidate.keepFlag, 0)
    }

    func testPortalBackdropSurfaceIsKept() throws {
        let (scene, camera) = try makeSceneWithCamera()
        _ = scene.addMesh(name: "Portal", mesh: Primitives.cube(), material: PortalBackdropMaterial(), position: .zero)
        let flags = try XCTUnwrap(keptFlags(forNodeNamed: "Portal", in: scene, camera: camera))
        XCTAssertNotEqual(flags & GPUVisibilityCandidate.keepFlag, 0)
    }

    func testBackgroundLayerSurfaceIsKept() throws {
        let (scene, camera) = try makeSceneWithCamera()
        let node = scene.addMesh(name: "Background", mesh: Primitives.cube(), material: BasicMaterial(), position: .zero)
        try XCTUnwrap(node.getComponent(MeshComponent.self)).renderLayer = .background
        let flags = try XCTUnwrap(keptFlags(forNodeNamed: "Background", in: scene, camera: camera))
        XCTAssertNotEqual(flags & GPUVisibilityCandidate.keepFlag, 0)
    }
}
