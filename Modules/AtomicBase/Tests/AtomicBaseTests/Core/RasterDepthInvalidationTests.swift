import XCTest
@testable import AtomicBase

@MainActor
final class RasterDepthInvalidationTests: XCTestCase {
    func testRasterReviewRejectsCoverageEditsButReusesUnchangedSnapshots() throws {
        let scene = Scene()
        let camera = try XCTUnwrap(scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero)
            .getComponent(CameraComponent.self))
        let pixels = DynamicTextureAsset(width: 1, height: 1, mipmapped: false,
                                         initialBytes: [255, 255, 255, 255])
        let material = TextureMaterial(diffuse: .dynamic(pixels), opacityThreshold: 0.5)
        let node = scene.addMesh(name: "Occluder", mesh: Primitives.cube(), material: material)
        let mesh = try XCTUnwrap(node.getComponent(MeshComponent.self))
        func signature() -> MetalHiZVisibilityCullingSignature {
            let snapshot = RenderFrameSnapshot.make(scene: scene, camera: camera)
            return MetalHiZVisibilityCullingGate.makeSignature(snapshot: snapshot,
                viewProjectionMatrix: snapshot.camera.viewProjectionMatrix)
        }
        var previous = signature()
        func checkEdit(_ name: String, _ edit: () -> Void) {
            edit()
            let current = signature()
            XCTAssertFalse(MetalHiZVisibilityCullingGate.canConsumePreviousFrame(
                isEnabled: true, previousSignature: previous, currentSignature: current), name)
            XCTAssertEqual(signature(), current, "unchanged snapshot must remain reusable")
            previous = current
        }
        XCTAssertEqual(signature(), previous)
        checkEdit("clip plane") { scene.clipPlane = ClipPlane(normal: Vector3(1, 0, 0), distance: 0) }
        checkEdit("clip participation") { mesh.ignoresClipPlane = true }
        checkEdit("bounds-preserving transform") { node.scale = Vector3(-1, 1, 1) }
        checkEdit("cutoff") { material.opacityThreshold = 0.9 }
        checkEdit("UV") { material.uvTransform.offset.x = 0.25 }
        checkEdit("dynamic mask pixels") { XCTAssertTrue(pixels.replaceSlice([255, 255, 255, 0])) }
        checkEdit("mask source/channel") { material.opacityTexture = .dynamic(pixels, colorEncoding: .linear) }
        // Changing radiance alone must not invalidate depth reuse.
        material.roughness = 0.23
        XCTAssertEqual(signature(), previous)
    }
}
