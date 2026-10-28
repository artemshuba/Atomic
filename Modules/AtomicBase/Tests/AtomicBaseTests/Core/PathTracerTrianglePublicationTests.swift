import Metal
import XCTest
@testable import AtomicBase

@MainActor
final class PathTracerTrianglePublicationTests: XCTestCase {
    func testSparseMaterialPackingPreservesPublishedBufferAndFullPrimitiveLayout() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 8), lookAt: .zero)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let material = BasicMaterial(color: Vector3(0.8, 0.2, 0.1))
        scene.addMesh(name: "Edited", mesh: Primitives.cube(size: 1), material: material)
        scene.addMesh(name: "Untouched", mesh: Primitives.quad(size: 2), material: BasicMaterial(), position: Vector3(3, 0, 0))
        let initial = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let order = Array(initial.items.indices)
        let pass = MetalPathTracerPass(device: device)
        pass.updatePrimitiveOrderedTrianglesIfNeeded(snapshot: initial, instanceGeometryIndices: order)
        let old = try XCTUnwrap(pass.triangleBufferForTesting)
        let frozen = Data(bytes: old.contents(), count: old.length)
        XCTAssertEqual(pass.preparedTriangleCount, 14)
        material.roughness = 0.123
        let edited = SceneRenderSnapshot.make(scene: scene, camera: camera)
        pass.updatePrimitiveOrderedTrianglesIfNeeded(snapshot: edited, instanceGeometryIndices: order)
        XCTAssertEqual(pass.preparedTriangleCount, 12, "only the edited cube is repacked")
        XCTAssertEqual(pass.publishedTriangleBytes, 14 * MemoryLayout<GPUPathTracerTriangle>.stride,
                       "current publication remains a full fresh buffer; partial CPU work is not partial upload")
        let current = try XCTUnwrap(pass.triangleBufferForTesting)
        XCTAssertFalse(current === old)
        XCTAssertEqual(Data(bytes: old.contents(), count: old.length), frozen,
                       "a retained reader must keep immutable old bytes")
        let reference = MetalPathTracerPass.packTriangles(from: edited)
        let expected = reference.withUnsafeBytes { Data($0) }
        XCTAssertEqual(Data(bytes: current.contents(), count: current.length), expected)
        pass.updatePrimitiveOrderedTrianglesIfNeeded(snapshot: edited, instanceGeometryIndices: order)
        XCTAssertEqual(pass.preparedTriangleCount, 0)
        XCTAssertEqual(pass.publishedTriangleBytes, 0)
        XCTAssertTrue(pass.triangleBufferForTesting === current)
    }
}
