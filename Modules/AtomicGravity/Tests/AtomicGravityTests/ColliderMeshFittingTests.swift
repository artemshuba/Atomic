import AtomicBase
import XCTest
@testable import AtomicGravity

/// Box colliders built from a scaled node's mesh: colliders ignore node scale, so the builders bake it in.
@MainActor
final class ColliderMeshFittingTests: XCTestCase {
    func testBoxFittingAScaledCubeMatchesWhatIsDrawn() throws {
        let scene = Scene()
        let pillar = scene.addMesh(name: "Pillar", mesh: Primitives.cube(), material: BasicMaterial(),
                                   position: Vector3(0, 3, 0), scale: Vector3(1.2, 6, 1.2))
        let collider = try XCTUnwrap(ColliderComponent.boxFittingMesh(of: pillar))
        XCTAssertEqual(collider.shape, .box(size: Vector3(1.2, 6, 1.2)))
        XCTAssertEqual(collider.center, .zero)
        pillar.addComponent(collider)

        let query = PhysicsQuery(scene: scene)
        let side = try XCTUnwrap(query.rayCast(from: Vector3(5, 5.5, 0), direction: Vector3(-1, 0, 0),
                                               maximumDistance: 10))
        XCTAssertEqual(side.point.x, 0.6, accuracy: 1e-4, "the face sits at the drawn half-width")
        XCTAssertNil(query.rayCast(from: Vector3(0, 6.5, 5), direction: Vector3(0, 0, -1), maximumDistance: 10),
                     "nothing above the drawn top")
    }

    func testOffCenterBoundsScaleTheCenterAndMirrorKeepsTheSizePositive() throws {
        // A unit cube shifted up so its bounds run 0…1 in y.
        let shifted = Primitives.cube().vertices.map { vertex -> Vertex in
            var moved = vertex
            moved.position = vertex.position + Vector3(0, 0.5, 0)
            return moved
        }
        let mesh = Mesh(vertices: shifted, indices: Primitives.cube().indices)

        let collider = ColliderComponent.boxFromMeshBounds(mesh, scale: Vector3(-2, 3, 1))
        XCTAssertEqual(collider.shape, .box(size: Vector3(2, 3, 1)))
        XCTAssertEqual(collider.center.y, 1.5, accuracy: 1e-6)
        XCTAssertEqual(collider.center.x, 0, accuracy: 1e-6)
    }

    func testUnscaledBuilderIsUnchangedAndNoMeshGivesNil() {
        let collider = ColliderComponent.boxFromMeshBounds(Primitives.cube(size: 2))
        XCTAssertEqual(collider.shape, .box(size: Vector3(2, 2, 2)))
        XCTAssertNil(ColliderComponent.boxFittingMesh(of: Node(name: "Empty")))
    }
}
