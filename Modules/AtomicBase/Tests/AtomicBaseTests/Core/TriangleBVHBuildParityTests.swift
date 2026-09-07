import XCTest
@testable import AtomicBase

@MainActor
final class TriangleBVHBuildParityTests: XCTestCase {
    /// Independent copy of the former recursive full-payload partitioning. Source extraction is
    /// checked by existing triangle/material tests; a single-leaf build supplies unsorted inputs here.
    private func reference(_ input: [RenderTriangle], leafLimit: Int)
        -> (triangles: [RenderTriangle], nodes: [RenderAccelerationNode]) {
        var ordered: [RenderTriangle] = []
        var nodes: [RenderAccelerationNode] = []
        func build(_ triangles: [RenderTriangle]) -> Int {
            let bounds = AxisAlignedBoundingBox.enclosing(points: triangles.flatMap { [$0.bounds.min, $0.bounds.max] })!
            let index = nodes.count
            nodes.append(RenderAccelerationNode(bounds: bounds))
            if triangles.count <= max(1, leafLimit) {
                let start = ordered.count
                ordered.append(contentsOf: triangles)
                nodes[index] = RenderAccelerationNode(bounds: bounds, triangleStart: start, triangleCount: triangles.count)
                return index
            }
            let centroidBounds = AxisAlignedBoundingBox.enclosing(points: triangles.map(\.centroid))!
            let e = centroidBounds.max - centroidBounds.min
            let axis = e.x >= e.y && e.x >= e.z ? 0 : e.y >= e.z ? 1 : 2
            func lane(_ p: Vector3) -> Float { axis == 0 ? p.x : axis == 1 ? p.y : p.z }
            let sorted = triangles.sorted { lane($0.centroid) < lane($1.centroid) }
            let midpoint = sorted.count / 2
            let left = build(Array(sorted[..<midpoint]))
            let right = build(Array(sorted[midpoint...]))
            nodes[index] = RenderAccelerationNode(bounds: bounds, leftChildIndex: left, rightChildIndex: right)
            return index
        }
        if !input.isEmpty { _ = build(input) }
        return (ordered, nodes)
    }

    func testMedianTopologyAndStableTiesMatchOriginalBuilder() throws {
        for pattern in ["grid", "overlap", "line", "clusters"] {
            let scene = Scene()
            let cameraNode = scene.addCamera(position: Vector3(0, 0, 40), lookAt: .zero, far: 2000)
            let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
            let mesh = Primitives.cube(size: 1)
            for i in 0..<47 {
                let position: Vector3
                switch pattern {
                case "overlap": position = .zero
                case "line": position = Vector3(Float(i), 0, 0)
                case "clusters": position = Vector3(Float(i % 3) * 100, Float(i % 5), Float(i % 7))
                default: position = Vector3(Float(i % 7), Float(i / 7), Float(i % 3))
                }
                scene.addMesh(name: "Object \(i)", mesh: mesh,
                              material: BasicMaterial(color: Vector3(Float(i % 3) / 2, 0.5, 0.5)), position: position)
            }
            let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
            let source = RenderAccelerationStructure(snapshot: snapshot, leafTriangleLimit: Int.max).triangles
            XCTAssertEqual(source.count, 47 * 12)
            for limit in [0, 1, 4, 7, 1024] {
                let expected = reference(source, leafLimit: limit)
                let built = RenderAccelerationStructure(snapshot: snapshot, leafTriangleLimit: limit)
                XCTAssertEqual(built.triangles, expected.triangles, "\(pattern), leaf \(limit)")
                XCTAssertEqual(built.nodes, expected.nodes, "\(pattern), leaf \(limit)")
                XCTAssertEqual(built.rootNodeIndex, 0)
            }
        }
    }

    func testEmptyAndFilteredDegenerateInputPreserveLeafIdentity() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let empty = RenderAccelerationStructure(snapshot: SceneRenderSnapshot.make(scene: scene, camera: camera))
        XCTAssertTrue(empty.triangles.isEmpty)
        XCTAssertTrue(empty.nodes.isEmpty)
        XCTAssertNil(empty.rootNodeIndex)
        let v = [Vertex(position: .zero, color: Vector3(1, 1, 1)),
                 Vertex(position: Vector3(1, 0, 0), color: Vector3(1, 1, 1)),
                 Vertex(position: Vector3(0, 1, 0), color: Vector3(1, 1, 1))]
        scene.addMesh(name: "Filtered", mesh: Mesh(vertices: v, indices: [0, 0, 0, 0, 1, 2, 0, 1, 99]), material: BasicMaterial())
        let built = RenderAccelerationStructure(snapshot: SceneRenderSnapshot.make(scene: scene, camera: camera))
        XCTAssertEqual(built.triangles.count, 1)
        XCTAssertEqual(built.triangles.first?.triangleIndex, 1)
        XCTAssertEqual(built.nodes.count, 1)
        let hit = try XCTUnwrap(built.intersect(Ray(origin: Vector3(0.2, 0.2, 4), direction: Vector3(0, 0, -1))))
        XCTAssertEqual(hit.distance, 4, accuracy: 0.00001)
    }
}
