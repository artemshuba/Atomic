import QuartzCore
import XCTest
@testable import AtomicBase

/// Compares independent reconstruction with production source materialization, including source
/// preparation inside the measured interval. Synthetic geometry; no native cadence claim.
@MainActor
final class MeshMaterializationPerformanceTests: XCTestCase {
    func testKnownSourceReuseEnvelope() throws {
        let env = ProcessInfo.processInfo.environment
        try XCTSkipUnless(env["ATOMIC_MESH_MATERIALIZATION_PERF"] == "1", "Opt-in Release materialization measurement")
        #if DEBUG
        throw XCTSkip("Materialization performance requires Release")
        #else
        // Same geometry size and placement count as the repeated external-mesh fixture.
        let vertices: [Vertex] = (0..<196_608).map { (index: Int) -> Vertex in
            let x = Float(index % 3)
            let y = Float((index / 3) % 256)
            let z = Float(index / 768)
            return Vertex(position: Vector3(x, y, z), color: Vector3(1, 1, 1))
        }
        let sourceID = UUID()
        var rows: [[String: Any]] = []
        for iteration in 0..<10 {
            for reuse in (iteration.isMultiple(of: 2) ? [false, true] : [true, false]) {
                let start = CACurrentMediaTime()
                let meshes: [Mesh]
                if reuse {
                    let source = MeshAsset(id: sourceID, vertices: vertices)
                    meshes = (0..<512).map { _ in source.makeMesh() }
                } else {
                    meshes = (0..<512).map { _ in Mesh(id: sourceID, vertices: vertices) }
                }
                let elapsed = (CACurrentMediaTime() - start) * 1_000
                XCTAssertEqual(meshes.count, 512)
                XCTAssertEqual(Set(meshes.map(\.contentVersion)).count, reuse ? 1 : 512)
                XCTAssertTrue(meshes.allSatisfy { $0.bounds == meshes[0].bounds && $0.vertices.count == 196_608 })
                // Value copies remain independently editable; sharing is not reference-material aliasing.
                var edited = meshes[0]
                edited.mutateVertices { $0[0].position.x = -7 }
                XCTAssertEqual(meshes[1].vertices[0].position.x, 0)
                XCTAssertNotEqual(edited.contentVersion, meshes[1].contentVersion)
                rows.append(["iteration": iteration, "reusePreparedSource": reuse, "milliseconds": elapsed])
            }
        }
        let output = env["ATOMIC_MESH_MATERIALIZATION_OUTPUT"] ?? "/tmp/atomic-mesh-materialization.json"
        try JSONSerialization.data(withJSONObject: ["schema": 2, "includesSourcePreparation": true, "vertexCount": 196_608,
            "placements": 512, "samples": rows], options: [.prettyPrinted, .sortedKeys])
            .write(to: URL(fileURLWithPath: output))
        #endif
    }
}
