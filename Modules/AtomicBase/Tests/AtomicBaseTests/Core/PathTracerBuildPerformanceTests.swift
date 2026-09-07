import Darwin
import Metal
import QuartzCore
import XCTest
@testable import AtomicBase

/// Opt-in Release CPU preparation and publication, excluding snapshot creation and GPU execution.
@MainActor
final class PathTracerBuildPerformanceTests: XCTestCase {
    private func fixture(trianglesPerItem: Int) throws -> (Scene, CameraComponent, [Node], [BasicMaterial]) {
        var vertices: [Vertex] = []
        vertices.reserveCapacity(trianglesPerItem * 3)
        for i in 0..<trianglesPerItem {
            let p = Vector3(Float(i % 64) * 0.1, Float(i / 64) * 0.1, Float(i % 7) * 0.001)
            for offset in [Vector3.zero, Vector3(0.08, 0, 0), Vector3(0, 0.08, 0)] {
                vertices.append(Vertex(position: p + offset, color: Vector3(1, 1, 1)))
            }
        }
        let mesh = Mesh(vertices: vertices, indices: [])
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 100), lookAt: .zero, far: 1000)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let materials = (0..<16).map { _ in BasicMaterial() }
        let nodes = (0..<16).map { i in
            scene.addMesh(name: "Patch \(i)", mesh: mesh, material: materials[i],
                          position: Vector3(Float(i % 4) * 8, Float(i / 4) * 16, 0))
        }
        return (scene, camera, nodes, materials)
    }

    func testColdBuildXCTestMemoryBaseline() throws {
        try XCTSkipUnless(ProcessInfo.processInfo.environment["ATOMIC_PT_BUILD_PERF"] == "1",
                          "Set ATOMIC_PT_BUILD_PERF=1 for Release PT build measurements")
        #if DEBUG
        throw XCTSkip("PT performance requires Release")
        #else
        let (scene, camera, _, _) = try fixture(trianglesPerItem: 8192)
        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let options = XCTMeasureOptions()
        options.iterationCount = 3
        measure(metrics: [XCTClockMetric(), XCTMemoryMetric()], options: options) {
            autoreleasepool {
                let result = RenderAccelerationStructure(snapshot: snapshot)
                XCTAssertEqual(result.triangles.count, 131072)
            }
        }
        #endif
    }

    func testBuildRefitAndPreparationMatrix() throws {
        try XCTSkipUnless(ProcessInfo.processInfo.environment["ATOMIC_PT_BUILD_PERF"] == "1",
                          "Set ATOMIC_PT_BUILD_PERF=1 for Release PT build measurements")
        #if DEBUG
        throw XCTSkip("PT performance requires Release")
        #else
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        var records: [[String: Any]] = []
        for trianglesPerItem in [256, 1024, 8192] {
            for stage in ["build", "refit-one", "refit-all", "software", "hardware-attributes"] {
                let phases = stage == "software" || stage == "hardware-attributes"
                    ? ["cold", "static", "move", "deform", "material"] : ["stage"]
                for phase in phases {
                    let (scene, camera, nodes, materials) = try fixture(trianglesPerItem: trianglesPerItem)
                    let original = SceneRenderSnapshot.make(scene: scene, camera: camera)
                    let structure = stage.hasPrefix("refit") ? RenderAccelerationStructure(snapshot: original) : nil
                    var pass = MetalPathTracerPass(device: device)
                    var samples: [[String: Any]] = []
                    for iteration in -1..<3 {
                        let offset: Float = iteration.isMultiple(of: 2) ? 0.02 : -0.02
                        if stage == "refit-all" { for node in nodes { node.position.z = offset } }
                        if stage == "refit-one" || phase == "move" { nodes[0].position.z = offset }
                        if phase == "deform" {
                            let component = try XCTUnwrap(nodes[0].getComponent(MeshComponent.self))
                            var mesh = component.mesh
                            mesh.mutateVertices { $0[0].position.z = offset }
                            component.mesh = mesh
                        }
                        if phase == "material" { materials[0].roughness = offset + 0.5 }
                        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
                        if phase == "cold" { pass = MetalPathTracerPass(device: device) }
                        try autoreleasepool {
                            var built: RenderAccelerationStructure?
                            let start = CACurrentMediaTime()
                            if stage == "build" { built = RenderAccelerationStructure(snapshot: snapshot) }
                            else if let structure { built = structure.refit(snapshot: snapshot) }
                            else if stage == "software" { _ = pass.updateSoftwareAccelerationStructureIfNeeded(snapshot: snapshot) }
                            else { pass.updatePrimitiveOrderedTrianglesIfNeeded(snapshot: snapshot, instanceGeometryIndices: Array(snapshot.items.indices)) }
                            let elapsed = (CACurrentMediaTime() - start) * 1000
                            if let built { XCTAssertEqual(built.triangles.count, trianglesPerItem * 16) }
                            else if stage == "build" || stage.hasPrefix("refit") { XCTFail("Expected valid acceleration structure") }
                            else { XCTAssertEqual(pass.triangleBufferForTesting?.length, trianglesPerItem * 16 * MemoryLayout<GPUPathTracerTriangle>.stride) }
                            if iteration >= 0 {
                                var heap = malloc_statistics_t()
                                malloc_zone_statistics(nil, &heap)
                                samples.append(["milliseconds": elapsed, "preparedTriangles": pass.preparedTriangleCount,
                                    "publishedTriangleBytes": pass.publishedTriangleBytes,
                                    "liveHeapBytes": heap.size_in_use, "liveHeapBlocks": heap.blocks_in_use,
                                    "processFootprintBytes": try PerfGateMetrics.processFootprintBytes(),
                                    "nodes": built?.nodes.count ?? 0])
                            }
                        }
                    }
                    records.append(["triangles": trianglesPerItem * 16, "stage": stage, "phase": phase, "samples": samples])
                }
            }
        }
        let path = ProcessInfo.processInfo.environment["ATOMIC_PT_BUILD_PERF_RESULT"]
            ?? "/private/tmp/atomic-pt-build-\(getpid()).json"
        try JSONSerialization.data(withJSONObject: ["schema": "atomic.pt-build-performance@1", "configuration": "Release",
            "device": device.name, "os": ProcessInfo.processInfo.operatingSystemVersionString, "records": records],
            options: [.prettyPrinted, .sortedKeys]).write(to: URL(fileURLWithPath: path), options: .atomic)
        print("R17_PERF_RESULT \(path)")
        #endif
    }
}
