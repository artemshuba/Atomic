import Darwin
import QuartzCore
import XCTest
@testable import AtomicBase

/// Opt-in Release collection/capture attribution. Timings exclude mutations and memory queries.
@MainActor
final class IncrementalEmissionPerformanceTests: XCTestCase {
    private struct Fixture {
        let scene: Scene
        let camera: CameraComponent
        let nodes: [Node]
        let materials: [BasicMaterial]
        let collector: SceneRenderCollector
    }

    private func fixture(count: Int, uniqueMaterials: Bool) throws -> Fixture {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 300), lookAt: .zero, fov: 90, far: 1000)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let materials = (0..<(uniqueMaterials ? count : 16)).map { _ in BasicMaterial() }
        let base = Primitives.cube()
        let side = Int(Double(count).squareRoot().rounded(.up))
        let nodes = (0..<count).map { i in
            // Independent mesh identities model sparse deformation without splitting a shared slot.
            scene.addMesh(name: "Cube \(i)", mesh: Mesh(vertices: base.vertices, indices: base.indices),
                          material: materials[i % materials.count],
                          position: Vector3(Float(i % side) * 2 - Float(side), Float(i / side) * 2 - Float(side), 0))
        }
        let collector = SceneRenderCollector()
        collector.useSpatialIndex = true
        collector.collectsSceneItems = false
        return Fixture(scene: scene, camera: camera, nodes: nodes, materials: materials, collector: collector)
    }

    private func requireRun() throws {
        try XCTSkipUnless(ProcessInfo.processInfo.environment["ATOMIC_EMISSION_PERF"] == "1",
                          "Set ATOMIC_EMISSION_PERF=1 for Release emission/capture measurements")
        #if DEBUG
        throw XCTSkip("Emission performance requires Release")
        #endif
    }

    func testCollectionAndCaptureMatrix() throws {
        try requireRun()
        var records: [[String: Any]] = []
        for (count, unique) in [(2499, false), (2499, true), (10000, false)] {
            for phase in ["static", "camera", "one", "many", "all", "deformation", "padding", "material"] {
                let f = try fixture(count: count, uniqueMaterials: unique)
                var previous: RenderFrameSnapshot?
                var samples: [[String: Any]] = []
                let changedMesh = try XCTUnwrap(f.nodes[0].getComponent(MeshComponent.self))
                for iteration in -3..<20 {
                    let value: Float = iteration.isMultiple(of: 2) ? 0.25 : -0.25
                    if phase == "camera" { f.camera.node?.position.x = value }
                    let movers = phase == "all" ? count : phase == "many" ? 200 : phase == "one" ? 1 : 0
                    for i in 0..<movers { f.nodes[i * count / max(1, movers)].position.z = value }
                    if phase == "deformation" {
                        var mesh = changedMesh.mesh
                        mesh.mutateVertices { $0[0].position.x = value - 0.5 }
                        changedMesh.mesh = mesh
                    }
                    if phase == "padding" { changedMesh.boundsPadding = value + 0.5 }
                    if phase == "material" { f.materials[0].roughness = value + 0.5 }
                    let start = CACurrentMediaTime()
                    let submission = f.collector.collect(scene: f.scene, camera: f.camera)
                    let collected = CACurrentMediaTime()
                    let frame: RenderFrameSnapshot
                    if let old = previous {
                        frame = RenderFrameSnapshot(reusingItemStoresFrom: old, submission: submission,
                            camera: f.camera, settings: old.settings, target: old.target, time: Float(iteration + 3))
                    } else { frame = RenderFrameSnapshot(submission: submission, camera: f.camera) }
                    let captured = CACurrentMediaTime()
                    XCTAssertEqual(frame.visibleItems.count, count)
                    XCTAssertEqual(frame.sceneTriangleCount, count * 12)
                    if iteration >= 0 {
                        // Live heap block/byte totals after capture, not cumulative allocation events
                        // or an intra-frame peak. Process footprint overlaps these totals.
                        var heap = malloc_statistics_t()
                        malloc_zone_statistics(nil, &heap)
                        samples.append(["collectMilliseconds": (collected - start) * 1000,
                            "snapshotMilliseconds": (captured - collected) * 1000,
                            "emissionItemsRebuilt": f.collector.emissionItemsRebuilt,
                            "emissionSortCount": f.collector.emissionSortCount,
                            "reusedItemStores": frame.reusedItemStores,
                            "liveHeapBlocks": Int(heap.blocks_in_use), "liveHeapBytes": Int(heap.size_in_use),
                            "processFootprintBytes": try PerfGateMetrics.processFootprintBytes()])
                    }
                    previous = frame
                }
                records.append(["objects": count, "uniqueMaterials": unique ? count : 16,
                                "phase": phase, "samples": samples])
            }
        }
        let path = ProcessInfo.processInfo.environment["ATOMIC_EMISSION_PERF_RESULT"]
            ?? FileManager.default.temporaryDirectory.appendingPathComponent("atomic-emission-\(getpid()).json").path
        let record: [String: Any] = ["schema": "atomic.emission-capture-performance@1", "configuration": "Release",
            "os": ProcessInfo.processInfo.operatingSystemVersionString, "records": records]
        try JSONSerialization.data(withJSONObject: record, options: [.prettyPrinted, .sortedKeys])
            .write(to: URL(fileURLWithPath: path), options: .atomic)
        print("R16_PERF_RESULT \(path)")
    }

    func testUniqueMaterialCaptureXCTestBaseline() throws {
        try requireRun()
        let f = try fixture(count: 2499, uniqueMaterials: true)
        var previous = RenderFrameSnapshot(submission: f.collector.collect(scene: f.scene, camera: f.camera), camera: f.camera)
        let options = XCTMeasureOptions()
        options.iterationCount = 5
        measure(metrics: [XCTClockMetric(), XCTMemoryMetric()], options: options) {
            for i in 0..<10 {
                f.materials[0].roughness = i.isMultiple(of: 2) ? 0.25 : 0.75
                let frame = RenderFrameSnapshot(reusingItemStoresFrom: previous,
                    submission: f.collector.collect(scene: f.scene, camera: f.camera), camera: f.camera,
                    settings: previous.settings, target: previous.target, time: Float(i))
                XCTAssertEqual(frame.visibleItems.count, 2499)
                XCTAssertFalse(frame.reusedItemStores)
                previous = frame
            }
        }
    }
}
