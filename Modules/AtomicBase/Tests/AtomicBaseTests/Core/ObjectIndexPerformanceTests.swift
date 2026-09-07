import QuartzCore
import XCTest
@testable import AtomicBase

/// Release stage measurements. No GPU work, presentation or universal timing threshold.
@MainActor
final class ObjectIndexPerformanceTests: XCTestCase {
    func testSparseAndDenseMaintenanceMatrix() throws {
        try XCTSkipUnless(ProcessInfo.processInfo.environment["ATOMIC_INDEX_PERF"] == "1",
                          "Set ATOMIC_INDEX_PERF=1 for object index measurements")
        #if DEBUG
        throw XCTSkip("Object index performance requires Release")
        #else
        var records: [[String: Any]] = []
        for count in [1024, 4096, 16384] {
            for stage in ["index", "collect", "standalone-refit"] {
                for phase in ["static", "camera", "one", "percent", "all"] {
                    if stage == "standalone-refit" && (phase == "static" || phase == "camera") { continue }
                    let scene = Scene()
                    let cameraNode = scene.addCamera(position: Vector3(0, 0, 400), lookAt: .zero, fov: 90, far: 1000)
                    let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
                    let mesh = Primitives.cube()
                    let material = BasicMaterial()
                    let side = Int(Double(count).squareRoot())
                    let nodes = (0..<count).map { i in
                        scene.addMesh(name: "Cube \(i)", mesh: mesh, material: material,
                            position: Vector3(Float(i % side) * 2 - Float(side), Float(i / side) * 2 - Float(side), 0))
                    }
                    let index = SceneRenderIndex()
                    let collector = SceneRenderCollector()
                    collector.useSpatialIndex = true
                    var boxes = nodes.map { $0.getComponent(MeshComponent.self)!.worldBounds! }
                    var tree = BoundingVolumeHierarchy(bounds: stage == "standalone-refit" ? boxes : [])
                    let movers = phase == "all" ? count : (phase == "percent" ? max(1, count / 100) : (phase == "one" ? 1 : 0))
                    let payloads = (0..<movers).map { $0 * count / max(1, movers) }
                    var samples: [[String: Any]] = []
                    for iteration in -3..<20 {
                        let z: Float = iteration.isMultiple(of: 2) ? 0.25 : -0.25
                        for payload in payloads {
                            if stage == "standalone-refit" {
                                let b = boxes[payload]
                                boxes[payload] = AxisAlignedBoundingBox(min: Vector3(b.min.x, b.min.y, z - 0.5),
                                                                      max: Vector3(b.max.x, b.max.y, z + 0.5))
                            } else { nodes[payload].position.z = z }
                        }
                        if phase == "camera" { cameraNode.position.x = z }
                        let start = CACurrentMediaTime()
                        var updated = 0, rebuilt = 0, refit = 0
                        if stage == "index" {
                            index.resetUpdateStats()
                            index.rebuildIfNeeded(scene: scene, contentRevision: scene.revisions.contentRevision,
                                geometryRevision: scene.revisions.geometryRevision,
                                renderTransformRevision: scene.revisions.renderTransformRevision)
                        } else if stage == "collect" {
                            // Submission is released each iteration; do not force pooled-array COW.
                            let result = collector.collect(scene: scene, camera: camera)
                            // Cached submissions carry the original collect counters; a cache hit does
                            // no index work (the renderer applies this same accounting boundary).
                            if !collector.lastCollectWasCacheHit {
                                updated = result.indexEntriesUpdated
                                rebuilt = result.indexRebuildCount
                                refit = result.indexRefitCount
                            }
                        } else { tree.refit(changedPayloads: payloads, currentBounds: { boxes[$0] }) }
                        let duration = CACurrentMediaTime() - start
                        if stage == "index" {
                            updated = index.updateStats.entriesUpdated
                            rebuilt = index.updateStats.rebuildCount
                            refit = index.updateStats.refitCount
                        }
                        if iteration >= 0 {
                            if stage != "standalone-refit" { XCTAssertEqual(updated, movers); XCTAssertEqual(rebuilt, 0) }
                            samples.append(["milliseconds": duration * 1000, "updated": updated, "rebuilt": rebuilt, "refit": refit])
                        }
                    }
                    if stage == "collect" { XCTAssertEqual(collector.collect(scene: scene, camera: camera).renderItems.count, count) }
                    records.append(["stage": stage, "phase": phase, "count": count, "movers": movers, "samples": samples])
                }
            }
        }
        let path = ProcessInfo.processInfo.environment["ATOMIC_INDEX_PERF_RESULT"]
            ?? FileManager.default.temporaryDirectory.appendingPathComponent("atomic-index-\(getpid()).json").path
        let result: [String: Any] = ["schema": "atomic.object-index-performance@1", "configuration": "Release",
            "os": ProcessInfo.processInfo.operatingSystemVersionString, "records": records]
        try JSONSerialization.data(withJSONObject: result, options: [.prettyPrinted, .sortedKeys])
            .write(to: URL(fileURLWithPath: path), options: .atomic)
        print("R15_PERF_RESULT \(path)")
        #endif
    }
}
