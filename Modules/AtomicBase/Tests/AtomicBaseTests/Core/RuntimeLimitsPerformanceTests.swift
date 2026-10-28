import XCTest
@testable import AtomicBase

/// Release-only interaction measurements. Clock durations are CPU wall time, not native cadence.
@MainActor
final class RuntimeLimitsPerformanceTests: XCTestCase {
    private func requireMeasurement() throws {
        try XCTSkipUnless(ProcessInfo.processInfo.environment["ATOMIC_RUNTIME_LIMITS_PERF"] == "1",
                          "Set ATOMIC_RUNTIME_LIMITS_PERF=1 for Release interaction measurements.")
        #if DEBUG
        throw XCTSkip("Runtime limit measurements require Release.")
        #endif
    }

    func testPickingLatency() throws {
        try requireMeasurement()
        var rows: [[String: Any]] = []
        for side in [128, 256, 512] {
            // One triangle per half-cell leaves broad-phase false positives inside the full bounds.
            var vertices: [Vertex] = []
            vertices.reserveCapacity(side * side * 6)
            for y in 0..<side {
                for x in 0..<side {
                    for p in [Vector3(Float(x), Float(y), 0), Vector3(Float(x + 1), Float(y), 0),
                              Vector3(Float(x), Float(y + 1), 0)] {
                        vertices.append(Vertex(position: p, color: Vector3(1, 1, 1)))
                    }
                    vertices.append(contentsOf: Array(vertices.suffix(3)))
                }
            }
            let mesh = Mesh(vertices: vertices)
            for instances in [1, 8] {
                let scene = Scene()
                var nodes: [Node] = []
                for i in 0..<instances {
                    nodes.append(scene.addMesh(name: "Instance_\(i)", mesh: mesh, position: Vector3(0, 0, -Float(i))))
                }
                for precision in [ScenePickPrecision.bounds, .triangles] {
                    for hit in [true, false] {
                        let offset: Float = hit ? 0.2 : 0.8
                        let ray = Ray(origin: Vector3(Float(side / 2) + offset,
                                                       Float(side / 2) + offset, 10),
                                      direction: Vector3(0, 0, -1))
                        for node in nodes { node.position.z += 0 }
                        var durations: [Double] = []
                        var coldMS: Double = 0
                        for index in 0..<33 {
                            let start = ContinuousClock.now
                            let result = ScenePicker.pick(inRoot: scene.root, ray: ray, precision: precision)
                            let ms = milliseconds(start.duration(to: .now))
                            if index == 0 { coldMS = ms } else { durations.append(ms) }
                            if hit || precision == .bounds {
                                XCTAssertTrue(result?.node === nodes[0])
                                XCTAssertEqual(result?.distance ?? -1, 10, accuracy: 0.001)
                            } else { XCTAssertNil(result) }
                        }
                        rows.append(["triangles_per_mesh":side * side * 2,"instances":instances,
                                     "precision":precision == .bounds ? "bounds" : "triangles",
                                     "ray":hit ? "hit" : "broad_phase_false_positive",
                                     "cold_ms":coldMS,"warm_ms":durations])
                    }
                }
            }
        }
        try write(["measurement":"picking_cpu_latency","samples":rows])
    }

    func testHierarchyOperations() throws {
        try requireMeasurement()
        var rows: [[String: Any]] = []
        for depth in [64, 256, 1024, 4096] {
            let scene = Scene()
            var nodes: [Node] = [scene.root]
            for _ in 1..<depth {
                let child = Node()
                child.position = Vector3(1, 0, 0)
                nodes.last!.addChild(child)
                nodes.append(child)
            }
            let leaf = nodes.last!
            _ = leaf.worldMatrix
            var samples: [Double] = []
            for i in 0..<33 {
                let start = ContinuousClock.now
                scene.root.position.x = Float(i + 1)
                let value = leaf.worldPosition.x
                scene.invalidateFixedUpdateComponents()
                scene.update(1 / 60)
                let ms = milliseconds(start.duration(to: .now))
                XCTAssertEqual(value, Float(depth + i))
                if i > 0 { samples.append(ms) }
            }
            rows.append(["depth":depth,"dirty_transform_gather_ms":samples])
            for node in nodes.reversed() { node.removeFromParent() }
        }
        try write(["measurement":"hierarchy_cpu_latency","samples":rows])
    }

    private func milliseconds(_ duration: Duration) -> Double {
        let parts = duration.components
        return Double(parts.seconds) * 1000 + Double(parts.attoseconds) / 1e15
    }

    private func write(_ payload: [String: Any]) throws {
        let env = ProcessInfo.processInfo.environment
        let prefix = try XCTUnwrap(env["ATOMIC_RUNTIME_LIMITS_OUTPUT"])
        let name = payload["measurement"] as! String
        try JSONSerialization.data(withJSONObject: payload, options: [.prettyPrinted, .sortedKeys])
            .write(to: URL(fileURLWithPath: "\(prefix)-\(name).json"))
    }
}
