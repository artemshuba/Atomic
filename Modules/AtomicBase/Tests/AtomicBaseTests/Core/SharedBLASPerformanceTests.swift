import Metal
import QuartzCore
import XCTest
@testable import AtomicBase

/// Opt-in Release builder/command throughput, not viewport cadence or a universal timing threshold.
@MainActor
final class SharedBLASPerformanceTests: XCTestCase {
    func testSharedGeometryColdDeformationRigidAndUnchangedMatrix() throws {
        try XCTSkipUnless(ProcessInfo.processInfo.environment["ATOMIC_BLAS_PERF"] == "1",
                          "Set ATOMIC_BLAS_PERF=1 for the Release acceleration benchmark")
        #if DEBUG
        throw XCTSkip("Acceleration performance measurements require Release")
        #else
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        try XCTSkipUnless(device.supportsRaytracing, "Hardware ray tracing unavailable")
        let queue = try XCTUnwrap(device.makeCommandQueue())
        var records: [[String: Any]] = []
        for count in [4, 128] {
            for phase in ["cold", "deformation", "rigid", "unchanged"] {
                let scene = Scene()
                let cameraNode = scene.addCamera(position: Vector3(0, 0, 60), lookAt: .zero, far: 200)
                let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
                var mesh = Primitives.sphere(radius: 0.5, latitudeSegments: 16, longitudeSegments: 24)
                let nodes = (0..<count).map { index in
                    scene.addMesh(name: "Instance \(index)", mesh: mesh,
                        position: Vector3(Float(index % 16) - 7.5, Float(index / 16), 0))
                }
                let builder = MetalRTAccelerationStructureBuilder(device: device)
                var samples: [[String: Any]] = []
                // Snapshot preparation is deliberately outside the builder CPU measurement.
                for index in -3..<20 {
                    if phase == "cold" { builder.reset() }
                    if phase == "deformation" {
                        mesh.mutateVertices { vertices in
                            for i in vertices.indices { vertices[i].position.y *= index.isMultiple(of: 2) ? 1.001 : 0.999 }
                        }
                        for node in nodes { node.getComponent(MeshComponent.self)?.mesh = mesh }
                    }
                    if phase == "rigid" { nodes[0].position.x += 0.001 }
                    let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
                    try autoreleasepool {
                        let command = try XCTUnwrap(queue.makeCommandBuffer())
                        let start = CACurrentMediaTime()
                        let result = builder.makeFrameResult(snapshot: snapshot, commandBuffer: command)
                        let cpu = CACurrentMediaTime() - start
                        let frame = try XCTUnwrap(result.frame)
                        XCTAssertEqual(frame.instanceCount, count)
                        command.commit()
                        command.waitUntilCompleted()
                        XCTAssertEqual(command.status, .completed)
                        XCTAssertNil(command.error)
                        if index >= 0 {
                            let gpu: Any = command.gpuEndTime > command.gpuStartTime
                                ? (command.gpuEndTime - command.gpuStartTime) * 1000 as Any : NSNull()
                            samples.append(["cpuMilliseconds": cpu * 1000, "gpuMilliseconds": gpu,
                                "built": result.buildStats.bottomLevelBuilt, "reused": result.buildStats.bottomLevelReused,
                                "wholeFrameReused": result.didReuseCachedFrame,
                                "uniqueFrameBLAS": Set(frame.bottomLevelAccelerationStructures.map { ObjectIdentifier($0 as AnyObject) }).count,
                                "frameMemoryBytes": frame.memoryByteCount, "builderMemoryBytes": builder.memoryByteCount])
                        }
                    }
                }
                let record: [String: Any] = ["schema": "atomic.shared-blas-performance@1", "configuration": "Release",
                    "phase": phase, "instances": count, "device": device.name,
                    "os": ProcessInfo.processInfo.operatingSystemVersionString, "samples": samples]
                records.append(record)
            }
        }
        let path = ProcessInfo.processInfo.environment["ATOMIC_BLAS_PERF_RESULT"]
            ?? FileManager.default.temporaryDirectory.appendingPathComponent("atomic-shared-blas-\(getpid()).json").path
        try JSONSerialization.data(withJSONObject: records, options: [.prettyPrinted, .sortedKeys])
            .write(to: URL(fileURLWithPath: path), options: .atomic)
        print("R14_PERF_RESULT \(path)")
        #endif
    }

    func testColdSharedBLASXCTestBaseline() throws {
        try XCTSkipUnless(ProcessInfo.processInfo.environment["ATOMIC_BLAS_PERF"] == "1",
                          "Set ATOMIC_BLAS_PERF=1 for the Release XCTest baseline")
        #if DEBUG
        throw XCTSkip("Acceleration performance measurements require Release")
        #else
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        try XCTSkipUnless(device.supportsRaytracing, "Hardware ray tracing unavailable")
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 20), lookAt: .zero)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let mesh = Primitives.sphere(radius: 0.5, latitudeSegments: 16, longitudeSegments: 24)
        for index in 0..<128 { scene.addMesh(name: "Instance \(index)", mesh: mesh) }
        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let builder = MetalRTAccelerationStructureBuilder(device: device)
        let options = XCTMeasureOptions()
        options.iterationCount = 5
        // End-to-end build/submit/wait/reset throughput; CPU stage samples are recorded above.
        measure(metrics: [XCTClockMetric(), XCTMemoryMetric()], options: options) {
            autoreleasepool {
                builder.reset()
                guard let command = queue.makeCommandBuffer() else { XCTFail("No command buffer"); return }
                let result = builder.makeFrameResult(snapshot: snapshot, commandBuffer: command)
                XCTAssertNotNil(result.frame)
                command.commit()
                command.waitUntilCompleted()
                XCTAssertEqual(command.status, .completed)
                XCTAssertNil(command.error)
            }
        }
        #endif
    }
}
