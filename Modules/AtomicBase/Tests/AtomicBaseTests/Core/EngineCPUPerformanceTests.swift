import XCTest
@testable import AtomicBase

/// Native XCTest baselines for CPU stages which live-render frame timings cannot isolate.
/// Opt in with ATOMIC_CPU_PERF=1 and use Release; ordinary package verification skips these tests.
///
@MainActor
final class EngineCPUPerformanceTests: XCTestCase {
    private let side = 64

    private struct Fixture {
        let scene: Scene
        let camera: CameraComponent
        let cameraNode: Node
        let meshes: [Node]
    }

    private func requirePerformanceRun() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["ATOMIC_CPU_PERF"] == "1",
            "Set ATOMIC_CPU_PERF=1 to run the CPU performance baselines.")
        #if DEBUG
        throw XCTSkip("CPU performance baselines require Release (-O); use swift test -c release.")
        #endif
    }

    private var measurementOptions: XCTMeasureOptions {
        let options = XCTMeasureOptions()
        options.iterationCount = 5
        options.invocationOptions = [.manuallyStart, .manuallyStop]
        return options
    }

    private var metrics: [any XCTMetric] {
        var result: [any XCTMetric] = [XCTClockMetric(), XCTMemoryMetric()]
        // Some host/toolchain combinations do not expose instruction counters to XCTest.
        // Opt in on supported hosts; missing counters must not become fabricated zero CPU work.
        if ProcessInfo.processInfo.environment["ATOMIC_CPU_PERF_INSTRUCTIONS"] == "1" {
            result.append(XCTCPUMetric(limitingToCurrentThread: true))
        }
        return result
    }

    /// A regular XY grid gives analytic hit/miss and bounds expectations without random placement,
    /// GPU resources, or filesystem input. Mesh and material sharing model an instanced scene.
    private func makeFixture() throws -> Fixture {
        let scene = Scene()
        let cameraNode = scene.addCamera(
            position: Vector3(0, 0, 200), lookAt: .zero, fov: 90, far: 400)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let mesh = Primitives.quad(size: 1)
        let material = BasicMaterial(color: Vector3(0.2, 0.4, 0.6))
        var meshes: [Node] = []
        meshes.reserveCapacity(side * side)
        for y in 0..<side {
            for x in 0..<side {
                meshes.append(scene.addMesh(
                    name: "Quad_\(x)_\(y)", mesh: mesh, material: material,
                    position: Vector3(Float(x * 2 - side), Float(y * 2 - side), 0)))
            }
        }
        return Fixture(scene: scene, camera: camera, cameraNode: cameraNode, meshes: meshes)
    }

    private func makeCollector(capturesSceneItems: Bool = false) -> SceneRenderCollector {
        let collector = SceneRenderCollector()
        collector.useSpatialIndex = true
        collector.collectsSceneItems = capturesSceneItems
        return collector
    }

    /// Do not retain a submission across a mutating collect: that would measure caller-induced
    /// copy-on-write of pooled arrays instead of the intended steady-state collector workload.
    private func warmCollector(_ collector: SceneRenderCollector, fixture: Fixture) {
        let submission = collector.collect(scene: fixture.scene, camera: fixture.camera)
        XCTAssertEqual(submission.renderItems.count, side * side)
        XCTAssertEqual(submission.sceneTriangleCount, side * side * 2)
    }

    private func snapshot(_ fixture: Fixture) -> SceneRenderSnapshot {
        let collector = makeCollector(capturesSceneItems: true)
        return SceneRenderSnapshot(
            submission: collector.collect(scene: fixture.scene, camera: fixture.camera),
            camera: RenderCameraSnapshot(camera: fixture.camera),
            capturesViewDependentSets: false)
    }

    func testCachedCollection4096Meshes1000Calls() throws {
        try requirePerformanceRun()
        let fixture = try makeFixture()
        let collector = makeCollector()
        warmCollector(collector, fixture: fixture)
        let calls = 1_000

        measure(metrics: metrics, options: measurementOptions) {
            var visibleCount = 0
            var hits = 0
            self.startMeasuring()
            for _ in 0..<calls {
                let submission = collector.collect(scene: fixture.scene, camera: fixture.camera)
                visibleCount += submission.renderItems.count
                hits += collector.lastCollectWasCacheHit ? 1 : 0
            }
            self.stopMeasuring()
            XCTAssertEqual(visibleCount, self.side * self.side * calls)
            XCTAssertEqual(hits, calls)
        }
    }

    func testCameraOnlyCollection4096Meshes50Frames() throws {
        try requirePerformanceRun()
        let fixture = try makeFixture()
        let collector = makeCollector()
        let frames = 50

        measure(metrics: metrics, options: measurementOptions) {
            fixture.cameraNode.position.x = -0.25
            self.warmCollector(collector, fixture: fixture)
            var visibleCount = 0
            var cacheMisses = 0
            var indexUpdates = 0
            var rebuilds = 0
            self.startMeasuring()
            for frame in 0..<frames {
                fixture.cameraNode.position.x = frame.isMultiple(of: 2) ? 0.25 : -0.25
                let submission = collector.collect(scene: fixture.scene, camera: fixture.camera)
                visibleCount += submission.renderItems.count
                cacheMisses += collector.lastCollectWasCacheHit ? 0 : 1
                indexUpdates += submission.indexEntriesUpdated
                rebuilds += submission.indexRebuildCount
            }
            self.stopMeasuring()
            XCTAssertEqual(visibleCount, self.side * self.side * frames)
            XCTAssertEqual(cacheMisses, frames)
            XCTAssertEqual(indexUpdates, 0)
            XCTAssertEqual(rebuilds, 0)
        }
    }

    func testOneMoverCollection4096Meshes20Frames() throws {
        try requirePerformanceRun()
        let fixture = try makeFixture()
        let collector = makeCollector()
        let mover = fixture.meshes[fixture.meshes.count / 2]
        let frames = 20

        measure(metrics: metrics, options: measurementOptions) {
            mover.position.z = -0.25
            self.warmCollector(collector, fixture: fixture)
            var visibleCount = 0
            var indexUpdates = 0
            var refits = 0
            var rebuilds = 0
            self.startMeasuring()
            for frame in 0..<frames {
                mover.position.z = frame.isMultiple(of: 2) ? 0.25 : -0.25
                let submission = collector.collect(scene: fixture.scene, camera: fixture.camera)
                visibleCount += submission.renderItems.count
                indexUpdates += submission.indexEntriesUpdated
                refits += submission.indexRefitCount
                rebuilds += submission.indexRebuildCount
            }
            self.stopMeasuring()
            XCTAssertEqual(visibleCount, self.side * self.side * frames)
            XCTAssertEqual(indexUpdates, frames, "Exactly one renderable must update per frame.")
            XCTAssertLessThanOrEqual(refits, frames, "At most one refit per update; unused tree maintenance may be eliminated.")
            XCTAssertEqual(rebuilds, 0)
            let submission = collector.collect(scene: fixture.scene, camera: fixture.camera)
            let movedItem = submission.renderItems.first { $0.node === mover }
            XCTAssertEqual(movedItem?.worldMatrix[2, 3], -0.25)
        }
    }

    func testPreCullSnapshot4096Meshes() throws {
        try requirePerformanceRun()
        let fixture = try makeFixture()
        let collector = makeCollector(capturesSceneItems: true)
        let submission = collector.collect(scene: fixture.scene, camera: fixture.camera)
        let camera = RenderCameraSnapshot(camera: fixture.camera)

        measure(metrics: metrics, options: measurementOptions) {
            self.startMeasuring()
            let captured = SceneRenderSnapshot(
                submission: submission, camera: camera, capturesViewDependentSets: false)
            self.stopMeasuring()
            XCTAssertEqual(captured.items.count, self.side * self.side)
            XCTAssertEqual(captured.sceneTriangleCount, self.side * self.side * 2)
            XCTAssertTrue(captured.visibleItems.isEmpty)
            XCTAssertTrue(captured.shadowItems.isEmpty)
            XCTAssertEqual(captured.items.first?.meshID, submission.sceneItems.first?.mesh.id)
        }
    }

    func testBroadPhaseRefit1024Movers20Frames() throws {
        try requirePerformanceRun()
        measureBroadPhaseRefit(gridSide: 32)
    }

    func testBroadPhaseRefit4096Movers20Frames() throws {
        try requirePerformanceRun()
        measureBroadPhaseRefit(gridSide: 64)
    }

    /// Paired sizes expose nonlinear changed-leaf deduplication without asserting a fragile time
    /// ratio. This is the standalone diagnostic object tree, no longer maintained by raster collection;
    /// it is distinct from the triangle acceleration structure.
    private func measureBroadPhaseRefit(gridSide: Int) {
        let boxes = (0..<(gridSide * gridSide)).map { index in
            let center = Vector3(Float(index % gridSide) * 2, Float(index / gridSide) * 2, 0)
            return AxisAlignedBoundingBox(min: center - Vector3(0.5, 0.5, 0.5), max: center + Vector3(0.5, 0.5, 0.5))
        }
        let positive = boxes.map { AxisAlignedBoundingBox(min: $0.min + Vector3(0, 0, 1), max: $0.max + Vector3(0, 0, 1)) }
        let negative = boxes.map { AxisAlignedBoundingBox(min: $0.min - Vector3(0, 0, 1), max: $0.max - Vector3(0, 0, 1)) }
        let payloads = Array(boxes.indices)
        var hierarchy = BoundingVolumeHierarchy(bounds: boxes)
        let frames = 20

        measure(metrics: metrics, options: measurementOptions) {
            hierarchy.refit(changedPayloads: payloads, currentBounds: { negative[$0] })
            self.startMeasuring()
            for frame in 0..<frames {
                let current = frame.isMultiple(of: 2) ? positive : negative
                hierarchy.refit(changedPayloads: payloads, currentBounds: { current[$0] })
            }
            self.stopMeasuring()
            XCTAssertEqual(hierarchy.rootBounds?.min, Vector3(-0.5, -0.5, -1.5))
            XCTAssertEqual(hierarchy.rootBounds?.max, Vector3(Float(gridSide - 1) * 2 + 0.5, Float(gridSide - 1) * 2 + 0.5, -0.5))
            var visited: [Int] = []
            hierarchy.traverse(accept: { $0.max.z < 0 }, visit: { visited.append($0) })
            XCTAssertEqual(visited.sorted(), payloads, "Every refitted leaf must preserve its payload identity.")
        }
    }

    func testBVHBuild8192Triangles() throws {
        try requirePerformanceRun()
        let fixture = try makeFixture()
        let input = snapshot(fixture)

        measure(metrics: metrics, options: measurementOptions) {
            self.startMeasuring()
            let built = RenderAccelerationStructure(snapshot: input)
            self.stopMeasuring()
            XCTAssertEqual(built.triangles.count, self.side * self.side * 2)
            XCTAssertEqual(built.rootBounds?.min, Vector3(-64.5, -64.5, 0))
            XCTAssertEqual(built.rootBounds?.max, Vector3(62.5, 62.5, 0))
            XCTAssertEqual(built.intersect(Ray(origin: Vector3(0.1, 0.2, 10), direction: Vector3(0, 0, -1)))?.distance, 10)
        }
    }

    func testBVHRefit8192Triangles() throws {
        try requirePerformanceRun()
        let fixture = try makeFixture()
        let original = RenderAccelerationStructure(snapshot: snapshot(fixture))
        for node in fixture.meshes { node.position.z = 1 }
        let movedInput = snapshot(fixture)

        measure(metrics: metrics, options: measurementOptions) {
            self.startMeasuring()
            let refitted = original.refit(snapshot: movedInput)
            self.stopMeasuring()
            XCTAssertEqual(refitted?.triangles.count, original.triangles.count)
            XCTAssertEqual(refitted?.nodes.count, original.nodes.count)
            XCTAssertEqual(refitted?.rootBounds?.min, Vector3(-64.5, -64.5, 1))
            XCTAssertEqual(refitted?.rootBounds?.max, Vector3(62.5, 62.5, 1))
            XCTAssertEqual(refitted?.intersect(Ray(origin: Vector3(0.1, 0.2, 10), direction: Vector3(0, 0, -1)))?.distance, 9)
            XCTAssertEqual(original.rootBounds?.min.z, 0, "Refitting must preserve the immutable source.")
        }
    }

    func testBVHTraversal8192MixedRaysReusesScratch() throws {
        try requirePerformanceRun()
        let fixture = try makeFixture()
        let acceleration = RenderAccelerationStructure(snapshot: snapshot(fixture))
        var rays: [Ray] = []
        rays.reserveCapacity(fixture.meshes.count * 2)
        for node in fixture.meshes {
            // One interior hit and one gap miss per quad. Most misses enter the root bounds, so the
            // batch exercises tree traversal rather than only the trivial root-rejection path.
            rays.append(Ray(origin: node.position + Vector3(0.1, 0.2, 10), direction: Vector3(0, 0, -1)))
            rays.append(Ray(origin: node.position + Vector3(0.75, 0.2, 10), direction: Vector3(0, 0, -1)))
        }
        var scratch = RenderAccelerationTraversalScratch()
        for ray in rays { _ = acceleration.intersect(ray, scratch: &scratch) }

        measure(metrics: metrics, options: measurementOptions) {
            var hits = 0
            var distanceSum: Float = 0
            self.startMeasuring()
            for ray in rays {
                if let hit = acceleration.intersect(ray, scratch: &scratch) {
                    hits += 1
                    distanceSum += hit.distance
                }
            }
            self.stopMeasuring()
            XCTAssertEqual(hits, self.side * self.side)
            XCTAssertEqual(distanceSum, Float(self.side * self.side) * 10, accuracy: 0.01)
        }
    }
}
