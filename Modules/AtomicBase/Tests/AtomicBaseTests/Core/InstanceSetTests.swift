import XCTest
@testable import AtomicBase

/// `InstanceSetComponent` contract: a set draws exactly what the
/// equivalent `MeshComponent` nodes draw, on the instanced and the scalar path, while the per-object
/// passes see one item per cluster.
@MainActor
final class InstanceSetTests: XCTestCase {
    /// A grid of tilted cubes on a ground plane, lit by a shadowing sun: as 150 mesh nodes under one
    /// parent, or as one set on that parent.
    private struct Fixture {
        let scene: Scene
        let camera: Node
        let parent: Node
    }

    private static let cube = Primitives.cube(size: 0.6)
    private static let material = BasicMaterial(color: Vector3(0.8, 0.45, 0.2), roughness: 0.6)

    /// Placement `index` applied to `node`'s local transform.
    private static func place(_ node: Node, _ index: Int) {
        node.position = Vector3(Float(index % 15) - 7, 0.3 + Float(index % 3) * 0.05, Float(index / 15) - 5)
        node.rotation = Vector3(0.1 * Float(index % 5), 0.37 * Float(index), 0)
        node.scale = Vector3(1, 1 + 0.1 * Float(index % 4), 1)
    }

    /// Instance transforms built through `Node`, so both fixtures use exactly the same local matrices
    /// (and an identity parent multiplies them exactly).
    private static func transforms() -> [Matrix4x4] {
        (0..<150).map { index in
            let node = Node(name: "probe")
            place(node, index)
            return node.worldMatrix
        }
    }

    private func makeFixture(asSet: Bool, material: (any Material)? = InstanceSetTests.material) -> Fixture {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.02, 0.03, 0.05), colorEncoding: .linear),
            ambientLight: .color(Vector3(0.15, 0.15, 0.18))
        ))
        let camera = scene.addCamera(position: Vector3(0, 9, 11), lookAt: Vector3(0, 0, 0), fov: 50,
                                     near: 0.1, far: 60)
        let sun = scene.addLight(name: "Sun", type: .directional, color: Vector3(1, 0.95, 0.9), intensity: 2.5,
                                 castsShadows: true, position: Vector3(6, 10, 4))
        sun.lookAt(target: .zero)
        scene.addMesh(name: "Ground", mesh: Primitives.plane(width: 30, depth: 30),
                      material: BasicMaterial(color: Vector3(0.5, 0.55, 0.5)), castsShadows: false)
        let parent = Node(name: "Props")
        scene.root.addChild(parent)
        let transforms = Self.transforms()
        if asSet {
            parent.addComponent(InstanceSetComponent(mesh: Self.cube, material: material, transforms: transforms))
        } else {
            for index in transforms.indices {
                let child = Node(name: "Prop")
                Self.place(child, index)
                child.addComponent(MeshComponent(mesh: Self.cube, material: material))
                parent.addChild(child)
            }
        }
        return Fixture(scene: scene, camera: camera, parent: parent)
    }

    private func render(_ renderer: MetalRenderer, _ fixture: Fixture, _ size: CGSize) async throws -> RenderedImage {
        let image = await renderer.renderImage(scene: fixture.scene, camera: fixture.camera, size: size,
                                               supersampleFactor: 1)
        return try XCTUnwrap(image)
    }

    func testSetRendersPixelExactlyLikeMeshNodesOnBothPathsAndCollapsesPerObjectWork() async throws {
        let renderer = try MetalRenderer()
        let size = CGSize(width: 160, height: 120)
        let meshes = makeFixture(asSet: false)
        let set = makeFixture(asSet: true)

        renderer.usesInstancedMeshDrawing = true
        let reference = try await render(renderer, meshes, size)
        let meshStats = renderer.lastOffscreenRasterStats
        let instanced = try await render(renderer, set, size)
        let setStats = renderer.lastOffscreenRasterStats
        renderer.usesInstancedMeshDrawing = false
        let scalar = try await render(renderer, set, size)

        XCTAssertEqual(instanced.rgba8Pixels, reference.rgba8Pixels, "instanced set must match mesh nodes exactly")
        XCTAssertEqual(scalar.rgba8Pixels, reference.rgba8Pixels, "scalar set must match mesh nodes exactly")
        XCTAssertEqual(setStats.drawnTriangleCount, meshStats.drawnTriangleCount)
        // 150 instances are three clusters (64 + 64 + 22) instead of 150 objects.
        XCTAssertLessThanOrEqual(setStats.forwardMeshDrawCallCount, 4, "ground + at most three cluster draws")
        XCTAssertEqual(setStats.drawnMeshInstanceCount, meshStats.drawnMeshInstanceCount)

        // Moving the set's node moves every instance, exactly like moving the mesh nodes' parent.
        meshes.parent.position = Vector3(1.5, 0, -0.75)
        set.parent.position = Vector3(1.5, 0, -0.75)
        renderer.usesInstancedMeshDrawing = true
        let movedReference = try await render(renderer, meshes, size)
        let movedSet = try await render(renderer, set, size)
        XCTAssertNotEqual(movedReference.rgba8Pixels, reference.rgba8Pixels)
        XCTAssertEqual(movedSet.rgba8Pixels, movedReference.rgba8Pixels)
    }

    func testTransparentSetDrawsPerInstanceSortedLikeMeshNodes() async throws {
        let renderer = try MetalRenderer()
        let size = CGSize(width: 120, height: 90)
        let glass = BasicMaterial(color: Vector3(0.3, 0.6, 0.9), roughness: 0.2, transmission: 0.6)
        let meshes = makeFixture(asSet: false, material: glass)
        let set = makeFixture(asSet: true, material: glass)
        let reference = try await render(renderer, meshes, size)
        let image = try await render(renderer, set, size)
        let differing = zip(image.rgba8Pixels, reference.rgba8Pixels).filter { $0 != $1 }
        XCTAssertEqual(differing.count, 0,
                       "\(differing.count) channels differ, max \(differing.map { abs(Int($0) - Int($1)) }.max() ?? 0)")
    }

    func testTransparentClustersExpandOnlyWhereTheyDraw() throws {
        let glass = BasicMaterial(color: Vector3(0.3, 0.6, 0.9), roughness: 0.2, transmission: 0.6)
        let set = makeFixture(asSet: true, material: glass)
        let camera = try XCTUnwrap(set.camera.getComponent(CameraComponent.self))
        let snapshot = RenderFrameSnapshot(submission: SceneRenderCollector().collect(scene: set.scene, camera: camera),
                                           camera: camera)
        let visible = snapshot.visibleItems.hot.filter { $0.rasterTransmission > 0.001 }
        XCTAssertEqual(visible.count, 150, "drawn back to front one instance at a time")
        XCTAssertEqual(Set(visible.map(\.visibilityObjectID)).count, 150)
        let shadow = snapshot.shadowItems.hot.filter { $0.rasterTransmission > 0.001 }
        XCTAssertEqual(shadow.map(\.instanceCount), [64, 64, 22], "non-casting clusters stay whole for shadows")
        XCTAssertTrue(shadow.allSatisfy { !$0.castsShadow })
    }

    func testCollectorEmitsOneItemPerClusterAndExpandsSceneItems() throws {
        let set = makeFixture(asSet: true)
        let camera = try XCTUnwrap(set.camera.getComponent(CameraComponent.self))
        let collector = SceneRenderCollector()
        collector.collectsSceneItems = true
        let submission = collector.collect(scene: set.scene, camera: camera)
        let clusters = submission.shadowItems.filter { $0.instances != nil }
        XCTAssertEqual(clusters.map(\.instanceCount), [64, 64, 22])
        XCTAssertEqual(submission.sceneItems.filter { $0.node === set.parent }.count, 150,
                       "ray tracing and the path tracer see every instance")
        XCTAssertEqual(submission.sceneTriangleCount, (150 * Self.cube.indices.count + 6) / 3)

        // Clusters are spatially coherent: every instance lies in its cluster's bounds.
        for cluster in clusters {
            let bounds = try XCTUnwrap(cluster.worldBounds)
            for transform in cluster.copyTransforms {
                let origin = Vector3(transform.world[0, 3], transform.world[1, 3], transform.world[2, 3])
                XCTAssertTrue(origin.x >= bounds.min.x && origin.x <= bounds.max.x
                              && origin.z >= bounds.min.z && origin.z <= bounds.max.z)
            }
        }
    }

    func testFrameSnapshotLaysOutClusterRecordsContiguously() throws {
        let set = makeFixture(asSet: true)
        let camera = try XCTUnwrap(set.camera.getComponent(CameraComponent.self))
        let submission = SceneRenderCollector().collect(scene: set.scene, camera: camera)
        let snapshot = RenderFrameSnapshot(submission: submission, camera: camera)
        let store = snapshot.shadowItems
        XCTAssertEqual(store.instanceRecordCount, 150)
        var next = 0
        for item in store.hot {
            XCTAssertEqual(item.instanceBufferIndex, next)
            next += item.instanceCount
        }
        let plan = RasterInstanceBatchPlanner.makePlan(items: store.hot)
        XCTAssertEqual(plan.instanceCount, 150)
        XCTAssertEqual(plan.runs.count, 1, "adjacent clusters of one set merge into one draw")
        XCTAssertEqual(plan.runs.first?.instanceCount, 150)
    }

    func testAssigningTransformsReclustersAndBumpsContent() throws {
        let set = makeFixture(asSet: true)
        let component = try XCTUnwrap(set.parent.getComponent(InstanceSetComponent.self))
        let before = set.scene.revisions.contentRevision
        component.transforms = Array(component.transforms.prefix(10))
        XCTAssertGreaterThan(set.scene.revisions.contentRevision, before)
        let camera = try XCTUnwrap(set.camera.getComponent(CameraComponent.self))
        let submission = SceneRenderCollector().collect(scene: set.scene, camera: camera)
        XCTAssertEqual(submission.shadowItems.filter { $0.instances != nil }.map(\.instanceCount), [10])
    }

    // MARK: - Levels of detail and distances

    /// Each cluster draws the level its nearest point's distance reaches, is not drawn past
    /// `drawDistance` and casts no shadow past `shadowDistance`; the path tracer still sees every
    /// instance at full detail. The cached emission, the uncached index path and the graph walk agree.
    func testClustersChooseLevelsAndDistancesByTheirNearestPoint() throws {
        let coarse = Primitives.cube(size: 0.5)
        enum Path: CaseIterable { case cachedIndex, uncachedIndex, graphWalk }
        for path in Path.allCases {
            let set = makeFixture(asSet: true)
            let component = try XCTUnwrap(set.parent.getComponent(InstanceSetComponent.self))
            let camera = try XCTUnwrap(set.camera.getComponent(CameraComponent.self))
            let eye = set.camera.worldPosition
            // Cluster distances without any distance settings, to place the thresholds between them.
            let plain = SceneRenderCollector().collect(scene: set.scene, camera: camera)
            let distances = Dictionary(uniqueKeysWithValues: plain.shadowItems.filter { $0.instances != nil }.map {
                ($0.instanceCluster, SceneRenderCollector.nearestDistance(to: $0.worldBounds, from: eye))
            })
            let sorted = distances.values.sorted()
            XCTAssertEqual(sorted.count, 3)
            XCTAssertLessThan(sorted[0], sorted[1])
            XCTAssertLessThan(sorted[1], sorted[2])
            let coarseFrom = (sorted[0] + sorted[1]) / 2, beyondDrawn = (sorted[1] + sorted[2]) / 2
            component.levelsOfDetail = [MeshLODLevel(minDistance: coarseFrom, mesh: coarse)]
            component.drawDistance = beyondDrawn
            component.shadowDistance = coarseFrom

            let collector = SceneRenderCollector()
            collector.collectsSceneItems = true
            switch path {
            case .cachedIndex: break
            case .uncachedIndex: collector.usesIndexEmissionCache = false
            case .graphWalk: collector.useSpatialIndex = false
            }
            let submission = collector.collect(scene: set.scene, camera: camera)
            let drawn = submission.renderItems.filter { $0.instances != nil }
            let casters = submission.shadowItems.filter { $0.instances != nil }
            for (cluster, distance) in distances {
                let item = drawn.first { $0.instanceCluster == cluster }
                if distance > beyondDrawn {
                    XCTAssertNil(item, "\(path): cluster \(cluster) at \(distance) m is past the draw distance")
                } else {
                    let expected = distance >= coarseFrom ? coarse.id : Self.cube.id
                    XCTAssertEqual(item?.mesh.id, expected, "\(path): cluster \(cluster) at \(distance) m")
                }
                let caster = casters.first { $0.instanceCluster == cluster }
                XCTAssertEqual(caster != nil, distance <= coarseFrom, "\(path): cluster \(cluster) casting at \(distance) m")
            }
            let traced = submission.sceneItems.filter { $0.node === set.parent }
            XCTAssertEqual(traced.count, 150, "\(path): the path tracer sees every instance")
            XCTAssertTrue(traced.allSatisfy { $0.mesh.id == Self.cube.id }, "\(path): at full detail")
            XCTAssertTrue(submission.activeMeshIDs.contains(coarse.id), "\(path): the drawn level stays resident")
        }
    }

    func testDistanceSettingsBumpContentAndDefaultToDrawingEverything() throws {
        let set = makeFixture(asSet: true)
        let component = try XCTUnwrap(set.parent.getComponent(InstanceSetComponent.self))
        XCTAssertTrue(component.levelsOfDetail.isEmpty)
        XCTAssertNil(component.drawDistance)
        XCTAssertNil(component.shadowDistance)
        var revision = set.scene.revisions.contentRevision
        component.drawDistance = 5
        XCTAssertGreaterThan(set.scene.revisions.contentRevision, revision)
        revision = set.scene.revisions.contentRevision
        component.levelsOfDetail = [MeshLODLevel(minDistance: 1, mesh: Primitives.cube(size: 0.2))]
        XCTAssertGreaterThan(set.scene.revisions.contentRevision, revision)
    }

    /// A set with a minimum draw distance draws, and casts, only its clusters at least that far: the
    /// far half of a model and its impostor. The three collection paths agree.
    func testMinimumDrawDistanceLeavesOutTheNearClusters() throws {
        enum Path: CaseIterable { case cachedIndex, uncachedIndex, graphWalk }
        for path in Path.allCases {
            let set = makeFixture(asSet: true)
            let component = try XCTUnwrap(set.parent.getComponent(InstanceSetComponent.self))
            let camera = try XCTUnwrap(set.camera.getComponent(CameraComponent.self))
            let eye = set.camera.worldPosition
            let plain = SceneRenderCollector().collect(scene: set.scene, camera: camera)
            let distances = Dictionary(uniqueKeysWithValues: plain.shadowItems.filter { $0.instances != nil }.map {
                ($0.instanceCluster, SceneRenderCollector.nearestDistance(to: $0.worldBounds, from: eye))
            })
            let sorted = distances.values.sorted()
            let from = (sorted[0] + sorted[1]) / 2
            component.minimumDrawDistance = from
            let collector = SceneRenderCollector()
            switch path {
            case .cachedIndex: break
            case .uncachedIndex: collector.usesIndexEmissionCache = false
            case .graphWalk: collector.useSpatialIndex = false
            }
            let submission = collector.collect(scene: set.scene, camera: camera)
            for (cluster, distance) in distances {
                let drawn = submission.renderItems.contains { $0.instances != nil && $0.instanceCluster == cluster }
                let casts = submission.shadowItems.contains { $0.instances != nil && $0.instanceCluster == cluster }
                XCTAssertEqual(drawn, distance >= from, "\(path): cluster \(cluster) at \(distance) m drawn")
                XCTAssertEqual(casts, distance >= from, "\(path): cluster \(cluster) at \(distance) m casting")
            }
        }
    }
}
