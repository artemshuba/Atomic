import XCTest
@testable import AtomicBase

/// Equivalence guard for the collector's index emission cache.
///
/// The cache holds per-entry render items and their render-state order across frames, so a frame that
/// only moved the camera or a few objects neither rebuilds the items nor re-sorts them. That is only
/// safe if it is *indistinguishable* from the per-frame build-and-sort path, so these tests drive both
/// paths through the same collector (toggling `usesIndexEmissionCache`) and compare the resulting
/// submissions field by field — including the emitted order and the collected-order tiebreak, which is
/// what the removed sort used to establish.
@MainActor
final class SceneRenderCollectorEmissionCacheTests: XCTestCase {

    // MARK: - Fixtures

    /// A scene with enough shared/distinct materials and meshes that the render-state sort has real
    /// work to do, spread over a volume so camera motion genuinely changes the visible set.
    private func makeMixedScene() throws -> (Scene, CameraComponent, [Node]) {
        let scene = Scene()
        let cameraNode = scene.addCamera(
            position: Vector3(0, 4, 18), lookAt: Vector3(0, 0, 0), fov: 60, far: 400)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))

        let materials: [any Material] = [
            BasicMaterial(color: Vector3(0.8, 0.2, 0.2)),
            BasicMaterial(color: Vector3(0.2, 0.8, 0.2)),
            BasicMaterial(color: Vector3(0.2, 0.2, 0.8)),
            BasicMaterial(color: Vector3(0.7, 0.7, 0.2))
        ]
        let meshes = [Primitives.cube(), Primitives.sphere(), Primitives.quad()]

        var nodes: [Node] = []
        for index in 0..<48 {
            let column = Float(index % 8) - 3.5
            let row = Float(index / 8) - 2.5
            let node = scene.addMesh(
                name: "mesh\(index)",
                mesh: meshes[index % meshes.count],
                material: materials[index % materials.count],
                position: Vector3(column * 3, row * 2, Float(index % 5) * -4)
            )
            nodes.append(node)
        }
        return (scene, camera, nodes)
    }

    /// Everything a downstream pass can observe about one collected item.
    private struct ItemFingerprint: Equatable, CustomStringConvertible {
        let node: ObjectIdentifier
        let meshID: UUID
        let meshContentVersion: UInt64
        let worldBounds: AxisAlignedBoundingBox?
        let worldMatrix: Matrix4x4
        let traversalIndex: Int
        let renderLayer: MeshRenderLayer
        let ignoresClipPlane: Bool
        let materialIdentitySlot: UInt32
        let meshIdentitySlot: UInt32
        let isInstanceBatchEligible: Bool
        let renderSortKey: RenderItemSortKey

        init(_ item: RenderItem) {
            node = ObjectIdentifier(item.node)
            meshID = item.mesh.id
            meshContentVersion = item.mesh.contentVersion
            worldBounds = item.worldBounds
            worldMatrix = item.worldMatrix
            traversalIndex = item.traversalIndex
            renderLayer = item.renderLayer
            ignoresClipPlane = item.ignoresClipPlane
            materialIdentitySlot = item.materialIdentitySlot
            meshIdentitySlot = item.meshIdentitySlot
            isInstanceBatchEligible = item.isInstanceBatchEligible
            renderSortKey = item.renderSortKey
        }

        static func == (lhs: Self, rhs: Self) -> Bool {
            lhs.node == rhs.node
                && lhs.meshID == rhs.meshID
                && lhs.meshContentVersion == rhs.meshContentVersion
                && lhs.worldBounds == rhs.worldBounds
                && lhs.worldMatrix.m == rhs.worldMatrix.m
                && lhs.traversalIndex == rhs.traversalIndex
                && lhs.renderLayer == rhs.renderLayer
                && lhs.ignoresClipPlane == rhs.ignoresClipPlane
                && lhs.materialIdentitySlot == rhs.materialIdentitySlot
                && lhs.meshIdentitySlot == rhs.meshIdentitySlot
                && lhs.isInstanceBatchEligible == rhs.isInstanceBatchEligible
                && lhs.renderSortKey == rhs.renderSortKey
        }

        var description: String { "node \(node) mesh \(meshID) traversal \(traversalIndex)" }
    }

    private struct SubmissionFingerprint: Equatable {
        let renderItems: [ItemFingerprint]
        let shadowItems: [ItemFingerprint]
        let sceneItems: [ItemFingerprint]
        let activeMeshIDs: Set<UUID>
        let activeMeshResourceKeys: Set<RenderMeshResourceKey>?
        let culledMeshCount: Int
        let sceneVertexCount: Int
        let sceneTriangleCount: Int
        let activeTextureReferences: Set<TextureReference>

        init(_ submission: SceneRenderSubmission) {
            renderItems = submission.renderItems.map(ItemFingerprint.init)
            shadowItems = submission.shadowItems.map(ItemFingerprint.init)
            sceneItems = submission.sceneItems.map(ItemFingerprint.init)
            activeMeshIDs = submission.activeMeshIDs
            activeMeshResourceKeys = submission.activeMeshResourceKeys
            culledMeshCount = submission.culledMeshCount
            sceneVertexCount = submission.sceneVertexCount
            sceneTriangleCount = submission.sceneTriangleCount
            activeTextureReferences = submission.activeTextureReferences
        }
    }

    /// Collects `scene` once through a freshly seeded collector on the requested path. A fresh
    /// collector per sample removes any dependence on what the previous sample cached.
    private func fingerprint(
        scene: Scene,
        camera: CameraComponent,
        usesEmissionCache: Bool,
        collectsSceneItems: Bool = false
    ) -> (SubmissionFingerprint, usedCache: Bool) {
        let collector = SceneRenderCollector()
        collector.useSpatialIndex = true
        collector.collectsSceneItems = collectsSceneItems
        collector.usesIndexEmissionCache = usesEmissionCache
        let submission = collector.collect(scene: scene, camera: camera)
        return (SubmissionFingerprint(submission), collector.lastCollectUsedEmissionCache)
    }

    // MARK: - Equivalence

    /// The cached path and the build-and-sort path must produce identical submissions — same items, in
    /// the same order, with the same collected-order tiebreak.
    func testEmissionCacheMatchesBuildAndSortOnFirstCollect() throws {
        let (scene, camera, _) = try makeMixedScene()

        let (cached, usedCache) = fingerprint(scene: scene, camera: camera, usesEmissionCache: true)
        let (legacy, usedLegacy) = fingerprint(scene: scene, camera: camera, usesEmissionCache: false)

        XCTAssertTrue(usedCache, "the mixed scene must be eligible for the emission cache")
        XCTAssertFalse(usedLegacy, "the control must take the build-and-sort path")
        XCTAssertFalse(cached.renderItems.isEmpty, "the fixture must produce visible items")
        XCTAssertEqual(cached.renderItems, legacy.renderItems, "emitted order or item content diverged")
        XCTAssertEqual(cached, legacy)
    }

    /// The `sceneItems` pre-cull set (path tracer / RT input) must keep entry order too.
    func testEmissionCacheMatchesBuildAndSortWithSceneItems() throws {
        let (scene, camera, _) = try makeMixedScene()

        let (cached, _) = fingerprint(
            scene: scene, camera: camera, usesEmissionCache: true, collectsSceneItems: true)
        let (legacy, _) = fingerprint(
            scene: scene, camera: camera, usesEmissionCache: false, collectsSceneItems: true)

        XCTAssertFalse(cached.sceneItems.isEmpty)
        XCTAssertEqual(cached.sceneItems, legacy.sceneItems)
        XCTAssertEqual(cached, legacy)
    }

    /// The cache's whole purpose is surviving camera motion, which is also what changes the visible
    /// subset. Walk the camera across the scene and require equivalence at every step, on one collector
    /// that keeps its cache (so later steps are genuine cache reuse, not rebuilds).
    func testEmissionCacheMatchesUnderCameraMotion() throws {
        let (scene, camera, _) = try makeMixedScene()
        let cameraNode = try XCTUnwrap(camera.node)

        let cachedCollector = SceneRenderCollector()
        cachedCollector.useSpatialIndex = true
        cachedCollector.collectsSceneItems = false

        for step in 0..<24 {
            cameraNode.position = Vector3(Float(step) * 1.5 - 18, 4 + Float(step % 3), 18 - Float(step))
            let cached = SubmissionFingerprint(cachedCollector.collect(scene: scene, camera: camera))
            XCTAssertTrue(
                cachedCollector.lastCollectUsedEmissionCache,
                "step \(step): a camera-only frame must emit from the cache")
            let (legacy, _) = fingerprint(scene: scene, camera: camera, usesEmissionCache: false)
            XCTAssertEqual(cached, legacy, "camera step \(step) diverged")
        }
    }

    /// Moving objects must refresh exactly the moved entries' cached items — a stale world matrix here
    /// would render the object at last frame's position.
    func testEmissionCacheMatchesUnderObjectMotion() throws {
        let (scene, camera, nodes) = try makeMixedScene()

        let cachedCollector = SceneRenderCollector()
        cachedCollector.useSpatialIndex = true
        cachedCollector.collectsSceneItems = false
        _ = cachedCollector.collect(scene: scene, camera: camera)

        for step in 1...16 {
            // A different, overlapping subset each step, including nodes leaving/entering the frustum.
            for (index, node) in nodes.enumerated() where index % (step % 5 + 2) == 0 {
                node.position = Vector3(
                    node.position.x + Float(step % 3) * 0.75,
                    node.position.y + sin(Float(step)) * 1.5,
                    node.position.z - Float(step % 4) * 1.25
                )
            }
            let cached = SubmissionFingerprint(cachedCollector.collect(scene: scene, camera: camera))
            let (legacy, _) = fingerprint(scene: scene, camera: camera, usesEmissionCache: false)
            XCTAssertEqual(cached, legacy, "object-motion step \(step) diverged")
        }
    }

    /// Content changes (add/remove/visibility/material) must re-derive the cache, not patch it.
    func testEmissionCacheRebuildsOnContentChange() throws {
        let (scene, camera, nodes) = try makeMixedScene()

        let cachedCollector = SceneRenderCollector()
        cachedCollector.useSpatialIndex = true
        cachedCollector.collectsSceneItems = false
        _ = cachedCollector.collect(scene: scene, camera: camera)

        func assertMatchesLegacy(_ label: String) {
            let cached = SubmissionFingerprint(cachedCollector.collect(scene: scene, camera: camera))
            let (legacy, _) = fingerprint(scene: scene, camera: camera, usesEmissionCache: false)
            XCTAssertEqual(cached, legacy, "\(label) diverged")
        }

        nodes[3].isVisible = false
        assertMatchesLegacy("hiding a node")

        scene.addMesh(
            name: "late", mesh: Primitives.sphere(),
            material: BasicMaterial(color: Vector3(0.9, 0.1, 0.9)), position: Vector3(1, 1, 1))
        assertMatchesLegacy("adding a node")

        let component = try XCTUnwrap(nodes[7].getComponent(MeshComponent.self))
        component.material = BasicMaterial(color: Vector3(0.05, 0.05, 0.05))
        assertMatchesLegacy("reassigning a material")

        nodes[11].removeFromParent()
        assertMatchesLegacy("removing a node")
    }

    /// Level-of-detail resolves the mesh per frame against the camera, which moves the mesh slot and
    /// the sort key — such a scene must fall back to build-and-sort rather than trust a stale order.
    func testLevelOfDetailSceneOptsOutOfTheCache() throws {
        let (scene, camera, nodes) = try makeMixedScene()
        let component = try XCTUnwrap(nodes[0].getComponent(MeshComponent.self))
        component.levelsOfDetail = [MeshLODLevel(minDistance: 5, mesh: Primitives.quad())]

        let collector = SceneRenderCollector()
        collector.useSpatialIndex = true
        collector.collectsSceneItems = false
        let cached = SubmissionFingerprint(collector.collect(scene: scene, camera: camera))
        XCTAssertFalse(
            collector.lastCollectUsedEmissionCache,
            "a level-of-detail scene must not emit from the cache")

        let (legacy, _) = fingerprint(scene: scene, camera: camera, usesEmissionCache: false)
        XCTAssertEqual(cached, legacy)
    }

    func testWarmGenerationAndPaddingEditsDoNotRebuildEmissionItems() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 30), lookAt: .zero, far: 200)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let material = BasicMaterial()
        let nodes = (0..<16).map { i in
            scene.addMesh(name: "Unique \(i)", mesh: Primitives.cube(), material: material,
                          position: Vector3(Float(i) - 8, 0, 0))
        }
        let collector = SceneRenderCollector()
        collector.useSpatialIndex = true
        collector.collectsSceneItems = true
        _ = collector.collect(scene: scene, camera: camera)
        XCTAssertEqual(collector.emissionItemsRebuilt, 16)
        let component = try XCTUnwrap(nodes[0].getComponent(MeshComponent.self))
        for phase in 0..<2 {
            if phase == 0 { component.boundsPadding = 2 }
            else {
                var mesh = component.mesh
                mesh.mutateVertices { $0[0].position.x -= 1 }
                component.mesh = mesh
            }
            let current = collector.collect(scene: scene, camera: camera)
            let (reference, _) = fingerprint(scene: scene, camera: camera, usesEmissionCache: false, collectsSceneItems: true)
            XCTAssertEqual(SubmissionFingerprint(current), reference)
            XCTAssertEqual(collector.emissionItemsRebuilt, 0)
            XCTAssertEqual(collector.emissionSortCount, 0)
            XCTAssertEqual(current.sceneItems.first { $0.node === nodes[0] }?.mesh.contentVersion, component.mesh.contentVersion)
            XCTAssertEqual(current.sceneItems.first { $0.node === nodes[0] }?.worldBounds, component.worldBounds)
        }
    }

    func testWarmEmissionRetainsMaterialBindingSlotsForSnapshotMemo() throws {
        let (scene, camera, nodes) = try makeMixedScene()
        let collector = SceneRenderCollector()
        collector.useSpatialIndex = true
        let initial = collector.collect(scene: scene, camera: camera)
        let slots = try XCTUnwrap(initial.materialBindings).map(\.slot)
        XCTAssertTrue(slots.allSatisfy { $0 > 0 })
        nodes[0].position.z -= 1
        let updated = collector.collect(scene: scene, camera: camera)
        XCTAssertEqual(try XCTUnwrap(updated.materialBindings).map(\.slot), slots,
                       "A cache hit must seed the frame memo under the slots carried by its items")
    }


    func testCompleteSharedGenerationAndTopologyReplacementPreservesFrozenCapture() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 30), lookAt: .zero, far: 200)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let material = BasicMaterial()
        let original = Primitives.cube()
        var changed = original
        let nodes = (0..<4).map { i in
            scene.addMesh(name: "Shared \(i)", mesh: original, material: material,
                          position: Vector3(Float(i) * 2 - 3, 0, 0))
        }
        _ = scene.addMesh(name: "Other", mesh: Primitives.cube(), material: material, position: Vector3(0, 3, 0))
        let collector = SceneRenderCollector()
        collector.useSpatialIndex = true
        collector.collectsSceneItems = true
        let initial = collector.collect(scene: scene, camera: camera)
        let oldKeys = initial.activeMeshResourceKeys
        let frozen = SceneRenderSnapshot(submission: initial, camera: camera)
        for phase in 0..<3 {
            if phase == 0 { changed.mutateVertices { $0[0].position.x -= 2 } }
            if phase == 1 { changed.vertices = []; changed.indices = [] }
            if phase == 2 { changed.vertices = original.vertices; changed.indices = Array(original.indices.prefix(3)) }
            for node in nodes { node.getComponent(MeshComponent.self)?.mesh = changed }
            let current = collector.collect(scene: scene, camera: camera)
            let (reference, _) = fingerprint(scene: scene, camera: camera, usesEmissionCache: false, collectsSceneItems: true)
            XCTAssertEqual(SubmissionFingerprint(current), reference)
            XCTAssertEqual(collector.emissionItemsRebuilt, 0)
            XCTAssertEqual(collector.emissionSortCount, 0)
            XCTAssertEqual(current.activeMeshResourceKeys?.count, 2)
            XCTAssertTrue(current.activeMeshResourceKeys?.contains(RenderMeshResourceKey(meshID: changed.id, contentVersion: changed.contentVersion)) == true)
            XCTAssertEqual(initial.activeMeshResourceKeys, oldKeys)
            XCTAssertEqual(frozen.items.filter { $0.meshID == original.id }.map(\.meshContentVersion),
                           Array(repeating: original.contentVersion, count: 4))
            XCTAssertEqual(frozen.sceneTriangleCount, 60)
        }
    }

    func testGenerationSplitMergeAndCullPolicyUseOrderedFullFallback() throws {
        for sortMode in [RenderItemSortMode.sceneTraversal, .byRenderState] {
            let scene = Scene()
            let cameraNode = scene.addCamera(position: Vector3(0, 0, 30), lookAt: .zero, far: 200)
            let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
            let material = BasicMaterial()
            let original = Primitives.cube()
            var changed = original
            changed.mutateVertices { $0[0].position.x -= 1 }
            var merged = original
            merged.mutateVertices { $0[0].position.y += 1 }
            let nodes = (0..<6).map { i in
                scene.addMesh(name: "Shared \(i)", mesh: original, material: material,
                              position: Vector3(Float(i) * 2 - 5, 0, 0))
            }
            let collector = SceneRenderCollector(renderItemSortMode: sortMode)
            collector.useSpatialIndex = true
            collector.collectsSceneItems = true
            _ = collector.collect(scene: scene, camera: camera)
            for phase in 0..<5 {
                switch phase {
                case 0: nodes[0].getComponent(MeshComponent.self)?.mesh = changed // split
                case 1: for node in nodes { node.getComponent(MeshComponent.self)?.mesh = changed } // merge into existing key
                case 2: nodes[0].getComponent(MeshComponent.self)?.mesh = original // split again
                case 3: for node in nodes { node.getComponent(MeshComponent.self)?.mesh = merged } // merge into a new key
                default: material.cullMode = .none
                }
                let current = collector.collect(scene: scene, camera: camera)
                let reference = SceneRenderCollector(renderItemSortMode: sortMode)
                reference.useSpatialIndex = false
                reference.collectsSceneItems = true
                XCTAssertEqual(SubmissionFingerprint(current), SubmissionFingerprint(reference.collect(scene: scene, camera: camera)))
                XCTAssertEqual(collector.emissionItemsRebuilt, 6)
                XCTAssertEqual(collector.emissionSortCount, sortMode == .byRenderState ? 1 : 0)
                XCTAssertEqual(current.activeMeshResourceKeys?.count, phase == 0 || phase == 2 ? 2 : 1)
            }
        }
    }

}
