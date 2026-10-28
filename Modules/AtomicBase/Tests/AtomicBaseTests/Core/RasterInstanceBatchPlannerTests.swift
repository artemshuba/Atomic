import XCTest
@testable import AtomicBase

final class RasterInstanceBatchPlannerTests: XCTestCase {
    @MainActor
    func testCollectorAssignsDenseMaterialIdentityAndExplicitEligibility() throws {
        let scene = Scene()
        let camera = try XCTUnwrap(scene
            .addCamera(position: Vector3(0, 0, 8), lookAt: .zero, fov: 90, far: 30)
            .getComponent(CameraComponent.self))
        let mesh = fixedCubeMesh(id: "00000000-0000-0000-0000-000000000001")
        let sharedMaterial = BasicMaterial(color: Vector3(0.2, 0.4, 0.6))
        scene.addMesh(name: "Shared A", mesh: mesh, material: sharedMaterial, position: Vector3(-2, 0, 0))
        scene.addMesh(name: "Default", mesh: mesh, position: .zero)
        scene.addMesh(name: "Shared B", mesh: mesh, material: sharedMaterial, position: Vector3(2, 0, 0))

        let collector = SceneRenderCollector(renderItemSortMode: .byRenderState)
        let firstStore = RasterRenderItemStore(items: collector.collect(scene: scene, camera: camera).renderItems)
        let secondStore = RasterRenderItemStore(items: collector.collect(scene: scene, camera: camera).renderItems)

        let firstSlotsByName = Dictionary(uniqueKeysWithValues: zip(
            firstStore.cold.map(\.nodeName),
            firstStore.hot.map(\.materialIdentitySlot)
        ))
        let secondSlotsByName = Dictionary(uniqueKeysWithValues: zip(
            secondStore.cold.map(\.nodeName),
            secondStore.hot.map(\.materialIdentitySlot)
        ))

        XCTAssertEqual(firstSlotsByName, secondSlotsByName)
        XCTAssertEqual(firstStore.hot.map(\.instanceBufferIndex), Array(firstStore.hot.indices))
        XCTAssertEqual(secondStore.hot.map(\.instanceBufferIndex), Array(secondStore.hot.indices))
        XCTAssertEqual(firstSlotsByName["Default"], 0)
        let sharedSlot = try XCTUnwrap(firstSlotsByName["Shared A"])
        XCTAssertGreaterThan(sharedSlot, 0)
        XCTAssertEqual(firstSlotsByName["Shared B"], sharedSlot)
        XCTAssertTrue(firstStore.hot.allSatisfy(\.isInstanceBatchEligible))

        let sharedItems = firstStore.hot.filter { $0.materialIdentitySlot == sharedSlot }
        let plan = RasterInstanceBatchPlanner.makePlan(items: sharedItems)
        assertPlan(
            plan,
            ranges: [0..<2],
            firstInstances: [1],
            counts: [2],
            modes: [.instanced],
            instanceCount: 2,
            fallbackCount: 0
        )
    }

    @MainActor
    func testMeshIdentitySplitsRunsExactly() {
        let material = BasicMaterial()
        let items = [
            makeHot(mesh: fixedCubeMesh(id: "00000000-0000-0000-0000-000000000011"), material: material,
                    instanceBufferIndex: 0),
            makeHot(mesh: fixedCubeMesh(id: "00000000-0000-0000-0000-000000000012"), material: material,
                    instanceBufferIndex: 1)
        ]

        let plan = RasterInstanceBatchPlanner.makePlan(items: items)

        assertTwoScalarRuns(plan)
        XCTAssertNotEqual(plan.runs[0].key.mesh.meshID, plan.runs[1].key.mesh.meshID)
    }

    @MainActor
    func testMeshContentVersionSplitsRunsExactly() {
        let material = BasicMaterial()
        let versionZero = fixedCubeMesh(id: "00000000-0000-0000-0000-000000000021")
        var versionOne = versionZero
        versionOne.mutateVertices { vertices in
            vertices[0].position.x += 0.25
        }
        let items = [
            makeHot(mesh: versionZero, material: material, instanceBufferIndex: 0),
            makeHot(mesh: versionOne, material: material, instanceBufferIndex: 1)
        ]

        let plan = RasterInstanceBatchPlanner.makePlan(items: items)

        assertTwoScalarRuns(plan)
        XCTAssertEqual(plan.runs.map(\.key.mesh.meshID), [versionZero.id, versionZero.id])
        XCTAssertEqual(plan.runs.map(\.key.mesh.contentVersion), [versionZero.contentVersion, versionOne.contentVersion])
    }

    @MainActor
    func testMaterialIdentitySlotSplitsRunsExactly() {
        let mesh = fixedCubeMesh(id: "00000000-0000-0000-0000-000000000031")
        let material = BasicMaterial()
        let items = [
            makeHot(mesh: mesh, material: material, materialIdentitySlot: 7, instanceBufferIndex: 0),
            makeHot(mesh: mesh, material: material, materialIdentitySlot: 8, instanceBufferIndex: 1)
        ]

        let plan = RasterInstanceBatchPlanner.makePlan(items: items)

        assertTwoScalarRuns(plan)
        XCTAssertEqual(plan.runs.map(\.key.materialIdentitySlot), [7, 8])
    }

    @MainActor
    func testMaterialKindSplitsRunsExactly() {
        let mesh = fixedCubeMesh(id: "00000000-0000-0000-0000-000000000041")
        let items = [
            makeHot(mesh: mesh, material: BasicMaterial(), materialIdentitySlot: 4, instanceBufferIndex: 0),
            makeHot(mesh: mesh, material: GridMaterial(), materialIdentitySlot: 4, instanceBufferIndex: 1)
        ]

        let plan = RasterInstanceBatchPlanner.makePlan(items: items)

        assertTwoScalarRuns(plan)
        XCTAssertEqual(plan.runs.map(\.key.materialKind), [.basic, .grid])
    }

    @MainActor
    func testRenderLayerSplitsRunsExactly() {
        let mesh = fixedCubeMesh(id: "00000000-0000-0000-0000-000000000051")
        let material = BasicMaterial()
        let items = [
            makeHot(mesh: mesh, material: material, renderLayer: .background, instanceBufferIndex: 0),
            makeHot(mesh: mesh, material: material, renderLayer: .main, instanceBufferIndex: 1)
        ]

        let plan = RasterInstanceBatchPlanner.makePlan(items: items)

        assertTwoScalarRuns(plan)
        XCTAssertEqual(plan.runs.map(\.key.renderLayer), [.background, .main])
    }

    @MainActor
    func testCullModeSplitsRunsExactly() {
        let mesh = fixedCubeMesh(id: "00000000-0000-0000-0000-000000000061")
        let items = [
            makeHot(mesh: mesh, material: BasicMaterial(cullMode: .back), instanceBufferIndex: 0),
            makeHot(mesh: mesh, material: BasicMaterial(cullMode: .front), instanceBufferIndex: 1)
        ]

        let plan = RasterInstanceBatchPlanner.makePlan(items: items)

        assertTwoScalarRuns(plan)
        XCTAssertEqual(plan.runs.map(\.key.cullMode), [.back, .front])
    }

    @MainActor
    func testClipPolicySplitsRunsExactly() {
        let mesh = fixedCubeMesh(id: "00000000-0000-0000-0000-000000000071")
        let material = BasicMaterial()
        let items = [
            makeHot(mesh: mesh, material: material, ignoresClipPlane: false, instanceBufferIndex: 0),
            makeHot(mesh: mesh, material: material, ignoresClipPlane: true, instanceBufferIndex: 1)
        ]

        let plan = RasterInstanceBatchPlanner.makePlan(items: items)

        assertTwoScalarRuns(plan)
        XCTAssertEqual(plan.runs.map(\.key.clipPolicy), [.participates, .exempt])
    }

    @MainActor
    func testIndexedModeSplitsRunsWithOneLogicalAssetID() {
        let id = UUID(uuidString: "00000000-0000-0000-0000-000000000081")!
        let cube = Primitives.cube()
        let indexed = Mesh(id: id, vertices: cube.vertices, indices: cube.indices)
        let nonIndexed = Mesh(id: id, vertices: cube.vertices, indices: [])
        let material = BasicMaterial()
        let items = [
            makeHot(mesh: indexed, material: material, instanceBufferIndex: 0),
            makeHot(mesh: nonIndexed, material: material, instanceBufferIndex: 1)
        ]

        let plan = RasterInstanceBatchPlanner.makePlan(items: items)

        assertTwoScalarRuns(plan)
        XCTAssertEqual(plan.runs.map(\.key.mesh), [
            RenderMeshResourceKey(meshID: id, contentVersion: indexed.contentVersion),
            RenderMeshResourceKey(meshID: id, contentVersion: nonIndexed.contentVersion)
        ])
        XCTAssertEqual(plan.runs.map(\.key.geometryKind), [.indexed, .nonIndexed])
    }

    @MainActor
    func testHiZHoleSplitsRunsWithoutCompactingSnapshotFirstInstance() {
        let mesh = fixedCubeMesh(id: "00000000-0000-0000-0000-000000000091")
        let material = BasicMaterial()
        let items = (0..<5).map { index in
            makeHot(mesh: mesh, material: material, instanceBufferIndex: index, nodeName: "Item \(index)")
        }
        let excluded = Set([items[2].visibilityObjectID])

        let plan = RasterInstanceBatchPlanner.makePlan(items: items, excludedObjectIDs: excluded)

        assertPlan(
            plan,
            ranges: [0..<2, 3..<5],
            firstInstances: [0, 3],
            counts: [2, 2],
            modes: [.instanced, .instanced],
            instanceCount: 4,
            fallbackCount: 0
        )
    }

    @MainActor
    func testFilteredSnapshotIndexGapSplitsOtherwiseCompatibleItems() {
        let mesh = fixedCubeMesh(id: "00000000-0000-0000-0000-000000000092")
        let material = BasicMaterial()
        // Models a pass-local filtered array that retained snapshot records 0 and 2. A single draw
        // with baseInstance 0/count 2 would incorrectly read the omitted record 1, so the gap is a
        // mandatory boundary even though every render-state key field matches.
        let items = [
            makeHot(mesh: mesh, material: material, instanceBufferIndex: 0, nodeName: "Snapshot 0"),
            makeHot(mesh: mesh, material: material, instanceBufferIndex: 2, nodeName: "Snapshot 2")
        ]

        let plan = RasterInstanceBatchPlanner.makePlan(items: items)

        assertPlan(
            plan,
            ranges: [0..<1, 1..<2],
            firstInstances: [0, 2],
            counts: [1, 1],
            modes: [.scalar, .scalar],
            instanceCount: 2,
            fallbackCount: 2
        )
    }

    @MainActor
    func testRepeatedCompatibleRunsStayOrderedAndDoNotMergeAcrossAnotherKey() {
        let mesh = fixedCubeMesh(id: "00000000-0000-0000-0000-000000000101")
        let material = BasicMaterial()
        let slots: [UInt32] = [1, 1, 2, 1, 1]
        let items = slots.enumerated().map { index, slot in
            makeHot(
                mesh: mesh,
                material: material,
                materialIdentitySlot: slot,
                instanceBufferIndex: index,
                nodeName: "Item \(index)"
            )
        }

        let plan = RasterInstanceBatchPlanner.makePlan(items: items)

        assertPlan(
            plan,
            ranges: [0..<2, 2..<3, 3..<5],
            firstInstances: [0, 2, 3],
            counts: [2, 1, 2],
            modes: [.instanced, .scalar, .instanced],
            instanceCount: 5,
            fallbackCount: 1
        )
    }

    @MainActor
    func testManualRenderItemAndSingletonUseScalarFallback() {
        let mesh = fixedCubeMesh(id: "00000000-0000-0000-0000-000000000111")
        let material = BasicMaterial()
        let items = [
            makeHot(mesh: mesh, material: material, instanceBufferIndex: 0, nodeName: "Eligible A"),
            makeHot(mesh: mesh, material: material, eligible: false, instanceBufferIndex: 1, nodeName: "Manual"),
            makeHot(mesh: mesh, material: material, instanceBufferIndex: 2, nodeName: "Eligible B")
        ]

        XCTAssertFalse(items[1].isInstanceBatchEligible)
        let plan = RasterInstanceBatchPlanner.makePlan(items: items)

        assertPlan(
            plan,
            ranges: [0..<1, 1..<2, 2..<3],
            firstInstances: [0, 1, 2],
            counts: [1, 1, 1],
            modes: [.scalar, .scalar, .scalar],
            instanceCount: 3,
            fallbackCount: 3
        )
    }

    @MainActor
    func testAdjacentSharedTransparentItemsRemainOrderedScalarFallbacks() throws {
        let scene = Scene()
        let camera = try XCTUnwrap(scene
            .addCamera(position: Vector3(0, 0, 8), lookAt: .zero, fov: 90, far: 30)
            .getComponent(CameraComponent.self))
        let mesh = fixedCubeMesh(id: "00000000-0000-0000-0000-000000000112")
        let material = BasicMaterial(transmission: 0.5)
        scene.addMesh(name: "Transparent A", mesh: mesh, material: material, position: Vector3(-1, 0, 0))
        scene.addMesh(name: "Transparent B", mesh: mesh, material: material, position: Vector3(1, 0, 0))

        let submission = SceneRenderCollector(renderItemSortMode: .sceneTraversal).collect(scene: scene, camera: camera)
        let store = RasterRenderItemStore(items: submission.renderItems)
        let plan = RasterInstanceBatchPlanner.makePlan(items: store.hot)

        XCTAssertEqual(store.cold.map(\.nodeName), ["Transparent B", "Transparent A"])
        XCTAssertEqual(store.hot.map(\.rasterTransmission), [0.5, 0.5])
        XCTAssertEqual(store.hot.map(\.isInstanceBatchEligible), [false, false])
        assertPlan(
            plan,
            ranges: [0..<1, 1..<2],
            firstInstances: [0, 1],
            counts: [1, 1],
            modes: [.scalar, .scalar],
            instanceCount: 2,
            fallbackCount: 2
        )
    }

    @MainActor
    func testReducedResolutionShaderItemsRemainScalarEvenWithOpaqueBlendPolicy() {
        let mesh = fixedCubeMesh(id: "00000000-0000-0000-0000-000000000113")
        let material = ShaderMaterial(
            shaderID: "atomic.test.instancing.reduced",
            rasterBlendMode: .opaque,
            reducedResolution: RendererReducedResolutionSettings(scale: 0.5)
        )
        let items = [
            makeHot(mesh: mesh, material: material, instanceBufferIndex: 0, nodeName: "Reduced A"),
            makeHot(mesh: mesh, material: material, instanceBufferIndex: 1, nodeName: "Reduced B")
        ]

        XCTAssertEqual(items.map(\.rasterTransmission), [0, 0], "Exercise reduced policy independently of alpha")
        XCTAssertEqual(items.map(\.reducesResolution), [true, true])
        XCTAssertEqual(items.map(\.isInstanceBatchEligible), [false, false])
        let plan = RasterInstanceBatchPlanner.makePlan(items: items)

        assertPlan(
            plan,
            ranges: [0..<1, 1..<2],
            firstInstances: [0, 1],
            counts: [1, 1],
            modes: [.scalar, .scalar],
            instanceCount: 2,
            fallbackCount: 2
        )
    }

    @MainActor
    func testSceneTraversalOrderIsPreservedAcrossSeparatedCompatibleItems() throws {
        let scene = Scene()
        let camera = try XCTUnwrap(scene
            .addCamera(position: Vector3(0, 0, 8), lookAt: .zero, fov: 90, far: 30)
            .getComponent(CameraComponent.self))
        let sharedMesh = fixedCubeMesh(id: "00000000-0000-0000-0000-000000000121")
        let otherMesh = fixedCubeMesh(id: "00000000-0000-0000-0000-000000000122")
        let material = BasicMaterial()
        // Scene traversal is LIFO over root children. Add in reverse so the captured order below is
        // exactly A1, B, A2; the two compatible A items must not jump over B to form a batch.
        scene.addMesh(name: "A2", mesh: sharedMesh, material: material, position: Vector3(2, 0, 0))
        scene.addMesh(name: "B", mesh: otherMesh, material: material, position: .zero)
        scene.addMesh(name: "A1", mesh: sharedMesh, material: material, position: Vector3(-2, 0, 0))

        let submission = SceneRenderCollector(renderItemSortMode: .sceneTraversal).collect(scene: scene, camera: camera)
        let store = RasterRenderItemStore(items: submission.renderItems)
        let plan = RasterInstanceBatchPlanner.makePlan(items: store.hot)

        XCTAssertEqual(store.cold.map(\.nodeName), ["A1", "B", "A2"])
        assertPlan(
            plan,
            ranges: [0..<1, 1..<2, 2..<3],
            firstInstances: [0, 1, 2],
            counts: [1, 1, 1],
            modes: [.scalar, .scalar, .scalar],
            instanceCount: 3,
            fallbackCount: 3
        )
    }

    @MainActor
    func testPlannerUsesCollectorResolvedLODMesh() throws {
        let scene = Scene()
        let lod0 = fixedCubeMesh(id: "00000000-0000-0000-0000-000000000131")
        let lod1 = fixedCubeMesh(id: "00000000-0000-0000-0000-000000000132")
        let material = BasicMaterial()
        let lodNode = scene.addMesh(name: "LOD", mesh: lod0, material: material, position: Vector3(-1, 0, 0))
        try XCTUnwrap(lodNode.getComponent(MeshComponent.self)).levelsOfDetail = [
            MeshLODLevel(minDistance: 8, mesh: lod1)
        ]
        scene.addMesh(name: "Direct LOD1", mesh: lod1, material: material, position: Vector3(1, 0, 0))
        let nearCamera = try XCTUnwrap(scene
            .addCamera(position: Vector3(0, 0, 5), lookAt: .zero, fov: 90, far: 100)
            .getComponent(CameraComponent.self))
        let farCamera = try XCTUnwrap(scene
            .addCamera(position: Vector3(0, 0, 20), lookAt: .zero, fov: 90, far: 100)
            .getComponent(CameraComponent.self))

        let nearItems = RasterRenderItemStore(items: SceneRenderCollector(renderItemSortMode: .sceneTraversal)
            .collect(scene: scene, camera: nearCamera).renderItems).hot
        let farItems = RasterRenderItemStore(items: SceneRenderCollector(renderItemSortMode: .sceneTraversal)
            .collect(scene: scene, camera: farCamera).renderItems).hot
        let nearPlan = RasterInstanceBatchPlanner.makePlan(items: nearItems)
        let farPlan = RasterInstanceBatchPlanner.makePlan(items: farItems)

        XCTAssertEqual(nearItems.map(\.mesh.meshID), [lod1.id, lod0.id])
        assertTwoScalarRuns(nearPlan)
        XCTAssertEqual(farItems.map(\.mesh.meshID), [lod1.id, lod1.id])
        assertPlan(
            farPlan,
            ranges: [0..<2],
            firstInstances: [0],
            counts: [2],
            modes: [.instanced],
            instanceCount: 2,
            fallbackCount: 0
        )
    }

    @MainActor
    func testPlanIsExactlyRepeatableWithHashSetExclusions() {
        let mesh = fixedCubeMesh(id: "00000000-0000-0000-0000-000000000141")
        let material = BasicMaterial()
        let items = (0..<8).map { index in
            makeHot(
                mesh: mesh,
                material: material,
                materialIdentitySlot: index == 4 || index == 5 ? 2 : 1,
                instanceBufferIndex: index,
                nodeName: "Item \(index)"
            )
        }
        let expected = RasterInstanceBatchPlanner.makePlan(
            items: items,
            excludedObjectIDs: Set([items[2].visibilityObjectID, items[6].visibilityObjectID])
        )

        for iteration in 0..<32 {
            let ids = iteration.isMultiple(of: 2)
                ? [items[2].visibilityObjectID, items[6].visibilityObjectID]
                : [items[6].visibilityObjectID, items[2].visibilityObjectID]
            XCTAssertEqual(
                RasterInstanceBatchPlanner.makePlan(items: items, excludedObjectIDs: Set(ids)),
                expected,
                "Planner changed result at deterministic repetition \(iteration)"
            )
        }

        assertPlan(
            expected,
            ranges: [0..<2, 3..<4, 4..<6, 7..<8],
            firstInstances: [0, 3, 4, 7],
            counts: [2, 1, 2, 1],
            modes: [.instanced, .scalar, .instanced, .scalar],
            instanceCount: 6,
            fallbackCount: 2
        )
    }

    @MainActor
    func testCallerOwnedRunBufferIsReplacedWithExactDeterministicResults() {
        let mesh = fixedCubeMesh(id: "00000000-0000-0000-0000-000000000151")
        let material = BasicMaterial()
        let firstItems = (0..<4).map { index in
            makeHot(mesh: mesh, material: material, instanceBufferIndex: index, nodeName: "First \(index)")
        }
        let secondItems = [
            makeHot(mesh: mesh, material: material, instanceBufferIndex: 8, nodeName: "Second")
        ]
        var reusedRuns: [RasterInstanceBatchRun] = []

        let firstCounts = RasterInstanceBatchPlanner.fillRuns(items: firstItems, into: &reusedRuns)
        XCTAssertEqual(firstCounts.instanceCount, 4)
        XCTAssertEqual(firstCounts.fallbackCount, 0)
        XCTAssertEqual(reusedRuns.map(\.itemRange), [0..<4])
        XCTAssertEqual(reusedRuns.map(\.firstInstance), [0])
        XCTAssertEqual(reusedRuns.map(\.mode), [.instanced])

        let sliceCounts = RasterInstanceBatchPlanner.fillRuns(items: firstItems[1..<4], into: &reusedRuns)
        XCTAssertEqual(sliceCounts.instanceCount, 3)
        XCTAssertEqual(sliceCounts.fallbackCount, 0)
        XCTAssertEqual(reusedRuns.map(\.itemRange), [1..<4], "ArraySlice indices must stay directly subscriptable")
        XCTAssertEqual(reusedRuns.map(\.firstInstance), [1])
        XCTAssertEqual(reusedRuns.map(\.mode), [.instanced])

        let secondCounts = RasterInstanceBatchPlanner.fillRuns(items: secondItems, into: &reusedRuns)
        XCTAssertEqual(secondCounts.instanceCount, 1)
        XCTAssertEqual(secondCounts.fallbackCount, 1)
        XCTAssertEqual(reusedRuns.map(\.itemRange), [0..<1], "No stale run from the prior fill may survive")
        XCTAssertEqual(reusedRuns.map(\.firstInstance), [8])
        XCTAssertEqual(reusedRuns.map(\.mode), [.scalar])

        var independentlyFilledRuns: [RasterInstanceBatchRun] = []
        let repeatedCounts = RasterInstanceBatchPlanner.fillRuns(items: secondItems, into: &independentlyFilledRuns)
        XCTAssertEqual(reusedRuns, independentlyFilledRuns)
        XCTAssertEqual(secondCounts.instanceCount, repeatedCounts.instanceCount)
        XCTAssertEqual(secondCounts.fallbackCount, repeatedCounts.fallbackCount)
    }

    @MainActor
    private func makeHot(
        mesh: Mesh,
        material: (any Material)?,
        materialIdentitySlot: UInt32 = 1,
        renderLayer: MeshRenderLayer = .main,
        ignoresClipPlane: Bool = false,
        eligible: Bool = true,
        instanceBufferIndex: Int = 0,
        nodeName: String = "Item"
    ) -> RasterRenderItemHot {
        let node = Node(name: nodeName)
        var item = RenderItem(
            node: node,
            mesh: mesh,
            material: material,
            worldMatrix: node.worldMatrix,
            normalMatrix: node.worldNormalMatrix,
            worldBounds: mesh.bounds,
            renderLayer: renderLayer,
            ignoresClipPlane: ignoresClipPlane
        )
        item.materialIdentitySlot = materialIdentitySlot
        item.isInstanceBatchEligible = eligible
        let materialSnapshot = RasterMaterialSnapshot(material: material)
        return RasterRenderItemHot(item: item, material: materialSnapshot, coldIndex: instanceBufferIndex)
    }

    private func assertTwoScalarRuns(
        _ plan: RasterInstanceBatchPlan,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        assertPlan(
            plan,
            ranges: [0..<1, 1..<2],
            firstInstances: [0, 1],
            counts: [1, 1],
            modes: [.scalar, .scalar],
            instanceCount: 2,
            fallbackCount: 2,
            file: file,
            line: line
        )
    }

    private func assertPlan(
        _ plan: RasterInstanceBatchPlan,
        ranges: [Range<Int>],
        firstInstances: [Int],
        counts: [Int],
        modes: [RasterInstanceRunMode],
        instanceCount: Int,
        fallbackCount: Int,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        XCTAssertEqual(plan.runs.map(\.itemRange), ranges, file: file, line: line)
        XCTAssertEqual(plan.runs.map(\.firstInstance), firstInstances, file: file, line: line)
        XCTAssertEqual(plan.runs.map(\.instanceCount), counts, file: file, line: line)
        XCTAssertEqual(plan.runs.map(\.mode), modes, file: file, line: line)
        XCTAssertEqual(plan.instanceCount, instanceCount, file: file, line: line)
        XCTAssertEqual(plan.fallbackCount, fallbackCount, file: file, line: line)
    }

    private func fixedCubeMesh(id: String) -> Mesh {
        let cube = Primitives.cube()
        return Mesh(id: UUID(uuidString: id)!, vertices: cube.vertices, indices: cube.indices)
    }
}
