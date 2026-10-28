import Metal
import XCTest
@testable import AtomicBase

/// Realtime acceleration-structure lifecycle.
///
/// The contract under test is a split: *geometry identity* (which meshes exist and their content
/// versions) decides whether an acceleration structure is built; *instance placement* (world and
/// material-UV transforms) decides whether the existing one is refit. Movement must therefore never be
/// read as a topology change, and a device that resolved hardware ray tracing must build no CPU BVH at
/// all — the Metal RT builder already owns that partition.
///
/// The counters are deterministic (no wall-clock), so these assertions are the machine-checkable form of
/// "one moving object no longer costs a full-scene rebuild".
final class PathTracerAccelerationLifecycleTests: XCTestCase {

    // MARK: - Key split

    @MainActor
    func testMovementChangesPlacementKeyButNotGeometryContentKey() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero, fov: 60, far: 50)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let mover = scene.addMesh(name: "Mover", mesh: Primitives.cube(size: 1), material: BasicMaterial())
        scene.addMesh(name: "Static", mesh: Primitives.cube(size: 1), material: BasicMaterial(), position: Vector3(3, 0, 0))

        let before = SceneRenderSnapshot.make(scene: scene, camera: camera)
        mover.position = Vector3(0, 1.5, 0)
        let after = SceneRenderSnapshot.make(scene: scene, camera: camera)

        XCTAssertEqual(
            PathTracerGeometryContentKey(snapshot: before),
            PathTracerGeometryContentKey(snapshot: after),
            "moving an object must not change geometry identity"
        )
        XCTAssertNotEqual(
            PathTracerInstancePlacementKey(snapshot: before),
            PathTracerInstancePlacementKey(snapshot: after),
            "moving an object must change instance placement"
        )
        XCTAssertNotEqual(
            PathTracerGeometryKey(snapshot: before),
            PathTracerGeometryKey(snapshot: after),
            "the combined key still moves — it is what the hardware builder keys whole-frame reuse on"
        )
    }

    @MainActor
    func testMeshContentEditChangesGeometryContentKey() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero, fov: 60, far: 50)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let node = scene.addMesh(name: "Deformer", mesh: Primitives.cube(size: 1), material: BasicMaterial())
        let meshComponent = try XCTUnwrap(node.getComponent(MeshComponent.self))

        let before = SceneRenderSnapshot.make(scene: scene, camera: camera)
        meshComponent.mesh.vertices[0].position = meshComponent.mesh.vertices[0].position + Vector3(0, 0.25, 0)
        let after = SceneRenderSnapshot.make(scene: scene, camera: camera)

        XCTAssertNotEqual(
            PathTracerGeometryContentKey(snapshot: before),
            PathTracerGeometryContentKey(snapshot: after),
            "editing vertices bumps the mesh content version, which is a real geometry change"
        )
    }

    @MainActor
    func testUVTransformChangeIsPlacementNotGeometry() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero, fov: 60, far: 50)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let material = TextureMaterial()
        scene.addMesh(name: "Scroller", mesh: Primitives.quad(size: 2), material: material)

        let before = SceneRenderSnapshot.make(scene: scene, camera: camera)
        material.uvTransform = MaterialUVTransform(offset: Vector2(0.25, 0), scale: Vector2(2, 2))
        let after = SceneRenderSnapshot.make(scene: scene, camera: camera)

        XCTAssertEqual(
            PathTracerGeometryContentKey(snapshot: before),
            PathTracerGeometryContentKey(snapshot: after)
        )
        XCTAssertNotEqual(
            PathTracerInstancePlacementKey(snapshot: before),
            PathTracerInstancePlacementKey(snapshot: after),
            "UVs are baked into the structure's triangles, so a UV transform must trigger a refit"
        )
    }

    // MARK: - Refit

    @MainActor
    func testRefitRebakesMovedTrianglesAndKeepsTreeTopology() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 8), lookAt: .zero, fov: 60, far: 60)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let mover = scene.addMesh(name: "Mover", mesh: Primitives.cube(size: 1), material: BasicMaterial())
        for index in 0..<6 {
            scene.addMesh(
                name: "Static\(index)",
                mesh: Primitives.cube(size: 1),
                material: BasicMaterial(),
                position: Vector3(Float(index) - 3, -2, 0)
            )
        }

        let before = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let built = RenderAccelerationStructure(snapshot: before)
        let movedBy = Vector3(0, 2, 0)
        mover.position = movedBy
        let after = SceneRenderSnapshot.make(scene: scene, camera: camera)

        let refitted = try XCTUnwrap(built.refit(snapshot: after))
        let rebuilt = RenderAccelerationStructure(snapshot: after)

        XCTAssertEqual(refitted.nodes.count, built.nodes.count, "a refit keeps the tree it was built with")
        XCTAssertEqual(refitted.rootNodeIndex, built.rootNodeIndex)
        XCTAssertEqual(refitted.triangles.count, built.triangles.count)

        // The snapshot's item order is the renderer's, not the scene-insertion order, so find the moved
        // item by the only thing that changed: its world transform.
        let movedGeometryIndex = try XCTUnwrap(
            after.items.indices.first { before.items[$0].worldMatrix.m != after.items[$0].worldMatrix.m }
        )

        // Every triangle keeps its slot and identity; only the mover's world positions moved, by exactly
        // the applied translation.
        for (index, triangle) in refitted.triangles.enumerated() {
            let source = built.triangles[index]
            XCTAssertEqual(triangle.geometryIndex, source.geometryIndex)
            XCTAssertEqual(triangle.triangleIndex, source.triangleIndex)
            let expectedOffset = source.geometryIndex == movedGeometryIndex ? movedBy : .zero
            assertEqual(triangle.v0, source.v0 + expectedOffset, "v0[\(index)]")
            assertEqual(triangle.v1, source.v1 + expectedOffset, "v1[\(index)]")
            assertEqual(triangle.v2, source.v2 + expectedOffset, "v2[\(index)]")
        }

        // The refit bounds must still enclose the moved geometry, so traversal finds it where a
        // from-scratch rebuild does.
        let ray = Ray(origin: Vector3(0, 2, 8), direction: Vector3(0, 0, -1))
        let refitHit = try XCTUnwrap(refitted.intersect(ray), "refit tree must find the moved object")
        let rebuiltHit = try XCTUnwrap(rebuilt.intersect(ray))
        XCTAssertEqual(refitHit.distance, rebuiltHit.distance, accuracy: 1e-4)
        // And the object's old location must now be empty in both.
        XCTAssertNil(refitted.intersect(Ray(origin: Vector3(0, 0, 8), direction: Vector3(0, 0, -1))))
    }

    @MainActor
    func testRefitRebakesUVsFromTheCurrentMaterial() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero, fov: 60, far: 50)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let material = TextureMaterial()
        scene.addMesh(name: "Scroller", mesh: Primitives.quad(size: 2), material: material)

        let before = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let built = RenderAccelerationStructure(snapshot: before)
        material.uvTransform = MaterialUVTransform(offset: Vector2(0.5, 0), scale: Vector2(1, 1))
        let after = SceneRenderSnapshot.make(scene: scene, camera: camera)

        let refitted = try XCTUnwrap(built.refit(snapshot: after))
        for (index, triangle) in refitted.triangles.enumerated() {
            XCTAssertEqual(triangle.uv0.x, built.triangles[index].uv0.x + 0.5, accuracy: 1e-5)
            XCTAssertEqual(triangle.uv0.y, built.triangles[index].uv0.y, accuracy: 1e-5)
        }
    }

    @MainActor
    func testRefitRejectsATopologyChange() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero, fov: 60, far: 50)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addMesh(name: "A", mesh: Primitives.cube(size: 1), material: BasicMaterial())
        let removable = scene.addMesh(name: "B", mesh: Primitives.cube(size: 1), material: BasicMaterial(), position: Vector3(2, 0, 0))

        let before = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let built = RenderAccelerationStructure(snapshot: before)
        removable.removeFromParent()
        let after = SceneRenderSnapshot.make(scene: scene, camera: camera)

        XCTAssertNil(built.refit(snapshot: after), "a removed mesh cannot be refit — the caller must rebuild")
    }

    @MainActor
    func testRefitQualityGuardFallsBackToARebuildWhenAnObjectFliesAway() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero, fov: 60, far: 5000)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let mover = scene.addMesh(name: "Mover", mesh: Primitives.cube(size: 1), material: BasicMaterial())
        scene.addMesh(name: "Static", mesh: Primitives.cube(size: 1), material: BasicMaterial(), position: Vector3(1, 0, 0))

        let before = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let built = RenderAccelerationStructure(snapshot: before)
        let builtArea = try XCTUnwrap(built.rootBounds?.surfaceArea)

        mover.position = Vector3(0.2, 0, 0)
        let nudged = try XCTUnwrap(built.refit(snapshot: SceneRenderSnapshot.make(scene: scene, camera: camera)))
        XCTAssertTrue(
            MetalPathTracerPass.refitPreservesQuality(nudged, builtRootSurfaceArea: builtArea),
            "a small move stays inside the refit budget"
        )

        mover.position = Vector3(500, 0, 0)
        let flung = try XCTUnwrap(built.refit(snapshot: SceneRenderSnapshot.make(scene: scene, camera: camera)))
        XCTAssertFalse(
            MetalPathTracerPass.refitPreservesQuality(flung, builtRootSurfaceArea: builtArea),
            "an object that left its build-time cluster must trip the rebuild threshold"
        )
    }

    // MARK: - Primitive-ordered attribute packing (hardware lane)

    @MainActor
    func testPrimitiveOrderedPackingMatchesInstancePrimitiveOffsets() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero, fov: 60, far: 50)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addMesh(name: "A", mesh: Primitives.cube(size: 1), material: BasicMaterial())
        scene.addMesh(name: "B", mesh: Primitives.quad(size: 2), material: BasicMaterial(), position: Vector3(2, 0, 0))
        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)

        let totalTriangleCount = snapshot.items.reduce(0) { $0 + $1.triangleCount }
        var packed = Array(repeating: GPUPathTracerTriangle.empty, count: totalTriangleCount)
        var primitiveStart = 0
        for item in snapshot.items {
            MetalPathTracerPass.packPrimitiveOrderedTriangles(
                from: item,
                into: &packed,
                range: primitiveStart..<(primitiveStart + item.triangleCount),
                textureSlotsByReference: [:],
                motionRows: (SIMD4<Float>(1, 0, 0, 0), SIMD4<Float>(0, 1, 0, 0), SIMD4<Float>(0, 0, 1, 0))
            )
            primitiveStart += item.triangleCount
        }

        // `packTriangles` is the layout the raster RT reflection fallback already indexes with
        // `instancePrimitiveOffsets[instance] + primitive_id`; the hardware path-tracer lane must agree
        // with it entry for entry.
        let reference = MetalPathTracerPass.packTriangles(from: snapshot)
        XCTAssertEqual(packed.count, totalTriangleCount)
        XCTAssertEqual(reference.count, totalTriangleCount)
        for index in 0..<totalTriangleCount {
            assertEqual(packed[index].v0, reference[index].v0, "v0[\(index)]")
            assertEqual(packed[index].v1, reference[index].v1, "v1[\(index)]")
            assertEqual(packed[index].v2, reference[index].v2, "v2[\(index)]")
            assertEqual(
                packed[index].normalAndLighting,
                reference[index].normalAndLighting,
                "normal[\(index)]"
            )
        }
    }

    @MainActor
    func testDegenerateTrianglesKeepPrimitiveAlignment() throws {
        // A mesh whose middle triangle is degenerate (all three corners coincident). Dropping it would
        // shift every later instance's attributes by one slot against the builder's primitive offsets.
        let white = Vector3(1, 1, 1)
        let mesh = Mesh(
            vertices: [
                Vertex(position: Vector3(0, 0, 0), color: white),
                Vertex(position: Vector3(1, 0, 0), color: white),
                Vertex(position: Vector3(0, 1, 0), color: white),
                Vertex(position: Vector3(2, 0, 0), color: white),
                Vertex(position: Vector3(2, 0, 0), color: white),
                Vertex(position: Vector3(2, 0, 0), color: white),
                Vertex(position: Vector3(0, 0, 1), color: white),
                Vertex(position: Vector3(1, 0, 1), color: white),
                Vertex(position: Vector3(0, 1, 1), color: white)
            ],
            indices: []
        )
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero, fov: 60, far: 50)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addMesh(name: "Degenerate", mesh: mesh, material: BasicMaterial())
        scene.addMesh(name: "Next", mesh: Primitives.quad(size: 1), material: BasicMaterial(), position: Vector3(4, 0, 0))
        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)

        let packed = MetalPathTracerPass.packTriangles(from: snapshot)
        XCTAssertEqual(
            packed.count,
            snapshot.items.reduce(0) { $0 + $1.triangleCount },
            "a degenerate triangle keeps an empty slot instead of collapsing the range"
        )
    }

    @MainActor
    func testMaterialTextureReferencesAreStableUnderMovement() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero, fov: 60, far: 50)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        var nodes: [Node] = []
        for index in 0..<4 {
            let material = TextureMaterial(
                diffuse: .file(URL(fileURLWithPath: "/tmp/atomic-lifecycle-\(index).png"), colorEncoding: .sRGB)
            )
            nodes.append(scene.addMesh(
                name: "Textured\(index)",
                mesh: Primitives.cube(size: 1),
                material: material,
                position: Vector3(Float(index) * 2, 0, 0)
            ))
        }
        let mover = try XCTUnwrap(nodes.first)

        let before = MetalPathTracerPass.materialTextureReferences(
            from: SceneRenderSnapshot.make(scene: scene, camera: camera)
        )
        mover.position = Vector3(0, 40, 0) // far enough to reorder any spatial (BVH) traversal
        let after = MetalPathTracerPass.materialTextureReferences(
            from: SceneRenderSnapshot.make(scene: scene, camera: camera)
        )

        XCTAssertEqual(before.count, 4)
        XCTAssertEqual(
            before,
            after,
            "the atlas content key is this list; movement must not reshuffle it into a full repack"
        )
    }

    // MARK: - Pass lifecycle (GPU)

    /// A scene with one continuously moving object must build the software BVH once and then only refit,
    /// no matter how many static objects surround the mover.
    @MainActor
    func testComputeBackendRefitsInsteadOfRebuildingWhenObjectsMove() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let library = try makeAtomicBaseLibrary(device: device)
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let resourceCache = MetalResourceCache(device: device)
        let pass = MetalPathTracerPass(device: device, maximumDimension: 32, frameSlotCount: 1)
        try pass.configure(library: library)

        let scene = makeMoverScene()
        let camera = try XCTUnwrap(scene.cameraNode.getComponent(CameraComponent.self))

        let first = try renderComputeFrame(pass: pass, scene: scene.scene, camera: camera, queue: queue, cache: resourceCache)
        XCTAssertEqual(first.pathTracerGeometryRebuildCount, 1, "the first frame has nothing to reuse")
        XCTAssertEqual(first.pathTracerGeometryRefitCount, 0)

        for step in 1...3 {
            scene.mover.position = Vector3(0, 0.05 * Float(step), 0)
            let stats = try renderComputeFrame(pass: pass, scene: scene.scene, camera: camera, queue: queue, cache: resourceCache)
            XCTAssertEqual(stats.pathTracerGeometryRebuildCount, 0, "step \(step): movement is not a geometry change")
            XCTAssertEqual(stats.pathTracerGeometryRefitCount, 1, "step \(step): a moved instance refits the tree")
        }

        // A static frame reuses the structure outright — neither counter fires.
        let settled = try renderComputeFrame(pass: pass, scene: scene.scene, camera: camera, queue: queue, cache: resourceCache)
        XCTAssertEqual(settled.pathTracerGeometryRebuildCount, 0)
        XCTAssertEqual(settled.pathTracerGeometryRefitCount, 0)
    }

    /// On a device that resolved hardware ray tracing the pass must build **no** CPU BVH — not on the
    /// first frame, and not on any moving frame. The Metal RT builder is the only structure in play.
    @MainActor
    func testHardwareBackendNeverBuildsTheSoftwareBVH() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        guard device.supportsRaytracing else { throw XCTSkip("Hardware ray tracing unavailable") }
        let library = try makeAtomicBaseLibrary(device: device)
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let resourceCache = MetalResourceCache(device: device)
        let pass = MetalPathTracerPass(device: device, maximumDimension: 32, frameSlotCount: 1)
        try pass.configure(library: library)
        let builder = MetalRTAccelerationStructureBuilder(device: device)

        let scene = makeMoverScene()
        let camera = try XCTUnwrap(scene.cameraNode.getComponent(CameraComponent.self))

        for step in 0...3 {
            scene.mover.position = Vector3(0, 0.05 * Float(step), 0)
            let snapshot = SceneRenderSnapshot.make(scene: scene.scene, camera: camera)
            let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
            let buildResult = builder.makeFrameResult(snapshot: snapshot, commandBuffer: commandBuffer)
            let accelerationFrame = try XCTUnwrap(buildResult.frame)
            var stats = RendererStats()
            _ = try XCTUnwrap(pass.renderMetalRT(
                snapshot: snapshot,
                requestedWidth: 32,
                requestedHeight: 32,
                exposure: 0,
                toneMappingMode: .none,
                frameSlot: 0,
                commandBuffer: commandBuffer,
                resourceCache: resourceCache,
                accelerationFrame: accelerationFrame,
                stats: &stats
            ))
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
            XCTAssertNil(commandBuffer.error)

            XCTAssertEqual(
                stats.pathTracerGeometryRebuildCount, 0,
                "step \(step): the hardware lane must not construct a CPU triangle BVH"
            )
            XCTAssertEqual(stats.pathTracerGeometryRefitCount, 0, "step \(step)")
            if step > 0 {
                XCTAssertEqual(
                    buildResult.buildStats.bottomLevelBuilt, 0,
                    "step \(step): a rigid mover reuses every bottom-level structure"
                )
                XCTAssertEqual(buildResult.buildStats.bottomLevelReused, snapshot.items.count)
            }
        }
    }

    // MARK: - Helpers

    private struct MoverScene {
        var scene: Scene
        var cameraNode: Node
        var mover: Node
    }

    @MainActor
    private func makeMoverScene(staticCount: Int = 12) -> MoverScene {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.02, 0.02, 0.03), colorEncoding: .linear),
            ambientLight: .color(Vector3(0.1, 0.1, 0.1))
        ))
        let cameraNode = scene.addCamera(position: Vector3(0, 1, 8), lookAt: .zero, fov: 60, far: 100)
        scene.addLight(type: .point, color: Vector3(1, 1, 1), intensity: 10, range: 50, position: Vector3(0, 4, 6))
        let mover = scene.addMesh(name: "Mover", mesh: Primitives.cube(size: 1), material: BasicMaterial())
        for index in 0..<staticCount {
            scene.addMesh(
                name: "Static\(index)",
                mesh: Primitives.sphere(radius: 0.4),
                material: BasicMaterial(),
                position: Vector3(Float(index % 4) * 1.5 - 2.25, -1.5, Float(index / 4) * 1.5 - 1.5)
            )
        }
        return MoverScene(scene: scene, cameraNode: cameraNode, mover: mover)
    }

    @MainActor
    private func renderComputeFrame(
        pass: MetalPathTracerPass,
        scene: Scene,
        camera: CameraComponent,
        queue: MTLCommandQueue,
        cache: MetalResourceCache
    ) throws -> RendererStats {
        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
        var stats = RendererStats()
        _ = try XCTUnwrap(pass.render(
            snapshot: snapshot,
            requestedWidth: 32,
            requestedHeight: 32,
            exposure: 0,
            toneMappingMode: .none,
            frameSlot: 0,
            commandBuffer: commandBuffer,
            resourceCache: cache,
            stats: &stats
        ))
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        XCTAssertNil(commandBuffer.error)
        return stats
    }

    private func assertEqual(
        _ lhs: Vector3,
        _ rhs: Vector3,
        _ label: String,
        accuracy: Float = 1e-5,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        XCTAssertEqual(lhs.x, rhs.x, accuracy: accuracy, "\(label).x", file: file, line: line)
        XCTAssertEqual(lhs.y, rhs.y, accuracy: accuracy, "\(label).y", file: file, line: line)
        XCTAssertEqual(lhs.z, rhs.z, accuracy: accuracy, "\(label).z", file: file, line: line)
    }

    private func assertEqual(
        _ lhs: SIMD4<Float>,
        _ rhs: SIMD4<Float>,
        _ label: String,
        accuracy: Float = 1e-5,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        for component in 0..<4 {
            XCTAssertEqual(
                lhs[component], rhs[component], accuracy: accuracy,
                "\(label)[\(component)]", file: file, line: line
            )
        }
    }

    private func makeAtomicBaseLibrary(device: MTLDevice) throws -> MTLLibrary {
        let testBundle = Bundle(for: PathTracerAccelerationLifecycleTests.self)
        for bundle in [testBundle, Bundle.main] {
            if let resourceURL = bundle.url(forResource: "Atomic_AtomicBase", withExtension: "bundle"),
               let resourceBundle = Bundle(url: resourceURL),
               let library = try? device.makeDefaultLibrary(bundle: resourceBundle) {
                return library
            }
            if let library = try? device.makeDefaultLibrary(bundle: bundle) {
                return library
            }
        }
        throw XCTSkip("AtomicBase Metal library unavailable")
    }
}
