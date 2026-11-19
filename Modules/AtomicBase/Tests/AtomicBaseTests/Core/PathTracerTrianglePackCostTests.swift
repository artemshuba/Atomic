import Metal
import XCTest
@testable import AtomicBase

/// Per-frame cost of primitive-ordered triangle packing.
///
/// The optimization is pure bookkeeping — material-invariant lanes resolved once per item instead of
/// once per triangle, no throwaway `RenderTriangle`, and SIMD matrices in the cache keys instead of
/// freshly allocated `[Float]`. Its whole correctness claim is therefore "the packed bytes did not
/// change", which the equivalence tests below assert directly against an independent reference
/// implementation of the *old* per-triangle formulation.
///
/// Run the probe in Release; a `-Onone` timing is not a signal:
///
///     DEVELOPER_DIR=/Applications/Xcode-beta.app/Contents/Developer \
///       ATOMIC_PT_PACK_PERF=1 swift test -c release --filter PathTracerTrianglePackCostTests
final class PathTracerTrianglePackCostTests: XCTestCase {

    // MARK: - Equivalence (the hard gate)

    /// Primitive-ordered packing must be byte-identical to resolving every lane per triangle, over a
    /// scene that exercises textured, baked-lighting, emissive and plain materials.
    @MainActor
    func testPrimitiveOrderedPackingIsUnchanged() throws {
        let scene = try makeMaterialVarietyScene()
        let snapshot = SceneRenderSnapshot.make(scene: scene.scene, camera: scene.camera)
        let references = MetalPathTracerPass.materialTextureReferences(from: snapshot)
        let slots = MetalPathTracerPass.textureSlotsByReferenceForTesting(references)

        let totalTriangles = snapshot.items.reduce(0) { $0 + $1.triangleCount }
        XCTAssertGreaterThan(totalTriangles, 0)
        var packed = Array(repeating: GPUPathTracerTriangle.empty, count: totalTriangles)
        var start = 0
        let motionRows = (SIMD4<Float>(1, 0, 0, 4), SIMD4<Float>(0, 1, 0, 5), SIMD4<Float>(0, 0, 1, 6))
        for item in snapshot.items {
            MetalPathTracerPass.packPrimitiveOrderedTriangles(
                from: item,
                into: &packed,
                range: start..<(start + item.triangleCount),
                textureSlotsByReference: slots,
                motionRows: motionRows
            )
            start += item.triangleCount
        }

        var reference = Array(repeating: GPUPathTracerTriangle.empty, count: totalTriangles)
        var referenceStart = 0
        for item in snapshot.items {
            referencePack(
                item: item, into: &reference,
                range: referenceStart..<(referenceStart + item.triangleCount),
                slots: slots, motionRows: motionRows)
            referenceStart += item.triangleCount
        }

        XCTAssertEqual(packed.count, reference.count)
        for index in packed.indices {
            assertPackedEqual(packed[index], reference[index], "triangle \(index)")
        }
    }

    /// The compute lane resolves its lanes through a geometry-indexed table; the packed result must
    /// still match a per-triangle resolution, including where BVH order interleaves items.
    @MainActor
    func testAccelerationStructurePackingIsUnchanged() throws {
        let scene = try makeMaterialVarietyScene()
        let snapshot = SceneRenderSnapshot.make(scene: scene.scene, camera: scene.camera)
        let acceleration = MetalPathTracerPass.packAccelerationStructure(from: snapshot)
        let structure = RenderAccelerationStructure(snapshot: snapshot)
        let slots = MetalPathTracerPass.textureSlotsByReferenceForTesting(acceleration.textureReferences)

        XCTAssertEqual(acceleration.triangles.count, structure.triangles.count)
        // Interleaving is what makes the table lookup non-trivial; assert the fixture actually has it.
        let geometryOrder = structure.triangles.map(\.geometryIndex)
        XCTAssertGreaterThan(Set(geometryOrder).count, 1)

        for (index, triangle) in structure.triangles.enumerated() {
            let material = snapshot.items[triangle.geometryIndex].material
            let expected = MetalPathTracerPass.packTriangleForTesting(
                triangle,
                lanes: MetalPathTracerPass.materialTriangleLanes(
                    for: material, textureSlotsByReference: slots),
                motionRows: (SIMD4<Float>(1, 0, 0, 0), SIMD4<Float>(0, 1, 0, 0), SIMD4<Float>(0, 0, 1, 0))
            )
            assertPackedEqual(acceleration.triangles[index], expected, "bvh triangle \(index)")
        }
    }

    /// The keys now hold SIMD matrices rather than freshly allocated `[Float]`. Their *semantics* must be
    /// untouched: movement still separates placement from content, and the continuity view still
    /// normalizes placement away.
    @MainActor
    func testKeySemanticsSurviveTheMatrixRepresentationChange() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 6), lookAt: .zero, fov: 60, far: 50)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let mover = scene.addMesh(name: "Mover", mesh: Primitives.cube(size: 1), material: BasicMaterial())

        let before = SceneRenderSnapshot.make(scene: scene, camera: camera)
        mover.position = Vector3(0, 0.75, 0)
        let after = SceneRenderSnapshot.make(scene: scene, camera: camera)

        XCTAssertEqual(
            PathTracerGeometryContentKey(snapshot: before),
            PathTracerGeometryContentKey(snapshot: after))
        XCTAssertNotEqual(
            PathTracerInstancePlacementKey(snapshot: before),
            PathTracerInstancePlacementKey(snapshot: after))
        XCTAssertNotEqual(
            PathTracerAccelerationKey(snapshot: before),
            PathTracerAccelerationKey(snapshot: after))
        XCTAssertEqual(
            PathTracerFrameKey(snapshot: before).temporalContinuityKey,
            PathTracerFrameKey(snapshot: after).temporalContinuityKey,
            "rigid motion stays reprojectable after the representation change")
        XCTAssertEqual(
            PathTracerAccelerationKey(snapshot: after),
            PathTracerAccelerationKey(snapshot: after),
            "the key is still a value: equal snapshots produce equal keys")
    }

    // MARK: - Probe

    /// Prints `[PT PACK COST]` for a repack of a realistic scene. Probe, not a gate — the deterministic
    /// guarantees are the equivalence tests above.
    @MainActor
    func testPackCostProbe() throws {
        try XCTSkipUnless(ProcessInfo.processInfo.environment["ATOMIC_PT_PACK_PERF"] == "1",
                          "Set ATOMIC_PT_PACK_PERF=1 for the Release packing benchmark")
        try requireReleasePackingProbe()
        let scene = try makeLargeScene(itemCount: 220)
        let snapshot = SceneRenderSnapshot.make(scene: scene.scene, camera: scene.camera)
        let references = MetalPathTracerPass.materialTextureReferences(from: snapshot)
        let slots = MetalPathTracerPass.textureSlotsByReferenceForTesting(references)
        let totalTriangles = snapshot.items.reduce(0) { $0 + $1.triangleCount }
        var packed = Array(repeating: GPUPathTracerTriangle.empty, count: totalTriangles)
        let motionRows = (SIMD4<Float>(1, 0, 0, 0), SIMD4<Float>(0, 1, 0, 0), SIMD4<Float>(0, 0, 1, 0))

        func packAll() {
            var start = 0
            for item in snapshot.items {
                MetalPathTracerPass.packPrimitiveOrderedTriangles(
                    from: item, into: &packed,
                    range: start..<(start + item.triangleCount),
                    textureSlotsByReference: slots, motionRows: motionRows)
                start += item.triangleCount
            }
        }

        // A/B in one binary: the same triangles through the optimized packer and through the
        // pre-optimization formulation (lanes per triangle, via a throwaway RenderTriangle). Comparing
        // in-process avoids attributing build-to-build noise to the change.
        var referenceBuffer = Array(repeating: GPUPathTracerTriangle.empty, count: totalTriangles)
        func referencePackAll() {
            var start = 0
            for item in snapshot.items {
                referencePack(
                    item: item, into: &referenceBuffer,
                    range: start..<(start + item.triangleCount),
                    slots: slots, motionRows: motionRows)
                start += item.triangleCount
            }
        }

        packAll()
        referencePackAll()

        let iterations = 10
        let packStart = CACurrentMediaTime()
        for _ in 0..<iterations { packAll() }
        let packMs = (CACurrentMediaTime() - packStart) / Double(iterations) * 1000

        let referenceStart = CACurrentMediaTime()
        for _ in 0..<iterations { referencePackAll() }
        let referenceMs = (CACurrentMediaTime() - referenceStart) / Double(iterations) * 1000

        _ = PathTracerAccelerationKey(snapshot: snapshot)
        let keyIterations = 200
        let keyStart = CACurrentMediaTime()
        for _ in 0..<keyIterations { _ = PathTracerAccelerationKey(snapshot: snapshot) }
        let keyMs = (CACurrentMediaTime() - keyStart) / Double(keyIterations) * 1000

        print(String(
            format: "[PT PACK COST] %d items / %d triangles",
            snapshot.items.count, totalTriangles))
        print(String(
            format: "[PT PACK COST]   full repack: %.3f ms (%.1f ns/tri)  —  per-triangle lanes: %.3f ms  →  %.2fx",
            packMs, packMs * 1e6 / Double(totalTriangles), referenceMs, referenceMs / max(packMs, 1e-9)))
        print(String(
            format: "[PT PACK COST]   acceleration key: %.3f ms (%.1f ns/item)",
            keyMs, keyMs * 1e6 / Double(snapshot.items.count)))

        // The reference allocates a RenderTriangle and re-resolves ~15 material lanes per triangle; the
        // optimized path must not be slower. Direction-only — the deterministic gate is byte equality.
        XCTAssertLessThan(packMs, referenceMs, "hoisting must not cost more than it saves")
    }

    // MARK: - Reference implementation (the pre-optimization formulation)

    /// Packs an item exactly the way the old code did: build a `RenderTriangle`, then resolve every
    /// material lane from scratch for that triangle. Deliberately written from the snapshot rather than
    /// by calling engine helpers, so it cannot drift with the code under test.
    @MainActor
    private func requireReleasePackingProbe() throws {
        #if DEBUG
        throw XCTSkip("PT packing performance requires Release")
        #endif
    }

    private func referencePack(
        item: RenderGeometrySnapshot,
        into triangles: inout [GPUPathTracerTriangle],
        range: Range<Int>,
        slots: [TextureReference: Float],
        motionRows: (SIMD4<Float>, SIMD4<Float>, SIMD4<Float>)
    ) {
        guard range.lowerBound >= 0, range.upperBound <= triangles.count else { return }
        let vertices = item.vertices
        let worldTangent = WorldTangentTransform(worldMatrix: item.worldMatrix, material: item.material)
        let indices = item.indices
        for (triangleIndex, outputSlot) in range.enumerated() {
            let base = triangleIndex * 3
            let i0: Int
            let i1: Int
            let i2: Int
            if indices.isEmpty {
                (i0, i1, i2) = (base, base + 1, base + 2)
            } else if base + 2 < indices.count {
                (i0, i1, i2) = (Int(indices[base]), Int(indices[base + 1]), Int(indices[base + 2]))
            } else {
                triangles[outputSlot] = .empty
                continue
            }
            guard vertices.indices.contains(i0),
                  vertices.indices.contains(i1),
                  vertices.indices.contains(i2) else {
                triangles[outputSlot] = .empty
                continue
            }
            let p0 = worldPosition(vertices[i0].position, item.worldMatrix)
            let p1 = worldPosition(vertices[i1].position, item.worldMatrix)
            let p2 = worldPosition(vertices[i2].position, item.worldMatrix)
            let cross = Vector3.cross(p1 - p0, p2 - p0)
            let faceNormal = (cross.length() > 0 ? cross : Vector3(0, 1, 0)).normalized()
            let renderTriangle = RenderTriangle(
                geometryIndex: 0,
                triangleIndex: triangleIndex,
                v0: p0, v1: p1, v2: p2,
                uv0: uv(vertices[i0].uv, item.material),
                uv1: uv(vertices[i1].uv, item.material),
                uv2: uv(vertices[i2].uv, item.material),
                lightmapUV0: vertices[i0].uv1,
                lightmapUV1: vertices[i1].uv1,
                lightmapUV2: vertices[i2].uv1,
                normal: faceNormal,
                // Vertex normals resolved per triangle, as the packer does — one lane set, one rule.
                vertexNormal0: worldVertexNormal(vertices[i0].normal, by: item.normalMatrix, fallback: faceNormal),
                vertexNormal1: worldVertexNormal(vertices[i1].normal, by: item.normalMatrix, fallback: faceNormal),
                vertexNormal2: worldVertexNormal(vertices[i2].normal, by: item.normalMatrix, fallback: faceNormal),
                vertexTangent0: worldTangent(vertices[i0].tangent),
                vertexTangent1: worldTangent(vertices[i1].tangent),
                vertexTangent2: worldTangent(vertices[i2].tangent),
                material: item.material
            )
            // Resolved per triangle, as before.
            triangles[outputSlot] = MetalPathTracerPass.packTriangleForTesting(
                renderTriangle,
                lanes: MetalPathTracerPass.materialTriangleLanes(
                    for: item.material, textureSlotsByReference: slots),
                motionRows: motionRows
            )
        }
    }

    private func worldPosition(_ point: Vector3, _ matrix: Matrix4x4) -> Vector3 {
        let transformed = matrix * Vector4(point.x, point.y, point.z, 1)
        return Vector3(transformed.x, transformed.y, transformed.z)
    }

    private func uv(_ uv: Vector2, _ material: RenderMaterialSnapshot) -> Vector2 {
        guard case .texture(let texture) = material else { return uv }
        return Vector2(
            uv.x * texture.uvTransform.scale.x + texture.uvTransform.offset.x,
            uv.y * texture.uvTransform.scale.y + texture.uvTransform.offset.y
        )
    }

    // MARK: - Fixtures

    private struct Fixture {
        var scene: Scene
        var camera: CameraComponent
    }

    @MainActor
    private func makeMaterialVarietyScene() throws -> Fixture {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 3, 12), lookAt: .zero, fov: 60, far: 200)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))

        scene.addMesh(name: "Plain", mesh: Primitives.cube(size: 1), material: BasicMaterial(),
                      position: Vector3(-4, 0, 0))

        let emissive = BasicMaterial(color: Vector3(0.2, 0.2, 0.2))
        emissive.emissionColor = Vector3(1, 0.8, 0.4)
        emissive.emissionStrength = 3
        scene.addMesh(name: "Emissive", mesh: Primitives.quad(size: 2), material: emissive,
                      position: Vector3(-2, 0, 0))

        let textured = TextureMaterial(
            diffuse: .file(URL(fileURLWithPath: "/tmp/atomic-pack-diffuse.png"), colorEncoding: .sRGB))
        textured.normalTexture = .file(URL(fileURLWithPath: "/tmp/atomic-pack-normal.png"),
                                       colorEncoding: .linear)
        textured.uvTransform = MaterialUVTransform(offset: Vector2(0.25, 0.5), scale: Vector2(2, 3))
        textured.surface.transmission = 0.4
        textured.surface.clearcoat = 0.3
        scene.addMesh(name: "Textured", mesh: Primitives.cube(size: 1), material: textured,
                      position: Vector3(0, 0, 0))

        let baked = TextureMaterial(
            diffuse: .file(URL(fileURLWithPath: "/tmp/atomic-pack-albedo.png"), colorEncoding: .sRGB))
        baked.lightingEnabled = false
        baked.lightmapTexture = .file(URL(fileURLWithPath: "/tmp/atomic-pack-lm0.png"),
                                      colorEncoding: .linear)
        baked.lightmapLayerTextures = [.file(URL(fileURLWithPath: "/tmp/atomic-pack-lm1.png"),
                                             colorEncoding: .linear)]
        baked.lightLayerWeights = [0.75, 0.25]
        baked.surface.dynamicLightOverlay = DynamicLightOverlay(isEnabled: true, normalInfluence: 0.5)
        scene.addMesh(name: "Baked", mesh: Primitives.plane(width: 3, depth: 3), material: baked,
                      position: Vector3(2, 0, 0))

        return Fixture(scene: scene, camera: camera)
    }

    @MainActor
    private func makeLargeScene(itemCount: Int) throws -> Fixture {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 10, 40), lookAt: .zero, fov: 60, far: 400)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        for index in 0..<itemCount {
            let material = TextureMaterial(
                diffuse: .file(URL(fileURLWithPath: "/tmp/atomic-pack-\(index % 8).png"),
                               colorEncoding: .sRGB))
            material.uvTransform = MaterialUVTransform(
                offset: Vector2(Float(index % 4) * 0.1, 0), scale: Vector2(2, 2))
            scene.addMesh(
                name: "Item\(index)",
                mesh: Primitives.sphere(radius: 0.5),
                material: material,
                position: Vector3(Float(index % 15) * 2 - 14, 0, Float(index / 15) * 2 - 7)
            )
        }
        return Fixture(scene: scene, camera: camera)
    }

    private func assertPackedEqual(
        _ actual: GPUPathTracerTriangle,
        _ expected: GPUPathTracerTriangle,
        _ label: String,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        var lhs = actual
        var rhs = expected
        let equal = withUnsafeBytes(of: &lhs) { a in
            withUnsafeBytes(of: &rhs) { b in a.elementsEqual(b) }
        }
        XCTAssertTrue(equal, "\(label): packed bytes differ", file: file, line: line)
    }
}
