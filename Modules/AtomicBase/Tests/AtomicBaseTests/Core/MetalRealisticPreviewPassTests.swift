import Metal
import XCTest
@testable import AtomicBase

final class MetalRealisticPreviewPassTests: XCTestCase {
    @MainActor
    func testPackTrianglesUsesWorldSpaceGeometryAndMaterialProperties() throws {
        let snapshot = try makeSnapshot()

        let triangles = MetalRealisticPreviewPass.packTriangles(from: snapshot)

        XCTAssertEqual(triangles.count, 1)
        let triangle = try XCTUnwrap(triangles.first)
        XCTAssertEqual(triangle.v0, SIMD4<Float>(2, 3, 4, 0))
        XCTAssertEqual(triangle.v1, SIMD4<Float>(3, 3, 4, 0))
        XCTAssertEqual(triangle.v2, SIMD4<Float>(2, 4, 4, 0))
        XCTAssertEqual(triangle.normalAndLighting.x, 0, accuracy: 0.0001)
        XCTAssertEqual(triangle.normalAndLighting.y, 0, accuracy: 0.0001)
        XCTAssertEqual(triangle.normalAndLighting.z, 1, accuracy: 0.0001)
        XCTAssertEqual(triangle.normalAndLighting.w, 0)
        XCTAssertEqual(triangle.baseColorAndRoughness, SIMD4<Float>(0.2, 0.3, 0.4, 0.25))
        XCTAssertEqual(triangle.material, SIMD4<Float>(0.5, 0.7, 0, -1))
        XCTAssertEqual(triangle.textureSlots, SIMD4<Float>(repeating: -1))
        XCTAssertEqual(triangle.textureSlots2, SIMD4<Float>(repeating: -1))
        XCTAssertEqual(triangle.textureFactors, SIMD4<Float>(1, 1, 1, 0))
    }

    @MainActor
    func testPackAccelerationStructureBuildsBVHNodesAndOrderedTriangles() throws {
        let snapshot = try makeMultiTriangleSnapshot()

        let acceleration = MetalRealisticPreviewPass.packAccelerationStructure(
            from: snapshot,
            leafTriangleLimit: 1
        )

        XCTAssertEqual(acceleration.triangles.count, 5)
        XCTAssertGreaterThan(acceleration.nodes.count, 1)
        let rootIndex = try XCTUnwrap(acceleration.rootNodeIndex)
        XCTAssertLessThan(Int(rootIndex), acceleration.nodes.count)

        let root = acceleration.nodes[Int(rootIndex)]
        XCTAssertEqual(root.data.w, 0)
        XCTAssertLessThan(root.data.x, UInt32(acceleration.nodes.count))
        XCTAssertLessThan(root.data.y, UInt32(acceleration.nodes.count))

        let leaves = acceleration.nodes.filter { $0.data.w > 0 }
        XCTAssertEqual(leaves.reduce(UInt32(0)) { $0 + $1.data.w }, UInt32(acceleration.triangles.count))
        for leaf in leaves {
            XCTAssertLessThanOrEqual(Int(leaf.data.z + leaf.data.w), acceleration.triangles.count)
            XCTAssertEqual(leaf.data.x, UInt32.max)
            XCTAssertEqual(leaf.data.y, UInt32.max)
        }
    }

    @MainActor
    func testPackAccelerationStructureAssignsDiffuseTextureSlotsAndUVs() throws {
        let textureURL = URL(fileURLWithPath: "/tmp/atomic-preview-texture.png")
        let textureReference = TextureReference.file(textureURL, colorEncoding: .sRGB)
        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0), colorEncoding: .linear)))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 45, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let mesh = Mesh(vertices: [
            Vertex(position: Vector3(0, 0, 0), color: Vector3(1, 1, 1), uv: Vector2(0, 0)),
            Vertex(position: Vector3(1, 0, 0), color: Vector3(1, 1, 1), uv: Vector2(1, 0)),
            Vertex(position: Vector3(0, 1, 0), color: Vector3(1, 1, 1), uv: Vector2(0, 1))
        ])
        scene.addMesh(
            name: "Textured",
            mesh: mesh,
            material: TextureMaterial(
                diffuse: textureReference,
                uvTransform: MaterialUVTransform(offset: Vector2(0.1, 0.2), scale: Vector2(2, 3))
            )
        )

        let acceleration = MetalRealisticPreviewPass.packAccelerationStructure(
            from: SceneRenderSnapshot.make(scene: scene, camera: camera)
        )

        XCTAssertEqual(acceleration.textureReferences, [textureReference])
        let triangle = try XCTUnwrap(acceleration.triangles.first)
        XCTAssertEqual(triangle.material.w, 0)
        XCTAssertEqual(triangle.uv2AndTexture.z, 0)
        XCTAssertEqual(triangle.textureSlots, SIMD4<Float>(0, -1, -1, -1))
        XCTAssertEqual(triangle.textureSlots2, SIMD4<Float>(repeating: -1))
        XCTAssertEqual(triangle.uv0uv1.x, 0.1, accuracy: 0.0001)
        XCTAssertEqual(triangle.uv0uv1.y, 0.2, accuracy: 0.0001)
        XCTAssertEqual(triangle.uv0uv1.z, 2.1, accuracy: 0.0001)
        XCTAssertEqual(triangle.uv0uv1.w, 0.2, accuracy: 0.0001)
        XCTAssertEqual(triangle.uv2AndTexture.x, 0.1, accuracy: 0.0001)
        XCTAssertEqual(triangle.uv2AndTexture.y, 3.2, accuracy: 0.0001)
    }

    @MainActor
    func testPackAccelerationStructureSupportsQuakeScaleDiffuseTextureCounts() throws {
        let textureCount = 81
        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0), colorEncoding: .linear)))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 45, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let mesh = Mesh(vertices: [
            Vertex(position: Vector3(0, 0, 0), color: Vector3(1, 1, 1), uv: Vector2(0, 0)),
            Vertex(position: Vector3(1, 0, 0), color: Vector3(1, 1, 1), uv: Vector2(1, 0)),
            Vertex(position: Vector3(0, 1, 0), color: Vector3(1, 1, 1), uv: Vector2(0, 1))
        ])

        for index in 0..<textureCount {
            let textureReference = TextureReference.file(
                URL(fileURLWithPath: "/tmp/atomic-preview-texture-\(index).png"),
                colorEncoding: .sRGB
            )
            scene.addMesh(
                name: "Textured \(index)",
                mesh: mesh,
                material: TextureMaterial(diffuse: textureReference)
            )
        }

        let acceleration = MetalRealisticPreviewPass.packAccelerationStructure(
            from: SceneRenderSnapshot.make(scene: scene, camera: camera)
        )

        XCTAssertEqual(acceleration.textureReferences.count, textureCount)
        let diffuseSlots = acceleration.triangles.map { Int($0.textureSlots.x) }
        XCTAssertEqual(Set(diffuseSlots).count, textureCount)
        XCTAssertEqual(diffuseSlots.min(), 0)
        XCTAssertEqual(diffuseSlots.max(), textureCount - 1)
        XCTAssertFalse(diffuseSlots.contains(-1))
    }

    @MainActor
    func testPackAccelerationStructureAssignsDataTextureSlotsAndFactors() throws {
        let diffuse = TextureReference.file(URL(fileURLWithPath: "/tmp/rt-diffuse.png"), colorEncoding: .sRGB)
        let roughness = TextureReference.file(URL(fileURLWithPath: "/tmp/rt-roughness.png"), colorEncoding: .linear)
        let metallic = TextureReference.file(URL(fileURLWithPath: "/tmp/rt-metallic.png"), colorEncoding: .linear)
        let ambientOcclusion = TextureReference.file(URL(fileURLWithPath: "/tmp/rt-ao.png"), colorEncoding: .linear)
        let orm = TextureReference.file(URL(fileURLWithPath: "/tmp/rt-orm.png"), colorEncoding: .linear)
        let specular = TextureReference.file(URL(fileURLWithPath: "/tmp/rt-specular.png"), colorEncoding: .linear)
        let normal = TextureReference.file(URL(fileURLWithPath: "/tmp/rt-normal.png"), colorEncoding: .linear)
        let displacement = TextureReference.file(URL(fileURLWithPath: "/tmp/rt-height.png"), colorEncoding: .linear)
        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0), colorEncoding: .linear)))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 45, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let mesh = Mesh(vertices: [
            Vertex(position: Vector3(0, 0, 0), color: Vector3(1, 1, 1), uv: Vector2(0, 0)),
            Vertex(position: Vector3(1, 0, 0), color: Vector3(1, 1, 1), uv: Vector2(1, 0)),
            Vertex(position: Vector3(0, 1, 0), color: Vector3(1, 1, 1), uv: Vector2(0, 1))
        ])
        scene.addMesh(
            name: "Textured",
            mesh: mesh,
            material: TextureMaterial(
                diffuse: diffuse,
                specular: specular,
                normal: normal,
                roughnessTexture: roughness,
                metallicTexture: metallic,
                ambientOcclusionTexture: ambientOcclusion,
                occlusionRoughnessMetallicTexture: orm,
                displacementTexture: displacement,
                textureFactors: MaterialTextureFactors(
                    roughness: 0.7,
                    metallic: 0.6,
                    ambientOcclusionStrength: 0.5,
                    displacementScale: 0.04
                )
            )
        )

        let acceleration = MetalRealisticPreviewPass.packAccelerationStructure(
            from: SceneRenderSnapshot.make(scene: scene, camera: camera)
        )

        XCTAssertEqual(acceleration.textureReferences, [diffuse, roughness, metallic, ambientOcclusion, orm, specular, normal, displacement])
        let triangle = try XCTUnwrap(acceleration.triangles.first)
        XCTAssertEqual(triangle.textureSlots, SIMD4<Float>(0, 1, 2, 3))
        XCTAssertEqual(triangle.textureSlots2.x, 4)
        XCTAssertEqual(triangle.textureSlots2.y, 5)
        XCTAssertEqual(triangle.textureSlots2.z, 6)
        XCTAssertEqual(triangle.textureSlots2.w, 7)
        XCTAssertEqual(triangle.textureFactors, SIMD4<Float>(0.7, 0.6, 0.5, 0.04))
    }

    @MainActor
    func testPackAccelerationStructureHandlesEmptyScenes() throws {
        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0), colorEncoding: .linear)))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 8), lookAt: Vector3(0, 0, 0), fov: 45, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))

        let acceleration = MetalRealisticPreviewPass.packAccelerationStructure(
            from: SceneRenderSnapshot.make(scene: scene, camera: camera)
        )

        XCTAssertTrue(acceleration.triangles.isEmpty)
        XCTAssertTrue(acceleration.nodes.isEmpty)
        XCTAssertNil(acceleration.rootNodeIndex)
    }

    @MainActor
    func testPackLightsClampsToShaderBudgetAndEncodesTypes() {
        let lights = [
            RenderLight(type: .directional, position: .zero, direction: Vector3(0, -1, 0), color: Vector3(1, 0.9, 0.8), intensity: 3, range: 10, castsShadows: true),
            RenderLight(type: .point, position: Vector3(1, 2, 3), direction: Vector3(0, -1, 0), color: Vector3(0.2, 0.3, 0.4), intensity: 5, range: 6, sourceRadius: 0.25),
            RenderLight(type: .spot, position: Vector3(4, 5, 6), direction: Vector3(0, 0, -1), color: Vector3(0.7, 0.8, 0.9), intensity: 2, range: 8, sourceRadius: 0.5, castsShadows: true),
            RenderLight(type: .ambient, position: .zero, direction: Vector3(0, -1, 0), color: .zero, intensity: 0, range: 1),
            RenderLight(type: .point, position: .zero, direction: Vector3(0, -1, 0), color: .zero, intensity: 0, range: 1),
            RenderLight(type: .point, position: .zero, direction: Vector3(0, -1, 0), color: .zero, intensity: 0, range: 1),
            RenderLight(type: .point, position: .zero, direction: Vector3(0, -1, 0), color: .zero, intensity: 0, range: 1),
            RenderLight(type: .point, position: .zero, direction: Vector3(0, -1, 0), color: .zero, intensity: 0, range: 1),
            RenderLight(type: .spot, position: Vector3(9, 9, 9), direction: Vector3(1, 0, 0), color: Vector3(1, 1, 1), intensity: 9, range: 9)
        ]

        let packed = MetalRealisticPreviewPass.packLights(lights)

        XCTAssertEqual(packed.count, MetalRenderer.maxShaderLights)
        XCTAssertEqual(packed[0].positionAndType.w, 1)
        XCTAssertEqual(packed[0].shadowData.x, 1)
        XCTAssertEqual(packed[1].positionAndType, SIMD4<Float>(1, 2, 3, 0))
        XCTAssertEqual(packed[1].directionAndRange.w, 6)
        XCTAssertEqual(packed[1].shadowData.x, 0)
        XCTAssertEqual(packed[1].shadowData.y, 0.25, accuracy: 0.0001)
        XCTAssertEqual(packed[2].positionAndType, SIMD4<Float>(4, 5, 6, 2))
        XCTAssertEqual(packed[2].colorAndIntensity, SIMD4<Float>(0.7, 0.8, 0.9, 2))
        XCTAssertEqual(packed[2].shadowData.x, 1)
        XCTAssertEqual(packed[2].shadowData.y, 0.5, accuracy: 0.0001)
        XCTAssertEqual(packed[3].positionAndType.w, 3)
        XCTAssertNotEqual(packed[7].positionAndType, SIMD4<Float>(9, 9, 9, 2))
    }

    @MainActor
    func testMaximumDimensionCanBeUpdatedAndClamped() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }

        let pass = MetalRealisticPreviewPass(device: device, maximumDimension: 720, frameSlotCount: 2)

        XCTAssertEqual(pass.configuredMaximumDimension, 720)
        pass.setMaximumDimension(1440)
        XCTAssertEqual(pass.configuredMaximumDimension, 1440)
        pass.setMaximumDimension(1)
        XCTAssertEqual(pass.configuredMaximumDimension, 32)
    }

    @MainActor
    func testGeometryKeyIgnoresMaterialTextureChanges() throws {
        let firstTexture = TextureReference.file(URL(fileURLWithPath: "/tmp/rt-frame-0.png"), colorEncoding: .sRGB)
        let secondTexture = TextureReference.file(URL(fileURLWithPath: "/tmp/rt-frame-1.png"), colorEncoding: .sRGB)
        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0), colorEncoding: .linear)))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 45, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let material = TextureMaterial(diffuse: firstTexture)
        let mesh = Mesh(vertices: [
            Vertex(position: Vector3(0, 0, 0), color: Vector3(1, 1, 1), uv: Vector2(0, 0)),
            Vertex(position: Vector3(1, 0, 0), color: Vector3(1, 1, 1), uv: Vector2(1, 0)),
            Vertex(position: Vector3(0, 1, 0), color: Vector3(1, 1, 1), uv: Vector2(0, 1))
        ])
        scene.addMesh(name: "Animated texture", mesh: mesh, material: material)

        let firstSnapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        material.diffuseTexture = secondTexture
        let secondSnapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)

        XCTAssertEqual(
            RealisticPreviewGeometryKey(snapshot: firstSnapshot),
            RealisticPreviewGeometryKey(snapshot: secondSnapshot)
        )
        XCTAssertNotEqual(
            RealisticPreviewAccelerationKey(snapshot: firstSnapshot),
            RealisticPreviewAccelerationKey(snapshot: secondSnapshot)
        )
    }

    @MainActor
    private func makeMultiTriangleSnapshot() throws -> SceneRenderSnapshot {
        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0), colorEncoding: .linear)))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 12), lookAt: Vector3(0, 0, 0), fov: 45, far: 30)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        var vertices: [Vertex] = []
        for index in 0..<5 {
            let x = Float(index) * 2
            vertices.append(Vertex(position: Vector3(x, 0, 0), color: Vector3(1, 1, 1)))
            vertices.append(Vertex(position: Vector3(x + 1, 0, 0), color: Vector3(1, 1, 1)))
            vertices.append(Vertex(position: Vector3(x, 1, 0), color: Vector3(1, 1, 1)))
        }
        scene.addMesh(
            name: "Triangles",
            mesh: Mesh(vertices: vertices),
            material: BasicMaterial(color: Vector3(0.8, 0.8, 0.8), colorEncoding: .linear)
        )
        return SceneRenderSnapshot.make(scene: scene, camera: camera)
    }

    @MainActor
    private func makeSnapshot() throws -> SceneRenderSnapshot {
        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0), colorEncoding: .linear)))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 8), lookAt: Vector3(0, 0, 0), fov: 45, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let mesh = Mesh(vertices: [
            Vertex(position: Vector3(0, 0, 0), color: Vector3(1, 1, 1)),
            Vertex(position: Vector3(1, 0, 0), color: Vector3(1, 1, 1)),
            Vertex(position: Vector3(0, 1, 0), color: Vector3(1, 1, 1))
        ])
        scene.addMesh(
            name: "Triangle",
            mesh: mesh,
            material: BasicMaterial(
                color: Vector3(0.2, 0.3, 0.4),
                colorEncoding: .linear,
                lightingEnabled: false,
                specularStrength: 0.7,
                roughness: 0.25,
                metallic: 0.5
            ),
            position: Vector3(2, 3, 4)
        )
        return SceneRenderSnapshot.make(scene: scene, camera: camera)
    }
}
