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
        XCTAssertEqual(triangle.material, SIMD4<Float>(0.5, 0.7, 0, 0))
    }

    @MainActor
    func testPackLightsClampsToShaderBudgetAndEncodesTypes() {
        let lights = [
            RenderLight(type: .directional, position: .zero, direction: Vector3(0, -1, 0), color: Vector3(1, 0.9, 0.8), intensity: 3, range: 10, castsShadows: true),
            RenderLight(type: .point, position: Vector3(1, 2, 3), direction: Vector3(0, -1, 0), color: Vector3(0.2, 0.3, 0.4), intensity: 5, range: 6),
            RenderLight(type: .spot, position: Vector3(4, 5, 6), direction: Vector3(0, 0, -1), color: Vector3(0.7, 0.8, 0.9), intensity: 2, range: 8, castsShadows: true),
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
        XCTAssertEqual(packed[2].positionAndType, SIMD4<Float>(4, 5, 6, 2))
        XCTAssertEqual(packed[2].colorAndIntensity, SIMD4<Float>(0.7, 0.8, 0.9, 2))
        XCTAssertEqual(packed[2].shadowData.x, 1)
        XCTAssertEqual(packed[3].positionAndType.w, 3)
        XCTAssertNotEqual(packed[7].positionAndType, SIMD4<Float>(9, 9, 9, 2))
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
