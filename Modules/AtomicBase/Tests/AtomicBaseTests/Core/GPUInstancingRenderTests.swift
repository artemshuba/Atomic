import XCTest
@testable import AtomicBase

@MainActor
final class GPUInstancingRenderTests: XCTestCase {
    func testOffscreenScalarAndInstancedPathsArePixelExactWithExactCounters() async throws {
        let renderer = try MetalRenderer()
        XCTAssertTrue(renderer.usesInstancedMeshDrawing, "production raster submission must default on")
        try renderer.registerShaderMaterial(MetalShaderMaterialDefinition(
            shaderID: "atomic.test.instancing.solid",
            fragmentFunctionName: "f_atomic_test_shader_material"
        ))
        let fixture = makeParityScene()
        let size = CGSize(width: 128, height: 96)

        renderer.usesInstancedMeshDrawing = false
        let scalarResult = await renderer.renderImage(
            scene: fixture.scene,
            camera: fixture.camera,
            size: size,
            supersampleFactor: 1
        )
        let scalar = try XCTUnwrap(scalarResult)
        let scalarStats = renderer.lastOffscreenRasterStats

        renderer.usesInstancedMeshDrawing = true
        let instancedResult = await renderer.renderImage(
            scene: fixture.scene,
            camera: fixture.camera,
            size: size,
            supersampleFactor: 1
        )
        let instanced = try XCTUnwrap(instancedResult)
        let instancedStats = renderer.lastOffscreenRasterStats

        XCTAssertEqual(scalar.width, 128)
        XCTAssertEqual(scalar.height, 96)
        XCTAssertEqual(scalar.rgba8Pixels.count, 128 * 96 * 4)
        XCTAssertEqual(instanced.width, scalar.width)
        XCTAssertEqual(instanced.height, scalar.height)
        XCTAssertEqual(
            instanced.rgba8Pixels,
            scalar.rgba8Pixels,
            "fixed single-sample raster output must be byte-identical across scalar/instanced submission"
        )
        let centerOffset = (48 * scalar.width + 64) * 4
        let scalarCenter = Array(scalar.rgba8Pixels[centerOffset..<(centerOffset + 4)])
        let instancedCenter = Array(instanced.rgba8Pixels[centerOffset..<(centerOffset + 4)])
        XCTAssertEqual(instancedCenter, scalarCenter, "the overlapping transparent order probe must match")
        XCTAssertGreaterThan(scalarCenter[0], 20, "near red transparency must contribute at the probe")
        XCTAssertGreaterThan(scalarCenter[2], 20, "far blue transparency must contribute at the probe")

        // Ten opaque objects form five normal batches of two. The two clip-participating cubes add
        // one instanced cap draw. Two overlapping transparent objects remain scalar and ordered, yielding
        // 14 logical forward submissions in either path.
        XCTAssertEqual(scalarStats.forwardMeshDrawCallCount, 14)
        XCTAssertEqual(scalarStats.instancedDrawCallCount, 0)
        XCTAssertEqual(scalarStats.drawnMeshInstanceCount, 14)
        XCTAssertEqual(scalarStats.largestInstanceBatch, 1)
        XCTAssertEqual(scalarStats.instanceBufferByteCount, 0)
        XCTAssertEqual(scalarStats.instancingFallbackCount, 14)

        XCTAssertEqual(instancedStats.forwardMeshDrawCallCount, 8)
        XCTAssertEqual(instancedStats.instancedDrawCallCount, 6)
        XCTAssertEqual(instancedStats.drawnMeshInstanceCount, 14)
        XCTAssertEqual(instancedStats.largestInstanceBatch, 2)
        XCTAssertEqual(instancedStats.instanceBufferByteCount, 12 * 2 * 128)
        XCTAssertEqual(instancedStats.instancingFallbackCount, 2,
                       "only the two transparent objects may use scalar fallback")
        XCTAssertEqual(instancedStats.drawnTriangleCount, scalarStats.drawnTriangleCount)
        XCTAssertEqual(instancedStats.drawnVertexCount, scalarStats.drawnVertexCount)
    }

    private func makeParityScene() -> (scene: Scene, camera: Node) {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.015, 0.02, 0.03), colorEncoding: .linear),
            ambientLight: .none
        ))
        let camera = scene.addCamera(
            position: Vector3(0, 0, 11),
            lookAt: Vector3(0, 0, 0),
            fov: 52,
            near: 0.1,
            far: 40
        )
        scene.clipPlane = ClipPlane(point: Vector3(0, 1.6, 0), normal: Vector3(0, -1, 0))

        let cube = Primitives.cube(size: 1.25)
        let clipMaterial = BasicMaterial(
            color: Vector3(0.9, 0.2, 0.15),
            isEmissive: true,
            lightingEnabled: false
        )
        // Added in this order so render-state sorting keeps each clip-policy pair on consecutive
        // snapshot indices; the pass then splits participating/exempt groups without a hidden reorder.
        scene.addMesh(name: "Clip A", mesh: cube, material: clipMaterial,
                      position: Vector3(-3, 1.6, 0), rotation: Vector3(0.1, 0.2, 0),
                      scale: Vector3(0.7, 1.2, 0.85), castsShadows: false)
        scene.addMesh(name: "Clip B", mesh: cube, material: clipMaterial,
                      position: Vector3(-1, 1.6, 0), rotation: Vector3(-0.15, 0.35, 0.1),
                      scale: Vector3(1.1, 0.75, 0.9), castsShadows: false)
        scene.addMesh(name: "Exempt A", mesh: cube, material: clipMaterial,
                      position: Vector3(1, 1.6, 0), rotation: Vector3(0.2, -0.25, 0),
                      scale: Vector3(0.8, 1.15, 0.65), castsShadows: false,
                      ignoresClipPlane: true)
        scene.addMesh(name: "Exempt B", mesh: cube, material: clipMaterial,
                      position: Vector3(3, 1.6, 0), rotation: Vector3(-0.1, -0.4, 0.15),
                      scale: Vector3(1.05, 0.7, 1.2), castsShadows: false,
                      ignoresClipPlane: true)

        let indexedTriangle = Primitives.triangle()
        let indexedMaterial = BasicMaterial(
            color: Vector3(0.15, 0.75, 0.95),
            isEmissive: true,
            lightingEnabled: false,
            cullMode: .none
        )
        scene.addMesh(name: "Indexed A", mesh: indexedTriangle, material: indexedMaterial,
                      position: Vector3(-2.7, -0.2, 0), rotation: Vector3(0, 0, -0.18),
                      scale: Vector3(0.75, 1.1, 1), castsShadows: false,
                      ignoresClipPlane: true)
        scene.addMesh(name: "Indexed B", mesh: indexedTriangle, material: indexedMaterial,
                      position: Vector3(-0.9, -0.2, 0), rotation: Vector3(0, 0, 0.23),
                      scale: Vector3(1.05, 0.65, 1), castsShadows: false,
                      ignoresClipPlane: true)

        let triangle = Primitives.triangle()
        let nonIndexedTriangle = Mesh(vertices: triangle.vertices, indices: [])
        let textureMaterial = TextureMaterial(
            color: Vector3(0.8, 0.75, 0.18),
            lightingEnabled: false,
            cullMode: .none
        )
        scene.addMesh(name: "Non-indexed A", mesh: nonIndexedTriangle, material: textureMaterial,
                      position: Vector3(0.9, -0.2, 0), rotation: Vector3(0, 0, -0.12),
                      scale: Vector3(0.8, 1.2, 1), castsShadows: false,
                      ignoresClipPlane: true)
        scene.addMesh(name: "Non-indexed B", mesh: nonIndexedTriangle, material: textureMaterial,
                      position: Vector3(2.7, -0.2, 0), rotation: Vector3(0, 0, 0.2),
                      scale: Vector3(1.15, 0.7, 1), castsShadows: false,
                      ignoresClipPlane: true)

        let shaderMaterial = ShaderMaterial(
            shaderID: "atomic.test.instancing.solid",
            parameters: ShaderMaterialParameters([SIMD4<Float>(0.2, 0.95, 0.35, 1)]),
            fallbackSurface: SurfaceProperties(baseColor: Vector3(0.2, 0.95, 0.35)),
            fallbackIsEmissive: true,
            fallbackLightingEnabled: false,
            rasterBlendMode: .opaque,
            cullMode: .none
        )
        scene.addMesh(name: "Shader A", mesh: indexedTriangle, material: shaderMaterial,
                      position: Vector3(-1.2, -2.0, 0), rotation: Vector3(0, 0, 0.1),
                      scale: Vector3(0.9, 0.7, 1), castsShadows: false,
                      ignoresClipPlane: true)
        scene.addMesh(name: "Shader B", mesh: indexedTriangle, material: shaderMaterial,
                      position: Vector3(1.2, -2.0, 0), rotation: Vector3(0, 0, -0.14),
                      scale: Vector3(0.65, 1.05, 1), castsShadows: false,
                      ignoresClipPlane: true)

        // Distinct colors overlap exactly in screen space at different depths. Standard alpha
        // compositing is order-sensitive here, so whole-image A/B parity plus the center probe above
        // catches any instancing change that reorders the established far-to-near scalar path.
        let transparentFar = BasicMaterial(
            color: Vector3(0.1, 0.35, 0.95),
            isEmissive: true,
            lightingEnabled: false,
            transmission: 0.35,
            cullMode: .none
        )
        let transparentNear = BasicMaterial(
            color: Vector3(0.95, 0.1, 0.2),
            isEmissive: true,
            lightingEnabled: false,
            transmission: 0.35,
            cullMode: .none
        )
        scene.addMesh(name: "Transparent Far", mesh: indexedTriangle, material: transparentFar,
                      position: Vector3(0, 0.35, -0.35), scale: Vector3(0.75, 0.75, 1),
                      castsShadows: false, ignoresClipPlane: true)
        scene.addMesh(name: "Transparent Near", mesh: indexedTriangle, material: transparentNear,
                      position: Vector3(0, 0.35, 0.35), scale: Vector3(0.75, 0.75, 1),
                      castsShadows: false, ignoresClipPlane: true)

        return (scene, camera)
    }
}
