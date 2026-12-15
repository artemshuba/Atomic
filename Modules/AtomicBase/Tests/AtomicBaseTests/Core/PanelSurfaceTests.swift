import XCTest
@testable import AtomicBase

@MainActor
final class PanelSurfaceTests: XCTestCase {
    private func sample(_ blue: UInt8) -> TextureReference {
        let bytes: [UInt8] = Array(repeating: [UInt8(128),UInt8(128),blue,UInt8(255)], count: 16).flatMap { $0 }
        return .generated(TextureAsset(width: 4, height: 4, pixelFormat: .rgba8Unorm, bytes: bytes),
                          colorEncoding: .linear)
    }

    private func fixture() -> (Scene, Node, ShaderMaterial) {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(1,1,1), colorEncoding: .linear),
            ambientLight: .color(Vector3(1,1,1)),
            lighting: SceneEnvironmentLighting(color: Vector3(1,1,1), colorEncoding: .linear, intensity: 1)))
        let material = ShaderMaterial(shaderID: "test.panel")
        material.cullMode = .none
        material.parameters.vector0 = SIMD4(0.13,0.15,0.08,1)
        material.textures = [sample(179), sample(128)]
        material.panelSurface = .woven
        let plane = Primitives.plane(width: 1, depth: 1)
        for side in [-1,1] {
            let vertices = plane.vertices.map { vertex in
                var v = vertex
                v.color = Vector3(v.uv.x, v.uv.y, side < 0 ? 0.4 : 0.8)
                return v
            }
            scene.addMesh(name: "Panel", mesh: Mesh(vertices: vertices, indices: plane.indices),
                          material: material, position: Vector3(Float(side) * 0.5, 0, 0))
        }
        let camera = scene.addCamera(position: Vector3(0,5,0), rotation: Vector3(-.pi/2,0,0), fov: 10,
                                     near: 1, far: 10)
        return (scene,camera,material)
    }

    func testSnapshotControlsAndAtlas() throws {
        let (scene, camera, shader) = fixture()
        let component = try XCTUnwrap(camera.getComponent(CameraComponent.self))
        func capture() -> SceneRenderSnapshot { SceneRenderSnapshot.make(scene: scene, camera: component) }
        let first = capture()
        let packed = MetalPathTracerPass.packAccelerationStructure(from: first)
        XCTAssertEqual(packed.textureReferences, shader.textures)
        let slots = MetalPathTracerPass.textureSlotsByReference(packed.textureReferences)
        for item in first.items {
            var triangles = Array(repeating: GPUPathTracerTriangle.empty, count: item.triangleCount)
            MetalPathTracerPass.packPrimitiveOrderedTriangles(from: item, into: &triangles,
                range: 0..<item.triangleCount, textureSlotsByReference: slots,
                motionRows: (.zero, .zero, .zero))
            for tri in triangles {
                XCTAssertEqual(tri.baseColorAndRoughness, shader.parameters.vector0)
                XCTAssertEqual(tri.clearcoat.w, 1)
                XCTAssertEqual(tri.lightmapSlots.z, item.vertices[0].color.z)
            }
        }
        XCTAssertEqual(Set(packed.triangles.map { $0.lightmapSlots.z }), [0.4, 0.8])
        for tri in packed.triangles {
            XCTAssertEqual(tri.v0.w, -1)
            XCTAssertEqual(tri.clearcoat.z, 0)
            XCTAssertEqual(tri.clearcoat.w, 1)
            XCTAssertEqual(tri.baseColorAndRoughness, shader.parameters.vector0)
            XCTAssertEqual(tri.lightmapSlots.z, tri.lightLayerWeights.z)
            XCTAssertEqual(tri.lightmapSlots.z, tri.textureFactors.z)
        }
        shader.parameters.vector0.w = 0
        XCTAssertNotEqual(PathTracerAccelerationKey(snapshot: first), PathTracerAccelerationKey(snapshot: capture()))
        shader.panelSurface = .tufted
        let leather = MetalPathTracerPass.packAccelerationStructure(from: capture())
        XCTAssertTrue(leather.textureReferences.isEmpty)
        XCTAssertTrue(leather.triangles.allSatisfy { $0.v0.w == -2 })
        shader.nonRasterFallback = TextureMaterial(diffuse: sample(80))
        guard case .texture = capture().items.first?.material else { return XCTFail("Explicit fallback lost") }
    }

    func testBothTracersEvaluatePanelDyeAndWeave() async throws {
        let (scene, camera, shader) = fixture()
        let renderer = try MetalRenderer()
        renderer.renderMode = .pathTracer
        renderer.pathTracerSettings.samplingBudget = .fixedSamples(8)
        func reds() async throws -> (Int, Int) {
            let result = await renderer.renderPathTracerImage(
                scene: scene, camera: camera, size: CGSize(width: 64,height: 64),
                options: RenderImageOptions(supersampleFactor: 1, includesPostProcessing: false), onSampleProgress: nil)
            let bytes = try XCTUnwrap(result).rgba8Pixels
            func mean(_ offset: Int) -> Int {
                var sum = 0
                for y in 24..<40 {
                    for x in offset..<(offset+16) { sum += Int(bytes[4*(64*y+x)]) }
                }
                return sum / 256
            }
            return (mean(8),mean(40))
        }
        for backend in [RayTracingBackend.compute, .hardware] {
            renderer.pathTracerBackend = backend
            shader.textures[1] = sample(128)
            let (left,right) = try await reds()
            XCTAssertGreaterThan(right, left + 15, "\(backend)")
            shader.textures[1] = sample(24)
            let (_, darker) = try await reds()
            XCTAssertGreaterThan(right, darker + 15, "\(backend)")
        }
    }
}
