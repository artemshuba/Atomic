//
//  VertexTangentConsumerTests.swift
//  AtomicBaseTests
//
// Authored tangents beyond the raster's stock shading: the path
//  tracer's normal-map frame on both backends, the host shader-material ABI, and ModelIO import.
//

import Foundation
import Metal
import ModelIO
import XCTest
@testable import AtomicBase

@MainActor
final class VertexTangentConsumerTests: XCTestCase {
    private static let renderSize = 48

    // MARK: - Path tracer

    /// The path tracer's frame follows the authored tangent: one along the UVs shades like the
    /// derived frame, a quarter turn turns the mapped normal away from the light.
    func testThePathTracerFollowsTheAuthoredFrame() async throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let library = try Self.atomicBaseLibrary(device)
        let renderer = await RenderActor.shared.run {
            MetalPathTracerStillImageRenderer(device: device, queue: queue)
        }

        for backend in [RayTracingBackend.compute, .automatic] {
            func mean(_ tangent: VertexTangent) async throws -> Double {
                let (scene, camera) = Self.normalMappedQuad(tangent: tangent)
                let rendered = await renderer.renderImage(
                    snapshot: SceneRenderSnapshot.make(scene: scene, camera: try XCTUnwrap(camera.getComponent(CameraComponent.self))),
                    backend: backend,
                    targetWidth: Self.renderSize, targetHeight: Self.renderSize, supersampleFactor: 1,
                    exposure: 0, toneMappingMode: .none,
                    qualitySettings: RendererPathTracerSettings(
                        maxBounces: 1, denoiseStrength: 0, upscalerMode: .native,
                        samplingBudget: .fixedSamples(8), lightSampling: .nee),
                    library: library, resourceCache: MetalResourceCache(device: device))
                return Self.centreMean(try XCTUnwrap(rendered))
            }

            let derived = try await mean(.none)
            let along = try await mean(VertexTangent(Vector3(1, 0, 0)))
            let turned = try await mean(VertexTangent(Vector3(0, 1, 0)))
            XCTAssertGreaterThan(derived, 40, "\(backend): the quad is lit")
            XCTAssertEqual(along, derived, accuracy: derived * 0.03, "\(backend): along the UVs")
            XCTAssertLessThan(turned, derived * 0.75, "\(backend): a quarter turn (\(turned) vs \(derived))")
        }
    }

    // MARK: - Host shader materials

    /// A host fragment reads the world-space tangent from `ShaderMaterialVertex`, through the engine's
    /// vertex stage and through the public vertex macro, and zero where the mesh has none.
    func testHostShaderMaterialsReadTheTangent() async throws {
        let renderer = try MetalRenderer()
        let source = try ShaderMaterialABISource.vertexHeader() + """

            void test_keep(thread AtomicVertexDisplacement& v, constant ShaderMaterialParameters& params) {}
            ATOMIC_SHADER_MATERIAL_VERTEX(v_test_keep, test_keep)

            fragment float4 f_test_tangent(ShaderMaterialVertex in [[stage_in]],
                                           constant ShaderMaterialParameters& params [[buffer(5)]]) {
                return float4(in.tangent.xyz * 0.5 + 0.5, 1.0);
            }
            """
        let library = try await renderer.device.makeLibrary(source: source, options: nil)
        try renderer.registerShaderMaterial(MetalShaderMaterialDefinition(
            shaderID: "atomic.test.tangent.engine", fragmentFunctionName: "f_test_tangent", library: library))
        try renderer.registerShaderMaterial(MetalShaderMaterialDefinition(
            shaderID: "atomic.test.tangent.host", fragmentFunctionName: "f_test_tangent",
            vertexFunctionName: "v_test_keep", library: library))

        for shaderID in ["atomic.test.tangent.engine", "atomic.test.tangent.host"] {
            func centre(_ tangent: VertexTangent) async throws -> (red: Int, green: Int, blue: Int) {
                let scene = Scene(environment: SceneEnvironment(background: .color(.zero, colorEncoding: .linear)))
                let camera = scene.addCamera(position: Vector3(0, 0, 3), lookAt: .zero, fov: 30)
                scene.addMesh(name: "Quad", mesh: Self.quad(tangent: tangent), material: ShaderMaterial(
                    shaderID: shaderID, parameters: ShaderMaterialParameters([]),
                    fallbackSurface: SurfaceProperties(baseColor: Vector3(1, 0, 0)), rasterBlendMode: .opaque))
                let rendered = await renderer.renderImage(
                    scene: scene, camera: camera, size: CGSize(width: 32, height: 32),
                    options: RenderImageOptions(includesPostProcessing: false))
                let image = try XCTUnwrap(rendered)
                let index = (16 * image.width + 16) * 4
                return (Int(image.rgba8Pixels[index]), Int(image.rgba8Pixels[index + 1]),
                        Int(image.rgba8Pixels[index + 2]))
            }

            // A tangent along +y: green at its top, red and blue at the middle.
            let authored = try await centre(VertexTangent(Vector3(0, 1, 0)))
            XCTAssertGreaterThan(authored.green, 240, "\(shaderID): \(authored)")
            XCTAssertLessThan(authored.red, authored.green - 40, "\(shaderID): \(authored)")
            XCTAssertEqual(authored.red, authored.blue, accuracy: 3, "\(shaderID): \(authored)")

            let none = try await centre(.none)
            XCTAssertEqual(none.green, none.red, accuracy: 3, "\(shaderID): no tangent reads zero (\(none))")
            XCTAssertEqual(none.green, none.blue, accuracy: 3, "\(shaderID): no tangent reads zero (\(none))")
        }
    }

    // MARK: - ModelIO import

    /// ModelIO's tangent basis comes through in Atomic's UV space: along +u, with the bitangent along
    /// +v after the import flips v.
    func testModelIOTangentsFollowTheImportedUVs() throws {
        let allocator = MDLMeshBufferDataAllocator()
        let mesh = MDLMesh(boxWithExtent: SIMD3<Float>(1, 1, 1), segments: SIMD3<UInt32>(1, 1, 1),
                           inwardNormals: false, geometryType: .triangles, allocator: allocator)
        mesh.name = "Tangent Box"
        mesh.addOrthTanBasis(forTextureCoordinateAttributeNamed: MDLVertexAttributeTextureCoordinate,
                             normalAttributeNamed: MDLVertexAttributeNormal,
                             tangentAttributeNamed: MDLVertexAttributeTangent)
        let asset = MDLAsset(bufferAllocator: allocator)
        asset.add(mesh)

        let sceneAsset = try ModelIOSceneAssetLoader().makeSceneAsset(
            from: asset, sourceURL: URL(fileURLWithPath: "/tmp/tangent_fixture.usdc"))
        let imported = try XCTUnwrap(Self.firstMesh(in: sceneAsset.nodes))
        XCTAssertTrue(imported.vertices.allSatisfy(\.tangent.isAuthored), "every corner has a tangent")

        // Each triangle's own UV directions, as the raster derives them.
        for start in stride(from: 0, to: imported.indices.count, by: 3) {
            let corners = (0..<3).map { imported.vertices[Int(imported.indices[start + $0])] }
            let (dPdu, dPdv) = Self.uvGradients(corners)
            for corner in corners {
                let tangent = corner.tangent
                let bitangent = Vector3.cross(corner.normal, tangent.direction) * tangent.bitangentSign
                XCTAssertGreaterThan(Vector3.dot(tangent.direction, dPdu.normalized()), 0.99, "along +u")
                XCTAssertGreaterThan(Vector3.dot(bitangent, dPdv.normalized()), 0.99, "the bitangent along +v")
            }
        }
    }

    // MARK: - Helpers

    /// A unit quad facing the camera, u along +x and v along +y.
    private static func quad(tangent: VertexTangent) -> Mesh {
        let corners: [(Vector3, Vector2)] = [
            (Vector3(-0.5, -0.5, 0), Vector2(0, 0)), (Vector3(0.5, -0.5, 0), Vector2(1, 0)),
            (Vector3(0.5, 0.5, 0), Vector2(1, 1)), (Vector3(-0.5, 0.5, 0), Vector2(0, 1)),
        ]
        let vertices = corners.map { position, uv in
            Vertex(position: position, color: Vector3(1, 1, 1), normal: Vector3(0, 0, 1), uv: uv, tangent: tangent)
        }
        return Mesh(vertices: vertices, indices: [0, 1, 2, 0, 2, 3])
    }

    /// The quad with a constant normal map tilted toward +u and +v, lit from (+x, +y, +z).
    private static func normalMappedQuad(tangent: VertexTangent) -> (Scene, Node) {
        let scene = Scene(environment: SceneEnvironment(background: .color(.zero, colorEncoding: .linear),
                                                        ambientLight: .none))
        let camera = scene.addCamera(position: Vector3(0, 0, 3), lookAt: .zero, fov: 30)
        let texel: [UInt8] = [191, 191, 218, 255]
        let normalMap = TextureAsset(width: 2, height: 2, pixelFormat: .rgba8Unorm,
                                     bytes: Array([[UInt8]](repeating: texel, count: 4).joined()))
        scene.addMesh(name: "Quad", mesh: quad(tangent: tangent), material: TextureMaterial(
            color: Vector3(0.8, 0.8, 0.8), normal: .generated(normalMap, colorEncoding: .linear),
            specularStrength: 0, roughness: 1))
        let sun = scene.addLight(name: "Sun", type: .directional, intensity: 2, castsShadows: false,
                                 position: Vector3(3, 3, 3))
        sun.lookAt(target: .zero)
        return (scene, camera)
    }

    /// Mean of the middle half of the frame, inside the quad.
    private static func centreMean(_ image: RenderedImage) -> Double {
        var sum = 0
        var count = 0
        for y in (image.height / 4)..<(image.height * 3 / 4) {
            for x in (image.width / 4)..<(image.width * 3 / 4) {
                let base = (y * image.width + x) * 4
                sum += Int(image.rgba8Pixels[base]) + Int(image.rgba8Pixels[base + 1]) + Int(image.rgba8Pixels[base + 2])
                count += 3
            }
        }
        return Double(sum) / Double(max(count, 1))
    }

    /// A triangle's dP/du and dP/dv.
    private static func uvGradients(_ corners: [Vertex]) -> (Vector3, Vector3) {
        let edge1 = corners[1].position - corners[0].position
        let edge2 = corners[2].position - corners[0].position
        let uv1 = Vector2(corners[1].uv.x - corners[0].uv.x, corners[1].uv.y - corners[0].uv.y)
        let uv2 = Vector2(corners[2].uv.x - corners[0].uv.x, corners[2].uv.y - corners[0].uv.y)
        let determinant = uv1.x * uv2.y - uv2.x * uv1.y
        return ((edge1 * uv2.y - edge2 * uv1.y) / determinant, (edge2 * uv1.x - edge1 * uv2.x) / determinant)
    }

    private static func firstMesh(in nodes: [SceneNodeAsset]) -> MeshAsset? {
        for node in nodes {
            if let mesh = node.mesh { return mesh }
            if let mesh = firstMesh(in: node.children) { return mesh }
        }
        return nil
    }

    private static func atomicBaseLibrary(_ device: MTLDevice) throws -> MTLLibrary {
        let bundles = [Bundle(for: VertexTangentConsumerTests.self), Bundle.main]
        for bundle in bundles {
            if let url = bundle.url(forResource: "Atomic_AtomicBase", withExtension: "bundle"),
               let resources = Bundle(url: url),
               let library = try? device.makeDefaultLibrary(bundle: resources) {
                return library
            }
        }
        throw XCTSkip("AtomicBase shader library unavailable")
    }
}
