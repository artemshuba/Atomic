import CoreGraphics
import ImageIO
import XCTest
@testable import AtomicBase

/// How the path tracer lays maps on a surface (`MaterialTextureMapping`): as the raster does, in world space
/// or through a furniture part's own frame, and with a map's mean where it samples none.
@MainActor
final class PathTracerTextureMappingTests: XCTestCase {
    private static let side = 64

    /// A map whose red is 0 in its first half and 255 in its second, along u (`alongU`) or down v.
    private func halves(alongU: Bool) -> TextureReference {
        let size = 16
        var bytes = [UInt8](repeating: 255, count: size * size * 4)
        for y in 0..<size {
            for x in 0..<size {
                let isFirst = (alongU ? x : y) < size / 2
                let i = (y * size + x) * 4
                bytes[i] = isFirst ? 0 : 255
                bytes[i + 1] = 0
                bytes[i + 2] = 0
            }
        }
        return .generated(TextureAsset(width: size, height: size, pixelFormat: .rgba8Unorm, bytes: bytes),
                          colorEncoding: .linear)
    }

    /// Reds of a path-traced 1 m plane filling the picture, seen from above under an even sky.
    private func trace(_ material: any Material, plane: Mesh = Primitives.plane(width: 1, depth: 1),
                       position: Vector3 = .zero, renderer: MetalRenderer? = nil) async throws -> [Int] {
        let renderer = try renderer ?? MetalRenderer()
        renderer.renderMode = .pathTracer
        renderer.pathTracerSettings.samplingBudget = .fixedSamples(32)
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(1, 1, 1), colorEncoding: .linear), ambientLight: .color(Vector3(1, 1, 1)),
            lighting: SceneEnvironmentLighting(color: Vector3(1, 1, 1), colorEncoding: .linear, intensity: 1)))
        scene.addMesh(name: "Plane", mesh: plane, material: material, position: position)
        let camera = scene.addCamera(position: position + Vector3(0, 5, 0), rotation: Vector3(-.pi / 2, 0, 0), fov: 10,
                                     near: 1, far: 10)
        let image = try await unwrapped(renderer.renderPathTracerImage(
            scene: scene, camera: camera, size: CGSize(width: Self.side, height: Self.side),
            options: RenderImageOptions(supersampleFactor: 1, includesPostProcessing: false), onSampleProgress: nil))
        return stride(from: 0, to: image.rgba8Pixels.count, by: 4).map { Int(image.rgba8Pixels[$0]) }
    }

    private func unwrapped(_ image: RenderedImage?) throws -> RenderedImage { try XCTUnwrap(image) }

    /// A plane whose UVs say nothing, so only its place in the world can map it.
    private var planeWithoutUVs: Mesh {
        let plane = Primitives.plane(width: 1, depth: 1)
        return Mesh(vertices: plane.vertices.map { var vertex = $0; vertex.uv = .zero; return vertex },
                    indices: plane.indices)
    }

    private func worldMapped(_ diffuse: TextureReference) -> TextureMaterial {
        let material = TextureMaterial(diffuse: diffuse, roughness: 1, cullMode: .none)
        material.textureMapping = .worldTriplanar
        return material
    }

    /// The mean red of the left and right middle of the picture.
    private func sides(_ reds: [Int]) -> (left: Int, right: Int) {
        func mean(_ columns: Range<Int>) -> Int {
            let values = (20..<44).flatMap { row in columns.map { reds[row * Self.side + $0] } }
            return values.reduce(0, +) / values.count
        }
        return (mean(10..<26), mean(38..<54))
    }

    func testWorldMappedMapsFollowTheWorld() async throws {
        func sides(at x: Float) async throws -> (left: Int, right: Int) {
            try await self.sides(trace(worldMapped(halves(alongU: true)), plane: planeWithoutUVs,
                                       position: Vector3(x, 0, 0.5)))
        }

        let here = try await sides(at: 0.5)
        let shifted = try await sides(at: 1)
        XCTAssertGreaterThan(here.right, here.left + 60, "red grows with world x, whatever the UVs")
        XCTAssertGreaterThan(shifted.left, shifted.right + 60, "half a window on, the halves change places")
    }

    /// A host shader's world-mapped bake is what the path tracer draws of it.
    func testAWorldMappedBakeStandsForItsShader() async throws {
        let shader = ShaderMaterial(shaderID: "test.unregistered.path-traced")
        shader.baked = worldMapped(halves(alongU: true))
        let (left, right) = try await sides(trace(shader, plane: planeWithoutUVs, position: Vector3(0.5, 0, 0.5)))

        XCTAssertGreaterThan(right, left + 60)
    }

    /// A part's edge, whose width does not change, goes on through its depth; its end does not.
    func testAPartsEdgeIsNotSmeared() async throws {
        func spread(grain: Vector3) async throws -> Int {
            let plane = Primitives.plane(width: 1, depth: 1)
            let face = Mesh(vertices: plane.vertices.map { plain in
                var vertex = plain
                vertex.uv = Vector2(plain.position.x, 0)
                vertex.uv1 = Vector2(0.3, plain.position.z + 8)
                vertex.tangent = VertexTangent(grain)
                return vertex
            }, indices: plane.indices)
            let material = TextureMaterial(diffuse: halves(alongU: false), roughness: 1, cullMode: .none)
            material.textureMapping = .partUV
            let reds = try await trace(material, plane: face)
            let column = (8..<56).map { reds[$0 * Self.side + 32] }
            return try XCTUnwrap(column.max()) - XCTUnwrap(column.min())
        }

        let edge = try await spread(grain: Vector3(1, 0, 0))
        let end = try await spread(grain: Vector3(0, 1, 0))
        XCTAssertGreaterThan(edge, 60)
        XCTAssertLessThan(end, 20)
    }

    /// Tracers that sample no maps see a mapped surface's mean, not the white factor over its map.
    func testUnmappedTracersSeeTheMean() throws {
        let material = worldMapped(halves(alongU: true))
        material.meanDiffuseColor = Vector3(0.5, 0.25, 0.125)
        let scene = Scene()
        scene.addMesh(name: "Plane", mesh: planeWithoutUVs, material: material)
        let camera = scene.addCamera(position: Vector3(0, 5, 0), rotation: Vector3(-.pi / 2, 0, 0))
        let component = try XCTUnwrap(camera.getComponent(CameraComponent.self))
        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: component)
        let triangle = try XCTUnwrap(MetalPathTracerPass.packTriangles(from: snapshot).first)

        XCTAssertEqual(triangle.baseColorAndRoughness.x, 0.5, accuracy: 1e-4)
        XCTAssertEqual(triangle.baseColorAndRoughness.y, 0.25, accuracy: 1e-4)
        XCTAssertEqual(triangle.baseColorAndRoughness.z, 0.125, accuracy: 1e-4)
    }

    /// A file-backed map with no mean set: unmapped tracers see the mean read from the file, in linear
    /// space and weighted by alpha, not the white factor (which made probes treat a dark floor as white).
    func testUnmappedTracersReadAFileMapsMean() throws {
        // Left half opaque sRGB (128, 64, 32); right half fully transparent magenta that must not count.
        let size = 16
        var bytes = [UInt8](repeating: 0, count: size * size * 4)
        for y in 0..<size {
            for x in 0..<size {
                let i = (y * size + x) * 4
                if x < size / 2 {
                    bytes[i] = 128
                    bytes[i + 1] = 64
                    bytes[i + 2] = 32
                    bytes[i + 3] = 255
                }
            }
        }
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("mean-\(UUID().uuidString).png")
        defer { try? FileManager.default.removeItem(at: url) }
        try writePNG(bytes, size: size, to: url)

        let material = TextureMaterial(diffuse: TextureReference(url: url), roughness: 1, cullMode: .none)
        XCTAssertNil(material.meanDiffuseColor)
        let scene = Scene()
        scene.addMesh(name: "Plane", mesh: planeWithoutUVs, material: material)
        let camera = scene.addCamera(position: Vector3(0, 5, 0), rotation: Vector3(-.pi / 2, 0, 0))
        let component = try XCTUnwrap(camera.getComponent(CameraComponent.self))
        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: component)
        let triangle = try XCTUnwrap(MetalPathTracerPass.packTriangles(from: snapshot).first)

        // sRGB 128, 64 and 32 decode to linear 0.2158, 0.0513 and 0.0144.
        XCTAssertEqual(triangle.baseColorAndRoughness.x, 0.2158, accuracy: 2e-3)
        XCTAssertEqual(triangle.baseColorAndRoughness.y, 0.0513, accuracy: 2e-3)
        XCTAssertEqual(triangle.baseColorAndRoughness.z, 0.0144, accuracy: 2e-3)
    }

    private func writePNG(_ rgba: [UInt8], size: Int, to url: URL) throws {
        var pixels = rgba
        let image = try pixels.withUnsafeMutableBytes { raw -> CGImage in
            let context = try XCTUnwrap(CGContext(
                data: raw.baseAddress, width: size, height: size, bitsPerComponent: 8, bytesPerRow: size * 4,
                space: XCTUnwrap(CGColorSpace(name: CGColorSpace.sRGB)),
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
            return try XCTUnwrap(context.makeImage())
        }
        let destination = try XCTUnwrap(CGImageDestinationCreateWithURL(url as CFURL, "public.png" as CFString, 1, nil))
        CGImageDestinationAddImage(destination, image, nil)
        XCTAssertTrue(CGImageDestinationFinalize(destination))
    }

    /// Realtime frames collect no scene set for the tracer; a still after them must.
    func testAStillAfterRealtimeFramesSeesTheScene() async throws {
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        renderer.renderMode = .realtime
        let scene = Scene()
        scene.addMesh(name: "Plane", mesh: planeWithoutUVs, material: BasicMaterial(color: Vector3(1, 0, 0)))
        let camera = scene.addCamera(position: Vector3(0, 5, 0), rotation: Vector3(-.pi / 2, 0, 0), fov: 10,
                                     near: 1, far: 10)
        _ = await renderer.renderAccumulatedImage(scene: scene, camera: camera,
                                                  size: CGSize(width: 32, height: 32), frames: 2)

        let reds = try await trace(BasicMaterial(color: Vector3(0, 0, 0), roughness: 1), plane: planeWithoutUVs,
                                   renderer: renderer)
        XCTAssertLessThan(reds[32 * Self.side + 32], 120, "the black plane is in the picture")
    }
}
