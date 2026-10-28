import XCTest
@testable import AtomicBase

/// Analytical pixel references, independent of the shader's derivative implementation.
@MainActor
final class MaterialTangentFrameTests: XCTestCase {
    func testMirroredAndRotatedUVNormalsMatchWorldDirections() async throws {
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        renderer.debugViewMode = .normals
        let texel: [UInt8] = [204, 166, 221, 255]
        let normal = Vector3(Float(texel[0]) / 255 * 2 - 1,
                             Float(texel[1]) / 255 * 2 - 1,
                             Float(texel[2]) / 255 * 2 - 1).normalized()
        for scale in [Vector2(1, 1), Vector2(-1, 1), Vector2(1, -1), Vector2(-1, -1)] {
            for angle: Float in [0, .pi / 2] {
                let material = TextureMaterial(normal: .generated(.rgba8Unorm(width: 1, height: 1, bytes: texel),
                    colorEncoding: .linear), uvTransform: .init(scale: scale))
                let scene = Scene()
                let node = scene.addMesh(name: "Normal plane", mesh: Primitives.quad(size: 2), material: material)
                node.rotation.z = angle
                let camera = scene.addCamera(position: Vector3(0, 0, 3), lookAt: .zero)
                let x = normal.x * scale.x, y = normal.y * scale.y
                let expected = Vector3(x * cos(angle) - y * sin(angle),
                                       x * sin(angle) + y * cos(angle), normal.z)
                try await assertNormal(expected, scene: scene, camera: camera, renderer: renderer,
                                       message: "UV scale \(scale), rotation \(angle)")
            }
        }
    }

    func testCollapsedUVsPreserveFiniteGeometricNormal() async throws {
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        renderer.debugViewMode = .normals
        let material = TextureMaterial(normal: .generated(.rgba8Unorm(width: 1, height: 1,
            bytes: [204, 166, 221, 255]), colorEncoding: .linear), uvTransform: .init(scale: .zero))
        let scene = Scene()
        scene.addMesh(name: "Normal plane", mesh: Primitives.quad(size: 2), material: material)
        let camera = scene.addCamera(position: Vector3(0, 0, 3), lookAt: .zero)
        try await assertNormal(Vector3(0, 0, 1), scene: scene, camera: camera, renderer: renderer,
                               message: "Collapsed UVs have no tangent frame")
        material.normalTexture = nil
        material.displacementTexture = .generated(.rgba8Unorm(width: 1, height: 1,
            bytes: [255, 255, 255, 255]), colorEncoding: .linear)
        material.textureFactors.displacementScale = 0.1
        try await assertNormal(Vector3(0, 0, 1), scene: scene, camera: camera, renderer: renderer,
                               message: "Height-only relief also has no tangent directions")
    }

    private func assertNormal(_ normal: Vector3, scene: Scene, camera: Node, renderer: MetalRenderer,
                              message: String, file: StaticString = #filePath, line: UInt = #line) async throws {
        for accumulated in [false, true] {
            let output: RenderedImage?
            if accumulated {
                output = await renderer.renderAccumulatedImage(scene: scene, camera: camera,
                    size: CGSize(width: 64, height: 64), frames: 2)
            } else {
                output = await renderer.renderImage(scene: scene, camera: camera,
                    size: CGSize(width: 64, height: 64), supersampleFactor: 1)
            }
            let image = try XCTUnwrap(output)
            let expected = [normal.x, normal.y, normal.z].map { component -> Int in
                let linear = Double(component * 0.5 + 0.5)
                let sRGB = linear <= 0.0031308 ? linear * 12.92 : 1.055 * pow(linear, 1 / 2.4) - 0.055
                return Int((sRGB * 255).rounded())
            }
            for y in 29...34 { for x in 29...34 { for channel in 0..<3 {
                XCTAssertEqual(Int(image.rgba8Pixels[(y * image.width + x) * 4 + channel]), expected[channel],
                    accuracy: 2, "\(message), accumulated=\(accumulated), channel=\(channel)", file: file, line: line)
            } } }
        }
    }
}
