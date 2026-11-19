//
//  ImpostorTests.swift
//  AtomicBaseTests
//
//  `MetalRenderer.renderImpostor`: a model's albedo from several sides in one atlas, with coverage
//  from rendering over black and over white, on crossed cards; and its normals in the cards' tangent
//  space, which light the cards as the model is lit.
//
import XCTest
@testable import AtomicBase

@MainActor
final class ImpostorTests: XCTestCase {
    private func pixels(_ reference: TextureReference?) throws -> TextureAsset {
        guard case .generated(let asset)? = reference?.source else {
            XCTFail("expected generated pixels")
            throw XCTSkip("no pixels")
        }
        return asset
    }

    func testImpostorShowsTheModelFromEachSideWithItsCoverage() async throws {
        let renderer = try MetalRenderer()
        // A red block, half as wide as it is tall, standing on the origin.
        let block = Primitives.cube(size: 1)
        let tall = Mesh(vertices: block.vertices.map { vertex in
            var v = vertex
            v.position = Vector3(v.position.x * 0.5, v.position.y + 0.5, v.position.z * 0.5)
            return v
        }, indices: block.indices)
        let red = BasicMaterial(color: Vector3(1, 0, 0), lightingEnabled: false)
        let rendered = await renderer.renderImpostor(
            of: [ImpostorPart(mesh: tall, material: red)], sides: 2, resolution: 32, normalMapped: false)
        let impostor = try XCTUnwrap(rendered)

        XCTAssertEqual(impostor.mesh.vertices.count, 8, "four corners per card")
        XCTAssertEqual(impostor.mesh.indices.count, 24, "both faces of two cards")
        XCTAssertTrue(impostor.mesh.vertices.allSatisfy { $0.normal == Vector3(0, 1, 0) }, "cards light from above")
        let bounds = try XCTUnwrap(impostor.mesh.bounds)
        XCTAssertEqual(bounds.min.y, 0, accuracy: 0.05, "the cards cover the model's height")
        XCTAssertEqual(bounds.max.y, 1, accuracy: 0.05)

        let color = try pixels(impostor.material.diffuseTexture)
        let coverage = try pixels(impostor.material.opacityTexture)
        XCTAssertEqual(color.width, 64)
        XCTAssertEqual(color.height, 32)
        for side in 0..<2 {
            let centre = (16 * 64 + side * 32 + 16) * 4
            XCTAssertGreaterThan(coverage.bytes[centre], 200, "side \(side): the block covers the tile's centre")
            XCTAssertGreaterThan(color.bytes[centre], 200, "side \(side): red")
            XCTAssertLessThan(color.bytes[centre + 1], 40, "side \(side): red")
            let corner = (1 * 64 + side * 32 + 1) * 4
            XCTAssertEqual(coverage.bytes[corner], 0, "side \(side): nothing at the corner")
            XCTAssertGreaterThan(color.bytes[corner], 200, "side \(side): empty texels take the model's colour")
        }
        XCTAssertGreaterThan(impostor.material.surface.opacityThreshold, 0, "the cards are alpha-tested")
        XCTAssertNil(impostor.material.normalTexture)
    }

    /// A block turned 45° about y shows two faces from each side, their normals half toward the
    /// card's left and half toward its right: the atlas holds them in the card's tangent space, and
    /// a light from the right brightens the right half of the drawn card.
    func testNormalMappedImpostorKeepsTheModelsNormals() async throws {
        let renderer = try MetalRenderer()
        let turn = Float.pi / 4
        let block = Primitives.cube(size: 1)
        let turned = Mesh(vertices: block.vertices.map { vertex in
            var v = vertex
            func rotate(_ p: Vector3) -> Vector3 {
                Vector3(p.x * cos(turn) + p.z * sin(turn), p.y, -p.x * sin(turn) + p.z * cos(turn))
            }
            v.position = rotate(v.position)
            v.normal = rotate(v.normal)
            return v
        }, indices: block.indices)
        let grey = BasicMaterial(color: Vector3(0.6, 0.6, 0.6))
        let rendered = await renderer.renderImpostor(of: [ImpostorPart(mesh: turned, material: grey)], sides: 1,
                                                     resolution: 32)
        let impostor = try XCTUnwrap(rendered)

        XCTAssertEqual(impostor.mesh.vertices.count, 8, "each face of the card has its own corners")
        XCTAssertTrue(impostor.mesh.vertices.allSatisfy(\.tangent.isAuthored), "the cards carry tangents")
        XCTAssertEqual(Set(impostor.mesh.vertices.map(\.normal.z)), [1, -1], "front and back face their sides")

        // Seen along −z, the turned block's two faces lean toward −x (left) and +x (right).
        let normals = try pixels(impostor.material.normalTexture)
        let left = (16 * 32 + 10) * 4
        let right = (16 * 32 + 22) * 4
        XCTAssertEqual(Int(normals.bytes[left]), 37, accuracy: 6, "x ≈ −0.71 on the left face")
        XCTAssertEqual(Int(normals.bytes[right]), 218, accuracy: 6, "x ≈ +0.71 on the right face")
        XCTAssertEqual(Int(normals.bytes[left + 1]), 128, accuracy: 6, "no tilt up or down")
        XCTAssertEqual(Int(normals.bytes[right + 2]), 218, accuracy: 6, "z ≈ 0.71 toward the camera")

        // Drawn and lit from +x, the right half of the card is the bright one.
        let scene = Scene(environment: SceneEnvironment(background: .color(.zero, colorEncoding: .linear),
                                                        ambientLight: .none))
        let camera = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero, fov: 30)
        scene.addMesh(name: "Impostor", mesh: impostor.mesh, material: impostor.material)
        let sun = scene.addLight(name: "Sun", type: .directional, intensity: 2, castsShadows: false,
                                 position: Vector3(5, 0, 1))
        sun.lookAt(target: .zero)
        let drawn = await renderer.renderImage(scene: scene, camera: camera, size: CGSize(width: 64, height: 64),
                                               supersampleFactor: 1)
        let image = try XCTUnwrap(drawn)
        let leftPixel = Int(image.rgba8Pixels[(32 * 64 + 26) * 4])
        let rightPixel = Int(image.rgba8Pixels[(32 * 64 + 38) * 4])
        XCTAssertGreaterThan(rightPixel, leftPixel + 40, "lit side \(rightPixel), shadow side \(leftPixel)")
    }
}
