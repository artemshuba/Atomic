//
//  VertexTangentTests.swift
//  AtomicBaseTests
//
// Authored vertex tangents: the packing, the JSON `.amesh` field,
//  and raster normal mapping that follows the authored frame where a mesh has one.
//

import Foundation
import Metal
import XCTest
@testable import AtomicBase

@MainActor
final class VertexTangentTests: XCTestCase {
    /// The packing's error bound on the direction: 10 bits per component give about 0.1°.
    private static let directionToleranceDegrees: Float = 0.2

    private let size = CGSize(width: 64, height: 64)

    // MARK: - Packing

    func testThePackingKeepsTheDirectionAndTheSign() {
        let directions = [Vector3(1, 0, 0), Vector3(0, -1, 0), Vector3(0.3, -0.5, 0.81), Vector3(-0.7, 0.1, -0.2)]
        for direction in directions {
            for sign: Float in [1, -1] {
                let tangent = VertexTangent(direction, bitangentSign: sign)
                let unit = direction.normalized()
                let cosine = Vector3.dot(tangent.direction.normalized(), unit)
                let degrees = acos(min(cosine, 1)) * 180 / .pi
                XCTAssertLessThan(degrees, Self.directionToleranceDegrees, "\(direction) came back \(tangent.direction)")
                XCTAssertEqual(tangent.bitangentSign, sign)
                XCTAssertTrue(tangent.isAuthored)
            }
        }
    }

    func testNoTangentIsAllZeros() {
        XCTAssertEqual(VertexTangent.none.packed, 0)
        XCTAssertEqual(VertexTangent(.zero), .none, "a zero direction carries no tangent")
        XCTAssertEqual(Vertex(position: .zero, color: .zero).tangent, .none)
        XCTAssertEqual(VertexTangent.none.bitangentSign, 0)
        XCTAssertFalse(VertexTangent.none.isAuthored)
    }

    /// The bits Metal's `int1010102Normalized` reads: x in the low 10 bits, the sign in the top 2.
    func testTheBitsAreMetalsLayout() {
        XCTAssertEqual(VertexTangent(Vector3(1, 0, 0)).packed, 511 | 0b01 << 30)
        XCTAssertEqual(VertexTangent(Vector3(0, 0, -1), bitangentSign: -1).packed, (0x3FF - 510) << 20 | 0b11 << 30)
    }

    // MARK: - Mesh files

    func testTheJSONMeshReadsTangents() async throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("atomic-vertex-tangents-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }

        let json = """
        {"vertices":[{"position":[0,0,0],"tangent":[0,2,0,-1]},{"position":[1,0,0]},{"position":[0,1,0]}],
         "indices":[0,1,2]}
        """
        let url = directory.appendingPathComponent("tangents.amesh")
        try Data(json.utf8).write(to: url)
        let registry = AssetRegistry(loaders: [AtomicMeshAssetLoader()])
        let asset = try await registry.load(AssetLoadRequest(url: url, requestedKind: .mesh),
                                            context: AssetLoadingContext(registry: registry))
        guard case .mesh(let mesh) = asset else { return XCTFail("expected a mesh") }

        XCTAssertEqual(mesh.vertices[0].tangent, VertexTangent(Vector3(0, 1, 0), bitangentSign: -1))
        XCTAssertEqual(mesh.vertices[1].tangent, .none)
    }

    // MARK: - Rendering

    /// A tangent along the UVs' own direction gives the frame the derivatives give.
    func testAnAuthoredTangentAlongTheUVsShadesLikeTheDerivedFrame() async throws {
        let renderer = try MetalRenderer()
        let derived = try await render(renderer, tangent: .none)
        let authored = try await render(renderer, tangent: VertexTangent(Vector3(1, 0, 0)))

        XCTAssertGreaterThan(derived.mean, 40, "the quad is lit")
        XCTAssertLessThan(Self.meanDifference(derived, authored), 1.5)
    }

    /// Turning the tangent a quarter turn, or flipping the bitangent, turns the mapped normal away
    /// from the light.
    func testTheMappedNormalFollowsTheAuthoredFrame() async throws {
        let renderer = try MetalRenderer()
        let derived = try await render(renderer, tangent: .none)
        let turned = try await render(renderer, tangent: VertexTangent(Vector3(0, 1, 0)))
        let mirrored = try await render(renderer, tangent: VertexTangent(Vector3(1, 0, 0), bitangentSign: -1))

        XCTAssertLessThan(turned.mean, derived.mean * 0.75, "a quarter turn (\(turned.mean) vs \(derived.mean))")
        XCTAssertLessThan(mirrored.mean, derived.mean * 0.75, "a flipped sign (\(mirrored.mean) vs \(derived.mean))")
    }

    /// A mirroring node transform flips the derived frame with the positions; the authored frame
    /// follows through the transform's handedness.
    func testAMirroringTransformKeepsTheAuthoredFrameRight() async throws {
        let renderer = try MetalRenderer()
        let mirror = Vector3(-1, 1, 1)
        // The raster pass does not flip the winding for a mirroring transform, so the mesh is wound
        // the other way to face the camera once mirrored.
        let derived = try await render(renderer, tangent: .none, scale: mirror)
        let authored = try await render(renderer, tangent: VertexTangent(Vector3(1, 0, 0)), scale: mirror)

        XCTAssertGreaterThan(derived.mean, 40, "the mirrored quad is drawn and lit")
        XCTAssertLessThan(Self.meanDifference(derived, authored), 1.5)
    }

    // MARK: - Helpers

    private struct Frame {
        var pixels: [UInt8]
        var mean: Double
    }

    /// A unit quad facing the camera, u along +x and v along +y, with a constant normal map that
    /// tilts the normal toward +u and +v, lit from (+x, +y, +z).
    private func render(_ renderer: MetalRenderer, tangent: VertexTangent,
                        scale: Vector3 = Vector3(1, 1, 1)) async throws -> Frame {
        let scene = Scene(environment: SceneEnvironment(background: .color(.zero, colorEncoding: .linear),
                                                        ambientLight: .none))
        let camera = scene.addCamera(position: Vector3(0, 0, 3), lookAt: .zero, fov: 30)
        let mirrors = scale.x * scale.y * scale.z < 0
        scene.addMesh(name: "Quad", mesh: Self.quad(tangent: tangent, reversed: mirrors), material: TextureMaterial(
            color: Vector3(0.8, 0.8, 0.8), normal: Self.tiltedNormalMap(), specularStrength: 0, roughness: 1),
            scale: scale)
        let sun = scene.addLight(name: "Sun", type: .directional, intensity: 2, castsShadows: false,
                                 position: Vector3(3, 3, 3))
        sun.lookAt(target: .zero)

        let rendered = await renderer.renderImage(scene: scene, camera: camera, size: size, supersampleFactor: 1)
        let image = try XCTUnwrap(rendered)
        return Self.centre(image)
    }

    private static func quad(tangent: VertexTangent, reversed: Bool) -> Mesh {
        let normal = Vector3(0, 0, 1)
        let corners: [(Vector3, Vector2)] = [
            (Vector3(-0.5, -0.5, 0), Vector2(0, 0)), (Vector3(0.5, -0.5, 0), Vector2(1, 0)),
            (Vector3(0.5, 0.5, 0), Vector2(1, 1)), (Vector3(-0.5, 0.5, 0), Vector2(0, 1)),
        ]
        let vertices = corners.map { position, uv in
            Vertex(position: position, color: Vector3(1, 1, 1), normal: normal, uv: uv, tangent: tangent)
        }
        let indices: [UInt32] = [0, 1, 2, 0, 2, 3]
        return Mesh(vertices: vertices, indices: reversed ? indices.reversed() : indices)
    }

    /// A 2×2 linear normal map of (0.5, 0.5, 0.707): half toward +u, half toward +v.
    private static func tiltedNormalMap() -> TextureReference {
        let texel: [UInt8] = [191, 191, 218, 255]
        let bytes = Array([[UInt8]](repeating: texel, count: 4).joined())
        let asset = TextureAsset(width: 2, height: 2, pixelFormat: .rgba8Unorm, bytes: bytes)
        return .generated(asset, colorEncoding: .linear)
    }

    /// The middle half of the frame, inside the quad.
    private static func centre(_ image: RenderedImage) -> Frame {
        var pixels: [UInt8] = []
        for y in (image.height / 4)..<(image.height * 3 / 4) {
            for x in (image.width / 4)..<(image.width * 3 / 4) {
                let base = (y * image.width + x) * 4
                pixels.append(contentsOf: image.rgba8Pixels[base..<(base + 3)])
            }
        }
        let mean = Double(pixels.reduce(0) { $0 + Int($1) }) / Double(max(pixels.count, 1))
        return Frame(pixels: pixels, mean: mean)
    }

    private static func meanDifference(_ a: Frame, _ b: Frame) -> Double {
        let total = zip(a.pixels, b.pixels).reduce(0) { $0 + abs(Int($1.0) - Int($1.1)) }
        return Double(total) / Double(max(a.pixels.count, 1))
    }
}
